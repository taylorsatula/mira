#!/usr/bin/env python3
"""
MIRA's FastAPI entry point and the one place the process is wired.

`lifespan` constructs every process-global singleton in a fixed order and
raises `RuntimeError` naming the failed component, so a broken dependency
stops the boot instead of surfacing later as a degraded turn: thread-pool
sizing, Vault secret preload, announcement, embeddings provider, continuum
repository, model_configs routes, LLMProvider, dialect-registry warm-up, the
lt_memory factory, and the CNS orchestrator. The Valkey flush then drops
every key outside `clients.valkey_client.BOOT_FLUSH_PRESERVE_PREFIXES`;
sessions, CSRF tokens, rate limits, pending memories, and compaction reports
survive a restart only because they are in that tuple. Scheduled-job
registration and `scheduler_service.start()` follow the orchestrator because
the jobs are registered with its event bus. Shutdown drains in reverse order:
scheduler, WebSocket connections, event bus, Valkey, the singletons, and the
MCP session-manager task group last.

`create_app` adds middleware in reverse-visibility order (CORS, when enabled,
is registered last and therefore outermost), installs the handlers that map
`APIError` codes onto HTTP status and flatten the auth ladder's error
envelope, mounts the routers, and then mounts the browser client. Every name
in `UI_BROWSER_FILES` is checked against `UI_BROWSER_DIR` at construction so a
missing page fails the boot rather than the first request for it. The
MCP sub-app mounts only under its config flag.

`main` parses `--firehose`, serves under Hypercorn with HTTP/2 preferred, runs
the pre-server POST gate before the port binds, and after a graceful shutdown
exits `utils.self_restart.RESTART_EXIT_CODE` when a restart was requested, so
the supervisor respawns the process instead of it lingering.
"""

import argparse
import asyncio
import logging
import os
import signal
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from utils.logging_config import setup_colored_root_logging, setup_anthropic_sdk_logging
setup_colored_root_logging(log_level=logging.WARNING, fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# Deployment installs set MIRA_LOG_DIR=/opt/mira/logs (systemd unit, macOS
# launcher, s6 run script). Everywhere else the relative default keeps the
# import pure-Python instead of touching a machine-level install path.
setup_anthropic_sdk_logging(log_dir=os.environ.get("MIRA_LOG_DIR", "logs"))

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import http_exception_handler
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from auth import api as auth_api
from auth.mode import auth_mode
from auth.remote_gate import RemoteGateMiddleware, router as remote_gate_router
from auth.security_middleware import SecurityHeadersMiddleware
from config.config_manager import config
from config.announcement import load_announcement
from cns.api import data, actions, health, websocket_chat, tool_config, trigger_rules, update
from cns.api import chat as chat_api
from cns.api import files as files_api
from cns.api import heartbeat_api
from cns.api import location
from cns.api import voice_stream
from cns.api.base import APIError, create_error_response, generate_request_id
from utils.scheduler_service import scheduler_service
from utils.scheduled_tasks import initialize_all_scheduled_tasks

logging.getLogger('apscheduler.executors.default').setLevel(logging.WARNING)
logging.getLogger('apscheduler.scheduler').setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# The in-tree browser client. Resolved from this file, not the process cwd, so
# the pages serve regardless of where the server is launched from.
UI_BROWSER_DIR = Path(__file__).resolve().parent / "ui" / "browser"

# Every file the page routes below serve by path. Checked at app construction
# so a missing file fails the boot, not the first page request.
UI_BROWSER_FILES = (
    "chat/index.html",
    "voicemode/index.html",
    "memories/index.html",
    "domaindocs/index.html",
    "settings/index.html",
    "verify-magic-link/index.html",
    "favicon.ico",
    "apple-touch-icon.png",
    "manifest.json",
)

# The shell (pages, manifest, icons) carries no version in its URL, so without
# a header browsers cache it heuristically and an installed PWA keeps launching
# a stale shell. no-cache forces a refetch on every load; FileResponse does not
# answer conditional requests, so this is a full GET, not a 304. /assets stays
# on the ?v= tag instead.
_APP_SHELL_HEADERS = {"Cache-Control": "no-cache"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    
    logger.info("  Starting MIRA...\n\n\n")
    logger.info("====================")

    # Two-mode identity bootstrap: `single` auto-provisions its local account
    # lazily through GET /v1/auth/local/session on first visit; `multi`
    # bootstraps through public signup and magic links. Neither mode seeds
    # anything at boot.
    logger.info(f"Auth mode: {auth_mode()}")


    from anyio import to_thread
    thread_limit = config.api_server.sync_endpoint_thread_limit
    to_thread.current_default_thread_limiter().total_tokens = thread_limit
    logger.info(f"FastAPI thread pool configured for {thread_limit} concurrent threads")

    logger.info("Pre-initializing singleton resources...")

    # Preload all Vault secrets into memory cache (prevents token expiration issues)
    from clients.vault_client import preload_secrets
    try:
        preload_secrets()
    except Exception as e:
        logger.critical(f"Failed to preload Vault secrets: {e}")
        raise RuntimeError(f"vault initialization failed - cannot start MIRA: {e}") from e

    try:
        load_announcement()
    except Exception as e:
        logger.critical(f"Failed to load announcement config: {e}")
        raise RuntimeError(f"announcement loading failed - cannot start MIRA: {e}") from e

    # Initialize the embeddings provider named by the embedding_config row
    from clients.embeddings_provider import get_embeddings_provider
    try:
        embeddings_provider = get_embeddings_provider()
    except Exception as e:
        logger.critical(f"Failed to initialize embeddings provider: {e}")
        raise RuntimeError(f"embeddings initialization failed - cannot start MIRA: {e}") from e
    logger.info(f"Embeddings provider initialized: {type(embeddings_provider).__name__}")
    
    from cns.infrastructure.continuum_repository import get_continuum_repository
    try:
        continuum_repo = get_continuum_repository()
    except Exception as e:
        logger.critical(f"Failed to initialize continuum repository: {e}")
        raise RuntimeError(f"continuum repository initialization failed - cannot start MIRA: {e}") from e
    logger.info("Continuum repository initialized with connection pool")

    # Load the fixed model_configs routes from database (fail-fast at startup)
    from utils.user_context import load_model_configs
    try:
        load_model_configs()
    except Exception as e:
        logger.critical(f"Failed to load model_configs routes: {e}")
        raise RuntimeError(f"model_configs loading failed - cannot start MIRA: {e}") from e
    logger.info("model_configs routes loaded from database")

    # No payments surface in mira-OSS; cost visibility lives in utils/cost_accumulator.py.

    # LLMProvider is core infrastructure owned by main: Mira cannot operate
    # without it, so it constructs here rather than nested inside whichever
    # component happened to need it first.
    from clients.llm_provider import get_llm_provider
    try:
        shared_llm_provider = get_llm_provider()
    except Exception as e:
        logger.critical(f"Failed to initialize LLMProvider: {e}")
        raise RuntimeError(f"llm_provider initialization failed - cannot start MIRA: {e}") from e

    # Warm the dialect registry: importing every dialect module (including the
    # anthropic SDK) is slow enough that doing it lazily would land on the
    # first LLM request of every fresh process instead of here at boot.
    from clients.llm.dialect_registry import get_registry
    get_registry().discover()

    logger.info("Initializing lt_memory factory...")
    try:
        from utils.database_session_manager import get_shared_session_manager
        from lt_memory.factory import get_lt_memory_factory

        lt_memory_factory = get_lt_memory_factory(
            session_manager=get_shared_session_manager(),
            embeddings_provider=embeddings_provider,
            llm_provider=shared_llm_provider,
            continuum_repo=continuum_repo
        )
        logger.info("lt_memory factory initialized as singleton")
    except Exception as e:
        logger.critical(f"Failed to initialize lt_memory factory: {e}")
        raise RuntimeError(f"lt_memory initialization failed - cannot start MIRA: {e}") from e

    # Global memory store: advisory. A configured store that fails leaves the
    # instance serving with the local copy's last contents; nothing is shared
    # until the next restart. KeyError/FileNotFoundError are the missing-token
    # cases from Vault; a Vault policy failure (PermissionError) propagates.
    from lt_memory.global_store import GlobalMemoryStoreMismatch, replace_global_memories_from_store
    from clients.global_memory_store_client import GlobalMemoryStoreError
    try:
        store_result = replace_global_memories_from_store(lt_memory_factory.db, embeddings_provider)
        if store_result.configured:
            logger.info(f"Global memory store active: {store_result.memories_loaded} memories loaded into the local copy")
    except (GlobalMemoryStoreError, GlobalMemoryStoreMismatch, KeyError, FileNotFoundError) as e:
        logger.error(
            f"Global memory store unavailable: {e}. "
            "Shared memories are served from the last successful pull and nothing new is shared until restart."
        )
    except Exception as e:
        raise RuntimeError(f"global_memory_store initialization failed - cannot start MIRA: {e}") from e

    logger.info("Initializing continuum orchestrator...")
    from cns.integration.factory import create_cns_orchestrator
    from cns.services.orchestrator import initialize_orchestrator

    try:
        orchestrator = create_cns_orchestrator()
        initialize_orchestrator(orchestrator)
    except Exception as e:
        logger.critical(f"Failed to initialize CNS orchestrator: {e}")
        raise RuntimeError(f"cns_orchestrator initialization failed - cannot start MIRA: {e}") from e
    logger.info("CNS Orchestrator initialized as global singleton")

    logger.info("Flushing Valkey caches (preserving sessions, CSRF tokens, rate limits, pending memories and compaction reports)...")
    from clients.valkey_client import BOOT_FLUSH_PRESERVE_PREFIXES, get_valkey_client
    try:
        valkey_client = get_valkey_client()
        flushed_count = valkey_client.flush_except_whitelist(
            preserve_prefixes=list(BOOT_FLUSH_PRESERVE_PREFIXES)
        )
    except Exception as e:
        logger.critical(f"Failed to flush Valkey caches on startup: {e}")
        raise RuntimeError(f"valkey initialization failed - cannot start MIRA: {e}") from e
    logger.info(f"Flushed {flushed_count} cache keys from Valkey")

    # PlaywrightService is lazy — Chromium launches on first web_tool fetch,
    # auto-shuts down after idle timeout. Just verify the import works.
    try:
        from utils.playwright_service import PlaywrightService
        PlaywrightService.get_instance()  # Creates singleton, does NOT launch Chromium
        logger.info("PlaywrightService ready (Chromium launches on first use)")
    except ImportError as e:
        logger.warning(f"Playwright not available: {e}")
        logger.warning("web_tool will not be able to render JavaScript-heavy pages")

    logger.info("Event bus initialized (synchronous)")

    try:
        initialize_all_scheduled_tasks(scheduler_service)

        from utils.scheduled_tasks import (
            register_background_job_notice_job,
            register_segment_timeout_job,
            register_sidebar_dispatcher_job,
        )
        register_segment_timeout_job(scheduler_service, orchestrator.event_bus)

        register_sidebar_dispatcher_job(
            scheduler_service, orchestrator.tool_repo, orchestrator.event_bus
        )

        register_background_job_notice_job(scheduler_service)

        from utils.update_check import register_update_check_job
        register_update_check_job(scheduler_service)

        # Register the failover recovery probe (skips itself when the diverter
        # is disabled in config, so the POST required-job set stays untouched)
        from utils.failover_jobs import register_failover_probe_job
        register_failover_probe_job(scheduler_service)

        scheduler_service.start()
    except Exception as e:
        logger.critical(f"Failed to initialize scheduled task system: {e}")
        raise RuntimeError(f"scheduled_task_system initialization failed - cannot start MIRA: {e}") from e

    # First release check of this process. Not registered as the job's first
    # fire: an IntervalTrigger's initial run is one full interval out, so a
    # restarted instance would offer no verdict for 24h. Off the boot path on
    # the default executor — check_for_update() is a bounded network call
    # (FETCH_TIMEOUT_SECONDS) that never raises, and gating the bind on GitHub's
    # latency would be a boot availability risk for an advisory feature.
    from utils.update_check import check_for_update
    asyncio.get_running_loop().run_in_executor(None, check_for_update)

    # Collapse any segments stale during downtime through the existing event pipeline.
    # check_timeouts() publishes SegmentTimeoutEvent for stale segments; the bus is
    # synchronous, so each collapse (summary + extraction) finishes here, before the
    # server binds, and check_timeouts logs each one. The 6-hour
    # extract_unprocessed_segments sweep catches any that fail.
    from cns.services.segment_timeout_service import get_timeout_service
    timeout_service = get_timeout_service(orchestrator.event_bus)
    try:
        timeout_service.check_timeouts()
    except Exception as e:
        logger.critical(f"Startup stale-segment timeout check failed: {e}")
        raise RuntimeError(f"segment_timeout_check failed - cannot start MIRA: {e}") from e
    logger.info("Startup timeout check complete")

    from clients.vault_client import test_vault_connection
    vault_status = test_vault_connection()
    if vault_status["status"] != "success":
        logger.warning(f"Vault connection issue: {vault_status['message']}")

    # Lattice federation is first-class but opt-in via config.lattice.enabled.
    # When enabled the node must be reachable and the mira service secret must
    # authenticate before the process binds; when disabled nothing lattice is
    # imported at all.
    if config.lattice.enabled:
        logger.info("Initializing Lattice federation inbox poller...")
        try:
            from clients.lattice_client import get_lattice_client
            node_id = get_lattice_client().node_id()
        except Exception as e:
            logger.critical(f"Lattice federation is enabled but unusable: {e}")
            raise RuntimeError(f"lattice initialization failed - cannot start MIRA: {e}") from e
        from cns.services.federation_poller import start_federation_inbox_poller
        start_federation_inbox_poller()
        logger.info(f"Lattice federation enabled (node {node_id.hex()[:16]}…), inbox poller started")
    else:
        logger.info("Lattice federation disabled (enable via config.lattice.enabled=true)")


    # MCP /v1/mcp (mounted in create_app only when config.system.mcp_enabled):
    # mounted sub-apps receive no lifespan events, so the MCP session manager's
    # task group is entered here — once per process — and closed at the very
    # end of shutdown below.
    mcp_stack = AsyncExitStack()
    mcp_manager = getattr(app.state, "mcp_session_manager", None)
    if mcp_manager is not None:
        await mcp_stack.enter_async_context(mcp_manager.run())
        logger.info("MCP /v1/mcp session manager running (check_in tool available)")

    logger.info("MIRA startup complete")
    
    
    
    
    
    yield
    
    
    
    
    
    
    logger.info("Shutting down MIRA...")
    from cns.services.federation_poller import stop_federation_inbox_poller
    stop_federation_inbox_poller()
    scheduler_service.stop()
    
    if orchestrator.event_bus:
        orchestrator.event_bus.shutdown()
        logger.info("Event bus shutdown complete")
    
    from clients.valkey_client import get_valkey_client
    valkey = get_valkey_client()
    if valkey:
        await valkey.shutdown()
    
    logger.info("Cleaning up singleton resources...")

    try:
        lt_memory_factory = get_lt_memory_factory()
        if lt_memory_factory:
            lt_memory_factory.cleanup()
            logger.info("LT_Memory factory cleaned up")
    except Exception as e:
        logger.warning(f"Error cleaning up LT_Memory factory: {e}")

    try:
        from utils.playwright_service import PlaywrightService
        if PlaywrightService._instance:
            PlaywrightService._instance.shutdown()
            logger.info("PlaywrightService shutdown complete")
    except Exception as e:
        logger.warning(f"Error shutting down PlaywrightService: {e}")

    from utils.userdata_manager import clear_manager_cache
    clear_manager_cache()
    logger.info("UserDataManager cache cleared (SQLite connections closed)")

    from lt_memory.global_store import close_global_store
    close_global_store()

    from clients.postgres_client import PostgresClient as ShutdownPostgresClient
    ShutdownPostgresClient.close_all_pools()
    logger.info("PostgreSQL connection pools closed")
    
    from utils.database_session_manager import get_shared_session_manager
    get_shared_session_manager().cleanup()

    # MCP session manager task group closes last of all.
    await mcp_stack.aclose()
    logger.info("MIRA shutdown complete")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    
    app = FastAPI(
        title="MIRA",
        description="A lil Brain-in-a-Box",
        version=(Path(__file__).resolve().parent / "VERSION").read_text().strip(),
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    
    @app.exception_handler(ValidationError)
    async def validation_error_handler(request: Request, exc: ValidationError):
        """Handle Pydantic validation errors."""
        request_id = generate_request_id()
        errors = exc.errors()
        
        formatted_errors = []
        for error in errors:
            formatted_errors.append({
                "field": ".".join(str(loc) for loc in error["loc"]),
                "message": error["msg"],
                "type": error["type"]
            })
        
        response = create_error_response(
            APIError("VALIDATION_ERROR", "Request validation failed", {"errors": formatted_errors}),
            request_id
        )
        return JSONResponse(
            status_code=422,
            content=response.to_dict()
        )
    
    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(request: Request, exc: RequestValidationError):
        """Handle FastAPI request validation errors."""
        request_id = generate_request_id()
        errors = exc.errors()
        
        formatted_errors = []
        for error in errors:
            formatted_errors.append({
                "loc": error["loc"],
                "msg": error["msg"],
                "type": error["type"]
            })
        
        _ = create_error_response(
            APIError("REQUEST_VALIDATION_ERROR", "Invalid request format", {"detail": formatted_errors}),
            request_id
        )
        return JSONResponse(
            status_code=422,
            content={"detail": formatted_errors}
        )
    
    @app.exception_handler(StarletteHTTPException)
    async def starlette_http_exception_handler(request: Request, exc: StarletteHTTPException):
        """Handle HTTPExceptions raised with the standard error envelope as detail.

        The auth dependency ladder raises HTTPException(detail=<flat envelope
        dict>); FastAPI's default wrapper would nest it under "detail", which
        the TUI's error extractor misses. Flatten only when the detail carries
        the success/error envelope keys; string details keep the default
        {"detail": ...} shape for their non-TUI consumers.
        """
        detail = exc.detail
        if isinstance(detail, dict) and "success" in detail and "error" in detail:
            return JSONResponse(
                status_code=exc.status_code,
                headers=exc.headers,
                content=detail,
            )
        return await http_exception_handler(request, exc)
    
    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        """Handle custom API errors."""
        request_id = generate_request_id()
        response = create_error_response(exc, request_id)

        status_code = 400  # Default to bad request
        if exc.code == "NOT_FOUND":
            status_code = 404
        elif exc.code == "UNAUTHORIZED":
            status_code = 401
        elif exc.code == "FORBIDDEN":
            status_code = 403
        elif exc.code == "SERVICE_UNAVAILABLE":
            status_code = 503
        elif exc.code == "INTERNAL_ERROR":
            status_code = 500
        elif exc.code == "RATE_LIMIT_EXCEEDED":
            status_code = 429
        
        return JSONResponse(
            status_code=status_code,
            content=response.to_dict()
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """Handle all unhandled exceptions."""
        request_id = generate_request_id()
        
        logger.error(f"Unhandled exception (request_id: {request_id}): {exc}", exc_info=True)
        
        response = create_error_response(
            APIError("INTERNAL_ERROR", "An unexpected error occurred", {"request_id": request_id}),
            request_id
        )
        return JSONResponse(
            status_code=500,
            content=response.to_dict()
        )
    
    # Middleware stack (order matters — applied in reverse registration order)
    from utils.perf import PerfMiddleware
    app.add_middleware(PerfMiddleware)
    # CSP posture is governed by MIRA_CSP=strict|off (strict by default), parsed strictly when
    # this constructor runs (auth/security_middleware.py). It takes no
    # importmap hash: the browser client (ui/browser/) loads no import map.
    app.add_middleware(SecurityHeadersMiddleware)

    if config.api_server.enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.api_server.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["*"],
        )

    # Outermost layer: the optional remote gate. No-op for loopback peers and
    # for installs with no `mira/gate` secret in Vault; otherwise every
    # non-loopback HTTP/WebSocket request needs the gate cookie.
    app.add_middleware(RemoteGateMiddleware)
    
    app.include_router(health.router, prefix="/v1/api", tags=["health"])
    app.include_router(update.router, prefix="/v1/api", tags=["update"])  # Public update check
    # The auth surface mounts unconditionally in both modes; every caller
    # authenticates through the shared credential ladder (session cookie →
    # issued API token).
    app.include_router(auth_api.router, prefix="/v1/auth", tags=["auth"])
    app.include_router(remote_gate_router)
    app.include_router(chat_api.router, prefix="/v1/api", tags=["chat"])
    app.include_router(data.router, prefix="/v1/api", tags=["data"])
    app.include_router(actions.router, prefix="/v1/api", tags=["actions"])
    app.include_router(tool_config.router, prefix="/v1/api", tags=["tool_config"])
    app.include_router(trigger_rules.router, prefix="/v1/api", tags=["trigger_rules"])
    app.include_router(files_api.router, prefix="/v1/api", tags=["files"])
    app.include_router(location.router, prefix="/v1/api", tags=["location"])
    app.include_router(heartbeat_api.router, prefix="/v1/api", tags=["heartbeat"])
    app.include_router(voice_stream.router, prefix="/v1/api", tags=["voice"])  # /v1/api/voice/stream (NDJSON)
    app.include_router(websocket_chat.router, prefix="/v1", tags=["websocket"])  # /v1/ws/chat
    # MCP check-in endpoint (opt-in, config.system.mcp_enabled — default off).
    # Lazy import: disabled mode constructs nothing MCP-related at boot — no
    # SDK import, no app, no session manager. mount() parks the session
    # manager on app.state for the lifespan block below.
    if config.system.mcp_enabled:
        from cns.api import mcp as mcp_api
        mcp_api.mount(app)

    # No payments routes in mira-OSS; cost visibility lives in utils/cost_accumulator.py.

    # Performance monitoring (gated by mira.perf logger level)
    from utils.perf import register_perf_routes, install_db_instrumentation
    register_perf_routes(app)
    install_db_instrumentation()

    # Browser client (ui/browser/) — page routes, root meta files, and the
    # /assets static mount. It is a single-user-mode surface: pages gate
    # behind get_current_user_for_pages, so under `single` an unauthenticated
    # visit round-trips through /v1/auth/local/session and its cookie, and
    # under `multi` a page request gets the standard 401 envelope (mira-OSS
    # has no /login/ page). Root meta files and /assets carry no user data
    # and stay public so a gated page can still load its own JS/CSS.
    for relative_path in UI_BROWSER_FILES:
        required_file = UI_BROWSER_DIR / relative_path
        if not required_file.is_file():
            raise RuntimeError(f"Browser client file missing: {required_file}")

    page_dependencies = [Depends(auth_api.get_current_user_for_pages)]

    @app.get("/", include_in_schema=False)
    async def serve_root():
        return RedirectResponse(url="/chat")

    @app.get("/chat", include_in_schema=False, dependencies=page_dependencies)
    @app.get("/chat/", include_in_schema=False, dependencies=page_dependencies)
    async def serve_chat():
        return FileResponse(UI_BROWSER_DIR / "chat" / "index.html", headers=_APP_SHELL_HEADERS)

    @app.get("/memories", include_in_schema=False, dependencies=page_dependencies)
    @app.get("/memories/", include_in_schema=False, dependencies=page_dependencies)
    async def serve_memories():
        return FileResponse(UI_BROWSER_DIR / "memories" / "index.html", headers=_APP_SHELL_HEADERS)

    @app.get("/domaindocs", include_in_schema=False, dependencies=page_dependencies)
    @app.get("/domaindocs/", include_in_schema=False, dependencies=page_dependencies)
    async def serve_domaindocs():
        return FileResponse(UI_BROWSER_DIR / "domaindocs" / "index.html", headers=_APP_SHELL_HEADERS)

    @app.get("/settings", include_in_schema=False, dependencies=page_dependencies)
    @app.get("/settings/", include_in_schema=False, dependencies=page_dependencies)
    async def serve_settings():
        return FileResponse(UI_BROWSER_DIR / "settings" / "index.html", headers=_APP_SHELL_HEADERS)

    # Ungated: the multi-mode email sign-in lands here before any session exists.
    @app.get("/verify-magic-link", include_in_schema=False)
    @app.get("/verify-magic-link/", include_in_schema=False)
    async def serve_verify_magic_link():
        return FileResponse(UI_BROWSER_DIR / "verify-magic-link" / "index.html", headers=_APP_SHELL_HEADERS)

    @app.get("/voicemode", include_in_schema=False, dependencies=page_dependencies)
    @app.get("/voicemode/", include_in_schema=False, dependencies=page_dependencies)
    async def serve_voicemode():
        return FileResponse(UI_BROWSER_DIR / "voicemode" / "index.html", headers=_APP_SHELL_HEADERS)

    @app.get("/apple-touch-icon.png", include_in_schema=False)
    async def serve_apple_touch_icon():
        return FileResponse(UI_BROWSER_DIR / "apple-touch-icon.png", headers=_APP_SHELL_HEADERS)

    @app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon():
        return FileResponse(UI_BROWSER_DIR / "favicon.ico", headers=_APP_SHELL_HEADERS)

    @app.get("/manifest.json", include_in_schema=False)
    async def serve_manifest():
        return FileResponse(UI_BROWSER_DIR / "manifest.json", headers=_APP_SHELL_HEADERS)

    # Static assets (JS/CSS/fonts/images) — mounted after page routes.
    # StaticFiles raises at construction when the directory is missing.
    app.mount("/assets", StaticFiles(directory=UI_BROWSER_DIR / "assets"), name="assets")

    return app



async def _serve(app: FastAPI, hypercorn_config) -> None:
    """Serve under Hypercorn, stopping chat turns and closing chat WebSockets before Hypercorn waits on connections.

    Hypercorn's shutdown awaits `Server.wait_closed()`, which returns only after
    every open connection has ended, and runs the lifespan shutdown after that. A
    chat socket ends only when this side closes it, so the close happens in the
    shutdown trigger: left to the lifespan, one connected client keeps the process
    alive and not listening — a supervisor stop ends in SIGKILL, and a
    `restart_mira` restart never exits while a tab stays open. HTTP chat turns
    in flight are stopped first for the same reason: their worker threads keep
    the process alive until they finish. Passing a
    shutdown_trigger turns off Hypercorn's own signal handlers, so SIGINT and
    SIGTERM (the signal `utils/self_restart.py` sends) are installed here.
    """
    import hypercorn.asyncio
    from cns.api.chat import cancel_in_flight_turns
    from cns.api.websocket_chat import close_all_connections

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    # ACCEPTED-RESIDUAL (2026-12-04): scheduled-job provider calls (follow-up, background-job
    # notice, collapse/extraction) are not cancelled here; asyncio.run joins them at exit, so a
    # stop waits up to the supervisor's stop timeout before SIGKILL. Those paths tolerate a crash.
    async def shutdown_trigger() -> None:
        await stop.wait()
        stopped = cancel_in_flight_turns()
        if stopped:
            logger.warning("Shutdown stopped %d HTTP chat turn(s) in flight; each keeps its partial reply", stopped)
        logger.info("Shutdown signal received; closing WebSocket connections")
        try:
            await close_all_connections()
        except Exception:
            logger.error(
                "Closing WebSocket connections failed; shutdown continues, and a "
                "client still connected holds the process until it disconnects",
                exc_info=True,
            )
            return
        logger.info("WebSocket connections closed")

    await hypercorn.asyncio.serve(app, hypercorn_config, shutdown_trigger=shutdown_trigger)


def main():
    """Main entry point."""

    parser = argparse.ArgumentParser(description='MIRA - AI Assistant with persistent memory')
    parser.add_argument('--firehose', action='store_true',
                       help='Enable firehose mode: log all LLM API calls to firehose_output.json for debugging')
    args = parser.parse_args()

    # Firehose: toggle live with kill -USR1 $(systemctl show mira -p MainPID --value)
    if args.firehose:
        from utils.llm_tap import toggle as _toggle_traffic_tap
        _toggle_traffic_tap(None, None)

    try:
        logging.getLogger().setLevel(getattr(logging, config.system.log_level.upper(), logging.INFO))
        
        logger.info(f"Starting MIRA on {config.api_server.host}:{config.api_server.port}")
        
        # HTTP/2 is required to prevent connection blocking during streaming
        from hypercorn import Config
        
        logger.info("Starting with Hypercorn (HTTP/2 enabled)")
        
        hypercorn_config = Config()
        hypercorn_config.bind = [f"{config.api_server.host}:{config.api_server.port}"]
        hypercorn_config.alpn_protocols = ["h2", "http/1.1"]  # Prefer HTTP/2, fallback to HTTP/1.1
        hypercorn_config.log_level = config.api_server.log_level

        # NOTE (recorded topology decision): this assignment is a NO-OP — Hypercorn's
        # Config has never had a `forwarded_allow_ips` attribute, and no proxy-header
        # trust is configured anywhere. X-Forwarded-For is deliberately ignored:
        # no proxy ships with MIRA, so request.client.host is the socket peer. If a
        # reverse proxy is ever put in front of MIRA, add a loopback-gated
        # proxy-header middleware here rather than re-flagging this line.
        hypercorn_config.forwarded_allow_ips = ["127.0.0.1", "::1"]
        
        
        hypercorn_config.workers = config.api_server.workers

        from utils.power_on_self_test import run_pre_server_post_gate
        run_pre_server_post_gate()
        
        asyncio.run(_serve(create_app(), hypercorn_config))

        # An in-process restart request (bash_tool restart_mira) SIGTERMed
        # this process at the requesting turn's end; hypercorn's graceful
        # shutdown has drained every connection and run the lifespan
        # shutdown. Exit with the dedicated non-zero code so the supervisor
        # starts a fresh process (contract owner: utils/self_restart.py).
        from utils.self_restart import RESTART_EXIT_CODE, restart_pending
        if restart_pending():
            logger.warning(
                "Exiting with code %d: in-process restart was requested",
                RESTART_EXIT_CODE,
            )
            sys.exit(RESTART_EXIT_CODE)
        
    except Exception as e:
        logger.error(f"Failed to start: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
