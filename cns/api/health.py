"""
Health probes: public liveness plus token-gated thread diagnostics.

`GET /health` is unauthenticated. It answers status per component, plus this
process's `version` and `uptime_seconds` — both public by decision: `version` is
load-bearing, because `deploy/update.sh` polls this route and waits for the new
version to appear, and neither field tells a caller anything a port scan does
not already reveal. Per-component detail and diagnostics stay out of the public
response and go to the log. The database probe requires the core schema
(`schema_migrations` and `users`) rather than a bare `SELECT 1`, which answers
green on a database whose tables were emptied. Valkey is probed with a
PING because every turn takes its per-user lock there: with Valkey down no turn
can be served. An unreachable database, a missing core schema, or an unreachable
Valkey returns 503.

`GET /health/threads` and `GET /health/thread-dump` require the Vault
`diagnostics_token`; a token that is not configured returns 503 instead of
skipping the check. Both read in-memory monitors only, which is why they are
async while every other route in this directory is sync.

`_PROCESS_START` is captured at import during app assembly, so `uptime_seconds`
is this process's age, not the host's.
"""
import logging
import secrets
import time

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import JSONResponse

from .base import BaseHandler, ErrorResponse, SuccessResponse, create_success_response
from clients.postgres_client import PostgresClient
from utils.timezone_utils import utc_now, format_utc_iso
from utils.thread_monitor import ThreadMonitor
from utils.scheduled_task_monitor import ScheduledTaskMonitor
from utils.release_identity import get_current_version

logger = logging.getLogger(__name__)

router = APIRouter()

DIAGNOSTICS_TOKEN_HEADER = "X-MIRA-Diagnostics-Token"

# Captured at import during app assembly — the effective process start for uptime reporting.
_PROCESS_START = time.time()


class HealthEndpoint(BaseHandler):
    """Health endpoint handler with basic system checks."""

    def process_request(self, **params) -> SuccessResponse | ErrorResponse:
        """Check system health components."""
        start_time = time.time()
        components: dict[str, dict] = {}
        overall_status = "healthy"

        # Unauthenticated endpoint: status only in the response — detail goes to the log.
        try:
            # DECLINED-ALTERNATIVE: a bare SELECT 1 — it answers green on an
            # emptied database too (an update interrupted while putting data
            # back, or a lost volume, leaves one under a live server;
            # witnessed: the Fedora Q13 failed-restore run). The health
            # contract is "can serve turns", which needs the core schema.
            db = PostgresClient("mira_service")
            row = db.execute_single(
                "SELECT to_regclass('public.schema_migrations') IS NOT NULL AS has_ledger, "
                "to_regclass('public.users') IS NOT NULL AS has_users"
            )
            if not row or not all(row.values()):
                raise RuntimeError("core schema missing (schema_migrations or users)")
            components["database"] = {"status": "healthy", "latency_ms": round((time.time() - start_time) * 1000, 1)}
        except Exception as e:
            logger.error("Health check: database unreachable or core schema missing", exc_info=e)
            components["database"] = {"status": "unhealthy"}
            overall_status = "unhealthy"

        try:
            from clients.valkey_client import get_valkey_client
            get_valkey_client().ping()
            components["valkey"] = {"status": "healthy"}
        except Exception as e:
            logger.error("Health check: Valkey unreachable", exc_info=e)
            components["valkey"] = {"status": "unhealthy"}
            overall_status = "unhealthy"

        components["system"] = {
            "status": "healthy",
            "uptime_seconds": int(time.time() - _PROCESS_START),
            "version": get_current_version()
        }

        total_time = round((time.time() - start_time) * 1000, 1)

        health_data: dict = {
            "status": overall_status,
            "timestamp": format_utc_iso(utc_now()),
            "components": components,
            "meta": {
                "check_duration_ms": total_time,
                "checks_run": len(components)
            }
        }

        if overall_status == "unhealthy":
            return ErrorResponse(
                error={
                    "code": "SYSTEM_UNHEALTHY",
                    "message": "One or more system components are unhealthy",
                    "details": health_data
                },
                meta={}
            )

        return create_success_response(health_data)


def get_health_handler() -> HealthEndpoint:
    """Get health endpoint handler instance."""
    return HealthEndpoint()


@router.get("/health")
def health_endpoint():
    """System health check endpoint (no authentication required)."""
    try:
        handler = get_health_handler()
        response = handler.handle_request()

        if isinstance(response, ErrorResponse):
            return JSONResponse(status_code=503, content=response.to_dict())

        return response.to_dict()

    except HTTPException:
        raise
    except Exception as e:
        # Unauthenticated endpoint: static body, never the exception text
        logger.error("Health endpoint error", exc_info=e)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "INTERNAL_ERROR", "message": "Health check failed"}},
        )


def _require_diagnostics_token(x_mira_diagnostics_token: str | None = Header(default=None)) -> None:
    """Require a Vault-backed diagnostics token for detailed health endpoints."""
    from clients.vault_client import get_service_config

    try:
        expected_token = get_service_config("diagnostics_token")
    except Exception as e:
        logger.error(f"Diagnostics token is not configured: {e}", exc_info=True)
        raise HTTPException(status_code=503, detail="Diagnostics endpoint not configured")

    if not x_mira_diagnostics_token:
        raise HTTPException(status_code=401, detail=f"Missing {DIAGNOSTICS_TOKEN_HEADER} header")
    if not secrets.compare_digest(x_mira_diagnostics_token, expected_token):
        raise HTTPException(status_code=403, detail="Invalid diagnostics token")


@router.get("/health/threads")
async def thread_health_endpoint(_: None = Depends(_require_diagnostics_token)):
    """
    Thread monitoring endpoint - shows active and stuck operations.

    Returns information about thread pool usage and potentially stuck operations.
    """
    try:
        from anyio import to_thread
        limiter = to_thread.current_default_thread_limiter()

        available_threads = limiter.available_tokens
        total_threads = limiter.total_tokens
        used_threads = total_threads - available_threads
        usage_percent = (used_threads / total_threads) * 100 if total_threads > 0 else 0

        stuck_ops = ThreadMonitor.get_stuck_operations()
        active_ops = ThreadMonitor.get_active_operations()

        job_stats = ScheduledTaskMonitor.get_job_stats()
        from utils.scheduler_service import scheduler_service
        scheduler_jobs = scheduler_service.scheduler.get_jobs() if scheduler_service._running else []
        scheduler_state = {
            "running": scheduler_service._running,
            "registered_jobs": sorted(scheduler_service._registered_jobs.keys()),
            "apscheduler_jobs": sorted(job.id for job in scheduler_jobs),
        }

        status = "healthy"
        if usage_percent > 90:
            status = "critical"
        elif usage_percent > 70:
            status = "warning"
        if stuck_ops:
            status = "critical"

        data = {
            "status": status,
            "thread_pool": {
                "available": available_threads,
                "total": total_threads,
                "used": used_threads,
                "usage_percent": round(usage_percent, 1)
            },
            "operations": {
                "active": len(active_ops),
                "stuck": len(stuck_ops),
                "active_operations": active_ops[:10],
                "stuck_operations": stuck_ops
            },
            "scheduled_jobs": job_stats,
            "scheduler": scheduler_state,
            "timestamp": format_utc_iso(utc_now())
        }

        response = create_success_response(data)

        if status == "critical":
            return JSONResponse(status_code=503, content=response.to_dict())

        return response.to_dict()

    except Exception as e:
        logger.error("Thread health endpoint error", exc_info=e)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "INTERNAL_ERROR", "message": "Health check failed"}},
        )


@router.get("/health/thread-dump")
def thread_dump_endpoint(_: None = Depends(_require_diagnostics_token)):
    """
    Generate a detailed thread dump for debugging.

    Returns complete thread state information for all threads.
    """
    try:
        dump = ThreadMonitor.dump_thread_states()

        import os
        import tempfile
        fd, dump_file = tempfile.mkstemp(prefix="thread_dump_api_", suffix=".txt")
        with os.fdopen(fd, 'w') as f:
            f.write(dump)

        return create_success_response({
            "thread_dump": dump,
            "saved_to": dump_file,
            "timestamp": format_utc_iso(utc_now())
        }).to_dict()

    except Exception as e:
        logger.error("Thread dump endpoint error", exc_info=e)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "INTERNAL_ERROR", "message": "Health check failed"}},
        )
