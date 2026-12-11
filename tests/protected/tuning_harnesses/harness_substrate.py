#!/usr/bin/env python3
"""
Shared substrate for the prompt tuning harnesses.

Every harness in this directory needs the same five things: a route to an
OpenAI-compatible endpoint resolved from the same `model_configs` row the
application uses, a Vault-sourced credential, a read-only psycopg3 connection
with RLS bound to one user, a prompt loaded from `config/prompts/`, and a
timestamped artifact written under `data/tuning_test_results/`. This module
is those five things and nothing else.

It is a development tool. It imports from the application; the application
never imports from it, and nothing here writes to the database.

Run every harness from the repository root, as a script
(`python tests/protected/tuning_harnesses/<name>.py`), because prompt paths, the
output directory, and the `sys.path` entry that makes `clients.*` importable
are all relative to the current directory.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, '.')

from clients.vault_client import get_api_key, get_database_url
from config import config
from utils.timezone_utils import utc_now

DEFAULT_ROUTE = "fast"

# Production's own per-request HTTP bound. A shorter harness bound turns a slow
# route into a ReadTimeout the application would never raise, and the harness
# then reports an outage that does not exist.
LLM_TIMEOUT_SECONDS = float(config.api.timeout)

# What the wire carries when a caller passes no temperature: `LLMProvider`
# substitutes `config.api.temperature` for a `None` temperature, so a harness
# that omitted the field would measure a request production never sends.
LLM_TEMPERATURE = float(config.api.temperature)


# ============================================================================
# RESULT TYPES
# ============================================================================

@dataclass(frozen=True)
class LLMResult:
    """One completion: the visible text, the thinking text, and the accounting.

    `text` is `message.content` exactly as the endpoint returned it, which can
    be empty: a reasoning model that starves its own budget returns its whole
    answer inside `reasoning` with `finish_reason="length"`. The two fields
    stay separate so a caller can tell "the model produced nothing" from "the
    model produced reasoning only".
    """
    text: str
    reasoning: str
    finish_reason: str
    elapsed_ms: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class Route:
    """The `model_configs` row a harness targets, plus its credential name."""
    name: str
    model: str
    endpoint: str
    api_key_name: str
    effort: str | None
    max_tokens: int


# ============================================================================
# ROUTE AND CREDENTIAL RESOLUTION
# ============================================================================

def load_route(name: str = DEFAULT_ROUTE) -> Route:
    """Read one `model_configs` row by route name, failing loudly if absent.

    Routes are the same names the application uses (`primary`, `fast`,
    `batch`, `assessment`, `other`), so a harness measures the model the
    install actually runs rather than a vendor name hardcoded here.
    """
    import psycopg
    from psycopg.rows import dict_row

    conn = psycopg.connect(_service_conninfo(), autocommit=True)
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT name, model, endpoint_url, api_key_name, effort, max_tokens "
                "FROM model_configs WHERE name = %s",
                (name,),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute("SELECT name FROM model_configs ORDER BY name")
                available = [r["name"] for r in cur.fetchall()]
                raise SystemExit(
                    f"No model_configs row named '{name}'. Available routes: {available}"
                )
    finally:
        conn.close()

    return Route(
        name=row["name"],
        model=row["model"],
        endpoint=row["endpoint_url"],
        api_key_name=row["api_key_name"],
        effort=row["effort"],
        max_tokens=row["max_tokens"],
    )


def resolve_api_key(
    api_key_direct: str | None,
    api_key_name: str,
    no_api_key: bool = False,
) -> str | None:
    """Return the credential for one endpoint: direct flag, or Vault, or none.

    `--no-api-key` exists for a local server that accepts an unauthenticated
    chat-completions request; it is never a fallback for a missing Vault key.
    """
    if no_api_key:
        return None
    if api_key_direct:
        return api_key_direct
    return get_api_key(api_key_name)


def _service_conninfo() -> str:
    """Rebuild the service URL as a psycopg conninfo string.

    `make_conninfo` re-escapes a password carrying spaces or parentheses;
    handing the raw URL to `psycopg.connect` splits it at the first `@`.
    """
    return _conninfo(get_database_url("mira_service"))


def _admin_conninfo() -> str:
    """The `mira_admin` conninfo: the role that bypasses RLS.

    Resolving which user a harness reads as is a cross-user read, so it
    cannot run under the service role — `users` is RLS-scoped, and the
    service role sees zero rows with no user bound.
    """
    return _conninfo(get_database_url("mira_service", admin=True))


def _conninfo(url: str) -> str:
    from urllib.parse import urlparse
    from psycopg.conninfo import make_conninfo

    parsed = urlparse(url)
    return make_conninfo(
        host=parsed.hostname or 'localhost',
        port=parsed.port or 5432,
        dbname=parsed.path.lstrip('/'),
        user=parsed.username,
        password=parsed.password,
    )


# ============================================================================
# USER CONTEXT
# ============================================================================

def resolve_user_id(user_id: str | None = None) -> str:
    """Return the user a harness reads as, from an explicit id or the install.

    A single-operator install has exactly one live row in `users`, so an omitted
    id is unambiguous there. Soft-deleted rows are excluded: they are retained
    history, not candidates to read as. An install carrying several live users
    requires `--user-id`, because guessing would quietly measure the wrong
    person's history.
    """
    import psycopg
    from psycopg.rows import dict_row

    if user_id:
        return user_id

    conn = psycopg.connect(_admin_conninfo(), autocommit=True)
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT id, email FROM users WHERE soft_deleted_at IS NULL ORDER BY created_at"
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        raise SystemExit("No rows in users; nothing to read as.")
    if len(rows) > 1:
        listed = "\n".join(f"  {r['id']}  {r['email']}" for r in rows)
        raise SystemExit(
            f"{len(rows)} users on this install; pass --user-id. Candidates:\n{listed}"
        )
    return str(rows[0]["id"])


def get_rls_connection(user_id: str | None = None) -> tuple:
    """Open a read-enforced psycopg3 connection with RLS bound to one user.

    Returns `(connection, user_id)`. The connection runs with autocommit and
    `app.current_user_id` set through `set_config`, which is what the RLS
    policies on every user-scoped table read.

    The session runs `default_transaction_read_only = on`, so PostgreSQL
    refuses any write issued through this connection with
    `ReadOnlySqlTransaction` — an UPDATE, a DELETE, and DDL alike — rather than
    trusting the caller's discipline. SELECTs and `set_config` still run. The
    state is asserted before the connection is returned: psycopg's
    `Connection.read_only` property does not reach an autocommit connection
    (`read_only=True` only flavours the next `BEGIN`), so a harness that
    believed that property would hold an unrestricted session. This is the
    enforcement behind the directory's read-only rule, and a pooled connection
    opened by an app service (see `app_session_manager`) is outside it.
    """
    import psycopg

    resolved = resolve_user_id(user_id)
    conn = psycopg.connect(_service_conninfo())
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("SET default_transaction_read_only = on")
        cur.execute("SHOW transaction_read_only")
        if cur.fetchone()[0] != "on":
            conn.close()
            raise RuntimeError(
                "Refusing to hand out a writable connection: "
                "default_transaction_read_only did not take effect"
            )
        cur.execute("SELECT set_config('app.current_user_id', %s, false)", (resolved,))
    return conn, resolved


def app_session_manager():
    """The shared app session manager, with every app-layer pool closed at exit.

    Constructing app services opens two sets of threads: the session manager's
    psycopg pool per database, and `PostgresClient`'s class-level pool that
    embedding-config loading reaches. Left to the interpreter's own
    finalization, either one prints `PythonFinalizationError: cannot join thread
    at interpreter shutdown` beside a `ConnectionPool.__del__` traceback on
    every run, which reads as a crash in a harness that in fact succeeded. Both
    cleanups close the pools while their threads can still be joined.
    """
    import atexit

    from clients.postgres_client import PostgresClient
    from utils.database_session_manager import get_shared_session_manager

    manager = get_shared_session_manager()
    atexit.register(manager.cleanup)
    atexit.register(PostgresClient.reset_all_pools)
    return manager


def setup_app_user_context(user_id: str | None = None) -> str:
    """Bind the contextvar user context so application services can be called.

    Harnesses that hook an app-layer service instead of issuing SQL directly
    need `utils.user_context.set_current_user_id` set, because every service
    resolves the user from that contextvar. Returns the resolved user id.
    """
    from utils.user_context import set_current_user_id

    resolved = resolve_user_id(user_id)
    set_current_user_id(resolved)
    return resolved


# ============================================================================
# LLM CALLING
# ============================================================================

def call_llm(
    *,
    messages: list[dict[str, str]],
    model: str,
    endpoint: str,
    api_key: str | None,
    max_tokens: int,
    temperature: float | None = None,
    effort: str | None = None,
    timeout: float | None = None,
) -> LLMResult:
    """POST one chat completion to any OpenAI-compatible endpoint.

    `effort` goes on the wire as the top-level `reasoning_effort` field the
    `openai` dialect sends and the gateway's routes expect; `None` omits the
    field entirely, leaving the endpoint's own default in place.
    """
    import httpx

    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if effort is not None:
        payload["reasoning_effort"] = effort

    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"

    if timeout is None:
        timeout = LLM_TIMEOUT_SECONDS

    start = time.monotonic()
    resp = httpx.post(endpoint, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    elapsed_ms = int((time.monotonic() - start) * 1000)

    data = resp.json()
    choice = data["choices"][0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}

    return LLMResult(
        text=message.get("content") or "",
        reasoning=message.get("reasoning") or message.get("reasoning_content") or "",
        finish_reason=choice.get("finish_reason") or "unknown",
        elapsed_ms=elapsed_ms,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        total_tokens=usage.get("total_tokens", 0),
    )


def print_stats(result: LLMResult, *, model: str | None = None) -> None:
    """Print the I/O accounting for one completion."""
    print("\n=== STATS ===")
    if model:
        print(f"  Model:          {model}")
    print(f"  Stop reason:    {result.finish_reason}")
    print(f"  Elapsed:        {result.elapsed_ms}ms")
    print(f"  Input tokens:   {result.prompt_tokens}")
    print(f"  Output tokens:  {result.completion_tokens}")
    print(f"  Total tokens:   {result.total_tokens}")
    if not result.text.strip() and result.reasoning.strip():
        print("  WARNING:         content is empty; the answer is in reasoning only")
        print(f"  Reasoning chars: {len(result.reasoning)}")


# ============================================================================
# CLI ARGUMENT GROUPS
# ============================================================================

def add_llm_args(
    parser: argparse.ArgumentParser,
    *,
    default_route: str = DEFAULT_ROUTE,
    default_temperature: float | None = LLM_TEMPERATURE,
    default_max_tokens: int | None = None,
) -> None:
    """Add the standard endpoint, model, credential, and sampling arguments.

    The defaults come from the `model_configs` row named by `--route`, so a
    bare run measures a model the install is configured for. Each of
    `--model`, `--endpoint`, `--api-key-name`, `--effort`, and `--max-tokens`
    overrides one field of that row.
    """
    group = parser.add_argument_group("LLM configuration")
    group.add_argument(
        "--route", type=str, default=default_route,
        help=f"model_configs route supplying endpoint/model/key defaults (default: {default_route})")
    group.add_argument(
        "--model", type=str, default=None,
        help="Model ID as the endpoint knows it (default: the route's model)")
    group.add_argument(
        "--endpoint", type=str, default=None,
        help="Chat-completions URL (default: the route's endpoint_url)")
    group.add_argument(
        "--api-key-name", type=str, default=None,
        help="Vault key holding the bearer token (default: the route's api_key_name)")
    group.add_argument(
        "--api-key", type=str, default=None,
        help="Bearer token given inline, bypassing Vault")
    group.add_argument(
        "--no-api-key", action="store_true",
        help="Send no Authorization header; for a local server that takes none")
    group.add_argument(
        "--effort", type=str, default=None,
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        help="reasoning_effort on the wire (default: the route's effort)")
    group.add_argument(
        "--temperature", type=float, default=default_temperature,
        help=f"Sampling temperature (default: {default_temperature})")
    group.add_argument(
        "--max-tokens", type=int, default=default_max_tokens,
        help="Max output tokens (default: the route's max_tokens, or the harness's own)")
    group.add_argument(
        "--timeout", type=float, default=LLM_TIMEOUT_SECONDS,
        help=f"Per-request timeout in seconds (default: {LLM_TIMEOUT_SECONDS:g}, production's config.api.timeout)")


def add_output_args(parser: argparse.ArgumentParser) -> None:
    """Add the standard artifact-saving arguments."""
    group = parser.add_argument_group("Output")
    group.add_argument(
        "--save", action="store_true",
        help="Write the run to data/tuning_test_results/")
    group.add_argument(
        "--out", type=str, default=None,
        help="Write the run under this directory instead of data/tuning_test_results/")


@dataclass(frozen=True)
class LLMCall:
    """Resolved call parameters: what `call_llm` needs, from args plus route."""
    model: str
    endpoint: str
    api_key: str | None
    effort: str | None
    max_tokens: int
    temperature: float | None
    timeout: float


def resolve_call(
    args: argparse.Namespace,
    *,
    default_max_tokens: int | None = None,
    default_temperature: float | None = LLM_TEMPERATURE,
) -> LLMCall:
    """Fold `--route` and its per-field overrides into one call specification."""
    route = load_route(getattr(args, "route", DEFAULT_ROUTE))
    max_tokens = args.max_tokens or default_max_tokens or route.max_tokens
    temperature = getattr(args, "temperature", default_temperature)
    if temperature is None:
        temperature = LLM_TEMPERATURE
    return LLMCall(
        model=args.model or route.model,
        endpoint=args.endpoint or route.endpoint,
        api_key=resolve_api_key(
            args.api_key,
            args.api_key_name or route.api_key_name,
            no_api_key=getattr(args, "no_api_key", False),
        ),
        effort=getattr(args, "effort", None) or route.effort,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=getattr(args, "timeout", LLM_TIMEOUT_SECONDS),
    )


# ============================================================================
# PROMPT LOADING
# ============================================================================

def load_prompt(path: str | Path, label: str = "prompt") -> str:
    """Read one prompt template, exiting loudly when the path is wrong.

    A harness pointed at a missing template would otherwise measure whatever
    empty string it got, so this refuses instead of returning "".
    """
    p = Path(path)
    if not p.exists():
        print(f"Error: {label} file not found at {p}", file=sys.stderr)
        sys.exit(1)
    return p.read_text().strip()


# ============================================================================
# OUTPUT SAVING
# ============================================================================

def save_output(
    *,
    harness_name: str,
    json_data: dict | None = None,
    markdown_text: str | None = None,
    model_slug: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Write a timestamped JSON and/or markdown artifact for one run.

    Path: `<out_dir or data/tuning_test_results/{harness_name}>/YYYY-MM-DD/{json,md}/`
    File: `{harness_name}_{HHMMSS}[_{model_slug}][_{counter}].{ext}`

    The counter suffix keeps two runs within the same second from overwriting
    each other. Returns the paths written, keyed `json` and `md`.
    """
    now = utc_now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H%M%S")

    if out_dir is None:
        base_dir = Path("data") / "tuning_test_results" / harness_name / date_str
    else:
        base_dir = Path(out_dir) / date_str
    json_dir = base_dir / "json"
    md_dir = base_dir / "md"

    version = f"{time_str}_{model_slug}" if model_slug else time_str

    json_path = json_dir / f"{harness_name}_{version}.json"
    md_path = md_dir / f"{harness_name}_{version}.md"

    counter = 2
    while json_path.exists() or md_path.exists():
        suffixed = f"{version}_{counter}"
        json_path = json_dir / f"{harness_name}_{suffixed}.json"
        md_path = md_dir / f"{harness_name}_{suffixed}.md"
        counter += 1

    saved: dict[str, Path] = {}

    if json_data is not None:
        json_dir.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(json_data, indent=2, default=str))
        print(f"\nJSON data: {json_path}")
        saved["json"] = json_path

    if markdown_text is not None:
        md_dir.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown_text)
        print(f"Markdown report: {md_path}")
        saved["md"] = md_path

    return saved
