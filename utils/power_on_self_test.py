"""
Power-on self-test: the boot gate that runs before Hypercorn binds, and the
live checks that run against the bound server.

The pre-server rounds run in a child process (``run_pre_server_post_gate``
spawns ``python -m utils.power_on_self_test pre-server``) so the checks' own
singletons never land in the serving process's memory, and so the parent can
kill a round at a hard deadline. (The dependency wait below runs in the
serving process and does create the Valkey/Vault singletons early — the app
would create them anyway.) Before the rounds, the gate waits a bounded
time for Postgres, Valkey and Vault to answer (``MIRA_DEPENDENCY_WAIT_SECONDS``,
default 180; 0 disables) — supervisor ordering starts services, it does not
wait for readiness, and a slow-booting dependency must not consume the round
budget. Rounds retry a bounded number of times; on the final failure the gate
does not return at all — it parks (default) or exits per
``MIRA_POST_GATE_FAILURE_ACTION``, because returning or exiting into a
restart-on-exit supervisor re-runs the billed provider reachability probes on
every restart. ``run_post_server_post`` does the live HTTP checks instead.

Checks are declared as ``CheckSpec`` rows marked required or advisory; a
required failure fails the phase with every check's diagnostic preserved in the
report. The database-revision check never runs a step: it refuses to serve
unless the ledger matches this tree exactly, and points at the remedy the
install can actually run (the ``mira`` wrapper when it exists, this tree's own
``scripts.migrate`` otherwise).
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Literal, NoReturn
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request as UrlRequest
from urllib.request import urlopen
from uuid import uuid4

from pydantic import BaseModel, Field

# Importing logging_config is load-bearing: it registers the TOAST level name
# (60) on checkouts lacking the deploy-installed _mira_log_levels .pth;
# deployed instances register it at startup via site-packages.
from utils.logging_config import TOAST

from utils.timezone_utils import format_utc_iso, utc_now

logger = logging.getLogger(__name__)

PRE_SERVER_POST_DEADLINE_SECONDS = 300
# Bounded startup gate policy (2f980ab): after this many failed gate rounds the
# gate performs its failure action instead of looping forever. Default park
# (sleep forever, server never binds), not exit: s6 restarts an exited service
# immediately and every restart re-runs the provider reachability probes - real,
# billed LLM requests - turning a failing gate into an unbounded probe loop that
# pins inference GPUs at load. systemd-supervised installs may prefer
# exit-and-restart: set MIRA_POST_GATE_FAILURE_ACTION=exit.
PRE_SERVER_GATE_ATTEMPTS = 3
PRE_SERVER_GATE_RETRY_SECONDS = 10
DEPENDENCY_WAIT_SECONDS_ENV = "MIRA_DEPENDENCY_WAIT_SECONDS"
DEPENDENCY_WAIT_DEFAULT_SECONDS = 180.0
DEPENDENCY_WAIT_POLL_SECONDS = 2.0
DEPENDENCY_WAIT_LOG_INTERVAL_SECONDS = 30.0
POST_GATE_FAILURE_ACTION_ENV = "MIRA_POST_GATE_FAILURE_ACTION"
POST_GATE_FAILURE_ACTIONS = ("park", "exit")
POST_SERVER_POST_DEADLINE_SECONDS = 60
LLM_PROVIDER_PROBE_MAX_WORKERS = 4
LLM_PROVIDER_PROBE_MAX_TOKENS = 32
# First-token stall bound for the reachability probe lives in
# clients/llm/probe.py (FIRST_TOKEN_PROBE_SECONDS) — the failover recovery job
# probes with the same bound, so one constant owns it.
POST_PROBE_TEXT = "mira post probe"
REPORT_BEGIN = "MIRA_POST_REPORT_BEGIN"
REPORT_END = "MIRA_POST_REPORT_END"

PostPhase = Literal["pre-server", "post-server"]


class PostCheckResult(BaseModel):
    """Result for one named POST component check."""

    component: str = Field(description="Stable component name for the check")
    required: bool = Field(description="Whether failure blocks the phase")
    passed: bool = Field(description="Whether the component check passed")
    duration_ms: float = Field(description="Wall-clock duration in milliseconds")
    diagnostic: str | None = Field(default=None, description="Failure diagnostic")
    details: dict[str, Any] = Field(default_factory=dict, description="Structured check metadata")


class PostReport(BaseModel):
    """Aggregated POST report for one phase."""

    phase: PostPhase = Field(description="POST phase")
    status: Literal["pass", "fail"] = Field(description="Overall required-check status")
    started_at: str = Field(description="UTC start timestamp")
    duration_ms: float = Field(description="Total phase duration in milliseconds")
    deadline_seconds: float | None = Field(default=None, description="Phase deadline, if enforced")
    checks: list[PostCheckResult] = Field(default_factory=list, description="Component check results")
    required_failures: list[str] = Field(default_factory=list, description="Failed required components")
    advisory_failures: list[str] = Field(default_factory=list, description="Failed advisory components")

    @property
    def required_passed(self) -> bool:
        """True when every required check passed."""
        return not self.required_failures


class PostFailure(RuntimeError):
    """Raised when a POST phase has failed required checks."""

    def __init__(self, report: PostReport):
        self.report = report
        super().__init__(
            f"{report.phase} POST failed required checks: "
            f"{', '.join(report.required_failures)}"
        )


@dataclass(frozen=True)
class CheckSpec:
    """Executable POST check registration."""

    component: str
    required: bool
    probe: Callable[[], dict[str, Any]]


def _post_gate_failure_action() -> str:
    """Parse the configured final gate action. Strict: anything else raises."""
    value = os.environ.get(POST_GATE_FAILURE_ACTION_ENV, "park")
    if value not in POST_GATE_FAILURE_ACTIONS:
        raise ValueError(
            f"{POST_GATE_FAILURE_ACTION_ENV} must be one of "
            f"{list(POST_GATE_FAILURE_ACTIONS)}; got {value!r}"
        )
    return value


def _dependency_wait_seconds() -> float:
    """Parse MIRA_DEPENDENCY_WAIT_SECONDS. Strict, like the failure action."""
    raw = os.environ.get(DEPENDENCY_WAIT_SECONDS_ENV)
    if raw is None:
        return DEPENDENCY_WAIT_DEFAULT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"{DEPENDENCY_WAIT_SECONDS_ENV} must be a finite number of seconds; got {raw!r}"
        ) from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{DEPENDENCY_WAIT_SECONDS_ENV} must be a finite number of seconds >= 0; got {raw!r}"
        )
    return value


def _probe_postgres() -> None:
    import psycopg

    from clients.vault_client import get_database_url

    try:
        database_url = get_database_url("mira_service")
    except Exception as exc:
        # The URL comes from Vault, so a Vault outage surfaces here first;
        # say so, or the operator reads a Vault failure as a Postgres one.
        raise RuntimeError(f"cannot read the database URL from Vault: {exc}") from exc
    with psycopg.connect(database_url, connect_timeout=2) as conn:
        conn.execute("SELECT 1")


def _probe_valkey() -> None:
    from clients.valkey_client import get_valkey_client

    get_valkey_client()  # construction pings; raises while Valkey is unreachable


def _probe_vault() -> None:
    from clients.vault_client import _ensure_vault_client

    _ensure_vault_client()  # AppRole login; raises while Vault is sealed or down


_DEPENDENCY_PROBES: dict[str, Callable[[], None]] = {
    "postgres": _probe_postgres,
    "valkey": _probe_valkey,
    "vault": _probe_vault,
}


def _short_error(exc: Exception | None) -> str:
    if exc is None:
        return "unknown error"
    return " ".join(str(exc).split())[:200]


def _wait_for_dependencies(deadline_seconds: float) -> list[str]:
    """Poll local infrastructure until it answers or the deadline passes.

    Cheap probes only — no LLM calls — so a dependency that is merely slow to
    boot is not mistaken for a broken one. The deadline is soft by up to one
    probe's duration: a blackholed (not refused) Vault can hold a probe for
    its client timeout. Returns the names of the dependencies still down at
    the deadline; empty means all answered.

    The vault_client logger is held at CRITICAL for the duration: every failed
    probe logs full tracebacks there, and a boot with Vault down would bury
    the one CRITICAL line that names the missing dependency. The not-ready,
    still-waiting and late-ready lines are WARNING because the process runs
    under a WARNING root filter (``main.py``); at INFO a sealed Vault reads as
    a silent hang for the whole wait.
    """
    pending = dict(_DEPENDENCY_PROBES)
    started = time.monotonic()
    deadline = started + deadline_seconds
    last_log = started
    last_errors: dict[str, Exception] = {}
    reported: set[str] = set()
    vault_logger = logging.getLogger("clients.vault_client")
    previous_vault_level = vault_logger.level
    vault_logger.setLevel(logging.CRITICAL)
    logger.info(
        "Waiting up to %.0fs for dependencies to come up: %s",
        deadline_seconds,
        ", ".join(sorted(pending)),
    )
    try:
        while pending:
            for name in list(pending):
                if time.monotonic() >= deadline:
                    break
                try:
                    _DEPENDENCY_PROBES[name]()
                except Exception as exc:
                    last_errors[name] = exc
                    if name not in reported:
                        reported.add(name)
                        logger.warning("Dependency not ready yet: %s: %s", name, _short_error(exc))
                else:
                    del pending[name]
                    (logger.warning if name in reported else logger.info)(
                        "Dependency ready: %s (after %.1fs)",
                        name,
                        time.monotonic() - started,
                    )
            if not pending:
                logger.info("All dependencies ready after %.1fs", time.monotonic() - started)
                return []
            now = time.monotonic()
            if now >= deadline:
                break
            if now - last_log >= DEPENDENCY_WAIT_LOG_INTERVAL_SECONDS:
                waiting = ", ".join(
                    f"{name} ({_short_error(last_errors[name])})" for name in sorted(pending)
                )
                logger.warning(
                    "Still waiting (%.0fs of %.0fs): %s",
                    now - started,
                    deadline_seconds,
                    waiting,
                )
                last_log = now
            time.sleep(min(DEPENDENCY_WAIT_POLL_SECONDS, max(0.0, deadline - time.monotonic())))
    finally:
        vault_logger.setLevel(previous_vault_level)
    for name in sorted(pending):
        logger.critical(
            "Dependency never came up after %.0fs: %s: %s",
            deadline_seconds,
            name,
            _short_error(last_errors.get(name)),
        )
    return sorted(pending)


def _park_or_exit(reason: str, remedy: str) -> NoReturn:
    action = _post_gate_failure_action()
    logger.critical(
        "%s; %s the process %s. %s",
        reason,
        action,
        "(server never binds)" if action == "park" else "(supervisor may restart)",
        remedy,
    )
    if action == "exit":
        raise SystemExit(1)
    while True:
        time.sleep(300)


def run_pre_server_post_gate(deadline_seconds: int = PRE_SERVER_POST_DEADLINE_SECONDS) -> PostReport:
    """Run the pre-server POST as a bounded hard startup gate.

    First waits (bounded by MIRA_DEPENDENCY_WAIT_SECONDS, default 180; 0
    disables) for Postgres, Valkey and Vault to answer, so a dependency that is
    merely slow to boot is not mistaken for a broken one and does not consume
    the round budget. If the wait expires, the gate takes the park/exit action
    without running the rounds — the rounds would re-run the billed provider
    probes against a boot whose infrastructure never came up.

    Rounds retry in-process up to PRE_SERVER_GATE_ATTEMPTS times, sleeping
    PRE_SERVER_GATE_RETRY_SECONDS between failures. On the final failure the
    gate never returns: it parks (default) or exits per
    MIRA_POST_GATE_FAILURE_ACTION, because returning/exiting to a
    restart-on-exit supervisor re-runs the billed provider probes (see
    PRE_SERVER_GATE_ATTEMPTS).

    Raises:
        PostFailure: a single round failed required checks (caught by the
            bounded loop; it only escapes if a future caller opts into
            single-round semantics).
    """
    wait_seconds = _dependency_wait_seconds()
    if wait_seconds > 0:
        missing = _wait_for_dependencies(wait_seconds)
        if missing:
            # The rounds would re-run the billed provider probes against a
            # boot whose infrastructure never came up; park instead.
            _park_or_exit(
                f"Dependencies did not come up within {wait_seconds:.0f}s: {', '.join(missing)}",
                "Fix the failing dependency, then restart the mira service manually.",
            )
    for attempt in range(1, PRE_SERVER_GATE_ATTEMPTS + 1):
        try:
            return _run_pre_server_post_round(deadline_seconds)
        except PostFailure:
            if attempt == PRE_SERVER_GATE_ATTEMPTS:
                _park_or_exit(
                    f"Pre-server POST failed {attempt} consecutive rounds",
                    "Fix the failing configuration, then restart the mira service manually.",
                )
            logger.error(
                "Pre-server POST attempt %d/%d failed; retrying in %ds",
                attempt,
                PRE_SERVER_GATE_ATTEMPTS,
                PRE_SERVER_GATE_RETRY_SECONDS,
            )
            time.sleep(PRE_SERVER_GATE_RETRY_SECONDS)


def _run_pre_server_post_round(deadline_seconds: int) -> PostReport:
    """One gate round: run the checks in a child process and fail on required misses."""
    report = run_pre_server_post_subprocess(deadline_seconds=deadline_seconds)
    report_json = report.model_dump_json(indent=2)

    if report.required_passed:
        # The pass verdict is the system itself speaking about its own boot:
        # emit at TOAST (60) so it survives the WARNING root filter and
        # reaches the journal. An operator must be able to confirm a healthy
        # boot actually ran and passed the gate (RLS canary, injection
        # screen, model routes). Failures stay at CRITICAL (below).
        logger.log(TOAST, "Pre-server POST passed:\n%s", report_json)
        return report

    logger.critical("Pre-server POST failed:\n%s", report_json)
    raise PostFailure(report)


def run_pre_server_post_subprocess(
    deadline_seconds: int = PRE_SERVER_POST_DEADLINE_SECONDS,
) -> PostReport:
    """Execute the pre-server POST in a child process and parse its report."""
    started = time.monotonic()
    command = [
        sys.executable,
        "-m",
        "utils.power_on_self_test",
        "pre-server",
        "--json",
        "--report-marker",
        "--fast-exit",
        "--deadline-seconds",
        str(deadline_seconds),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=deadline_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        report = _parse_report_from_stdout(error.stdout)
        if report is not None:
            if report.required_passed:
                return _append_advisory_failure(
                    report,
                    "pre_server_child_cleanup",
                    (
                        "POST child printed a passing report but did not exit "
                        f"within {deadline_seconds}s"
                    ),
                    {"stderr": _tail_text(error.stderr)},
                )
            return report

        duration_ms = round((time.monotonic() - started) * 1000, 1)
        return _build_report(
            phase="pre-server",
            started_at=format_utc_iso(utc_now()),
            started_monotonic=started,
            deadline_seconds=deadline_seconds,
            checks=[
                PostCheckResult(
                    component="pre_server_deadline",
                    required=True,
                    passed=False,
                    duration_ms=duration_ms,
                    diagnostic=(
                        f"Pre-server POST exceeded {deadline_seconds}s and was killed "
                        "before server bind"
                    ),
                    details={
                        "command": command,
                        "stdout": _tail_text(error.stdout),
                        "stderr": _tail_text(error.stderr),
                    },
                )
            ],
        )

    report = _parse_report_from_stdout(completed.stdout)
    if report is not None:
        if completed.returncode != 0 and report.required_passed:
            return _append_advisory_failure(
                report,
                "pre_server_child_exit",
                (
                    f"POST child exited {completed.returncode} after printing "
                    "a passing report"
                ),
                {"stderr": _tail_text(completed.stderr)},
            )
        return report

    duration_ms = round((time.monotonic() - started) * 1000, 1)
    return _build_report(
        phase="pre-server",
        started_at=format_utc_iso(utc_now()),
        started_monotonic=started,
        deadline_seconds=deadline_seconds,
        checks=[
            PostCheckResult(
                component="pre_server_report_parse",
                required=True,
                passed=False,
                duration_ms=duration_ms,
                diagnostic="Pre-server POST child did not return a valid JSON report",
                details={
                    "returncode": completed.returncode,
                    "stdout": _tail_text(completed.stdout),
                    "stderr": _tail_text(completed.stderr),
                },
            )
        ],
    )


def run_pre_server_post(
    deadline_seconds: float | None = PRE_SERVER_POST_DEADLINE_SECONDS,
) -> PostReport:
    """Run required pre-server checks in the current process."""
    specs = [
        CheckSpec("configuration", True, _check_configuration),
        CheckSpec("vault", True, _check_vault),
        CheckSpec("vault_secrets_manifest", True, _check_vault_secrets_manifest),
        CheckSpec("postgres_rls", True, _check_postgres_rls),
        CheckSpec("schema_revision", True, _check_schema_revision),
        CheckSpec("valkey", True, _check_valkey),
        CheckSpec("embeddings", True, _check_embeddings),
        CheckSpec("injection_screen", True, _check_injection_screen),
        CheckSpec("llm_configuration", True, _check_llm_configuration),
        CheckSpec("llm_provider_reachability", True, _check_llm_provider_reachability),
        CheckSpec("tool_call_summary", False, _check_tool_call_summary),
        CheckSpec("tools", True, _check_tools),
        CheckSpec("subcortical_analysis", True, _check_subcortical_analysis),
        CheckSpec("dependency_initialization", True, _check_dependency_initialization),
        CheckSpec("scheduler_registration", True, _check_scheduler_registration),
        CheckSpec("playwright_service", False, _check_playwright_service),
        CheckSpec("global_memory_store", False, _check_global_memory_store),
    ]
    return _run_specs("pre-server", specs, deadline_seconds=deadline_seconds)


def run_post_server_post(
    base_url: str | None = None,
    deadline_seconds: float | None = POST_SERVER_POST_DEADLINE_SECONDS,
) -> PostReport:
    """Run live checks against an already-bound MIRA server."""
    resolved_base_url = base_url or default_post_server_base_url()
    specs = [
        CheckSpec("http_health", True, lambda: _check_http_health(resolved_base_url)),
        CheckSpec("http_diagnostics", True, lambda: _check_http_diagnostics(resolved_base_url)),
    ]
    return _run_specs("post-server", specs, deadline_seconds=deadline_seconds)


def default_post_server_base_url() -> str:
    """Return a loopback URL for the configured API server."""
    from config.config_manager import config

    host = config.api_server.host
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    return f"http://{host}:{config.api_server.port}"


def _run_specs(
    phase: PostPhase,
    specs: list[CheckSpec],
    *,
    deadline_seconds: float | None,
) -> PostReport:
    started_at = format_utc_iso(utc_now())
    started_monotonic = time.monotonic()
    checks: list[PostCheckResult] = []

    for spec in specs:
        if deadline_seconds is not None:
            elapsed = time.monotonic() - started_monotonic
            if elapsed >= deadline_seconds:
                checks.append(
                    PostCheckResult(
                        component=f"{phase.replace('-', '_')}_deadline",
                        required=True,
                        passed=False,
                        duration_ms=round(elapsed * 1000, 1),
                        diagnostic=f"{phase} POST exceeded {deadline_seconds}s",
                    )
                )
                break
        checks.append(_run_one_check(spec))

    return _build_report(
        phase=phase,
        started_at=started_at,
        started_monotonic=started_monotonic,
        deadline_seconds=deadline_seconds,
        checks=checks,
    )


def _run_one_check(spec: CheckSpec) -> PostCheckResult:
    started = time.monotonic()
    try:
        details = spec.probe()
        return PostCheckResult(
            component=spec.component,
            required=spec.required,
            passed=True,
            duration_ms=round((time.monotonic() - started) * 1000, 1),
            details=details,
        )
    except Exception as error:
        return PostCheckResult(
            component=spec.component,
            required=spec.required,
            passed=False,
            duration_ms=round((time.monotonic() - started) * 1000, 1),
            diagnostic=f"{type(error).__name__}: {error}",
            details={"traceback": traceback.format_exc(limit=8)},
        )


def _build_report(
    *,
    phase: PostPhase,
    started_at: str,
    started_monotonic: float,
    deadline_seconds: float | None,
    checks: list[PostCheckResult],
) -> PostReport:
    required_failures = [
        check.component for check in checks if check.required and not check.passed
    ]
    advisory_failures = [
        check.component for check in checks if not check.required and not check.passed
    ]
    return PostReport(
        phase=phase,
        status="fail" if required_failures else "pass",
        started_at=started_at,
        duration_ms=round((time.monotonic() - started_monotonic) * 1000, 1),
        deadline_seconds=deadline_seconds,
        checks=checks,
        required_failures=required_failures,
        advisory_failures=advisory_failures,
    )


def _append_required_failure(
    report: PostReport,
    component: str,
    diagnostic: str,
    details: dict[str, Any],
) -> PostReport:
    checks = list(report.checks)
    checks.append(
        PostCheckResult(
            component=component,
            required=True,
            passed=False,
            duration_ms=0,
            diagnostic=diagnostic,
            details=details,
        )
    )
    return PostReport(
        phase=report.phase,
        status="fail",
        started_at=report.started_at,
        duration_ms=report.duration_ms,
        deadline_seconds=report.deadline_seconds,
        checks=checks,
        required_failures=[*report.required_failures, component],
        advisory_failures=report.advisory_failures,
    )


def _append_advisory_failure(
    report: PostReport,
    component: str,
    diagnostic: str,
    details: dict[str, Any],
) -> PostReport:
    checks = list(report.checks)
    checks.append(
        PostCheckResult(
            component=component,
            required=False,
            passed=False,
            duration_ms=0,
            diagnostic=diagnostic,
            details=details,
        )
    )
    return PostReport(
        phase=report.phase,
        status=report.status,
        started_at=report.started_at,
        duration_ms=report.duration_ms,
        deadline_seconds=report.deadline_seconds,
        checks=checks,
        required_failures=report.required_failures,
        advisory_failures=[*report.advisory_failures, component],
    )


def _parse_report_from_stdout(stdout: str | bytes | None) -> PostReport | None:
    if stdout is None:
        return None
    if isinstance(stdout, bytes):
        candidate = stdout.decode("utf-8", errors="replace").strip()
    else:
        candidate = stdout.strip()
    if not candidate:
        return None
    begin = candidate.rfind(REPORT_BEGIN)
    end = candidate.rfind(REPORT_END)
    if begin != -1 and end != -1 and begin < end:
        candidate = candidate[begin + len(REPORT_BEGIN):end].strip()
    try:
        return PostReport.model_validate_json(candidate)
    except Exception:
        return None


def _tail_text(value: str | bytes | None, limit: int = 4000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[-limit:]
    return value[-limit:]


def _check_configuration() -> dict[str, Any]:
    from config.config_manager import config

    if not config.system_prompt.strip():
        raise RuntimeError("System prompt is empty")
    if not isinstance(config.api_server.port, int) or config.api_server.port <= 0:
        raise RuntimeError(f"Invalid API server port: {config.api_server.port}")
    return {
        "api_host": config.api_server.host,
        "api_port": config.api_server.port,
        "workers": config.api_server.workers,
        "provider_response_timeout_seconds": config.api.provider_response_timeout,
        "system_prompt_chars": len(config.system_prompt),
    }


def _check_vault_secrets_manifest() -> dict[str, Any]:
    from clients.vault_client import (
        REQUIRED_SECRET_MANIFEST,
        check_required_secrets,
        format_secret_gap,
    )

    gaps = check_required_secrets()
    if gaps:
        commands = format_secret_gap(gaps)
        raise RuntimeError(
            f"Vault is missing {len(gaps)} required setting(s). Add each one, then restart MIRA: {commands}"
        )
    return {
        "paths_checked": len(REQUIRED_SECRET_MANIFEST),
        "fields_checked": sum(len(fields) for fields in REQUIRED_SECRET_MANIFEST.values()),
    }


def _check_vault() -> dict[str, Any]:
    from clients.vault_client import (
        VaultClient,
        get_database_url,
        get_service_config,
        preload_secrets,
    )

    vault_client = VaultClient()
    if not vault_client.client.is_authenticated():
        raise PermissionError("Vault client is not authenticated")
    if vault_client.client.sys.is_sealed():
        raise RuntimeError("Vault is sealed")

    preload_secrets()
    service_url = get_database_url("mira_service", admin=False)
    admin_url = get_database_url("mira_service", admin=True)

    # Validate every required service-config field at boot rather than at
    # first use — a missing credential should fail the gate, not the first
    # request that needs it.
    required_service_fields = [
        "valkey_url",
        "app_url",
        "userdata_encryption_key",
    ]
    service_values = {
        field: get_service_config(field)
        for field in required_service_fields
    }
    for field, value in service_values.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"Vault mira/services {field} must be a non-empty string")

    for label, database_url in {
        "service_url": service_url,
        "admin_url": admin_url,
    }.items():
        parsed = urlparse(database_url)
        if parsed.scheme not in {"postgresql", "postgres"}:
            raise RuntimeError(f"Vault mira/database {label} is not a PostgreSQL URL")
        if not parsed.hostname or not parsed.username:
            raise RuntimeError(f"Vault mira/database {label} is missing host or username")
        # Lockstep with the runtime connection builder: validate through
        # PostgresClient._parse_database_url so gate and pools share one
        # credential-encoding rule (percent-encoded URL userinfo, decoded by
        # libpq). A URL the builder rejects (query parameters, malformed
        # credentials) fails boot here, not at first pool creation.
        from clients.postgres_client import PostgresClient
        import psycopg
        try:
            PostgresClient._parse_database_url(database_url)
        except (ValueError, psycopg.Error) as exc:
            raise RuntimeError(f"Vault mira/database {label}: {exc}") from exc

    # Allow-list only the schemes the Valkey client implements: it has no TLS,
    # so rediss/valkeys must fail boot here, not be accepted by the gate and
    # dropped by the client.
    parsed_valkey = urlparse(service_values["valkey_url"])
    if parsed_valkey.scheme not in {"redis", "valkey"}:
        raise RuntimeError(
            "Vault mira/services valkey_url scheme is not supported (the client "
            "implements plaintext valkey:// and redis:// only; rediss/valkeys TLS "
            f"is not implemented): {parsed_valkey.scheme!r}"
        )

    parsed_app_url = urlparse(service_values["app_url"])
    if parsed_app_url.scheme not in {"http", "https"} or not parsed_app_url.hostname:
        raise RuntimeError("Vault mira/services app_url is not an HTTP(S) URL")

    # Magic-link delivery is the one email consumer, and it exists only in
    # `multi`. Fail at boot for a multi install that cannot mail — the
    # alternative is discovering it at first signup — while single-mode
    # installs never configure mail, which auth/email_service.py only reads
    # when a send is attempted.
    from auth.mode import auth_mode

    if auth_mode() == "multi":
        from auth.email_service import get_mail_sender

        if get_mail_sender() is None:
            raise RuntimeError(
                "MIRA_AUTH_MODE=multi requires an email transport: Vault "
                "secret/mira/services (the only runtime SMTP source) has "
                "no smtp_host/smtp_from. Post-install, write them directly: "
                "vault kv patch secret/mira/services smtp_host=... "
                "smtp_from=..."
            )

    return {
        "vault_addr": vault_client.vault_addr,
        "namespace_configured": bool(vault_client.vault_namespace),
        "database_fields": ["service_url", "admin_url"],
        "service_fields": required_service_fields,
    }


def _boot_refusal(message_id: str, **values: object) -> str:
    """
    The boot refusal for ``message_id``, naming a remedy this install can run.
    ``operator_message`` ends the wrapper-era messages with ``mira update`` — runnable
    wherever the /usr/local/bin/mira wrapper exists (deploy/finalize.sh is its
    only writer) and a command-not-found everywhere else, e.g. the manual
    install of docs/MANUAL_INSTALL.md, whose remedy is this tree's own
    ``scripts.migrate`` command (-MANUAL twin id, same head). The wrapper is
    looked up as the message is composed, so each install shape is told a
    command it can actually run.
    """
    from utils.schema_migrations import operator_message

    if os.path.exists("/usr/local/bin/mira"):
        return operator_message(message_id, **values)
    return operator_message(f"{message_id}-MANUAL", **values)


def _check_schema_revision() -> dict[str, Any]:
    """
    The boot guard: refuse to serve unless the database is exactly at this
    tree's last step. Read-only, as mira_dbuser; never runs a step (database
    steps run only where a backup and a rollback exist — deploy/update.sh, the
    installer, the container's mira-migrate oneshot).
    """
    from clients.postgres_client import PostgresClient
    from utils.schema_migrations import StepOrderError, discover_steps, operator_message, order_steps

    try:
        chain = order_steps(discover_steps())
    except StepOrderError as error:
        raise RuntimeError(operator_message("S-BOOT-MISSING", missing=error.revision)) from error
    # Presence probes run on one raw connection, not the pooled client: the pool
    # registers pgvector on every connection, which raises on a database without
    # the extension — exactly the empty shape these probes exist to name. Through
    # the pool that shape died in 30 s of pool exhaustion and a raw traceback
    # instead of the refusal (Q18's probe finding).
    import psycopg
    from clients.vault_client import get_database_url
    with psycopg.connect(get_database_url("mira_service"), connect_timeout=5) as probe:
        if not probe.execute("SELECT to_regclass('public.schema_migrations') IS NOT NULL").fetchone()[0]:
            # No ledger. Two shapes reach here and only one of them is fixed by
            # an update: a pre-mechanism install still has MIRA's tables (mira
            # update adopts them); an empty database — an update interrupted
            # while putting data back, or a lost volume — is fixed by a restore,
            # and `mira update` would no-op on it because the interrupted update
            # already stamped the version (live-witnessed: Q11 recovery A, Q16's
            # interrupted-rollback observation).
            has_mira_tables = probe.execute(
                "SELECT count(*) > 0 FROM information_schema.tables WHERE table_schema = 'public'"
            ).fetchone()[0]
            if has_mira_tables:
                raise RuntimeError(_boot_refusal("S-BOOT-UNPREPARED"))
            raise RuntimeError(_boot_refusal("S-BOOT-EMPTY"))
    db = PostgresClient("mira_service")
    rows = db.execute_query("SELECT revision FROM schema_migrations WHERE kind = 'versioned'")
    applied = {row["revision"] for row in rows}
    ledger_head = max((int(revision) for revision in applied), default=0)
    if ledger_head > chain.head:
        raise RuntimeError(operator_message("S-BOOT-AHEAD", ledger_head=f"{ledger_head:04d}", tree_head=f"{chain.head:04d}"))
    pending = [step.revision for step in chain.versioned if step.revision not in applied]
    if pending:
        raise RuntimeError(_boot_refusal("S-BOOT-BEHIND", ledger_head=f"{ledger_head:04d}", tree_head=f"{chain.head:04d}"))
    return {"ledger_head": ledger_head, "tree_head": chain.head, "pending": len(pending)}


def _check_postgres_rls() -> dict[str, Any]:
    from clients.postgres_client import PostgresClient

    service_db = PostgresClient("mira_service")
    admin_db = PostgresClient("mira_service", admin=True)

    service_row = service_db.execute_single(
        """
        SELECT 1 AS ok,
               current_database() AS database_name,
               current_user AS role_name,
               current_setting('app.current_user_id', true) AS current_user_id
        """
    )
    if not service_row or service_row["ok"] != 1:
        raise RuntimeError("Service database SELECT 1 failed")
    if service_row["database_name"] != "mira_service":
        raise RuntimeError(f"Connected to unexpected database {service_row['database_name']}")
    if service_row["current_user_id"] not in ("", None):
        raise RuntimeError("Non-admin pool inherited app.current_user_id")

    admin_row = admin_db.execute_single(
        """
        SELECT current_user AS role_name,
               rolsuper,
               rolbypassrls
        FROM pg_roles
        WHERE rolname = current_user
        """
    )
    if not admin_row or not admin_row["rolbypassrls"]:
        raise RuntimeError("Admin database role does not have BYPASSRLS")

    expected_tables = [
        "continuums",
        "messages",
        "memories",
        "entities",
        "memory_entities",
        "user_activity_days",
        "domain_knowledge_blocks",
        "domain_knowledge_block_content",
        "api_tokens",
        "feedback_signals",
        "feedback_synthesis_tracking",
        "users",
        "magic_links",
        "persona_revisions",
        "persona_state",
        "persona_signals",
        "user_feedback",
    ]
    policy_rows = admin_db.execute_query(
        """
        SELECT c.relname,
               c.relrowsecurity,
               COUNT(p.polname) AS policy_count
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        LEFT JOIN pg_policy p ON p.polrelid = c.oid
        WHERE n.nspname = 'public'
          AND c.relname IN (
              'continuums',
              'messages',
              'memories',
              'entities',
              'memory_entities',
              'user_activity_days',
              'domain_knowledge_blocks',
              'domain_knowledge_block_content',
              'api_tokens',
              'feedback_signals',
              'feedback_synthesis_tracking',
              'users',
              'magic_links',
              'persona_revisions',
              'persona_state',
              'persona_signals',
              'user_feedback'
          )
        GROUP BY c.relname, c.relrowsecurity
        """
    )
    policies_by_table = {row["relname"]: row for row in policy_rows}
    missing_tables = [name for name in expected_tables if name not in policies_by_table]
    rls_disabled = [
        name for name, row in policies_by_table.items() if not row["relrowsecurity"]
    ]
    missing_policies = [
        name for name, row in policies_by_table.items() if row["policy_count"] < 1
    ]
    if missing_tables or rls_disabled or missing_policies:
        raise RuntimeError(
            "RLS metadata invalid: "
            f"missing_tables={missing_tables}, "
            f"rls_disabled={rls_disabled}, "
            f"missing_policies={missing_policies}"
        )

    canary = _run_postgres_rls_canary(admin_db)
    return {
        "service_role": service_row["role_name"],
        "admin_role": admin_row["role_name"],
        "rls_tables_checked": len(expected_tables),
        "rls_canary": canary,
    }


def _run_postgres_rls_canary(admin_db: Any) -> dict[str, Any]:
    from clients.postgres_client import PostgresClient

    owner_id = uuid4()
    other_id = uuid4()
    continuum_id = uuid4()
    suffix = uuid4().hex

    # Self-healing sweep: this child can be SIGKILLed by the parent's
    # subprocess timeout between the INSERT below and the `finally` cleanup
    # (and a failing cleanup DELETE is only logged), and `PostgresClient`
    # runs autocommit, so an interrupted run leaves committed canary rows
    # behind. Stray users rows also skew any probe that counts or lists
    # accounts, so purge canary-shaped leftovers first and every run repairs
    # the last one. The prefixes are canary-only — the single-mode local
    # account (`user@localhost`) sits off the @mira.local domain entirely,
    # and `%`/`_` need no LIKE escaping here.
    try:
        swept = admin_db.execute_update(
            "DELETE FROM users WHERE email LIKE %s OR email LIKE %s",
            ("post-owner-%@mira.local", "post-other-%@mira.local"),
        )
        if swept:
            logger.warning(
                "Swept %d stale POST RLS canary user row(s) left by an interrupted run",
                swept,
            )
    except Exception:
        # Fail loud in the report, not silently: if the sweep cannot run,
        # postgres_rls fails this round and the gate never reaches the
        # boot guard with debris in place.
        logger.exception("Failed to sweep stale POST RLS canary users")
        raise

    try:
        admin_db.execute_insert(
            """
            INSERT INTO users (id, email, first_name, last_name, timezone)
            VALUES (%s, %s, %s, %s, 'UTC'), (%s, %s, %s, %s, 'UTC')
            """,
            (
                str(owner_id),
                f"post-owner-{suffix}@mira.local",
                "POST",
                "Owner",
                str(other_id),
                f"post-other-{suffix}@mira.local",
                "POST",
                "Other",
            ),
        )
        admin_db.execute_insert(
            "INSERT INTO continuums (id, user_id, metadata) VALUES (%s, %s, %s)",
            (str(continuum_id), str(owner_id), json.dumps({"post_probe": suffix})),
        )

        owner_db = PostgresClient("mira_service", user_id=str(owner_id))
        other_db = PostgresClient("mira_service", user_id=str(other_id))
        owner_count = owner_db.execute_scalar(
            "SELECT COUNT(*) FROM continuums WHERE id = %s",
            (str(continuum_id),),
        )
        other_count = other_db.execute_scalar(
            "SELECT COUNT(*) FROM continuums WHERE id = %s",
            (str(continuum_id),),
        )

        if owner_count != 1:
            raise RuntimeError("Owner-scoped RLS query could not see its continuum canary")
        if other_count != 0:
            raise RuntimeError("Other-user RLS query could see owner continuum canary")

        return {"owner_visible": owner_count, "other_visible": other_count}
    finally:
        try:
            admin_db.execute_update(
                "DELETE FROM users WHERE id IN (%s, %s)",
                (str(owner_id), str(other_id)),
            )
        except Exception:
            logger.exception("Failed to clean up POST RLS canary users")


def _check_valkey() -> dict[str, Any]:
    from clients.valkey_client import get_valkey_client

    valkey_client = get_valkey_client()
    key = f"post:pre-server:{uuid4()}"
    value = "ok"
    try:
        if not valkey_client.set(key, value, ex=60):
            raise RuntimeError("Valkey SET returned false")
        observed = valkey_client.get(key)
        if observed != value:
            raise RuntimeError("Valkey GET did not return the probe value")
        ttl = valkey_client.ttl(key)
        if ttl <= 0:
            raise RuntimeError(f"Valkey probe key has invalid TTL {ttl}")
        return {
            "host": valkey_client.host,
            "port": valkey_client.port,
            "ttl_seconds": ttl,
        }
    finally:
        valkey_client.delete(key)


# Vector columns the schema sizes from embedding_config.dimensions.
_EMBEDDING_COLUMNS = (
    ("messages", "segment_embedding"),
    ("memories", "embedding"),
    ("global_memories", "embedding"),
)
_EMBEDDING_CONFIG_LOCK_TRIGGER = "embedding_config_locked_once_vectors_exist"


def _check_embeddings() -> dict[str, Any]:
    import numpy as np

    from clients.embeddings_provider import get_embeddings_provider, load_embedding_config
    from clients.postgres_client import PostgresClient

    embedding_config = load_embedding_config()
    provider = get_embeddings_provider()
    dimensions = provider.dimensions

    admin_db = PostgresClient("mira_service", admin=True)
    column_rows = admin_db.execute_query(
        """
        SELECT c.relname AS table_name,
               a.attname AS column_name,
               format_type(a.atttypid, a.atttypmod) AS column_type
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public'
          AND NOT a.attisdropped
          AND c.relname = ANY(%(tables)s)
          AND a.attname = ANY(%(columns)s)
        """,
        {
            "tables": [table for table, _ in _EMBEDDING_COLUMNS],
            "columns": [column for _, column in _EMBEDDING_COLUMNS],
        },
    )
    column_types = {(row["table_name"], row["column_name"]): row["column_type"] for row in column_rows}
    expected_type = f"vector({dimensions})"
    mismatched = {
        f"{table}.{column}": column_types.get((table, column))
        for table, column in _EMBEDDING_COLUMNS
        if column_types.get((table, column)) != expected_type
    }
    if mismatched:
        raise RuntimeError(
            f"embedding_config fixes {dimensions} dimensions ({embedding_config.provider} "
            f"{embedding_config.model}), but these vector columns disagree: {mismatched}"
        )

    lock_rows = admin_db.execute_query(
        """
        SELECT t.tgenabled
        FROM pg_trigger t
        JOIN pg_class c ON c.oid = t.tgrelid
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public'
          AND c.relname = 'embedding_config'
          AND t.tgname = %(trigger)s
          AND NOT t.tgisinternal
        """,
        {"trigger": _EMBEDDING_CONFIG_LOCK_TRIGGER},
    )
    if len(lock_rows) != 1 or lock_rows[0]["tgenabled"] == "D":
        raise RuntimeError(
            f"Trigger {_EMBEDDING_CONFIG_LOCK_TRIGGER} on embedding_config is missing or disabled; "
            "without it the embedding model can change underneath stored vectors"
        )

    embedding = provider.encode_realtime(POST_PROBE_TEXT)
    if not isinstance(embedding, np.ndarray):
        raise RuntimeError(f"Embedding result is {type(embedding).__name__}, not ndarray")
    if embedding.shape != (dimensions,):
        raise RuntimeError(f"Embedding shape {embedding.shape} does not match ({dimensions},)")
    if embedding.dtype != np.float16:
        raise RuntimeError(f"Embedding dtype {embedding.dtype} does not match float16")
    if not np.isfinite(embedding).all():
        raise RuntimeError("Embedding contains NaN or infinity")

    cache_hit = False
    if provider.query_cache is not None:
        cached = provider.query_cache.get(POST_PROBE_TEXT)
        cache_hit = cached is not None and cached.shape == (dimensions,)
        cache_key = provider.query_cache._get_cache_key(POST_PROBE_TEXT)
        provider.query_cache.valkey.valkey_binary.delete(cache_key)
        if not cache_hit:
            raise RuntimeError("Embedding cache did not return the probe vector")

    return {
        "provider": type(provider).__name__,
        "model": embedding_config.model,
        "dimensions": dimensions,
        "vector_columns_verified": len(_EMBEDDING_COLUMNS),
        "config_lock_trigger": _EMBEDDING_CONFIG_LOCK_TRIGGER,
        "dtype": str(embedding.dtype),
        "query_cache_verified": cache_hit,
    }


def _check_injection_screen() -> dict[str, Any]:
    """Injection-screen liveness: shape only, never disposition.

    Disabled constructs nothing. Enabled runs one real tier-1 `assess()` —
    boot never bills the `fast` escalation route — and asserts all six
    `SCREEN_QUESTIONS` signals came back. Calibration drift moves
    probabilities, not the signal set, so drift cannot fail boot; an
    enabled-but-broken screen (missing Vault key, unreachable endpoint)
    parks the boot gate here instead of surfacing at first dispatch.
    """
    from config.config_manager import config
    from utils.untrusted_content import SCREEN_QUESTIONS, get_injection_screen

    if not config.system.injection_screen_enabled:
        return {"enabled": False}

    verdict = get_injection_screen().assess(POST_PROBE_TEXT)
    if set(verdict.signals) != set(SCREEN_QUESTIONS):
        raise RuntimeError(
            f"injection screen returned {sorted(verdict.signals)} for the probe text; "
            f"the screen must answer every question in {list(SCREEN_QUESTIONS)}"
        )
    return {
        "enabled": True,
        "provider": config.systemone.provider,
        "model": config.systemone.model,
        "disposition": verdict.disposition,
        "chunks_screened": verdict.chunks_screened,
    }


def _check_llm_configuration() -> dict[str, Any]:
    from clients.llm.dialect_registry import get_registry
    from clients.llm.resolver import ModelSelection
    from clients.llm.types import coerce_dialect_name
    from config.config_manager import config

    registry = get_registry()
    registry.discover()
    rows = _load_llm_config_rows()
    names = {row["name"] for row in rows}
    if names != {"primary", "fast", "batch", "assessment", "other"} or len(rows) != 5:
        raise RuntimeError(
            "model_configs must contain exactly primary, fast, batch, assessment, "
            f"and other; found {sorted(names)}"
        )

    validated = []
    for row in rows:
        dialect_name = coerce_dialect_name(row["dialect_name"])
        registry.get(dialect_name)
        ModelSelection(
            dialect_name=dialect_name,
            model=row["model"],
            endpoint_url=row["endpoint_url"],
            api_key_name=row["api_key_name"],
            max_tokens=row["max_tokens"],
            effort=row["effort"],
            model_config_name=row["name"],
        )
        validated.append(row["name"])

    primary_row = next(row for row in rows if row["name"] == "primary")
    config.api.validate_compaction_budget(primary_row["max_tokens"])

    return {
        "rows_validated": len(validated),
        "registered_dialects": sorted(registry._classes.keys()),
        "validated_configs": validated,
    }


def _load_llm_config_rows() -> list[dict[str, Any]]:
    from clients.llm.resolver import optional_api_key_name
    from clients.postgres_client import PostgresClient

    db = PostgresClient("mira_service")
    rows = db.execute_query(
        "SELECT name, model, endpoint_url, api_key_name, dialect_name, effort, max_tokens FROM model_configs"
    )
    # The POST reads model_configs directly rather than through the runtime
    # cache, so it owns the same normalisation load_model_configs() applies:
    # api_key_name is NOT NULL on disk and '' means "no credential" (offline
    # installs). Normalise once here so the selection check below and the probe
    # targets both see None and never hand the sentinel to a Vault lookup.
    for row in rows:
        row["api_key_name"] = optional_api_key_name(
            row["api_key_name"],
            f"model_config '{row['name']}' api_key_name",
        )
    return rows


def _check_tools() -> dict[str, Any]:
    from clients.llm.types import ToolDefinition
    from config.config_manager import config
    from tools.repo import ESSENTIAL_TOOLS, ToolRepository

    repo = ToolRepository()
    repo.discover_tools()

    missing_essential = [name for name in ESSENTIAL_TOOLS if name not in repo.tool_classes]
    if missing_essential:
        raise RuntimeError(f"Essential tools missing from discovery: {missing_essential}")

    disabled_essential = []
    for name in ESSENTIAL_TOOLS:
        tool_config = getattr(config, name, None)
        if tool_config is not None and not getattr(tool_config, "enabled", True):
            disabled_essential.append(name)
    if disabled_essential:
        raise RuntimeError(f"Essential tools disabled in config: {disabled_essential}")

    repo.enable_tools_from_config()
    missing_enabled = [name for name in ESSENTIAL_TOOLS if name not in repo.enabled_tools]
    if missing_enabled:
        raise RuntimeError(f"Essential tools not enabled: {missing_enabled}")

    static_schema_count = 0
    dynamic_schema_tools = []
    schema_errors = []
    for name, tool_class in sorted(repo.tool_classes.items()):
        schema_attr = inspect.getattr_static(tool_class, "tool_schema", None)
        if isinstance(schema_attr, dict):
            try:
                ToolDefinition.from_mapping(schema_attr)
                static_schema_count += 1
            except Exception as error:
                schema_errors.append(f"{name}: {error}")
        elif isinstance(schema_attr, property) or schema_attr is None:
            dynamic_schema_tools.append(name)

    if schema_errors:
        raise RuntimeError(f"Tool schema validation failed: {schema_errors}")

    return {
        "discovered_tools": len(repo.tool_classes),
        "enabled_essential_tools": sorted(repo.enabled_tools),
        "static_schemas_validated": static_schema_count,
        "dynamic_schema_tools": dynamic_schema_tools,
    }


def _check_subcortical_analysis() -> dict[str, Any]:
    """Boot-holdable slice of the subcortical prompt/schema contract.

    The full byte-identity of the built prompt is a per-change probe (the
    rendered prompt embeds per-user timezone and wall clock, which boot has no
    user contextvar to produce); this gate holds the invariants boot can reach:
    the system prompt still orders the analysis call, the per-call schema
    still makes a fabricated retention ID unrepresentable, and the worked
    examples still carry the invented vocabulary that keeps them from
    contaminating real answers. A disabled install runs no subcortical LLM pass,
    so the check returns early and the prompt files are not a boot dependency
    there.
    """
    from config.config_manager import config

    if not config.system.subcortical_enabled:
        return {"enabled": False}

    from jsonschema import Draft202012Validator

    from cns.services.subcortical import SubcorticalLayer

    layer = SubcorticalLayer(None)
    if "record_subcortical_analysis" not in layer.system_prompt:
        raise RuntimeError(
            "subcortical_system.txt no longer orders the record_subcortical_analysis "
            "call — the fast route would answer in prose and every turn would degrade"
        )

    supplied = [{"id": "7e7e7e7e-0000-4000-8000-000000000001",
                 "text": "probe", "importance_score": 0.5}]
    tool = layer._analysis_tool(supplied)
    violations = list(Draft202012Validator(dict(tool.input_schema)).iter_errors({
        "query_expansion": "desk height", "entities": [],
        "pinned_memory_ids": ["mem_deadbeef"],
    }))
    if not violations:
        raise RuntimeError(
            "subcortical per-call schema accepts a fabricated retention ID — "
            "the pinned_memory_ids enum gate is gone"
        )
    empty_tool = layer._analysis_tool(None)
    if empty_tool.input_schema["properties"]["pinned_memory_ids"].get("maxItems") != 0:
        raise RuntimeError(
            "subcortical per-call schema allows retention IDs with no passages supplied"
        )

    demonstration_text = " ".join(
        str(message.get("content", "")) for message in layer._demonstration
    )
    for token in ("velmari", "ostrek", "pelliston"):
        if token not in demonstration_text.lower():
            raise RuntimeError(
                f"subcortical worked examples lost their invented vocabulary ({token!r} "
                "absent) — real-vocabulary examples contaminate retrieval answers"
            )

    return {
        "directive_present": True,
        "fabricated_id_refused": violations[0].message,
        "empty_supply_max_items_zero": True,
        "demonstration_vocabulary": "invented",
    }


def _check_dependency_initialization() -> dict[str, Any]:
    from clients.embeddings_provider import get_embeddings_provider
    from clients.llm_provider import get_llm_provider
    from cns.infrastructure.continuum_pool import get_continuum_pool
    from cns.infrastructure.continuum_repository import get_continuum_repository
    from cns.integration.factory import create_cns_orchestrator
    from cns.services.orchestrator import get_orchestrator, initialize_orchestrator
    from lt_memory.factory import get_lt_memory_factory
    from utils.database_session_manager import get_shared_session_manager
    from utils.user_context import load_model_configs

    embeddings_provider = get_embeddings_provider()
    continuum_repo = get_continuum_repository()
    load_model_configs()
    lt_memory_factory = get_lt_memory_factory(
        session_manager=get_shared_session_manager(),
        embeddings_provider=embeddings_provider,
        llm_provider=get_llm_provider(),
        continuum_repo=continuum_repo,
    )
    orchestrator = create_cns_orchestrator()
    initialize_orchestrator(orchestrator)

    if get_orchestrator() is not orchestrator:
        raise RuntimeError("Global orchestrator getter did not return initialized instance")
    continuum_pool = get_continuum_pool()

    return {
        "embeddings_provider": type(embeddings_provider).__name__,
        "continuum_repository": type(continuum_repo).__name__,
        "lt_memory_factory": type(lt_memory_factory).__name__,
        "orchestrator": type(orchestrator).__name__,
        "continuum_pool": type(continuum_pool).__name__,
        "tool_count": len(orchestrator.tool_repo.tool_classes),
        "working_memory": type(orchestrator.working_memory).__name__,
    }


def _check_scheduler_registration() -> dict[str, Any]:
    from cns.services.orchestrator import get_orchestrator
    from utils.scheduled_tasks import (
        initialize_all_scheduled_tasks,
        register_background_job_notice_job,
        register_segment_timeout_job,
        register_sidebar_dispatcher_job,
    )
    from utils.scheduler_service import SchedulerService

    scheduler = SchedulerService()
    initialize_all_scheduled_tasks(scheduler)

    orchestrator = get_orchestrator()
    register_segment_timeout_job(scheduler, orchestrator.event_bus)
    register_sidebar_dispatcher_job(
        scheduler,
        orchestrator.tool_repo,
        orchestrator.event_bus,
    )
    register_background_job_notice_job(scheduler)

    registered = set(scheduler._registered_jobs.keys())

    # Both modes authenticate through the session stack, so the auth cleanup
    # jobs register unconditionally (utils/scheduled_tasks.py) and must be
    # present everywhere.
    required = {
        "background_job_notice",
        "lt_memory_extract_unprocessed_segments",
        "lt_memory_temporal_score_recalculation",
        "lt_memory_bulk_score_recalculation",
        "lt_memory_entity_merge",
        "segment_timeout_detection",
        "auth_cleanup",
        "account_garbage_collection",
    }
    missing = sorted(required - registered)
    if missing:
        raise RuntimeError(f"Required scheduler jobs not registered: {missing}")

    return {
        "registered_jobs": sorted(registered),
        "job_count": len(registered),
        "scheduler_started": scheduler._running,
    }


def _check_playwright_service() -> dict[str, Any]:
    from utils.playwright_service import PlaywrightService

    instance = PlaywrightService.get_instance()
    return {"service": type(instance).__name__}


def _check_global_memory_store() -> dict[str, Any]:
    """Witness that the shared memory store answers and embeds like this instance.

    Non-required: a configured-but-unreachable or mismatched store leaves the
    instance serving with its local copy, so this check reports and never
    blocks boot. Writes nothing; the local copy is replaced only by the
    serving process at boot.
    """
    from clients.embeddings_provider import get_embeddings_provider
    from clients.global_memory_store_client import GlobalMemoryStoreClient
    from clients.vault_client import get_api_key
    from config import config
    from lt_memory.global_store import check_store_compatibility

    url = config.system.global_memory_store_url.strip()
    if not url:
        return {"configured": False}

    provider = get_embeddings_provider(cache_enabled=False)
    # One 5s attempt, no retries: this check runs last inside the hard
    # PRE_SERVER_POST_DEADLINE_SECONDS budget whose gate failure action is park,
    # and the client default (3 attempts x 30s) would spend a third of that
    # budget on a store host that is merely down. The lifespan boot step bounds
    # its own compatibility probe the same way and keeps the retrying client for
    # the paginated pull.
    client = GlobalMemoryStoreClient(
        url, get_api_key("global_memory_store"), timeout=5.0, max_retries=0
    )
    try:
        identity, cosine = check_store_compatibility(client, provider)
    finally:
        client.close()
    return {
        "configured": True,
        "model": identity.model,
        "dimensions": identity.dimensions,
        "memory_count": identity.memory_count,
        "probe_cosine": round(cosine, 6),
    }


def _check_http_health(base_url: str) -> dict[str, Any]:
    payload = _http_get_json(base_url, "/v1/api/health", timeout_seconds=5)
    if not payload.get("success"):
        raise RuntimeError(f"Health endpoint returned unsuccessful payload: {payload}")
    data = payload.get("data") or {}
    if data.get("status") != "healthy":
        raise RuntimeError(f"Health endpoint status is {data.get('status')}")
    components = data.get("components") or {}
    database = components.get("database") or {}
    if database.get("status") != "healthy":
        raise RuntimeError(f"Health endpoint database status is {database.get('status')}")
    return {
        "base_url": base_url,
        "status": data.get("status"),
        "components": sorted(components.keys()),
    }


def _check_http_diagnostics(base_url: str) -> dict[str, Any]:
    from clients.vault_client import get_service_config

    diagnostics_token = get_service_config("diagnostics_token")
    payload = _http_get_json(
        base_url,
        "/v1/api/health/threads",
        timeout_seconds=5,
        headers={"X-MIRA-Diagnostics-Token": diagnostics_token},
    )
    if not payload.get("success"):
        raise RuntimeError(f"Diagnostics endpoint returned unsuccessful payload: {payload}")
    data = payload.get("data") or {}
    if data.get("status") == "critical":
        raise RuntimeError("Diagnostics endpoint reports critical status")

    scheduler = data.get("scheduler")
    if not isinstance(scheduler, dict):
        raise RuntimeError("Diagnostics payload does not include scheduler state")
    if not scheduler.get("running"):
        raise RuntimeError("Scheduler is not running in the live server")

    registered = set(scheduler.get("registered_jobs") or [])

    required = {
        "background_job_notice",
        "lt_memory_extract_unprocessed_segments",
        "segment_timeout_detection",
        "auth_cleanup",
        "account_garbage_collection",
    }
    missing = sorted(required - registered)
    if missing:
        raise RuntimeError(f"Live scheduler missing required jobs: {missing}")

    return {
        "status": data.get("status"),
        "scheduler_running": scheduler.get("running"),
        "registered_jobs": sorted(registered),
        "apscheduler_jobs": scheduler.get("apscheduler_jobs") or [],
    }


def _http_get_json(
    base_url: str,
    path: str,
    *,
    timeout_seconds: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    url = urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    request = UrlRequest(url, headers=headers or {}, method="GET")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GET {url} returned HTTP {error.code}: {body}") from error
    except URLError as error:
        raise RuntimeError(f"GET {url} failed: {error}") from error

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"GET {url} did not return JSON: {body[:500]}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"GET {url} returned non-object JSON")
    return payload


def _check_llm_provider_reachability() -> dict[str, Any]:
    rows = _load_llm_config_rows()
    targets = _llm_probe_targets(rows)
    if not targets:
        raise RuntimeError("No active LLM provider targets found")

    successes = []
    failures = []
    max_workers = min(LLM_PROVIDER_PROBE_MAX_WORKERS, len(targets))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_probe_llm_target, target): target for target in targets}
        for future in as_completed(futures):
            target = futures[future]
            try:
                successes.append(future.result())
            except Exception as error:
                failures.append(
                    {
                        "routes": sorted(target["represented_configs"]),
                        "target": _llm_target_label(target),
                        "diagnostic": f"{type(error).__name__}: {error}",
                    }
                )

    if failures:
        # All five routes are critical: OSS seeds every route at a cloud vendor,
        # so there is no local fallback target to degrade onto. Name each failed
        # route with the vendor, model, and endpoint it is seeded to, so an
        # operator staring at a parked process learns from this message alone
        # which credential or endpoint to fix.
        detail = "; ".join(
            f"route(s) {', '.join(failure['routes'])} at {failure['target']} "
            f"-> {failure['diagnostic']}"
            for failure in failures
        )
        raise RuntimeError(
            "MIRA requires every model route - primary, fast, batch, assessment, "
            "other - to be reachable at startup; there are no fallback routes, so "
            "startup is parked until each listed endpoint answers (check the "
            f"vendor credentials in Vault and the model_configs seeding). Failed: {detail}"
        )

    return {
        "targets_probed": len(successes),
        "providers": successes,
    }


def _check_tool_call_summary() -> dict[str, Any]:
    """Witness the fast route can produce a tool-call summary.

    Non-required: a display decoration must never fail boot. The service
    already degrades every failure to "no summary" and forces a single line,
    so this check only witnesses the route answers; a failure parks.
    """
    from cns.services.tool_call_summary_service import is_summarizable, summarize_tool_call
    from utils.user_context import load_model_configs

    # Self-sufficient: this check runs before dependency_initialization loads
    # the shared cache, and load_model_configs() is idempotent.
    load_model_configs()

    arguments = {
        "operation": "run",
        "command": (
            "cd ~/Programming/Scratch/mira && grep -rn 'def tool_line' ui/tui/transcript.py "
            "| head -5 && python3 -m py_compile ui/tui/protocol.py && echo done"
        ),
    }
    if not is_summarizable(arguments):
        raise RuntimeError(
            "tool-call summary eligibility is broken: a long call no longer qualifies"
        )
    summary = summarize_tool_call("bash_tool", arguments)
    return {"summary": summary}


def _llm_probe_targets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            row["dialect_name"],
            row.get("endpoint_url") or "",
            row.get("api_key_name") or "",
            row["model"],
        )
        if key not in grouped:
            grouped[key] = dict(row)
            grouped[key]["represented_configs"] = [row["name"]]
        else:
            grouped[key]["represented_configs"].append(row["name"])
    return list(grouped.values())


def _probe_llm_target(target: dict[str, Any]) -> dict[str, Any]:
    """One first-token reachability probe of a deduped provider target.

    The probe mechanism itself lives in clients/llm/probe.py so the failover
    recovery job probes with the same first-token semantics; this wrapper only
    builds the selection from the raw model_configs row and shapes the report
    entry.
    """
    from clients.llm.probe import FIRST_TOKEN_PROBE_SECONDS, probe_first_token
    from clients.llm.resolver import ModelSelection
    from clients.llm.types import coerce_dialect_name

    dialect_name = coerce_dialect_name(target["dialect_name"])
    max_tokens = min(target["max_tokens"], LLM_PROVIDER_PROBE_MAX_TOKENS)
    selection = ModelSelection(
        dialect_name=dialect_name,
        model=target["model"],
        endpoint_url=target.get("endpoint_url"),
        api_key_name=target.get("api_key_name"),
        max_tokens=max_tokens,
        effort=None,
        model_config_name=target["name"],
    )
    first = probe_first_token(selection, FIRST_TOKEN_PROBE_SECONDS)
    return {
        "target": _llm_target_label(target),
        "dialect_name": dialect_name,
        "model": target["model"],
        "represented_configs": sorted(target.get("represented_configs") or []),
        "first_event": first.event_type,
        "first_event_chars": first.content_chars,
    }


def _llm_target_label(target: dict[str, Any]) -> str:
    endpoint = target.get("endpoint_url") or target["dialect_name"]
    return f"{target['dialect_name']}:{target['model']}@{endpoint}"


def _print_report(report: PostReport, *, json_output: bool, report_marker: bool = False) -> None:
    if json_output:
        if report_marker:
            print(REPORT_BEGIN)
        print(report.model_dump_json(indent=2))
        if report_marker:
            print(REPORT_END)
        sys.stdout.flush()
        return

    print(f"{report.phase} POST: {report.status}")
    for check in report.checks:
        label = "required" if check.required else "advisory"
        status = "PASS" if check.passed else "FAIL"
        print(f"- {check.component} [{label}]: {status} ({check.duration_ms}ms)")
        if check.diagnostic:
            print(f"  {check.diagnostic}")
    sys.stdout.flush()


def _run_cli_phase(args: argparse.Namespace) -> int:
    try:
        if args.phase == "pre-server":
            report = run_pre_server_post(deadline_seconds=args.deadline_seconds)
        else:
            report = run_post_server_post(
                base_url=args.base_url,
                deadline_seconds=args.deadline_seconds,
            )
        _print_report(report, json_output=args.json, report_marker=args.report_marker)
        exit_code = 0 if report.required_passed else 1
        if getattr(args, "fast_exit", False):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)
        return exit_code
    finally:
        if not getattr(args, "fast_exit", False):
            _close_cli_resources()


def _close_cli_resources() -> None:
    """Close process-local infrastructure created by standalone POST checks."""
    def cleanup_step(label: str, callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception:
            logger.warning("POST cleanup step failed: %s", label, exc_info=True)

    def cleanup_lt_memory_factory() -> None:
        import lt_memory.factory as factory_module

        instance = getattr(factory_module, "_lt_memory_factory_instance", None)
        if instance is not None:
            instance.cleanup()
            factory_module._lt_memory_factory_instance = None

    def cleanup_orchestrator() -> None:
        import cns.services.orchestrator as orchestrator_module

        instance = getattr(orchestrator_module, "_orchestrator_instance", None)
        if instance is not None and getattr(instance, "event_bus", None) is not None:
            instance.event_bus.shutdown()
        orchestrator_module._orchestrator_instance = None

    def cleanup_session_manager() -> None:
        import utils.database_session_manager as session_module

        manager = getattr(session_module, "_shared_session_manager", None)
        if manager is not None:
            manager.cleanup()
            session_module._shared_session_manager = None

    def cleanup_user_data_managers() -> None:
        from utils.userdata_manager import clear_manager_cache

        clear_manager_cache()

    def cleanup_playwright() -> None:
        from utils.playwright_service import PlaywrightService

        instance = getattr(PlaywrightService, "_instance", None)
        if instance is not None:
            instance.shutdown()
            PlaywrightService._instance = None

    def cleanup_postgres() -> None:
        from clients.postgres_client import PostgresClient

        PostgresClient.close_all_pools()

    cleanup_step("lt_memory_factory", cleanup_lt_memory_factory)
    cleanup_step("orchestrator", cleanup_orchestrator)
    cleanup_step("database_session_manager", cleanup_session_manager)
    cleanup_step("userdata_manager", cleanup_user_data_managers)
    cleanup_step("playwright", cleanup_playwright)
    cleanup_step("postgres", cleanup_postgres)


def main(argv: list[str] | None = None) -> int:
    """CLI for running either POST phase."""
    parser = argparse.ArgumentParser(description="Run MIRA power-on self-test checks")
    parser.add_argument("phase", choices=["pre-server", "post-server"])
    parser.add_argument("--base-url", help="Base URL for post-server HTTP checks")
    parser.add_argument(
        "--deadline-seconds",
        type=float,
        default=None,
        help="Phase deadline in seconds",
    )
    parser.add_argument("--json", action="store_true", help="Print structured JSON report")
    parser.add_argument("--report-marker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fast-exit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.deadline_seconds is None:
        args.deadline_seconds = (
            PRE_SERVER_POST_DEADLINE_SECONDS
            if args.phase == "pre-server"
            else POST_SERVER_POST_DEADLINE_SECONDS
        )
    return _run_cli_phase(args)


def post_server_cli(argv: list[str] | None = None) -> int:
    """CLI for scripts/post_server_post.py."""
    parser = argparse.ArgumentParser(description="Run MIRA post-server POST checks")
    parser.add_argument("--base-url", help="Base URL for live MIRA server")
    parser.add_argument(
        "--deadline-seconds",
        type=float,
        default=POST_SERVER_POST_DEADLINE_SECONDS,
        help="Phase deadline in seconds",
    )
    parser.add_argument("--json", action="store_true", help="Print structured JSON report")
    args = parser.parse_args(argv)
    try:
        report = run_post_server_post(
            base_url=args.base_url,
            deadline_seconds=args.deadline_seconds,
        )
        _print_report(report, json_output=args.json)
        return 0 if report.required_passed else 1
    finally:
        _close_cli_resources()


if __name__ == "__main__":
    raise SystemExit(main())
