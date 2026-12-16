"""
MIRA logging configuration: the TOAST level, colored output, the filters that
add context and remove secrets, and the opt-in Anthropic SDK tracing.

TOAST (60) is "the system itself is speaking": always-visible structural
lifecycle events (server start/stop, infrastructure connections, a passing boot
gate). The deploy-installed ``_mira_log_levels`` .pth registers the level before
app code runs; this module re-registers it idempotently at import so a bare
process (a probe, a CLI) still has ``logger.toast``.

Two filters are wired into root logging by ``setup_colored_root_logging``:
``UserContextFilter`` injects ``user_id`` from the contextvar into every record,
and ``CredentialRedactionFilter`` scrubs passwords and credential-bearing
conninfo from records before they reach the console handler (and from the
``psycopg.pool`` logger for defense in depth); the Anthropic SDK file handler
and the update log do not carry it. Message content and full SDK request
bodies are logged only when ``config.system.anthropic_sdk_content_logging`` is
enabled — default OFF attaches no file handler and creates no log file.
"""

import json
import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import anthropic

import colorama
from colorama import Fore, Style

# colorama wrap=True corrupts stdout used as a protocol channel: the POST gate
# prints BEGIN/END markers + JSON on stdout; wrapping only aids legacy Windows consoles.
colorama.init(autoreset=False, strip=False, wrap=False)

from utils.release_identity import GITHUB_REPO
from utils.user_context import get_current_user_id

# _mira_log_levels is deployed via .pth so TOAST registers at interpreter startup; this import is the fallback when not deployed.
try:
    from _mira_log_levels import TOAST
except ImportError:
    TOAST = 60
    if not hasattr(logging.Logger, 'toast'):
        logging.addLevelName(TOAST, "TOAST")

        def _toast(self, message, *args, **kwargs):
            if self.isEnabledFor(TOAST):
                self._log(TOAST, message, args, **kwargs)

        logging.Logger.toast = _toast



class UserContextFilter(logging.Filter):
    """Injects user_id from contextvar into every log record."""

    def filter(self, record):
        """Add formatted user_id to record from contextvar, empty if not in user context."""
        try:
            user_id = get_current_user_id()
            record.user_id = f"[{user_id}] " if user_id else ""
        except (LookupError, RuntimeError):
            record.user_id = ""
        return True



# Matches password='..' or keyword-value pairs that psycopg might log
_CONNINFO_PASSWORD_RE = re.compile(r"password='[^']*'")
# Matches postgresql:// URIs with embedded credentials
_URI_CREDS_RE = re.compile(r'(postgresql://)[^@]+@')
# Catch-all for quoted strings in psycopg pool "unexpected spaces" errors
_QUOTED_SECRET_RE = re.compile(r'"[^"]*"')


class CredentialRedactionFilter(logging.Filter):
    """Redacts database credentials from psycopg log messages.

    psycopg3's pool worker threads log connection errors verbatim, which can
    include passwords from conninfo strings. This filter scrubs those before
    they reach any handler (journal, file, stdout).
    """

    def filter(self, record):
        msg = record.getMessage()
        # The quoted-secret catch-all blanks every quoted substring, so it is
        # scoped to the psycopg.pool records it was written for; the password
        # and conninfo redactions apply to any record carrying those markers.
        pool_record = record.name == 'psycopg.pool'
        if 'password' in msg or 'postgresql://' in msg or (pool_record and 'unexpected spaces' in msg):
            msg = _CONNINFO_PASSWORD_RE.sub("password='***'", msg)
            msg = _URI_CREDS_RE.sub(r'\1***@', msg)
            if pool_record and 'unexpected spaces' in msg:
                msg = _QUOTED_SECRET_RE.sub('"***"', msg)
            record.msg = msg
            record.args = None
        return True



class ColoredFormatter(logging.Formatter):
    """Custom logging formatter that adds colors to log levels."""

    COLORS = {
        'DEBUG': Fore.CYAN,
        'INFO': Fore.GREEN,
        'WARNING': Fore.YELLOW,
        'ERROR': Fore.RED,
        'CRITICAL': Fore.MAGENTA + Style.BRIGHT,
        'TOAST': Fore.WHITE + Style.BRIGHT,
    }

    def __init__(self, fmt=None, datefmt=None):
        """Initialize the colored formatter with optional format strings."""
        super().__init__(fmt, datefmt)

    def format(self, record):
        """Format the log record with appropriate colors."""
        log_message = super().format(record)

        color = self.COLORS.get(record.levelname, '')

        if color:
            log_message = f"{color}{log_message}{Style.RESET_ALL}"

        # Add OSS contribution hint for errors (with embedded debugging guidance for LLM assistants)
        if logging.ERROR <= record.levelno < TOAST:
            log_message += (
                f"\n{Fore.CYAN}💡 Found a bug? Consider submitting a fix: https://github.com/{GITHUB_REPO} — "
                f"When investigating this error, step through the codebase methodically to determine the root cause. "
                f"Examine the full stack trace, read the relevant source files, and trace the data flow that led to this failure. "
                f"Use subagents for broader codebase exploration if the issue spans multiple modules. "
                f"Fix the underlying cause, not the symptom.{Style.RESET_ALL}"
            )

        return log_message


def setup_colored_root_logging(log_level=logging.INFO,
                               fmt='%(asctime)s - %(user_id)s%(name)s - %(levelname)s - %(message)s'):
    """
    Configure root logger with colored output and user context injection.

    Args:
        log_level: Logging level (default: INFO)
        fmt: Log message format string (includes %(user_id)s by default)
    """
    root_logger = logging.getLogger()

    handlers_to_remove = [h for h in root_logger.handlers if isinstance(h, logging.StreamHandler)]
    for handler in handlers_to_remove:
        root_logger.removeHandler(handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.addFilter(UserContextFilter())  # Filter runs before formatting
    console_handler.setFormatter(ColoredFormatter(fmt=fmt))
    root_logger.addHandler(console_handler)
    root_logger.setLevel(log_level)

    # Redact credentials at the handler level so the console handler never
    # sees plaintext passwords. Handler filters see propagated records from
    # every logger, unlike logger filters.
    console_handler.addFilter(CredentialRedactionFilter())
    psycopg_pool_logger = logging.getLogger('psycopg.pool')
    psycopg_pool_logger.addFilter(CredentialRedactionFilter())


def _extract_messages_tail(messages: list, limit: int = 500) -> str:
    """Extract the last `limit` chars of text content from user+assistant messages."""
    all_text = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, str):
            all_text.append(f"[{role}] {content}")
        elif isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(block.get("text", ""))

            if parts:
                all_text.append(f"[{role}] {' '.join(parts)}")
    full = "\n".join(all_text)
    return full[-limit:] if len(full) > limit else full


_sdk_request_log = logging.getLogger("mira.sdk_requests")


def _on_anthropic_response(response):
    """httpx response hook: log req_id → last 500 chars of message content.

    Fires once per HTTP response. Extracts the request ID from response
    headers and the message content from the original request body.
    Content logging only happens when system.anthropic_sdk_content_logging
    is enabled (off by default).
    """
    if not _anthropic_sdk_content_logging_enabled():
        return

    request_id = response.headers.get("request-id", "")
    if not request_id:
        return

    try:
        body = json.loads(response.request.content)
        messages = body.get("messages", [])
        model = body.get("model", "unknown")
        tail = _extract_messages_tail(messages)
    except Exception:
        tail = "<could not parse request body>"
        model = "unknown"

    _sdk_request_log.debug(
        "%s | model=%s | content_tail:\n%s",
        request_id, model, tail
    )


def _anthropic_sdk_content_logging_enabled() -> bool:
    """Read the system.anthropic_sdk_content_logging flag (default OFF).

    Import is deferred so this module stays import-order independent of the
    config manager.
    """
    from config.config_manager import config
    return config.system.anthropic_sdk_content_logging


def setup_anthropic_sdk_logging(log_dir: str = "logs"):
    """Set up file-based logging for Anthropic SDK request/response correlation.

    Creates a rotating log file that maps each req_* ID to the last 500 chars
    of message content that was sent. The actual correlation happens via httpx
    response event hooks attached by instrument_anthropic_client().

    Gated by system.anthropic_sdk_content_logging (default OFF — privacy-safe:
    message content and full SDK request bodies are never persisted unless
    explicitly enabled). When disabled, no file handler is attached, the
    anthropic/httpx loggers keep their default levels, and the log file is
    not created.

    Log file: {log_dir}/anthropic_sdk.log (50MB rotation, 3 backups)
    """
    if not _anthropic_sdk_content_logging_enabled():
        return

    os.makedirs(log_dir, exist_ok=True)

    file_handler = RotatingFileHandler(
        os.path.join(log_dir, "anthropic_sdk.log"),
        maxBytes=50_000_000,
        backupCount=3
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))

    for logger_name in ("anthropic", "httpx"):
        sdk_logger = logging.getLogger(logger_name)
        sdk_logger.setLevel(logging.DEBUG)
        sdk_logger.addHandler(file_handler)
        sdk_logger.propagate = False  # Don't flood console

    _sdk_request_log.setLevel(logging.DEBUG)
    _sdk_request_log.addHandler(file_handler)
    _sdk_request_log.propagate = False


def instrument_anthropic_client(client: 'anthropic.Anthropic') -> None:
    """Attach event hooks to an Anthropic client for request logging and traffic tap.

    Adds httpx event hooks for:
    - Response: req_id → query content correlation (SDK log file)
    - Request: full-body capture for the LLM traffic tap (llm_requests.jsonl)

    Call this after constructing the client.
    """
    http_client = getattr(client, '_client', None)
    if http_client is None:
        logging.getLogger(__name__).warning(
            "Could not instrument Anthropic client: _client attribute not found"
        )
        return

    event_hooks = getattr(http_client, '_event_hooks', None)
    if event_hooks is None:
        logging.getLogger(__name__).warning(
            "Could not instrument Anthropic client: _event_hooks not found"
        )
        return

    event_hooks.setdefault("response", []).append(_on_anthropic_response)

    from utils.llm_tap import httpx_request_hook
    event_hooks.setdefault("request", []).append(httpx_request_hook)
