"""
The ``user_id`` contextvar family: identity, segment id, request cancellation,
the audio-screen sink, user preferences and their cache, the five fixed model
routes, and the cumulative-activity-days cache.

Identity lives in one contextvar, set once at the API boundary; every
user-scoped component reads it from here rather than taking a ``user_id``
parameter it would have to thread through. ``get_current_user_id`` raises
``RuntimeError`` when nothing is set — the failing call site is the bug, and a
default user would be a cross-user data leak.

``get_user_preferences`` caches the row in Valkey under ``user_prefs:{user_id}``
for 5 minutes; ``invalidate_user_preferences_cache`` is the only way a write
becomes visible to other contexts before that TTL expires.

``get_model_configs``/``get_model_config`` serve the fixed route set loaded by
``load_model_configs()``, which raises until it has run and raises if the table
does not hold exactly the five route names. There is no fallback route: a
caller that cannot resolve its route fails here, not at the provider.

The activity counter is cached in the same context dict under
``cumulative_activity_days``, so a caller already holding that key does not
re-query (``utils/user_activity.py`` writes it after a persisted increment).
"""

import contextvars
import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Any, Literal, Optional

logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field

_user_context: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    'user_context',
    default=None
)

_current_segment_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'current_segment_id',
    default=None
)

# Context variable for request cancellation (set by WebSocket handler, checked by LLM provider)
_cancel_event: contextvars.ContextVar[Optional[threading.Event]] = contextvars.ContextVar(
    'cancel_event',
    default=None
)


def set_cancel_event(event: threading.Event) -> None:
    """Set the cancellation event for the current request."""
    _cancel_event.set(event)


def get_cancel_event() -> Optional[threading.Event]:
    """Get the cancellation event for the current request, or None if not set."""
    return _cancel_event.get(None)


CancelReason = Literal["halt", "disconnect", "stall"]


def set_cancel_reason(reason: CancelReason) -> None:
    """Attach the stop reason to the shared cancellation signal.

    ``halt`` — the user asked to stop; ``disconnect`` — the client socket
    went away; ``stall`` — the server's own event loop failed to run a
    frame send within ``STREAM_SEND_TIMEOUT_SECONDS`` (websocket_chat.py).
    """
    if reason not in {"halt", "disconnect", "stall"}:
        raise ValueError("Cancellation reason must be halt, disconnect, or stall")
    event = _cancel_event.get(None)
    if event is None:
        raise RuntimeError("Cannot set a cancellation reason without an active signal")
    event.mira_stop_reason = reason


def signal_cancel(event: threading.Event, reason: CancelReason) -> None:
    """Stop the turn that owns ``event`` from outside that turn's context.

    Server shutdown uses this for HTTP turns, whose signal it holds only by
    reference (``cns/api/chat.py:cancel_in_flight_turns``).
    """
    if reason not in {"halt", "disconnect", "stall"}:
        raise ValueError("Cancellation reason must be halt, disconnect, or stall")
    event.mira_stop_reason = reason
    event.set()


def get_cancel_reason() -> CancelReason:
    """Return the active signal's exact persistence reason."""
    event = _cancel_event.get(None)
    reason = getattr(event, "mira_stop_reason", "halt") if event is not None else "halt"
    if reason not in {"halt", "disconnect", "stall"}:
        raise RuntimeError(f"Invalid cancellation reason on active signal: {reason}")
    return reason


def check_cancelled() -> None:
    """Raise GenerationCancelled if the current request has been cancelled.

    Lightweight check — call between stream chunks, before tool execution,
    and at agentic loop boundaries. A tool that blocks between boundaries
    longer than a moment must also observe the signal itself, polling
    ``get_cancel_event()`` at a bounded cadence and terminating its own
    work (see ``bash_tool._execute_local``); a blocking call placed between
    cancellation checks makes cancellation unreachable for its duration.
    """
    evt = _cancel_event.get(None)
    if evt is not None and evt.is_set():
        from clients.llm.events import GenerationCancelled
        raise GenerationCancelled()


# Turn-scoped sink for display_audioscreen_tool: the HTTP chat boundary sets a
# list on audio turns and None on text turns; the tool appends and the response
# drains it. The WebSocket and streaming-voice turns set a streaming sink on
# audio turns only. Presence is the audio-turn gate — text turns and sidebar
# agents never set it, so the tool refuses there. The list travels by reference through
# tool_loop's copy_context(), so appends from parallel tool threads reach the
# request thread. Set on EVERY HTTP turn (None for text): a reused Starlette
# worker thread must never carry a stale sink into a text turn.
_audio_screen_sink: contextvars.ContextVar[Optional[list[str]]] = contextvars.ContextVar(
    'audio_screen_sink',
    default=None
)


def set_audio_screen_sink(sink: Optional[list[str]]) -> None:
    """Set the audio-screen sink for the current turn (None = not an audio turn)."""
    _audio_screen_sink.set(sink)


def get_audio_screen_sink() -> Optional[list[str]]:
    """The current turn's audio-screen sink, or None when the turn is not audio."""
    return _audio_screen_sink.get()


def set_current_user_id(user_id: str) -> None:
    """
    Set current user ID in context (standardized key: 'user_id').
    """
    current = _user_context.get() or {}
    current["user_id"] = user_id
    _user_context.set(current)


def get_current_user_id() -> str:
    """
    Get current user ID from context (reads 'user_id').
    """
    context = _user_context.get()
    if not context or "user_id" not in context:
        raise RuntimeError("No user context set. Ensure authentication is properly initialized.")
    return context["user_id"]


def set_current_user_data(user_data: Dict[str, Any]) -> None:
    """
    Set complete user data in context.
    Standardizes to 'user_id' and does not maintain legacy 'id'.
    """
    data = user_data.copy()
    if "user_id" not in data and "id" in data:
        data["user_id"] = data.pop("id")
    current = _user_context.get() or {}
    current.update(data)
    _user_context.set(current)


def get_current_user() -> Dict[str, Any]:
    """
    Get current user data from context.

    Returns:
        Copy of current user data dictionary

    Raises:
        RuntimeError: If no user context is set
    """
    context = _user_context.get()
    if not context:
        raise RuntimeError("No user context set. Ensure authentication is properly initialized.")
    return context.copy()


def update_current_user(updates: Dict[str, Any]) -> None:
    """
    Update current user data with new values.

    Args:
        updates: Dictionary of updates to apply
    """
    current = _user_context.get() or {}
    current.update(updates)
    _user_context.set(current)


def clear_user_context() -> None:
    """
    Clear the current user context.

    Useful for cleanup or testing scenarios.
    """
    _user_context.set(None)


def has_user_context() -> bool:
    """
    Check if user context is currently set.

    Returns:
        True if user context exists, False otherwise
    """
    context = _user_context.get()
    return context is not None and "user_id" in context


def get_current_segment_id() -> Optional[str]:
    """
    Get current segment ID from context.

    Returns None if no segment is active (first message before segment creation).
    """
    return _current_segment_id.get()


def set_current_segment_id(segment_id: str) -> contextvars.Token:
    """
    Set current segment ID in context.

    Called at conversation entry points (websocket/HTTP chat handlers)
    when the active segment is known.

    Returns:
        Token that can be used with reset_current_segment_id()
    """
    return _current_segment_id.set(segment_id)



@dataclass(frozen=True)
class ModelConfig:
    """One of MIRA's five fixed model routes.

    Routes are capability-addressed: a caller names the capability it needs
    and the model_configs row owns dialect, model, endpoint, Vault key,
    default effort, and output-token ceiling for it. `other` is seeded to a
    different served model than `primary` so it can consult an outside model;
    the default install routes both through one gateway, though an operator can
    point `other` at an outside vendor.

    `api_key_name` is None when the route requires no credential. The column is
    `text NOT NULL` and stores '' for that case, so `load_model_configs()`
    normalises the sentinel to None here — the only place that has to know it.
    """

    name: str
    model: str
    dialect_name: str
    endpoint_url: str
    api_key_name: str | None
    effort: str | None
    max_tokens: int


_model_config_cache: dict[str, ModelConfig] | None = None
_MODEL_CONFIG_NAMES = frozenset({"primary", "fast", "batch", "assessment", "other"})


def load_model_configs() -> None:
    """Load and validate the complete fixed model-config set at startup."""
    global _model_config_cache
    from clients.llm.resolver import optional_api_key_name
    from clients.postgres_client import PostgresClient
    db = PostgresClient("mira_service")

    results = db.execute_query(
        "SELECT name, model, dialect_name, endpoint_url, api_key_name, effort, max_tokens FROM model_configs"
    )

    loaded = {
        row["name"]: ModelConfig(
            name=row["name"],
            model=row["model"],
            dialect_name=row["dialect_name"],
            endpoint_url=row["endpoint_url"],
            api_key_name=optional_api_key_name(
                row["api_key_name"],
                f"model_config '{row['name']}' api_key_name",
            ),
            effort=row["effort"],
            max_tokens=row["max_tokens"],
        )
        for row in results
    }

    if set(loaded) != _MODEL_CONFIG_NAMES:
        raise RuntimeError(
            "model_configs must contain exactly primary, fast, batch, assessment, "
            f"and other; found {sorted(loaded)}"
        )

    # D14 seeding constraint: `other` exists to consult an outside model. If
    # it resolves to primary's model, the phone-a-friend consult
    # (PhoneAFriendAgent via subagent_tool activate/continue) degenerates
    # into self-review. Warn rather than fail — an operator with a single
    # provider available must still be able to boot (O-3).
    if loaded["other"].model == loaded["primary"].model:
        logger.warning(
            "model_configs route 'other' is seeded to the same model as 'primary' (%s); "
            "outside-model consultation will be consulting the same model it is asking for help",
            loaded["other"].model,
        )

    from clients.llm.resolver import ModelSelection
    from clients.llm.types import coerce_dialect_name, coerce_effort

    for model_config in loaded.values():
        dialect_name = coerce_dialect_name(model_config.dialect_name)
        effort = coerce_effort(model_config.effort) if model_config.effort else None
        ModelSelection(
            dialect_name=dialect_name,
            model=model_config.model,
            endpoint_url=model_config.endpoint_url,
            api_key_name=model_config.api_key_name,
            max_tokens=model_config.max_tokens,
            effort=effort,
            model_config_name=model_config.name,
        )

    from config import config

    config.api.validate_compaction_budget(loaded["primary"].max_tokens)
    _model_config_cache = loaded


def get_model_configs() -> dict[str, ModelConfig]:
    """Return all fixed model routes after startup loading."""
    if _model_config_cache is None:
        raise RuntimeError("Model configs not loaded. Call load_model_configs() at startup.")
    return dict(_model_config_cache)


def get_model_config(name: str) -> ModelConfig:
    """Resolve one fixed model route by name or raise."""
    configs = get_model_configs()
    try:
        return configs[name]
    except KeyError as error:
        raise KeyError(f"Unknown model_config '{name}'") from error



def _config_default_timezone() -> str:
    """Timezone default from system config; lazy import avoids a module-level cycle."""
    from config.config_manager import config
    return config.system.timezone


class UserPreferences(BaseModel):
    """
    User preferences and profile data loaded from database.
    Cached in Valkey with invalidation on updates.
    """
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    timezone: str = Field(default_factory=_config_default_timezone)
    temperature_unit: str = Field(default="fahrenheit")
    memory_manipulation_enabled: bool = Field(default=True)
    created_at: Optional[datetime] = None


def get_user_preferences() -> UserPreferences:
    """
    Get current user's preferences with Valkey caching.

    Cache hierarchy:
    1. Valkey (shared across all contexts - WebSocket, HTTP, etc.)
    2. Database (source of truth)

    Valkey cache is invalidated on preference updates, ensuring
    all contexts see changes immediately.
    """
    import json
    from clients.valkey_client import get_valkey_client
    from clients.postgres_client import PostgresClient

    user_id = get_current_user_id()
    cache_key = f"user_prefs:{user_id}"

    valkey = get_valkey_client()
    cached = valkey.get(cache_key)
    if cached:
        data = json.loads(cached)
        return UserPreferences(**data)

    db = PostgresClient('mira_service', user_id=user_id)
    result = db.execute_single(
        """SELECT first_name, last_name, timezone, temperature_unit, memory_manipulation_enabled, created_at
           FROM users WHERE id = %s""",
        (user_id,)
    )
    if result is None:
        raise RuntimeError(f"users row not visible for user_id {user_id}; the account may not be provisioned, or the row is invisible to this context (RLS failing closed, wrong role, or context mismatch)")

    prefs = UserPreferences(
        first_name=result.get('first_name'),
        last_name=result.get('last_name'),
        timezone=result.get('timezone') or _config_default_timezone(),
        temperature_unit=result.get('temperature_unit') or 'fahrenheit',
        memory_manipulation_enabled=result.get('memory_manipulation_enabled', True),
        created_at=result.get('created_at'),
    )

    # Cache in Valkey with 5-minute TTL (safety net - invalidation handles freshness)
    valkey.set(cache_key, prefs.model_dump_json(), ex=300)

    return prefs


def invalidate_user_preferences_cache(user_id: str) -> None:
    """
    Invalidate the Valkey cache entry for a user's preferences.

    user_context owns the ``user_prefs:{user_id}`` cache-key format; callers
    that write preferences (e.g. the update_profile action) call this after
    persisting so every context sees the change immediately.
    """
    from clients.valkey_client import get_valkey_client
    get_valkey_client().delete(f"user_prefs:{user_id}")



# Activity tracking (not a preference - computed value)

def get_user_cumulative_activity_days() -> int:
    """
    Get current user's cumulative activity days with context caching.

    This is the canonical way to get "how many days" for scoring calculations.
    Returns activity days (not calendar days) to ensure vacation-proof decay.

    Context caching ensures we only query the database once per session,
    with subsequent calls returning the cached value.

    Returns:
        Cumulative activity days for current user

    Raises:
        RuntimeError: If no user context is set
    """
    try:
        user_data = get_current_user()
        if 'cumulative_activity_days' in user_data:
            return user_data['cumulative_activity_days']
    except RuntimeError:
        raise RuntimeError("No user context set. Cannot get activity days without user context.")

    user_id = get_current_user_id()

    from utils.user_activity import get_user_cumulative_activity_days as get_activity_days
    activity_days = get_activity_days(user_id)

    update_current_user({'cumulative_activity_days': activity_days})

    return activity_days
