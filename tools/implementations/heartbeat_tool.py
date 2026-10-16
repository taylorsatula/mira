"""
heartbeat_tool -- MIRA's keepsleeping/breakout decision record for the wake cycle,
plus the persistent scheduled-routine store.

The heartbeat scheduler (cns/services/heartbeat_service.py) wakes MIRA with a
synthetic stimulus; MIRA records its decision here via `confirm`. The service
reads the decision back from this table after the turn to drive breakout
pushes, and the digest in the next stimulus includes recent decisions.

Scheduled routines (`schedule_create` and friends) are standing wake
obligations that outlive every sleep cycle: a daily/weekly/monthly local
wall-clock time or a fixed interval, plus the prompt of what to do when the
routine fires. They persist in this user's store and never need re-arming —
the dispatcher fires a tick whenever one is due and carries the routine's
prompt in the stimulus. The tool never fires anything itself: it owns the
record-keeping half (log + routines), the service owns firing.
"""
import inspect
import logging
from datetime import timedelta
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from tools.repo import Tool
from tools.registry import registry
from utils.timezone_utils import (
    convert_from_utc,
    convert_to_utc,
    format_utc_iso,
    get_default_timezone,
    parse_utc_time_string,
    utc_now,
)
from utils.user_context import get_user_preferences

logger = logging.getLogger(__name__)

_VALID_DECISIONS = ("keepsleeping", "breakout")

# Single DDL source for the heartbeat log. The tool creates it on first use;
# cns/services/heartbeat_service.py calls ensure_heartbeat_log() before its
# read paths (digest, decision readback, state) so ordering never matters.
HEARTBEAT_LOG_DDL = """
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tick_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT NOT NULL,
    wake_in_seconds INTEGER,
    created_at TEXT NOT NULL
"""

HEARTBEAT_LOG_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_heartbeat_log_tick ON heartbeat_log(tick_id)"
)

# Persistent scheduled routines. Cadence shapes: 'daily' (local HH:MM every
# day), 'weekly' (weekday + local HH:MM), 'monthly' (day 1-28 + local HH:MM —
# 28 keeps every calendar month valid), 'interval' (time_spec holds whole
# minutes between fires). next_fire_at/last_fired_at are UTC ISO strings;
# wall-clock times are the user's preference timezone, resolved at each
# computation so DST shifts apply naturally.
HEARTBEAT_ROUTINES_DDL = """
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    cadence TEXT NOT NULL,
    time_spec TEXT NOT NULL,
    weekday INTEGER,
    day_of_month INTEGER,
    prompt TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    next_fire_at TEXT NOT NULL,
    last_fired_at TEXT,
    created_at TEXT NOT NULL
"""

HEARTBEAT_ROUTINES_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_heartbeat_routines_next "
    "ON heartbeat_routines(next_fire_at)"
)

_VALID_CADENCES = ("daily", "weekly", "monthly", "interval")
# Interval floor: below this a routine is a tight retry loop burning a full
# LLM turn per iteration.
_MIN_INTERVAL_MINUTES = 10
# A routine count ceiling keeps a model loop from scheduling itself into an
# every-minute fleet; the error names the deletion path.
_MAX_ROUTINES = 20
_MAX_NAME_CHARS = 80
_MAX_PROMPT_CHARS = 500

# Minimum accepted wake_in_seconds. Below this a "sleep" is a tight retry loop
# that burns a full LLM turn per iteration; the default interval (300s) is the
# floor for meaningful quiet periods.
_MIN_WAKE_SECONDS = 60


def ensure_heartbeat_log(db) -> None:
    """Create the heartbeat log table and index if absent (idempotent).

    Also adds wake_in_seconds to a table created before that column existed;
    the duplicate-column error from an already-migrated table is the expected
    no-op path."""
    db.create_table("heartbeat_log", HEARTBEAT_LOG_DDL)
    try:
        db.execute(
            "ALTER TABLE heartbeat_log ADD COLUMN wake_in_seconds INTEGER"
        )
    except Exception as exc:
        if "duplicate column name" not in str(exc):
            raise
    db.execute(HEARTBEAT_LOG_INDEX_DDL)


def ensure_heartbeat_routines(db) -> None:
    """Create the scheduled-routines table and index if absent (idempotent).

    The dispatcher calls this before reading due routines, and the tool calls
    it on first use, so ordering never matters."""
    db.create_table("heartbeat_routines", HEARTBEAT_ROUTINES_DDL)
    db.execute(HEARTBEAT_ROUTINES_INDEX_DDL)


def _user_timezone_name() -> str:
    """The user's preference timezone, or the system default when unset."""
    return get_user_preferences().timezone or get_default_timezone()


def _parse_wall_time(time_spec: str) -> tuple[int, int]:
    """Validate an 'HH:MM' 24-hour local wall time; returns (hour, minute)."""
    parts = time_spec.strip().split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(
            f"time must be 'HH:MM' in 24-hour form (e.g. '08:30'), got: {time_spec!r}"
        )
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(
            f"time must be 'HH:MM' with hour 00-23 and minute 00-59, got: {time_spec!r}"
        )
    return hour, minute


def compute_next_fire(
    cadence: str,
    time_spec: str,
    weekday: Optional[int],
    day_of_month: Optional[int],
    tz_name: str,
    *,
    after=None,
) -> str:
    """The next fire time strictly after `after` (default now), as UTC ISO.

    Wall-clock cadences resolve in the given timezone each time, so a daily
    08:00 follows the user's DST shifts. Wall times that land on a DST gap or
    fold resolve by ZoneInfo's rule — minute-level, never day-level, drift.
    """
    after = after or utc_now()
    local_now = convert_from_utc(after, tz_name)
    if cadence == "interval":
        return format_utc_iso(after + timedelta(minutes=int(time_spec)))
    hour, minute = _parse_wall_time(time_spec)
    if cadence == "daily":
        candidate = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= local_now:
            candidate += timedelta(days=1)
    elif cadence == "weekly":
        if weekday is None:
            raise ValueError("weekly cadence requires weekday")
        days_ahead = (weekday - local_now.weekday()) % 7
        candidate = (local_now + timedelta(days=days_ahead)).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        if candidate <= local_now:
            candidate += timedelta(days=7)
    elif cadence == "monthly":
        if day_of_month is None:
            raise ValueError("monthly cadence requires day_of_month")
        month_delta = 0 if day_of_month >= local_now.day else 1
        month_date = (local_now + timedelta(days=32 * month_delta)).replace(day=1)
        candidate = month_date.replace(
            day=day_of_month, hour=hour, minute=minute, second=0, microsecond=0
        )
        if candidate <= local_now:
            next_month = (month_date + timedelta(days=32)).replace(day=1)
            candidate = next_month.replace(
                day=day_of_month, hour=hour, minute=minute, second=0, microsecond=0
            )
    else:
        raise ValueError(f"cadence must be one of {', '.join(_VALID_CADENCES)}, got: {cadence!r}")
    return format_utc_iso(convert_to_utc(candidate, tz_name))


def advance_routine(db, routine: Dict[str, Any], now=None) -> str:
    """Mark one routine fired: stamp last_fired_at and roll next_fire_at to
    the next occurrence strictly after now. Returns the new next_fire_at.

    Called by the dispatcher at fire time, before the turn runs — a failed
    turn does not refire the routine at ticker cadence; the next occurrence
    is the next time the routine runs."""
    now = now or utc_now()
    tz_name = _user_timezone_name()
    next_fire_at = compute_next_fire(
        routine["cadence"], routine["time_spec"],
        routine.get("weekday"), routine.get("day_of_month"),
        tz_name, after=now,
    )
    db.execute(
        "UPDATE heartbeat_routines SET next_fire_at = ?, last_fired_at = ? "
        "WHERE id = ?",
        (next_fire_at, format_utc_iso(now), routine["id"]),
    )
    return next_fire_at


def due_routines(db, now=None) -> List[Dict[str, Any]]:
    """Enabled routines whose next_fire_at is at or before `now` (default
    now), oldest first. Comparison is parsed-datetime, not string order."""
    now = now or utc_now()
    rows = db.fetchall(
        "SELECT id, name, cadence, time_spec, weekday, day_of_month, prompt, "
        "next_fire_at FROM heartbeat_routines "
        "WHERE enabled = 1 ORDER BY next_fire_at ASC"
    )
    return [
        row for row in rows
        if parse_utc_time_string(row["next_fire_at"]) <= now
    ]


def earliest_routine_fire(db, now=None) -> Optional[str]:
    """The earliest enabled routine's next_fire_at (UTC ISO), or None when
    the user has none. Device-binding aggregation uses it as a wake
    obligation beside the sentinel stamps."""
    now = now or utc_now()
    row = db.fetchone(
        "SELECT MIN(next_fire_at) AS earliest FROM heartbeat_routines WHERE enabled = 1"
    )
    if not row or not row.get("earliest"):
        return None
    # Guard against a stored stamp already in the past: the obligation is
    # the next FUTURE fire, and a past stamp means due now, which the tick
    # loop handles by firing, not by sleeping the device.
    earliest = row["earliest"]
    if parse_utc_time_string(earliest) <= now:
        return None
    return earliest


class HeartbeatToolConfig(BaseModel):
    """Configuration for heartbeat_tool."""

    enabled: bool = Field(default=True, description="Whether the heartbeat tool is enabled")
    status_limit: int = Field(default=10, ge=1, le=50, description="Max records returned by 'status'")


registry.register("heartbeat_tool", HeartbeatToolConfig)


class HeartbeatTool(Tool):
    """Record heartbeat wake-cycle decisions and expose their history."""

    name = "heartbeat_tool"
    simple_description = "records keepsleeping/breakout heartbeat decisions"
    parallel_safe = False  # confirm writes; sequential by default

    _parallel_safe_operations = frozenset({"status", "schedule_list"})

    @classmethod
    def is_call_parallel_safe(cls, tool_input: Dict[str, Any]) -> bool:
        return tool_input.get("operation") in cls._parallel_safe_operations

    tool_schema = {
        "name": "heartbeat_tool",
        "description": (
            "Record the keepsleeping/breakout decision for a heartbeat wake tick, and "
            "manage persistent scheduled routines (daily/weekly/monthly/interval tasks "
            "the heartbeat scheduler fires without re-arming: check email, poll "
            "sensors, periodic reports)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": [
                        "confirm", "status",
                        "schedule_create", "schedule_list", "schedule_delete",
                    ],
                    "description": "Operation to perform."
                },
                "tick_id": {
                    "type": "string",
                    "description": "Tick identifier in hb_ form, taken verbatim from the heartbeat stimulus message. Required for 'confirm'; ignored by every other operation."
                },
                "decision": {
                    "type": "string",
                    "enum": ["keepsleeping", "breakout"],
                    "description": "keepsleeping: nothing needs attention, end the turn after confirming. breakout: something needs attention or action, continue the turn. Required for 'confirm'; ignored by every other operation."
                },
                "reason": {
                    "type": "string",
                    "description": "One-line justification for the decision, under 300 characters; longer values are rejected. Required for 'confirm'; ignored by every other operation."
                },
                "wake_in_seconds": {
                    "type": "integer",
                    "description": "With decision 'keepsleeping' only — providing it with 'breakout' raises an error: sleep this many seconds before the next wake, with no heartbeat ticks in between. Minimum 60; values above the configured ceiling are rejected. Omit to sleep the default interval. Only for 'confirm'."
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum records returned by 'status', 1-50, default 10. Only for 'status'."
                },
                "name": {
                    "type": "string",
                    "description": "Routine label, unique for this user, 1-80 characters, e.g. 'morning email check'. Required for 'schedule_create' and 'schedule_delete'; ignored by every other operation."
                },
                "cadence": {
                    "type": "string",
                    "enum": ["daily", "weekly", "monthly", "interval"],
                    "description": "When the routine fires. Only for 'schedule_create'."
                },
                "time": {
                    "type": "string",
                    "description": "For 'daily', 'weekly', 'monthly': the local wall-clock time 'HH:MM' in 24-hour form, in the user's timezone — the routine fires at that time. For 'interval': whole minutes between fires, minimum 10. Required for 'schedule_create'."
                },
                "weekday": {
                    "type": "integer",
                    "description": "For 'weekly' only (required): day of the week, 0=Monday through 6=Sunday."
                },
                "day_of_month": {
                    "type": "integer",
                    "description": "For 'monthly' only (required): day of the month, 1-28 (28 keeps every calendar month valid)."
                },
                "prompt": {
                    "type": "string",
                    "description": "What to do when the routine fires, 1-500 characters — carried verbatim in the wake stimulus, e.g. 'Check the inbox and summarize anything new for Taylor.' Required for 'schedule_create'."
                }
            },
            "required": ["operation"],
            "additionalProperties": False
        }
    }

    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        from utils.user_context import has_user_context
        if has_user_context():
            self._ensure_tables()

    def _ensure_tables(self) -> None:
        ensure_heartbeat_log(self.db)
        ensure_heartbeat_routines(self.db)

    def run(self, operation: str, **kwargs) -> Dict[str, Any]:
        try:
            self._ensure_tables()
            handlers = {
                "confirm": self._confirm,
                "status": self._status,
                "schedule_create": self._schedule_create,
                "schedule_list": self._schedule_list,
                "schedule_delete": self._schedule_delete,
            }
            method = handlers.get(operation)
            if method is None:
                raise ValueError(
                    f"Unknown operation: {operation}. Valid: {', '.join(handlers)}"
                )
            accepted = set(inspect.signature(method).parameters)
            return method(**{k: v for k, v in kwargs.items() if k in accepted})
        except Exception as e:
            self.logger.error(f"Error in {operation}: {e}")
            raise

    def _confirm(
        self, tick_id: str, decision: str, reason: str,
        wake_in_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        from config.config_manager import config

        if not tick_id or not tick_id.startswith("hb_"):
            raise ValueError(
                "tick_id is required for 'confirm' and must be the hb_ identifier "
                "from the heartbeat stimulus message"
            )
        if decision not in _VALID_DECISIONS:
            raise ValueError(
                f"decision must be one of {', '.join(_VALID_DECISIONS)}, got: {decision}"
            )
        if not reason or not reason.strip():
            raise ValueError("reason is required for 'confirm' and must not be blank")
        if len(reason) > 300:
            raise ValueError(f"reason exceeds 300 characters (got {len(reason)})")

        requested_sleep: Optional[int] = None
        if wake_in_seconds is not None:
            if decision != "keepsleeping":
                raise ValueError(
                    "wake_in_seconds only applies with decision 'keepsleeping'; "
                    "a breakout turn is already awake"
                )
            max_sleep = config.heartbeat.max_sleep_seconds
            if not isinstance(wake_in_seconds, int) or wake_in_seconds < _MIN_WAKE_SECONDS:
                raise ValueError(
                    f"wake_in_seconds must be an integer of at least {_MIN_WAKE_SECONDS} "
                    f"seconds, got: {wake_in_seconds!r}"
                )
            if wake_in_seconds > max_sleep:
                raise ValueError(
                    f"wake_in_seconds exceeds the configured ceiling of {max_sleep} "
                    f"seconds ({max_sleep / 3600:.0f}h), got: {wake_in_seconds}"
                )
            requested_sleep = wake_in_seconds

        self.db.insert("heartbeat_log", {
            "tick_id": tick_id,
            "decision": decision,
            "reason": reason.strip(),
            "wake_in_seconds": requested_sleep,
            "created_at": format_utc_iso(utc_now()),
        })

        if decision == "keepsleeping":
            if requested_sleep is not None:
                guidance = (
                    f"Decision recorded. Sleeping for {requested_sleep} seconds with "
                    "no heartbeat ticks in between. End the turn now; your final "
                    "message must be exactly the single word: keepsleeping"
                )
            else:
                guidance = (
                    "Decision recorded. Nothing needs attention. End the turn now; "
                    "your final message must be exactly the single word: keepsleeping"
                )
        else:
            prefs = get_user_preferences()
            display_name = (prefs.first_name or "").strip() or "friend"
            guidance = (
                f"Decision recorded. Continue this turn normally: act on what needs "
                f"attention, then end with the message {display_name} should see. Write it "
                f"to stand alone; {display_name} may not have been watching."
            )
        return {
            "success": True,
            "decision": decision,
            "wake_in_seconds": requested_sleep,
            "message": guidance,
        }

    def _status(self, limit: Optional[int] = None) -> Dict[str, Any]:
        from config.config_manager import config

        max_records = config.heartbeat_tool.status_limit
        if limit is not None:
            max_records = max(1, min(int(limit), 50))
        rows = self.db.fetchall(
            "SELECT tick_id, decision, reason, wake_in_seconds, created_at FROM heartbeat_log "
            "ORDER BY created_at DESC LIMIT ?",
            (max_records,),
        )
        return {
            "success": True,
            "records": rows,
            "count": len(rows),
            "wake_mode": config.heartbeat.wake_mode,
            "interval_seconds": config.heartbeat.interval_seconds,
            "max_sleep_seconds": config.heartbeat.max_sleep_seconds,
        }

    def _schedule_create(
        self, name: str, cadence: str, time: str, prompt: str,
        weekday: Optional[int] = None, day_of_month: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not name or not name.strip():
            raise ValueError("name is required for 'schedule_create' and must not be blank")
        if len(name) > _MAX_NAME_CHARS:
            raise ValueError(f"name exceeds {_MAX_NAME_CHARS} characters (got {len(name)})")
        if cadence not in _VALID_CADENCES:
            raise ValueError(
                f"cadence must be one of {', '.join(_VALID_CADENCES)}, got: {cadence!r}"
            )
        if not prompt or not prompt.strip():
            raise ValueError("prompt is required for 'schedule_create' and must not be blank")
        if len(prompt) > _MAX_PROMPT_CHARS:
            raise ValueError(
                f"prompt exceeds {_MAX_PROMPT_CHARS} characters (got {len(prompt)})"
            )
        name = name.strip()
        prompt = prompt.strip()

        weekday_value: Optional[int] = None
        day_value: Optional[int] = None
        if cadence == "weekly":
            if not isinstance(weekday, int) or not 0 <= weekday <= 6:
                raise ValueError(
                    "weekly cadence requires weekday as an integer 0-6 (0=Monday), "
                    f"got: {weekday!r}"
                )
            weekday_value = weekday
        elif cadence == "monthly":
            if not isinstance(day_of_month, int) or not 1 <= day_of_month <= 28:
                raise ValueError(
                    "monthly cadence requires day_of_month as an integer 1-28 "
                    f"(28 keeps every calendar month valid), got: {day_of_month!r}"
                )
            day_value = day_of_month
        if cadence == "interval":
            if not time.isdigit() or int(time) < _MIN_INTERVAL_MINUTES:
                raise ValueError(
                    f"interval cadence requires time as whole minutes of at least "
                    f"{_MIN_INTERVAL_MINUTES} (got: {time!r})"
                )

        existing = self.db.fetchall(
            "SELECT id FROM heartbeat_routines WHERE name = ?", (name,)
        )
        if existing:
            raise ValueError(
                f"a routine named {name!r} already exists; delete it first with "
                "schedule_delete or pick another name"
            )
        count = self.db.fetchone("SELECT COUNT(*) AS n FROM heartbeat_routines")
        if count and count.get("n", 0) >= _MAX_ROUTINES:
            raise ValueError(
                f"routine limit of {_MAX_ROUTINES} reached; delete one with "
                "schedule_delete before creating another"
            )

        tz_name = _user_timezone_name()
        next_fire_at = compute_next_fire(
            cadence, time, weekday_value, day_value, tz_name
        )
        self.db.insert("heartbeat_routines", {
            "name": name,
            "cadence": cadence,
            "time_spec": time.strip(),
            "weekday": weekday_value,
            "day_of_month": day_value,
            "prompt": prompt,
            "enabled": 1,
            "next_fire_at": next_fire_at,
            "last_fired_at": None,
            "created_at": format_utc_iso(utc_now()),
        })
        return {
            "success": True,
            "name": name,
            "cadence": cadence,
            "next_fire_at": next_fire_at,
            "timezone": tz_name,
            "message": (
                "Routine recorded. The heartbeat scheduler fires a tick when it is "
                "due and carries the prompt in the stimulus; the routine persists "
                "across restarts and never needs re-arming."
            ),
        }

    def _schedule_list(self) -> Dict[str, Any]:
        rows = self.db.fetchall(
            "SELECT id, name, cadence, time_spec, weekday, day_of_month, prompt, "
            "enabled, next_fire_at, last_fired_at, created_at FROM heartbeat_routines "
            "ORDER BY next_fire_at ASC"
        )
        return {"success": True, "routines": rows, "count": len(rows)}

    def _schedule_delete(self, name: str) -> Dict[str, Any]:
        if not name or not name.strip():
            raise ValueError("name is required for 'schedule_delete'")
        name = name.strip()
        existing = self.db.fetchall(
            "SELECT id FROM heartbeat_routines WHERE name = ?", (name,)
        )
        if not existing:
            raise ValueError(
                f"no routine named {name!r}; use schedule_list to see the routine names"
            )
        self.db.execute(
            "DELETE FROM heartbeat_routines WHERE name = ?", (name,)
        )
        return {"success": True, "deleted": name}
