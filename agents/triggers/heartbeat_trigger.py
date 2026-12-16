"""
HeartbeatTrigger -- dispatcher-driven wake-up source for due briefs.

Surfaces one work item per user per poll when that user has armed briefs due
(now >= next_wake_at). Pure deterministic discovery: one SQLite query, no
LLM. All evaluation and mission work belongs to the HeartbeatAgent.

One work item batches ALL of the user's due briefs: briefs are rare, and
batching avoids dispatching N agent runs for a morning cluster. The work
item's context carries each due brief's full payload (mission,
condition_check, bail_if, prior last_result for continuity) so the agent
acts on what is handed to it, never reconstructs intent from archaeology.

Dedup: item_id is stable per due-window (brf_{user_id}_{minute_key}),
derived from the earliest due brief's next_wake_at truncated to the poll
minute. A re-arm stamps a new next_wake_at, so the next due-window is a
genuinely new work item; the same window never double-dispatches.

Eligibility: users with armed briefs remain pollable by the dispatcher
even when dormant (the heartbeat_armed_users UNION in
agents/sidebar.py:_get_eligible_users).

Dispatch stamp: before returning, every due brief's last_wake_at is written
with the run's format_utc_iso(now) and that same string travels in the work
item under each brief's dispatch_stamp. HeartbeatAgent compares the pair to
find briefs that were handed out and never reported, and every
heartbeat_tool report outcome overwrites last_wake_at a moment later. Change
the write, the context key, or the comparison and unreported briefs stay
armed behind a stale stamp until the completion sweep reaches them.

agent_class is a lazy property because a module-level import of
HeartbeatAgent drags its tool module (and that module's Postgres session
machinery) into utils/sidebar_jobs.py's boot-time registration import path.

The module also owns the device-power publisher. register_device_wake_job
schedules publish_device_wake_aggregate, which reads the earliest
heartbeat_armed_users.earliest_wake_at in one admin session and hands it to
notify_heartbeat_sleep. It is a separate job rather than a piggyback on the
poll because that read is cross-user Postgres while the dispatcher works per
user in SQLite; its cadence is borrowed from
config.sidebar_dispatcher.poll_interval_minutes, and both the job's
registration and check_for_new_items re-check config.heartbeat.enabled.
"""
import logging

from agents.sidebar import SidebarTrigger, WorkItem
from agents.triggers.rule_filter import apply_trigger_rules

logger = logging.getLogger(__name__)


class HeartbeatTrigger(SidebarTrigger):
    """Surfaces due armed briefs as one batched work item per user."""

    trigger_id = "heartbeat"
    interface_name = "heartbeat"

    # No scalar context keys to match rules against — the briefs list is the
    # payload; declared empty per the trigger-rules contract.
    FILTERABLE_FIELDS = ()

    # Lazily imported: a module-level import pulls the agent (and
    # heartbeat_tool's Postgres session machinery) into
    # utils/sidebar_jobs.py's registration import path.
    @property
    def agent_class(self) -> type:
        from agents.implementations.heartbeat_agent import HeartbeatAgent

        return HeartbeatAgent

    def check_for_new_items(self, user_id: str) -> list[WorkItem]:
        from config.config_manager import config

        # Poll-time half of the opt-in double gate
        if not config.heartbeat.enabled:
            return []

        from utils.timezone_utils import format_utc_iso, parse_utc_time_string, utc_now
        from utils.userdata_manager import get_user_data_manager
        from tools.implementations.heartbeat_tool import ensure_briefs_table, _decrypt_field

        db = get_user_data_manager(user_id)
        ensure_briefs_table(db)

        now = utc_now()
        rows = db.fetchall(
            "SELECT * FROM briefs WHERE state = 'armed' ORDER BY next_wake_at ASC"
        )
        if not rows:
            return []

        due = []
        for row in rows:
            try:
                wake_at = parse_utc_time_string(row["next_wake_at"])
            except (ValueError, TypeError):
                logger.warning(
                    "Unparseable next_wake_at %r on brief %s; skipping",
                    row.get("next_wake_at"), row.get("id"),
                )
                continue
            if wake_at <= now:
                due.append(row)

        if not due:
            return []

        # Stable item_id per due-window: the earliest due brief's wake time
        # truncated to the poll minute. Every brief in this batch shares it.
        minute_key = due[0]["next_wake_at"][:16]  # 'YYYY-MM-DDTHH:MM'
        item_id = f"brf_{user_id}_{minute_key}"

        # Rules filter first: a dropped item means no dispatch, so the
        # briefs must not be stamped as handed out.
        items = [
            WorkItem(
                item_id=item_id,
                interface_name=self.interface_name,
                context={"briefs": []},
            )
        ]
        items = apply_trigger_rules(user_id, self.trigger_id, items)
        if not items:
            return []

        # Dispatch stamp: marks these briefs as handed to this run. The
        # HeartbeatAgent compares against it on failure to find briefs that
        # never received a report; every report overwrites it. A brief
        # already stamped in this poll minute is left alone — re-stamping
        # would overwrite the stamp an in-flight run's completion sweep
        # compares against, and the sweep would never fire.
        dispatch_stamp = format_utc_iso(now)
        window_start = now.replace(second=0, microsecond=0)
        for r in due:
            last = r.get("last_wake_at")
            try:
                last_dt = parse_utc_time_string(last) if last else None
            except (ValueError, TypeError):
                logger.warning(
                    "Unparseable last_wake_at %r on brief %s; treating it as unstamped",
                    last, r.get("id"),
                )
                last_dt = None
            if last_dt is not None and last_dt >= window_start:
                r["dispatch_stamp"] = last
                continue
            db.execute(
                "UPDATE briefs SET last_wake_at = :stamp WHERE id = :id",
                {"stamp": dispatch_stamp, "id": r["id"]},
            )
            r["dispatch_stamp"] = dispatch_stamp

        items[0].context["briefs"] = [
            {
                "id": r["id"],
                "type": r["type"],
                "mission": _decrypt_field(r.get("encrypted__mission")),
                "condition_check": _decrypt_field(r.get("encrypted__condition_check")),
                "bail_if": _decrypt_field(r.get("encrypted__bail_if")),
                "schedule": r.get("schedule"),
                "interval_seconds": r.get("interval_seconds"),
                "last_result": _decrypt_field(r.get("encrypted__last_result")),
                "agent_id": r.get("agent_id"),
                "dispatch_stamp": r["dispatch_stamp"],
            }
            for r in due
        ]
        return items


def publish_device_wake_aggregate() -> None:
    """Publish the earliest armed-brief wake time to the device binding.

    Reads min(earliest_wake_at) from heartbeat_armed_users and hands it to
    notify_heartbeat_sleep; an empty table publishes nothing (device stays
    at full power). notify never raises, so this function owns only the
    aggregation query.
    """
    from utils.database_session_manager import get_shared_session_manager
    from utils.device_binding import notify_heartbeat_sleep

    session = get_shared_session_manager()
    with session.get_admin_session() as admin:
        rows = admin.execute_query(
            "SELECT user_id, earliest_wake_at FROM heartbeat_armed_users "
            "ORDER BY earliest_wake_at ASC LIMIT 1"
        )
    if not rows:
        return
    earliest = rows[0]
    notify_heartbeat_sleep(
        earliest["earliest_wake_at"],
        {"kind": "heartbeat_sleep", "user_wake_times": {
            str(earliest["user_id"]): earliest["earliest_wake_at"]
        }},
    )


def register_device_wake_job(scheduler_service) -> None:
    """Register the device-binding aggregation job (once, at boot).

    Own job rather than dispatcher-poll piggyback: the aggregate is a
    cross-user Postgres read, while the dispatcher is per-user and
    SQLite-oriented; coupling them would give the dispatcher a heartbeat
    import it does not otherwise need. Cadence matches the sidebar poll
    (1m) so wake obligations propagate promptly without a second cadence
    knob.
    """
    from apscheduler.triggers.interval import IntervalTrigger
    from config.config_manager import config

    if not config.heartbeat.enabled:
        return
    scheduler_service.register_job(
        job_id="heartbeat_device_wake_aggregate",
        func=publish_device_wake_aggregate,
        trigger=IntervalTrigger(
            seconds=config.sidebar_dispatcher.poll_interval_minutes * 60
        ),
        component="agents",
        description="Publish earliest armed-brief wake time to the device binding",
    )
