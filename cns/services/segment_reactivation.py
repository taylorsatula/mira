"""
Reopen the newest collapsed segment and undo what its collapse produced.

`reactivate_last_segment` backs the `/reactivate` action: it restores the
newest segment boundary sentinel to the live paused shape, deletes the
memories keyed on that segment's id, retires the segment's persona and
feedback signals through the tables' own consumption markers (they are
append-only evidence the app role cannot delete), strips dangling memory
links that referenced those memories, and invalidates the caches the
collapsed segment left behind. The next user message resumes the same
segment through `increment_segment_turn`.

Two post-collapse writes are refused rather than half-reverted: a user-model
synthesis (its previous output is not retained anywhere) and a persona
revision or portrait written after the collapse (reactivating would orphan
it). The snapshot written before the mutation is the only record of what was
removed.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import psycopg.errors

from cns.core.events import ManifestUpdatedEvent
from cns.services.segment_helpers import create_segment_boundary_sentinel
from utils.database_session_manager import get_shared_session_manager
from utils.timezone_utils import format_utc_iso, parse_utc_time_string, utc_now

logger = logging.getLogger(__name__)

BACKUP_DIR = Path("/opt/mira/backups")


def reactivate_last_segment(user_id: str) -> dict:
    """
    Reopen the newest collapsed segment as a live paused segment.

    Raises:
        ValueError: any refusal — a live turn, no collapsed segment, a
            post-collapse write that cannot be undone, or a lost race.

    Returns:
        Response payload: `reactivated`, `title`, `message`.
    """
    from cns.api.chat import _user_request_lock

    if _user_request_lock.is_locked(user_id):
        raise ValueError("A turn is currently running — reactivate once it completes.")

    from cns.infrastructure.continuum_pool import get_continuum_pool

    continuum_pool = get_continuum_pool()
    continuum = continuum_pool.get_or_create()
    continuum_id = str(continuum.id)

    session_manager = get_shared_session_manager()

    with session_manager.get_session(user_id) as session:
        sentinel = session.execute_single("""
            SELECT id, content, metadata, created_at
            FROM messages
            WHERE continuum_id = %s
                AND metadata->>'is_segment_boundary' = 'true'
            ORDER BY created_at DESC, id DESC
            LIMIT 1
        """, (continuum_id,))

        if sentinel is None:
            raise ValueError("No segment to reactivate — this conversation has no segments yet.")

        metadata = sentinel['metadata'] or {}
        status = metadata.get('status')

        if status in ('active', 'paused'):
            raise ValueError(
                f"A segment is already open ({status}) — /reactivate applies only "
                "when the newest segment is collapsed."
            )
        if status == 'collapsing':
            raise ValueError("A segment collapse is in progress — try again in a moment.")
        if status != 'collapsed':
            raise ValueError(f"Unrecognised segment status {status!r} — refusing to guess.")

        segment_id = metadata['segment_id']
        sentinel_id = sentinel['id']
        title = metadata.get('display_title') or ''
        start_time = metadata.get('segment_start_time')
        if not isinstance(start_time, str) or not start_time:
            raise ValueError("Collapsed segment sentinel has no segment_start_time — cannot rebuild it.")

        collapsed_at_raw = metadata.get('collapsed_at')
        collapsed_at = parse_utc_time_string(collapsed_at_raw) if collapsed_at_raw else None
        if collapsed_at is None:
            logger.warning(
                "Collapsed segment %s has no collapsed_at; post-collapse write checks are skipped",
                segment_id,
            )
        else:
            _raise_if_post_collapse_writes(session, user_id, collapsed_at)

        prev = session.execute_single("""
            SELECT metadata->>'segment_id' AS segment_id
            FROM messages
            WHERE continuum_id = %s
                AND metadata->>'is_segment_boundary' = 'true'
                AND metadata->>'status' = 'collapsed'
                AND created_at < %s
            ORDER BY created_at DESC, id DESC
            LIMIT 1
        """, (continuum_id, sentinel['created_at']))
        prev_segment_id = prev['segment_id'] if prev else None

        _write_snapshot(session, user_id, sentinel_id, segment_id)

    # Rebuild the live metadata from the creation helper's declaration rather
    # than subtracting collapse keys — a blacklist would leak whatever key the
    # next collapse change adds.
    live = create_segment_boundary_sentinel(
        first_message_time=parse_utc_time_string(start_time),
        continuum_id=continuum_id,
        segment_id=segment_id,
    ).with_metadata(
        status='paused',
        paused_at=format_utc_iso(utc_now()),
        segment_turn_count=metadata.get('segment_turn_count', 1),
        segment_start_time=start_time,
        segment_end_time=start_time,
        last_turn_at=metadata.get('last_turn_at', start_time),
        content_type='text',
    )

    try:
        with session_manager.get_session(user_id) as session:
            with session.transaction():
                memory_ids = [
                    str(row['id']) for row in session.execute_query(
                        "SELECT id FROM memories WHERE source_segment_id = %s",
                        (segment_id,),
                    )
                ]
                if memory_ids:
                    session.execute_update("""
                        UPDATE memories
                        SET inbound_links = COALESCE((
                                SELECT jsonb_agg(e)
                                FROM jsonb_array_elements(inbound_links) e
                                WHERE NOT (e->>'uuid' = ANY(%s))
                            ), '[]'::jsonb),
                            outbound_links = COALESCE((
                                SELECT jsonb_agg(e)
                                FROM jsonb_array_elements(outbound_links) e
                                WHERE NOT (e->>'uuid' = ANY(%s))
                            ), '[]'::jsonb)
                        WHERE user_id = %s
                            AND (inbound_links::text ~ ANY(%s) OR outbound_links::text ~ ANY(%s))
                    """, (memory_ids, memory_ids, user_id, memory_ids, memory_ids))

                session.execute_update(
                    "DELETE FROM memories WHERE source_segment_id = %s", (segment_id,)
                )

                # Signals are append-only evidence (the role holds no DELETE on
                # them) — retire them with the substrate's own exclusion markers
                # so the next refinement / synthesis never consumes them:
                # persona_signals.consumed_by_revision_id and feedback_signals.synthesized.
                rev = session.execute_single(
                    "SELECT current_revision_id FROM persona_state WHERE user_id = %s",
                    (user_id,),
                )
                if rev:
                    session.execute_update("""
                        UPDATE persona_signals
                        SET consumed_by_revision_id = %s
                        WHERE user_id = %s
                            AND segment_id = %s
                            AND consumed_by_revision_id IS NULL
                    """, (rev['current_revision_id'], user_id, segment_id))
                session.execute_update("""
                    UPDATE feedback_signals
                    SET synthesized = TRUE
                    WHERE user_id = %s
                        AND segment_id = %s
                        AND NOT synthesized
                """, (user_id, segment_id))

                # Latest evaluated segment pointer: only when it still points at
                # the segment being reopened, so a concurrent evaluation that
                # moved on keeps its pointer.
                session.execute_update("""
                    UPDATE persona_state
                    SET latest_evaluated_segment_id = %s
                    WHERE user_id = %s
                        AND latest_evaluated_segment_id = %s
                """, (prev_segment_id, user_id, segment_id))

                # Compare-and-set on status='collapsed' is the concurrency
                # control: a second /reactivate or a collapse claim loses here.
                updated = session.execute_update("""
                    UPDATE messages
                    SET content = %s,
                        metadata = %s::jsonb,
                        segment_embedding = NULL
                    WHERE id = %s
                        AND metadata->>'status' = 'collapsed'
                """, (live.content, json.dumps(live.metadata), sentinel_id))
                if updated != 1:
                    raise ValueError(
                        "Segment state changed before the update — it was already "
                        "reactivated or a collapse claimed it."
                    )
    except psycopg.errors.UniqueViolation as e:
        raise ValueError(
            "A segment is already open — /reactivate applies only when the newest "
            "segment is collapsed."
        ) from e

    # Cache invalidation post-commit, through the same surfaces the collapse
    # path uses: the continuum cache, the manifest TTL key, and the two
    # trinket hash fields that would otherwise serve the collapsed state.
    continuum_pool.invalidate()

    from cns.services.orchestrator import get_orchestrator

    orchestrator = get_orchestrator()
    with session_manager.get_session(user_id) as session:
        count_row = session.execute_single(
            "SELECT COUNT(*) AS count FROM messages WHERE user_id = %s "
            "AND metadata->>'is_segment_boundary' = 'true'",
            (user_id,),
        )
    orchestrator.event_bus.publish(ManifestUpdatedEvent.create(
        continuum_id=continuum_id,
        segment_count=count_row['count'] if count_row else 0,
    ))
    orchestrator.working_memory.invalidate_trinket("ManifestTrinket", user_id)
    orchestrator.working_memory.invalidate_trinket("ProactiveMemoryTrinket", user_id)

    logger.info("Reactivated segment %s (%s) to paused", segment_id, title)

    return {
        "reactivated": True,
        "title": title,
        "message": "Segment reactivated and paused — your next message resumes it.",
    }


def _raise_if_post_collapse_writes(session, user_id: str, collapsed_at) -> None:
    """Refuse when something built on the collapsed segment now exists."""
    row = session.execute_single("""
        SELECT
            (SELECT MAX(revision_number) FROM persona_revisions
             WHERE user_id = %s AND created_at > %s) AS persona_revision_number,
            (SELECT portrait_generated_at FROM users WHERE id = %s) AS portrait_generated_at
    """, (user_id, collapsed_at, user_id))

    if row:
        revision_number = row.get('persona_revision_number')
        if revision_number is not None:
            raise ValueError(
                f"A persona revision (rev {revision_number}) was published after this "
                "segment collapsed — /reactivate would orphan it."
            )
        portrait_at = row.get('portrait_generated_at')
        if portrait_at is not None and portrait_at > collapsed_at:
            raise ValueError(
                f"The portrait was regenerated at {format_utc_iso(portrait_at)} after this "
                "segment collapsed — /reactivate would orphan it."
            )

    tracking = session.execute_single(
        "SELECT last_synthesis_at FROM feedback_synthesis_tracking WHERE user_id = %s",
        (user_id,),
    )
    last_synthesis_at = tracking.get('last_synthesis_at') if tracking else None
    if last_synthesis_at is not None and last_synthesis_at > collapsed_at:
        raise ValueError(
            f"A user-model synthesis at {format_utc_iso(last_synthesis_at)} consumed this "
            "collapse's signals; the previous model is not recoverable from the database. "
            "Use the feedback reset if you want a clean model, then reactivate."
        )


def _write_snapshot(session, user_id: str, sentinel_id, segment_id: str) -> Path:
    """Write the pre-mutation snapshot. Raises before any mutation if it fails."""
    def one(sql, params):
        row = session.execute_single(sql, params)
        return row['j'] if row else None

    def many(sql, params):
        return [row['j'] for row in session.execute_query(sql, params)]

    snapshot = {
        "sentinel": one(
            "SELECT row_to_json(t) AS j FROM ("
            "SELECT id, continuum_id, role, content, metadata, created_at, "
            "       segment_embedding::text AS segment_embedding "
            "FROM messages WHERE id = %s) t",
            (sentinel_id,),
        ),
        "memories": many(
            "SELECT row_to_json(t) AS j FROM ("
            "SELECT * FROM memories WHERE source_segment_id = %s) t",
            (segment_id,),
        ),
        "persona_signals": many(
            "SELECT row_to_json(t) AS j FROM ("
            "SELECT * FROM persona_signals WHERE segment_id = %s) t",
            (segment_id,),
        ),
        "feedback_signals": many(
            "SELECT row_to_json(t) AS j FROM ("
            "SELECT * FROM feedback_signals WHERE segment_id = %s) t",
            (segment_id,),
        ),
        "persona_state": one(
            "SELECT row_to_json(t) AS j FROM ("
            "SELECT * FROM persona_state WHERE user_id = %s) t",
            (user_id,),
        ),
        "feedback_synthesis_tracking": one(
            "SELECT row_to_json(t) AS j FROM ("
            "SELECT * FROM feedback_synthesis_tracking WHERE user_id = %s) t",
            (user_id,),
        ),
    }

    memory_ids = [m['id'] for m in snapshot["memories"]]
    snapshot["memory_entities"] = many(
        "SELECT row_to_json(t) AS j FROM ("
        "SELECT * FROM memory_entities WHERE memory_id = ANY(%s)) t",
        (memory_ids,),
    ) if memory_ids else []
    snapshot["linked_memories"] = many(
        "SELECT row_to_json(t) AS j FROM ("
        "SELECT id, inbound_links, outbound_links FROM memories "
        "WHERE inbound_links::text ~ ANY(%s) OR outbound_links::text ~ ANY(%s)) t",
        (memory_ids, memory_ids),
    ) if memory_ids else []

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    path = BACKUP_DIR / f"reactivate-{segment_id[:8]}-{stamp}.json"
    path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("Wrote segment reactivate snapshot to %s", path)
    return path
