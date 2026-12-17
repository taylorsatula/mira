"""
Portrait synthesis and refinement service.

Generates a prose portrait of the user from collapsed segment summaries and
stores it on the users table in PostgreSQL. The portrait populates the
{user_context} placeholder in the system prompt <user> section.

Synthesis is triggered by segment collapse: _process_portrait_synthesis() in
segment_collapse_handler.py calls should_synthesize_portrait() to check the
use-day gate, then synthesize_and_store() to generate and persist.
WorkingMemory reads the stored portrait via read_portrait() (no on-demand
synthesis — the collapse chain is the sole synthesis trigger).

User-initiated refinement: Users can request portrait revisions from the
settings UI via refine_portrait(), which produces a preview stored in Valkey
with a 10-minute TTL. The user then accepts or declines the preview before
it touches the database. This prevents junk prompts from corrupting the
portrait and requiring multiple follow-up corrections.

Two deliberate tolerances, both because the portrait is optional content rather
than required infrastructure: `read_portrait` returns "" when the read fails,
which working memory treats exactly like the pre-portrait state, and the
in-memory `_portrait_last_synthesized` dedup clears on restart, costing at most
one extra synthesis per user. `synthesize_and_store` does raise on
infrastructure failure and on an empty result, so the collapse handler logs a
real error instead of silently storing nothing.
"""
import hashlib
import json
import logging
from typing import Optional
from uuid import UUID, uuid4

from clients.llm_provider import LLMProvider, get_llm_provider

logger = logging.getLogger(__name__)

MIN_SUMMARIES = 3  # Below this the LLM has too little signal to produce useful output
BOOTSTRAP_USE_DAYS = 5  # Early first bio sweep for newer users before the 30-day cadence

# Fetch all collapsed segments within the user's last N activity days.
# Replaces the old flat LIMIT — gives consistent temporal coverage regardless
# of how many segments a user produces per day.
ACTIVITY_DAY_WINDOW = 20

# TTL for portrait refinement previews stored in Valkey.
# 10 minutes — long enough for a user to review, short enough to avoid stale
# previews accumulating. Expired keys are invisible to accept/decline.
PREVIEW_TTL_SECONDS = 600

_PORTRAIT_PREVIEW_PREFIX = "portrait_preview"


_system_prompt: Optional[str] = None
_user_template: Optional[str] = None
_llm_provider: Optional[LLMProvider] = None

# In-memory dedup: tracks {user_id: activity_days_at_last_synthesis}.
# Prevents redundant LLM calls when multiple segments collapse on the same
# qualifying activity day. Clears on process restart — at most one extra
# synthesis per user, which is harmless for a portrait refresh.
_portrait_last_synthesized: dict[str, int] = {}


def should_synthesize_portrait(user_id: str, threshold: int) -> bool:
    """
    Check whether a <user> bio sweep should run for this user.

    Fires on an early bootstrap (no bio stored yet and activity_days >=
    BOOTSTRAP_USE_DAYS) or on the periodic threshold boundary (default 30
    use-days), guarded by an in-memory dedup per activity_day.
    """
    from utils.user_context import get_user_cumulative_activity_days

    activity_days = get_user_cumulative_activity_days()
    if activity_days <= 0:
        return False

    if activity_days <= _portrait_last_synthesized.get(user_id, 0):
        return False

    if activity_days % threshold == 0:
        return True

    if activity_days >= BOOTSTRAP_USE_DAYS and not read_portrait(user_id).strip():
        return True

    return False


def save_and_record_bio(
    user_id: str,
    bio: str,
    *,
    activity_days: Optional[int] = None,
) -> None:
    """Atomically persist a newly synthesized <user> bio, clear cache, and record dedup."""
    cleaned = bio.strip()
    if not cleaned:
        raise ValueError("Cannot persist empty user bio")
    _save_portrait(user_id, cleaned)
    _invalidate_portrait_cache(user_id)
    if activity_days is None:
        from utils.user_context import get_user_cumulative_activity_days
        activity_days = get_user_cumulative_activity_days()
    _portrait_last_synthesized[user_id] = activity_days


def _load_prompts() -> None:
    """Load portrait prompt templates (lazy, once per process)."""
    global _system_prompt, _user_template

    if _system_prompt is not None:
        return

    from config.prompts.loader import load_prompt
    _system_prompt = load_prompt("portrait_synthesis_system.txt")
    _user_template = load_prompt("portrait_synthesis_user.txt")


def _get_llm_provider() -> LLMProvider:
    global _llm_provider
    if _llm_provider is None:
        _llm_provider = get_llm_provider()
    return _llm_provider


def synthesize_and_store(user_id: str) -> bool:
    """
    Generate a portrait from the user's collapsed segment summaries and persist it.

    Returns True if synthesis was attempted (LLM was called), False if skipped
    due to insufficient data. Raises on infrastructure failures so the collapse
    handler can log and continue.

    Args:
        user_id: UUID string for the user (contextvar must already be set by caller)
    """
    _load_prompts()

    summaries = _fetch_summaries(user_id)

    if len(summaries) < MIN_SUMMARIES:
        logger.info(
            "Portrait skipped for user %s: %d summaries available, need %d",
            user_id, len(summaries), MIN_SUMMARIES
        )
        return False

    portrait = _call_llm(summaries)
    if not portrait:
        raise ValueError("Portrait synthesis produced no output — collapsed summaries were not usable.")
    _save_portrait(user_id, portrait)

    from utils.user_context import get_user_cumulative_activity_days
    _portrait_last_synthesized[user_id] = get_user_cumulative_activity_days()

    logger.info(
        "Portrait synthesized for user %s: %d summaries → %d chars",
        user_id, len(summaries), len(portrait)
    )
    return True


def read_portrait(user_id: str) -> str:
    """
    Read the stored portrait for a user from PostgreSQL.

    Returns "" when no portrait exists or if the read fails. This is the correct
    fallback — working memory treats it identically to the pre-portrait state.
    The portrait is optional content, not required infrastructure.
    """
    try:
        from clients.postgres_client import PostgresClient
        db = PostgresClient('mira_service', user_id=user_id)
        row = db.execute_single(
            "SELECT portrait FROM users WHERE id = %s",
            (user_id,)
        )
        return (row.get("portrait") or "") if row else ""
    except Exception as e:
        logger.error("Portrait read failed for user %s: %s", user_id, e)
        return ""


def _fetch_summaries(user_id: str) -> list[str]:
    """
    Fetch collapsed segment summaries from the last ACTIVITY_DAY_WINDOW activity days.

    Uses a user-scoped session — the caller has already set the user context
    via set_current_user_id(), so RLS enforces isolation on both
    user_activity_days and messages tables.
    """
    from utils.database_session_manager import get_shared_session_manager

    session_manager = get_shared_session_manager()
    with session_manager.get_session(user_id) as session:
        rows = session.execute_query(
            """
            SELECT content FROM messages
            WHERE metadata->>'is_segment_boundary' = 'true'
              AND metadata->>'status' = 'collapsed'
              AND created_at >= COALESCE(
                  (SELECT activity_date FROM user_activity_days
                   ORDER BY activity_date DESC
                   LIMIT 1 OFFSET %(offset)s),
                  '1970-01-01'::date
              )
            ORDER BY created_at DESC
            """,
            {"offset": ACTIVITY_DAY_WINDOW - 1},
        )
    return [row["content"] for row in rows]


def _call_llm(summaries: list[str]) -> str:
    """Generate portrait text from numbered segment summaries."""
    assert _system_prompt is not None
    assert _user_template is not None

    numbered = "\n\n".join(f"[{i + 1}] {s}" for i, s in enumerate(summaries))
    user_message = _user_template.replace("{segment_summaries}", numbered)

    llm = _get_llm_provider()
    response = llm.generate_response(
        messages=[{"role": "user", "content": user_message}],
        system_prompt=_system_prompt,
        model_config="batch",
    )

    return llm.extract_text_content(response).strip()


def refine_portrait(user_id: str, instructions: str) -> dict[str, str]:
    """
    Generate a revised portrait based on user instructions and store as a preview.

    The existing portrait is combined with the user's refinement instructions
    and sent to the LLM. The result is stored in Valkey with a 10-minute TTL
    under an opaque preview_id — the client never handles the portrait text
    directly on save, preventing arbitrary text injection.

    Returns dict with 'preview_id' and 'proposed' (the revised portrait text).
    Raises ValueError if the user has no existing portrait.
    Raises on LLM or Valkey infrastructure failures.

    Args:
        user_id: UUID string for the user (contextvar must already be set by caller)
        instructions: The user's free-text instructions for refining the portrait
    """
    current = read_portrait(user_id)
    if not current:
        raise ValueError("No portrait exists to refine — portrait synthesis runs automatically based on conversation history.")

    if not instructions or not instructions.strip():
        raise ValueError("Refinement instructions cannot be empty.")

    refinement_system = _load_prompt_file("portrait_refinement_system.txt")

    user_message = (
        f"## Existing Portrait\n{current}\n\n"
        f"## Instructions\n{instructions.strip()}"
    )

    llm = _get_llm_provider()
    response = llm.generate_response(
        messages=[{"role": "user", "content": user_message}],
        system_prompt=refinement_system,
        model_config="batch",
    )
    proposed = llm.extract_text_content(response).strip()

    if not proposed:
        raise ValueError("Portrait refinement produced no output — try different instructions.")

    preview_id = str(uuid4())
    valkey_key = f"{_PORTRAIT_PREVIEW_PREFIX}:{user_id}:{preview_id}"

    # The preview carries a marker of the portrait it was built from. An
    # automatic synthesis can rewrite the stored portrait while a preview sits
    # in Valkey, and accepting then would silently discard the newer text — the
    # same compare-and-set Persona's revisions use.
    payload = json.dumps({
        "text": proposed,
        "parent": _parent_marker(current),
    })

    from clients.valkey_client import get_valkey_client
    valkey = get_valkey_client()
    valkey.setex(valkey_key, PREVIEW_TTL_SECONDS, payload)

    logger.info(
        "Portrait preview created for user %s: preview_id=%s, %d chars",
        user_id, preview_id, len(proposed)
    )

    return {"preview_id": preview_id, "proposed": proposed}


def accept_portrait(user_id: str, preview_id: str) -> None:
    """
    Accept a portrait preview: fetch from Valkey and persist to PostgreSQL.

    Raises ValueError if the preview_id is expired, invalid, or does not belong
    to this user. Raises on database failures.

    Args:
        user_id: UUID string for the user
        preview_id: Opaque ID returned by refine_portrait()
    """
    proposed, parent = _pop_preview(user_id, preview_id)

    current = _read_portrait_strict(user_id)
    if _parent_marker(current) != parent:
        raise ValueError(
            "The portrait changed after this preview was created; generate a new preview"
        )

    _save_portrait(user_id, proposed)
    _invalidate_portrait_cache(user_id)

    logger.info(
        "Portrait preview accepted for user %s: preview_id=%s, %d chars",
        user_id, preview_id, len(proposed)
    )


def decline_portrait(user_id: str, preview_id: str) -> None:
    """
    Decline a portrait preview: delete from Valkey without persisting.

    No-op if the preview has already expired or been consumed.

    Args:
        user_id: UUID string for the user
        preview_id: Opaque ID returned by refine_portrait()
    """
    if _pop_preview(user_id, preview_id, required=False) is None:
        logger.info(
            "Portrait preview already expired or consumed for user %s: preview_id=%s",
            user_id, preview_id
        )
        return

    logger.info(
        "Portrait preview declined for user %s: preview_id=%s",
        user_id, preview_id
    )


def _pop_preview(
    user_id: str, preview_id: str, required: bool = True
) -> Optional[tuple[str, str]]:
    """
    Fetch and delete a portrait preview from Valkey (single-consume).

    Validates that the preview belongs to the requesting user and hasn't expired.
    Returns (text, parent_marker), or None when the key is missing and required
    is False. Raises ValueError if not found and required is True.

    A payload that is not the current JSON shape is treated as expired: the only
    way to see one is a preview written before this contract existed, and
    accepting it would skip the parent check this function exists to supply.

    Args:
        user_id: UUID string for the user
        preview_id: Opaque preview ID
    """
    if not preview_id or not preview_id.strip():
        raise ValueError("preview_id is required.")

    valkey_key = f"{_PORTRAIT_PREVIEW_PREFIX}:{user_id}:{preview_id}"

    from clients.valkey_client import get_valkey_client
    valkey = get_valkey_client()

    payload = valkey.getdel(valkey_key)
    if payload is None:
        if not required:
            return None
        raise ValueError(
            "Portrait preview not found — it may have expired (10-minute lifetime). "
            "Please generate a new preview."
        )

    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")

    try:
        decoded = json.loads(payload)
        return decoded["text"], decoded["parent"]
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(
            "Portrait preview is not readable and may have expired; generate a new preview."
        ) from error


def _parent_marker(portrait: str) -> str:
    """Identity of the portrait text a preview was built from."""
    return hashlib.sha256(portrait.encode("utf-8")).hexdigest()


def _read_portrait_strict(user_id: str) -> str:
    """Read the stored portrait, raising rather than reporting empty on failure.

    `read_portrait` returns "" for a database failure, which is right for working
    memory and wrong here: an unreadable parent would let a stale preview through
    the compare-and-set.
    """
    from clients.postgres_client import PostgresClient

    db = PostgresClient('mira_service', user_id=user_id)
    row = db.execute_single("SELECT portrait FROM users WHERE id = %s", (user_id,))
    return (row.get("portrait") or "") if row else ""


def _load_prompt_file(filename: str) -> str:
    """Load a prompt file from config/prompts/."""
    from config.prompts.loader import load_prompt
    return load_prompt(filename)


def _invalidate_portrait_cache(user_id: str) -> None:
    """Invalidate the portrait cache after accepting a refined portrait."""
    from cns.services.orchestrator import get_orchestrator

    get_orchestrator().working_memory.invalidate_portrait(user_id)


def _save_portrait(user_id: str, content: str) -> None:
    """Write portrait to the users table in PostgreSQL."""
    from clients.postgres_client import PostgresClient
    from utils.timezone_utils import utc_now

    db = PostgresClient('mira_service', user_id=user_id)
    db.execute_update(
        "UPDATE users SET portrait = %s, portrait_generated_at = %s WHERE id = %s",
        (content, utc_now(), UUID(user_id)),
    )
