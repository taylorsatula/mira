"""
The read surface: `GET /data`, type-routed over one query parameter.

Each `DataType` member owns one `_get_*` method and the router's `if` chain
routes to it, so a new read is an enum member plus a method plus a branch.

Two read contracts the code does not show by itself. History is
keyset-paginated only: `before` is an opaque cursor, and `offset` and `search`
are rejected rather than deprecated, because offset over a descending,
insert-heavy table skips and repeats rows across a page boundary and free-text
search has no stable keyset to page on at all. And a domaindoc listing must go
through `UserDataManager.select`, which decrypts each row; `fetchall` hands back
the raw `encrypted__*` columns and puts ciphertext in a response. A shared
document whose owner row cannot be read is logged and skipped, so one broken
share does not fail the whole listing.
"""
import base64
import binascii
import json
import logging
from datetime import datetime
from typing import Any
from enum import Enum
from uuid import UUID

from fastapi import APIRouter, Query, Depends
from fastapi.encoders import jsonable_encoder

from utils.user_context import get_current_user_id
from auth.api import get_current_user
from auth.types import SessionData, APITokenContext
from .base import PropagatingHandler, ValidationError, NotFoundError
from utils.timezone_utils import utc_now, format_utc_iso, parse_utc_time_string

logger = logging.getLogger(__name__)

router = APIRouter()


def _encode_history_cursor(created_at: datetime, message_id: UUID) -> str:
    """Encode an exclusive history keyset without exposing a mutable offset."""
    payload = json.dumps(
        {"created_at": created_at.isoformat(), "id": str(message_id)},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_history_cursor(cursor: object) -> tuple[datetime, UUID] | None:
    """Decode and validate the opaque history keyset."""
    if cursor is None:
        return None
    if not isinstance(cursor, str) or cursor == "":
        raise ValidationError("before must be a non-empty opaque history cursor")
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        raw = base64.b64decode(padded, altchars=b"-_", validate=True)
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"created_at", "id"}:
            raise ValueError("cursor payload has unexpected fields")
        if not isinstance(payload["created_at"], str) or not isinstance(payload["id"], str):
            raise ValueError("cursor values must be strings")
        created_at = parse_utc_time_string(payload["created_at"])
        message_id = UUID(payload["id"])
    except (binascii.Error, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValidationError("before is not a valid history cursor") from error
    return created_at, message_id


def _compose_display_name(first_name: str | None, last_name: str | None) -> str | None:
    """Join the non-empty name parts into a display name; None when both are unset.

    A missing part is omitted, never rendered: a NULL last_name (the local
    single-mode account stores one, ``LOCAL_SESSION_LAST_NAME``) must not
    interpolate Python ``None`` into a user-facing string like "Friend None".
    """
    parts = [part.strip() for part in (first_name, last_name) if part]
    return " ".join(parts) or None


class DataType(str, Enum):
    """Supported data types."""
    HISTORY = "history"
    MEMORIES = "memories"
    DASHBOARD = "dashboard"
    USER = "user"
    DOMAINDOCS = "domaindocs"
    WORKING_MEMORY = "working_memory"
    LORA = "lora"
    PERSONA = "persona"
    SKILLS = "skills"


class DataEndpoint(PropagatingHandler):
    """Main data endpoint handler with type-based routing."""
    
    def process_request(self, **params) -> dict[str, Any]:
        """Route request to appropriate handler."""
        from utils.user_context import set_current_user_id
        user_id = params.get('user_id')
        if user_id:
            set_current_user_id(user_id)

        data_type = params['data_type']
        request_params = params.get('request_params', {})

        if data_type == DataType.HISTORY:
            return self._get_history(**request_params)
        elif data_type == DataType.MEMORIES:
            return self._get_memories(**request_params)
        elif data_type == DataType.DASHBOARD:
            return self._get_dashboard(**request_params)
        elif data_type == DataType.USER:
            return self._get_user(**request_params)
        elif data_type == DataType.DOMAINDOCS:
            return self._get_domains(**request_params)
        elif data_type == DataType.WORKING_MEMORY:
            return self._get_working_memory(**request_params)
        elif data_type == DataType.LORA:
            return self._get_lora(**request_params)
        elif data_type == DataType.PERSONA:
            return self._get_persona(**request_params)
        elif data_type == DataType.SKILLS:
            return self._get_skills(**request_params)
        else:
            raise ValidationError(f"Invalid data type: {data_type}")
    
    def _get_history(self, **params) -> dict[str, Any]:
        """Get one chronological history page using an opaque keyset cursor.

        Offset pagination and history search are removed, not deprecated.
        Offset over a descending, insert-heavy table skips and repeats rows
        across a page boundary, and a full-text search over those same rows has
        no stable keyset to page on at all. `before` is the only continuation
        token, and it is opaque so a client cannot aim it at a row it was never
        given.
        """
        user_id = get_current_user_id()

        limit = params.get('limit', 50)
        if 'offset' in params:
            raise ValidationError("offset is not supported for history; use before")
        if params.get('search'):
            raise ValidationError("search is not supported by the ordered history endpoint")
        start_date = params.get('start_date')
        end_date = params.get('end_date')
        message_type = params.get('message_type', 'regular')
        if message_type not in {'regular', 'all'}:
            raise ValidationError("message_type must be regular or all")
        before = _decode_history_cursor(params.get('before'))
        from cns.infrastructure.continuum_repository import get_continuum_repository

        repo = get_continuum_repository()

        start_dt = None
        end_dt = None
        try:
            if start_date:
                start_dt = parse_utc_time_string(start_date.replace('Z', '+00:00'))
            if end_date:
                end_dt = parse_utc_time_string(end_date.replace('Z', '+00:00'))
        except ValueError as error:
            raise ValidationError(f"start_date and end_date must be ISO-8601 timestamps: {error}") from error

        history_data = repo.get_history(
            user_id=user_id,
            limit=limit,
            before=before,
            start_date=start_dt,
            end_date=end_dt,
            message_type=message_type,
        )
        next_before = history_data["next_before"]

        return {
            "messages": history_data["messages"],
            "meta": {
                "has_more": history_data["has_more"],
                "next_before": (
                    _encode_history_cursor(*next_before)
                    if next_before is not None
                    else None
                ),
            }
        }
    
    def _get_memories(self, **params) -> dict[str, Any]:
        """Get memories using LTMemoryDB."""
        from lt_memory.db_access import LTMemoryDB
        from utils.database_session_manager import get_shared_session_manager

        user_id = get_current_user_id()
        limit = params.get('limit', 50)
        offset = params.get('offset', 0)
        search_query = params.get('search')

        session_manager = get_shared_session_manager()
        lt_db = LTMemoryDB(session_manager)

        memory_data = lt_db.get_memories_paginated(
            limit=limit,
            offset=offset,
            user_id=user_id,
            search=search_query
        )

        return jsonable_encoder({
            "memories": memory_data.get("memories", []),
            "meta": {
                "total_returned": len(memory_data.get("memories", [])),
                "has_more": memory_data.get("has_more", False),
                "next_offset": memory_data.get("next_offset"),
                "limit": limit,
                "offset": offset,
                "search_query": memory_data.get("search_query")
            }
        })
    
    def _get_dashboard(self, **params) -> dict[str, Any]:
        """Get dashboard data - system health and context usage metrics."""
        from clients.postgres_client import PostgresClient
        from config import config

        user_id = get_current_user_id()

        # DB health check — let infrastructure failures propagate
        db = PostgresClient("mira_service", user_id=user_id)
        db.execute_single("SELECT 1")

        # Context usage is Anthropic-side prompt caching; token tracking is stateless — cache markers applied unconditionally, thresholds handled server-side.
        return {
            "system_health": "healthy",
            "context_usage": {
                "max_tokens": config.api.context_window_tokens,
                "note": "Token tracking delegated to Anthropic prompt caching"
            },
            "meta": {
                "timestamp": format_utc_iso(utc_now())
            }
        }
    
    def _get_user(self, **params) -> dict[str, Any]:
        """Get user profile and preferences."""
        from clients.postgres_client import PostgresClient
        from config.announcement import get_cached_announcement

        user_id = get_current_user_id()

        db = PostgresClient("mira_service", user_id=user_id)
        user = db.execute_single(
            """SELECT id, email, first_name, last_name, created_at, last_login_at, timezone
               FROM users WHERE id = %(user_id)s""",
            {"user_id": user_id}
        )

        if not user:
            raise NotFoundError("user", str(user_id))

        name = _compose_display_name(user.get('first_name'), user.get('last_name'))

        return {
            "profile": {
                "id": str(user["id"]),
                "email": user["email"],
                "name": name,
                "created_at": format_utc_iso(user["created_at"]) if user.get("created_at") else None,
                "last_login": format_utc_iso(user["last_login_at"]) if user.get("last_login_at") else None
            },
            "preferences": {
                # Preferences system not implemented — only timezone stored in users table
                "theme": None,
                "timezone": user.get("timezone", "UTC"),
                "display_preferences": None,
                "announcement": get_cached_announcement()
            },
            "meta": {
                "loaded_at": format_utc_iso(utc_now())
            }
        }

    def _get_domains(self, **params) -> dict[str, Any]:
        """Get domaindocs from SQLite storage, including shared docs from other users."""
        from utils.userdata_manager import get_user_data_manager
        from utils.domaindoc_shares import resolve_domaindoc, get_accepted_shares

        user_id = get_current_user_id()
        db = get_user_data_manager(user_id)

        label = params.get('label')

        if label:
            try:
                resolved = resolve_domaindoc(user_id, label, require_enabled=False)
            except ValueError:
                raise NotFoundError("domaindoc", label)

            doc = resolved.doc
            sections = resolved.db.fetchall(
                "SELECT header, encrypted__content, encrypted__summary, sort_order, collapsed, parent_section_id "
                "FROM domaindoc_sections WHERE domaindoc_id = :doc_id ORDER BY sort_order",
                {"doc_id": doc["id"]}
            )

            content_parts = []
            for sec in sections:
                decrypted = resolved.db._decrypt_dict(sec)
                header = decrypted.get("header", "")
                section_content = decrypted.get("encrypted__content", "")
                content_parts.append(f"## {header}\n{section_content}")

            result = {
                "label": label,
                "name": doc.get("name", label),
                "content": "\n\n".join(content_parts),
                "enabled": doc.get("enabled", False),
                "archived": doc.get("archived", False),
                "description": doc.get("encrypted__description"),
                "created_at": doc.get("created_at"),
                "updated_at": doc.get("updated_at"),
                "shared": resolved.is_shared
            }
            if resolved.is_shared:
                shares = get_accepted_shares(user_id)
                for s in shares:
                    if s.collaborator_label == label:
                        result["shared_by"] = s.owner_display_name
                        break
            return result

        # List domaindocs (own + shared): db.select decrypts rows — fetchall would return raw encrypted__* columns, leaking ciphertext.
        show_archived = params.get('archived', False)
        if show_archived:
            all_docs = db.select("domaindocs", "archived = TRUE", order_by="label")
        else:
            all_docs = db.select("domaindocs", "archived = FALSE", order_by="label")

        domain_list = [
            {
                "label": doc.get("label"),
                "name": doc.get("name", doc.get("label")),
                "description": doc.get("encrypted__description", ""),
                "enabled": doc.get("enabled", False),
                "archived": doc.get("archived", False),
                "created_at": doc.get("created_at"),
                "updated_at": doc.get("updated_at"),
                "shared": False
            }
            for doc in all_docs
        ]

        if not show_archived:
            shares = get_accepted_shares(user_id)
            for share in shares:
                try:
                    owner_db = get_user_data_manager(share.owner_user_id)
                    owner_docs = owner_db.select("domaindocs", "label = :label AND enabled = TRUE AND archived = FALSE", {"label": share.domaindoc_label})
                    if owner_docs:
                        # db.select already decrypts; do not call _decrypt_dict again.
                        owner_doc = owner_docs[0]
                        domain_list.append({
                            "label": share.collaborator_label,
                            "name": owner_doc.get("name", share.domaindoc_label),
                            "description": owner_doc.get("encrypted__description", ""),
                            "enabled": True,
                            "archived": False,
                            "created_at": owner_doc.get("created_at"),
                            "updated_at": owner_doc.get("updated_at"),
                            "shared": True,
                            "shared_by": share.owner_display_name
                        })
                except Exception:
                    logger.warning(f"Failed to load shared domaindoc '{share.domaindoc_label}' from owner {share.owner_user_id}", exc_info=True)
                    continue

        enabled_count = sum(1 for d in domain_list if d.get("enabled", False))

        return {
            "domaindocs": domain_list,
            "total_count": len(domain_list),
            "enabled_count": enabled_count
        }

    def _get_working_memory(self, **params) -> dict[str, Any]:
        """Get current working memory trinket states.

        If 'section' param provided, returns only that trinket's content.
        Otherwise returns all trinkets.
        """
        from cns.services.orchestrator import get_orchestrator

        orchestrator = get_orchestrator()
        working_memory = orchestrator.working_memory

        section_filter = params.get('section')
        if section_filter:
            state = working_memory.get_trinket_state(section_filter)
            if state is None:
                raise NotFoundError("trinket", section_filter)
            return state

        return working_memory.get_all_trinket_states()

    def _get_lora(self, **params) -> dict[str, Any]:
        """Get user model from the assessment pipeline.

        Returns the current user model observations that provide contextual
        knowledge about the user. Auto-updated every 7 use-days via the
        assessment/synthesis/critic pipeline.
        """
        import re
        from cns.infrastructure.feedback_tracker import FeedbackTracker

        user_id = get_current_user_id()
        tracker = FeedbackTracker()

        lora_content = tracker.get_lora_content(user_id)
        synthesis_xml = lora_content['synthesis_xml']
        needs_checkin = lora_content['needs_checkin']
        tracking_status = tracker.get_tracking_status(user_id)

        observations = []
        checkin_topics = []
        if synthesis_xml:
            obs_pattern = r'<mira:observation\s+section="([^"]+)"\s+confidence="([^"]+)">(.*?)</mira:observation>'
            for match in re.finditer(obs_pattern, synthesis_xml, re.DOTALL):
                body = match.group(3)
                changelog_match = re.search(r'<changelog>(.*?)</changelog>', body, re.DOTALL)
                changelog = changelog_match.group(1).strip() if changelog_match else ""
                obs_text = re.sub(r'<changelog>.*?</changelog>', '', body, flags=re.DOTALL).strip()

                observations.append({
                    "section_id": match.group(1).strip(),
                    "confidence": match.group(2).strip(),
                    "observation": obs_text,
                    "changelog": changelog
                })

            topic_pattern = r'<mira:topic\s+section="([^"]+)"\s+reason="([^"]+)"\s*(?:/>|>\s*</mira:topic>)'
            for match in re.finditer(topic_pattern, synthesis_xml, re.DOTALL):
                checkin_topics.append({
                    "section_id": match.group(1).strip(),
                    "reason": match.group(2).strip()
                })

        tracking = {
            "use_days_since_synthesis": tracking_status.get('use_days_since_synthesis', 0),
            "last_synthesis_at": format_utc_iso(tracking_status['last_synthesis_at']) if tracking_status.get('last_synthesis_at') else None,
            "has_previous_synthesis": tracking_status.get('has_previous_synthesis', False)
        }

        if not observations:
            return {
                "has_observations": False,
                "observations": [],
                "checkin_topics": [],
                "needs_checkin": False,
                "raw_xml": None,
                "tracking": tracking,
                "message": "No user model yet. Observations emerge after 7 use-days."
            }

        return {
            "has_observations": True,
            "observations": observations,
            "checkin_topics": checkin_topics,
            "needs_checkin": needs_checkin,
            "raw_xml": synthesis_xml,
            "tracking": tracking,
            "message": f"User model: {len(observations)} observations across {len(set(o['section_id'] for o in observations))} sections"
        }

    def _get_persona(self, **params) -> dict[str, Any]:
        """Return the current Persona and its immutable revision history.

        Reads MIRA's own behavioral directives, not observations about the user —
        `type=lora` above remains the user-model read. The revision rows exist for every
        user regardless of MIRA_PERSONA_ENABLED, because the baseline is provisioned by
        an AFTER INSERT trigger on users, so this read stays available even where the
        evaluation pass is switched off.
        """
        from cns.services.persona_service import PersonaService

        user_id = get_current_user_id()
        service = PersonaService()
        current = service.get_current(user_id)
        return {
            "current": {
                "id": str(current.id),
                "revision_number": current.revision_number,
                "directives": current.directives,
                "source": current.source,
                "created_at": format_utc_iso(current.created_at),
            },
            "revisions": [
                {
                    "id": str(revision.id),
                    "revision_number": revision.revision_number,
                    "directives": revision.directives,
                    "source": revision.source,
                    "parent_revision_id": (
                        str(revision.parent_revision_id)
                        if revision.parent_revision_id else None
                    ),
                    "created_at": format_utc_iso(revision.created_at),
                }
                for revision in service.get_history(user_id)
            ],
        }


    def _get_skills(self, **params) -> dict[str, Any]:
        """Get the merged skill catalog, or one skill with its body.

        Without `name`: every skill available to the user — their own plus the
        boot-cached global catalog — each tagged with its source. With `name`:
        that skill's full record including body. Global skills are read-only
        repo content surfaced here for display; only user skills are
        manageable via the skills action domain.
        """
        from utils.skill_files import SkillNotFoundError, catalog_for, load_skill

        user_id = get_current_user_id()
        name = params.get('name')

        if name:
            try:
                record, body = load_skill(user_id, name)
            except SkillNotFoundError:
                raise NotFoundError("skill", name)
            return {
                "name": record.name,
                "description": record.description,
                "body": body,
                "source": record.source,
            }

        records = catalog_for(user_id)
        skills = [
            {
                "name": r.name,
                "description": r.description,
                "source": r.source,
            }
            for r in records
        ]
        return {
            "skills": skills,
            "user_count": sum(1 for s in skills if s["source"] == "user"),
            "global_count": sum(1 for s in skills if s["source"] == "global"),
        }


def get_data_handler() -> DataEndpoint:
    """Get data endpoint handler instance."""
    return DataEndpoint()


@router.get("/data")
def data_endpoint(
    type: DataType = Query(..., description="Data type to retrieve"),
    limit: int | None = Query(None, ge=1, le=500, description="Pagination limit"),
    offset: int | None = Query(None, ge=0, description="Pagination offset (memories only)"),
    before: str | None = Query(None, description="Opaque exclusive history cursor"),
    start_date: str | None = Query(None, description="Start date filter (ISO-8601)"),
    end_date: str | None = Query(None, description="End date filter (ISO-8601)"),
    fields: str | None = Query(None, description="Comma-separated field selection"),
    search: str | None = Query(None, description="Search query for full-text search (memories only)"),
    message_type: str = Query("regular", description="History message filter: 'regular' or 'all'"),
    label: str | None = Query(None, description="Domain label to retrieve (for type=domaindocs)"),
    archived: bool | None = Query(None, description="Filter archived domaindocs: true=archived only, false/absent=non-archived (for type=domaindocs)"),
    section: str | None = Query(None, description="Specific trinket section to retrieve (for type=working_memory)"),
    name: str | None = Query(None, description="Skill name to retrieve with its body (for type=skills)"),
    current_user: SessionData | APITokenContext = Depends(get_current_user)
):
    """Unified data access endpoint.

    Deliberately sync (not async def) so Starlette runs it in a threadpool
    instead of blocking the event loop during blocking DB/Valkey reads.
    Handler errors propagate to main.py's global exception handlers, which
    assign the HTTP status and build the standard error body.
    """
    handler = get_data_handler()

    request_params: dict[str, object] = {}
    if limit is not None:
        request_params['limit'] = limit
    if offset is not None:
        request_params['offset'] = offset
    if before is not None:
        request_params['before'] = before
    if start_date is not None:
        request_params['start_date'] = start_date
    if end_date is not None:
        request_params['end_date'] = end_date
    if fields is not None:
        request_params['fields'] = fields
    if search is not None:
        request_params['search'] = search
    if message_type is not None:
        request_params['message_type'] = message_type
    if label is not None:
        request_params['label'] = label
    if archived is not None:
        request_params['archived'] = archived
    if section is not None:
        request_params['section'] = section
    if name is not None:
        request_params['name'] = name

    response = handler.handle_request(
        data_type=type,
        request_params=request_params,
        user_id=current_user.user_id
    )

    return response.to_dict()
