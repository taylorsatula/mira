"""
One synchronous HTTP chat turn: `POST /chat`.

The request acquires the per-user turn lock before size validation (the
oversized-message path persists a message, so it is ordered like a real turn),
runs the orchestrator's tool loop inside a UnitOfWork this module commits, and
releases the lock in a `finally`. Three orderings are load-bearing. A failure
after the message is accepted still commits the staged user message before the
exception propagates, because the client was told the message was received. The
lock is renewed just before the commit so a long turn cannot race its own lock
expiry. `trigger_restart_if_pending()` runs after the response dict exists, so
hypercorn's graceful shutdown drains this request before a pending restart ends
the process. Each turn registers its cancel signal for its whole run, so server
shutdown (`main.py:_serve`) stops it through `cancel_in_flight_turns` instead of
waiting on a worker thread the supervisor would SIGKILL; a stopped turn commits
what it has and answers 503.

`_HTTP_TURN_LOCK_TTL_SECONDS` is the only derivation of the turn-lock TTL;
`websocket_chat.py` imports it as `_TURN_LOCK_TTL_SECONDS` rather than deriving a
second one, because a drifting TTL lets a legal turn outlive its lock.
`_BUSY_REJECTION_MESSAGE` is imported by `mcp.py` to key its busy mapping, so it
is changed here and nowhere else.
"""
import base64
import binascii
import logging
import threading
from typing import Any

from cns.core.message import ContentBlock

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, model_validator

from auth.api import get_current_user
from auth.types import SessionData, APITokenContext
from config.config_manager import config as app_config
from utils.distributed_lock import UserRequestLock

from utils.document_processing import process_document, ProcessedDocument, SUPPORTED_DOCUMENT_FORMATS, MAX_DOCUMENT_SIZE_MB
from utils.image_compression import compress_image, CompressedImage
from cns.api import voice as voice_api
from utils.self_restart import enter_turn, exit_turn, trigger_restart_if_pending
from utils.text_sanitizer import sanitize_message_content
from utils.timezone_utils import utc_now, format_utc_iso
from utils.user_context import set_audio_screen_sink, set_cancel_event, signal_cancel

from .base import PropagatingHandler, ServiceUnavailableError, SuccessResponse, ValidationError, create_success_response
from cns.services.orchestrator import get_orchestrator, MAX_LOCAL_TOOL_CALLS_PER_TURN
from cns.infrastructure.continuum_pool import get_continuum_pool


logger = logging.getLogger(__name__)

router = APIRouter()


# Image validation constants (keep consistent with websocket implementation)
SUPPORTED_IMAGE_FORMATS = {"image/jpeg", "image/png", "image/gif", "image/webp"}
MAX_IMAGE_SIZE_MB = 5

# Text message size limit - prevents context overflow in summarization
#
# Deliberately tighter than the WebSocket gate (MAX_CONTENT_LENGTH = 100_000 in
# cns/api/websocket_chat.py). A WS turn streams content continuously, so it can
# afford a more permissive bound; this HTTP endpoint must hold the connection
# open for the full synchronous request, so the tighter limit protects request
# duration, not model input. Do not "fix" the inconsistency by aligning them.
MAX_TEXT_MESSAGE_LENGTH = 20000

# Structural worst-case bound on one HTTP chat turn: the tool loop admits up
# to MAX_LOCAL_TOOL_CALLS_PER_TURN model steps, each bounded by the provider
# HTTP/stall timeouts, plus a final generation step. The lock TTL must exceed
# the worst legal turn plus margin — approximating it downward lets a long
# turn outlive the lock and admit a concurrent second turn on the same
# segment. Background renewal (start_renewal, cadence TTL/3) keeps a live
# turn's TTL refreshed, so the TTL is a crash backstop, not a turn-length
# estimate.
_HTTP_TURN_LOCK_TTL_SECONDS = (
    (MAX_LOCAL_TOOL_CALLS_PER_TURN + 1)
    * max(app_config.api.timeout, app_config.api.provider_response_timeout)
    * 2
)

_user_request_lock = UserRequestLock(ttl=_HTTP_TURN_LOCK_TTL_SECONDS)

# cns/api/mcp.py imports this constant to key its busy-mapping row — change it here and nowhere else.
_BUSY_REJECTION_MESSAGE = "Another chat request is already in progress for this user"

# Cancel signals of the HTTP turns in flight. Server shutdown stops them here:
# a turn running in a worker thread otherwise holds the process past the
# supervisor's stop timeout, and the SIGKILL loses its staged user message.
_in_flight_turns: set[threading.Event] = set()
_in_flight_turns_lock = threading.Lock()


def cancel_in_flight_turns() -> int:
    """Stop every HTTP chat turn in flight (server shutdown); returns how many were signalled.

    Each stops through the orchestrator's cancelled-turn path; the request then
    commits the staged user message and any partial reply and answers 503.
    """
    with _in_flight_turns_lock:
        events = list(_in_flight_turns)
    for event in events:
        signal_cancel(event, "disconnect")
    return len(events)


class ChatRequest(BaseModel):
    """Chat request payload."""
    message: str | None = Field(None, description="User message text")
    audio: str | None = Field(None, description="Optional recorded speech as base64 (no data: prefix); transcribed server-side before the turn")
    audio_type: str | None = Field(None, description="Audio container as a bare token ('m4a') or MIME type ('audio/webm'); required when audio is provided")
    image: str | None = Field(None, description="Optional image as base64 string (no data: prefix)")
    image_type: str | None = Field(None, description="MIME type for image (e.g., image/jpeg)")
    document: str | None = Field(None, description="Optional document as base64 string")
    document_type: str | None = Field(None, description="MIME type for document (e.g., application/pdf)")
    include_thinking: bool = Field(False, description="Include thinking trace in response")
    show_cost: bool = Field(False, description="Include per-request token usage and USD cost in the response under `data.cost`")

    @model_validator(mode="after")
    def validate_attachment_exclusion(self) -> "ChatRequest":
        """One message carries an image or a document, never both — the same
        contract MessageFrame enforces on the WS transport
        (websocket_chat.py:MessageFrame.validate_attachment_pairs); keep the
        wording identical in both. Before this validator, the HTTP endpoint
        silently dropped the document when both arrived. Audio is its own
        input shape: it replaces the message text and carries no attachment.
        """
        if self.audio is not None:
            if self.message is not None:
                raise ValueError("one request may carry audio or message text, not both")
            if not self.audio_type:
                raise ValueError("audio_type is required when audio is provided")
            if self.image is not None or self.document is not None:
                raise ValueError("an audio request may not carry an image or a document")
        elif self.message is None:
            raise ValueError("one of message or audio is required")
        if self.image is not None and self.document is not None:
            raise ValueError("one message may contain an image or a document, not both")
        return self


class ChatEndpoint(PropagatingHandler):
    """Handler for HTTP chat requests (non-streaming)."""

    def process_request(
        self,
        *,
        user_id: str,
        message: str | None,
        audio: str | None = None,
        audio_type: str | None = None,
        image: str | None,
        image_type: str | None,
        document: str | None,
        document_type: str | None,
        include_thinking: bool = False,
        show_cost: bool = False,
    ) -> SuccessResponse:
        start_time = utc_now()

        from utils.user_context import set_current_user_id
        set_current_user_id(user_id)

        # Voice turns carry a screen sink: display_audioscreen_tool appends here
        # and the response drains it below. Set on every turn (None for text) so
        # a reused worker thread never carries a stale sink into a text turn.
        screen_sink: list[str] | None = [] if audio is not None else None
        set_audio_screen_sink(screen_sink)

        if audio is not None:
            # STT runs before the turn lock: transcription is minutes-scale-free
            # CPU work and must not extend the lock's held window.
            msg = voice_api.transcribe_audio_clip(audio, audio_type)
            if not msg:
                raise ValidationError("No speech detected in the audio — hold the button a little longer and try again")
        else:
            msg = (message or "").strip()
            if not msg:
                raise ValidationError("Message cannot be empty")

        msg = sanitize_message_content(msg)

        if audio is not None:
            # A voice-originated turn: the reply is heard, not read, so the model
            # is told to keep it short. The tag survives sanitizing (which strips
            # null bytes only) and persists with the message like any user text.
            msg = f"<mira:sent_via_audio>{msg}</mira:sent_via_audio>"

        # One active request per user; the oversized rejection persists a message, so it is ordered like a real turn.
        lock_token = _user_request_lock.acquire(user_id)
        if lock_token is None:
            # The message is the anchor cns/api/mcp.py keys its busy-mapping row on (imported constant — no transcription).
            raise ValidationError(_BUSY_REJECTION_MESSAGE)

        # Renewal at TTL/3 so a legal-length turn cannot outlive its own lock and admit a second turn.
        renewal_stop = _user_request_lock.start_renewal(user_id, lock_token)
        enter_turn()
        cancel_event = threading.Event()
        set_cancel_event(cancel_event)
        with _in_flight_turns_lock:
            _in_flight_turns.add(cancel_event)

        try:
            if len(msg) > MAX_TEXT_MESSAGE_LENGTH:
                rejection_msg = (
                    f"I can't process messages longer than {MAX_TEXT_MESSAGE_LENGTH:,} characters. "
                    f"Your message was {len(msg):,} characters. "
                    f"Please break it into smaller chunks or summarize the key points you'd like to discuss."
                )

                continuum_pool = get_continuum_pool()
                continuum = continuum_pool.get_or_create()

                # Add the rejection as an assistant message.
                # add_assistant_message is cache-only (same contract the
                # orchestrator relies on): the row is durable only if staged
                # into the UnitOfWork before commit — the same staging idiom as
                # orchestrator.process_message's unit_of_work.add_messages().
                # The user's oversized message is NOT staged: it was rejected,
                # not accepted (same convention as the empty-message and
                # bad-image rejections — a rejected user message persists
                # nothing), and storing the 20k+ text would feed it right
                # back into the history/summarization the limit protects.
                rejection, _ = continuum.add_assistant_message(
                    rejection_msg, {"type": "size_limit_rejection"}
                )
                unit_of_work = continuum_pool.begin_work(continuum)
                unit_of_work.add_messages(rejection)
                unit_of_work.commit()

                return create_success_response(
                    data={"response": rejection_msg, "rejected": True},
                    meta={"timestamp": utc_now().isoformat()}
                )

            compressed: CompressedImage | None = None
            if image:
                if not image_type:
                    raise ValidationError("image_type is required when image is provided")
                if image_type not in SUPPORTED_IMAGE_FORMATS:
                    raise ValidationError(
                        f"Unsupported image format. Supported: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}"
                    )
                try:
                    decoded = base64.b64decode(image, validate=True)
                except binascii.Error as e:
                    raise ValidationError(f"Invalid base64 image: {e}")
                if len(decoded) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
                    raise ValidationError(f"Image exceeds maximum size of {MAX_IMAGE_SIZE_MB}MB")
                try:
                    compressed = compress_image(decoded, image_type)
                except ValueError as e:
                    raise ValidationError(f"Image compression failed: {e}")

            document_bytes: bytes | None = None
            if document:
                if not document_type:
                    raise ValidationError("document_type is required when document is provided")
                if document_type not in SUPPORTED_DOCUMENT_FORMATS:
                    raise ValidationError(
                        "Unsupported document format. Supported: PDF, DOCX, XLSX, TXT, CSV, JSON"
                    )
                try:
                    document_bytes = base64.b64decode(document, validate=True)
                    if len(document_bytes) > MAX_DOCUMENT_SIZE_MB * 1024 * 1024:
                        raise ValidationError(f"Document exceeds maximum size of {MAX_DOCUMENT_SIZE_MB}MB")
                except binascii.Error as e:
                    raise ValidationError(f"Invalid base64 document: {e}")

            orchestrator = get_orchestrator()
            continuum_pool = get_continuum_pool()

            continuum = continuum_pool.get_or_create()

            # Increment segment turn counter at API boundary (before any internal processing)
            # so only real user messages increment the counter, not synthetic messages.
            # increment_segment_turn also sets current_segment_id contextvar and
            # (for new segments) defers sentinel persistence to commit-time.
            result = continuum_pool.repository.increment_segment_turn(
                continuum.id, user_id
            )
            segment_turn_number = result.turn_number

            processed_doc: ProcessedDocument | None = None
            if document_bytes:
                try:
                    processed_doc = process_document(
                        document_bytes,
                        document_type,
                        filename=f"document.{document_type.split('/')[-1]}",
                    )
                except ValueError as e:
                    raise ValidationError(f"Document processing failed: {e}")
                except Exception as e:
                    raise ValidationError(f"Document upload failed: {e}")

            # Build content arrays (inference tier for LLM, storage tier for persistence)
            inference_content: str | list[ContentBlock]
            storage_content: str | list[ContentBlock] | None = None

            if compressed:
                inference_content = [
                    {"type": "text", "text": msg},
                    {
                        "type": "image",
                        "media_type": compressed.inference_media_type,
                        "data": compressed.inference_base64,
                    }
                ]
                storage_content = [
                    {"type": "text", "text": msg},
                    {
                        "type": "image",
                        "media_type": compressed.storage_media_type,
                        "data": compressed.storage_base64,
                    }
                ]
            elif processed_doc:
                doc_block: ContentBlock = {
                    "type": "text",
                    "text": f"[Document: {processed_doc.media_type}]\n{processed_doc.data}",
                }

                inference_content = [{"type": "text", "text": msg}, doc_block]
                storage_content = [
                    {"type": "text", "text": msg},
                    doc_block
                ]
            else:
                inference_content = msg

            uow = continuum_pool.begin_work(continuum)

            # Per-request cost tracking: started before any LLM call fires (subcortical included), drained after the orchestrator so the summary covers every call the turn triggered.
            if show_cost:
                from utils import cost_accumulator
                cost_accumulator.start()

            try:
                continuum, response_text, metadata = orchestrator.process_message(
                    continuum,
                    inference_content,
                    app_config.system_prompt,
                    stream=True,
                    stream_callback=None,
                    unit_of_work=uow,
                    storage_content=storage_content,
                    segment_turn_number=segment_turn_number,
                )
            except Exception:
                # process_message stages the accepted user message before model
                # work begins, so a failure after acceptance must still commit
                # what the user was told was received — the HTTP analogue of the
                # websocket turn path. Commit the staged rows, then let the
                # exception propagate to the error response (the outer finally
                # still releases the request lock).
                if uow.pending_messages:
                    uow.commit()
                raise

            # Renew before commit so a long turn cannot race lock expiry against its own commit.
            _user_request_lock.renew(user_id, lock_token)

            uow.commit()

            if metadata.get("stopped"):
                # Only server shutdown stops an HTTP turn (cancel_in_flight_turns); the
                # commit above kept the message and any partial reply.
                raise ServiceUnavailableError(
                    "MIRA shut down mid-reply. Your message and any partial reply were "
                    "saved; send again once MIRA is back."
                )

            cost_summary = None
            if show_cost:
                from utils import cost_accumulator
                try:
                    summary = cost_accumulator.drain()
                except Exception:
                    # The turn already committed; a pricing-DB hiccup must not
                    # turn a completed reply into a 500.
                    logger.warning("cost summary drain failed; omitting cost from the response", exc_info=True)
                    summary = None
                if summary is not None:
                    cost_summary = summary.to_dict()

            processing_time_ms = int((utc_now() - start_time).total_seconds() * 1000)

            data: dict[str, Any] = {
                "continuum_id": str(continuum.id),
                "response": response_text,
                "metadata": {
                    "tools_used": metadata.get("tools_used", []),
                    "referenced_memories": metadata.get("referenced_memories", []),
                    "surfaced_memories": metadata.get("surfaced_memories", []),
                    "processing_time_ms": processing_time_ms,
                },
            }
            if screen_sink:
                # Last display wins: the screen is one current state, not a log.
                data["screen"] = screen_sink[-1]
            if audio is not None and response_text.strip():
                # TTS runs after the commit: a synthesis failure loses the audio,
                # never the turn — the message and reply are already durable.
                data["audio"] = voice_api.synthesize_reply(response_text)
            if include_thinking and metadata.get("thinking"):
                data["thinking"] = metadata["thinking"]
            if cost_summary is not None:
                data["cost"] = cost_summary

            return create_success_response(
                data=data,
                meta={
                    "timestamp": format_utc_iso(utc_now()),
                },
            )

        finally:
            with _in_flight_turns_lock:
                _in_flight_turns.discard(cancel_event)
            renewal_stop.set()
            _user_request_lock.release(user_id, lock_token)
            exit_turn()


@router.post("/chat")
def chat_endpoint(
    request: ChatRequest,
    http_request: Request,
    current_user: SessionData | APITokenContext = Depends(get_current_user)
):
    """Send a message and receive assistant response as JSON.

    Deliberately sync (not async def) so Starlette runs it in a threadpool
    instead of blocking the event loop during the multi-round tool execution.
    Handler errors propagate to main.py's global exception handlers, which
    assign the HTTP status and build the standard error body.
    """
    # The watch marks voice input with X-Content-Type: audio/mp4 (header names
    # are case-insensitive; Starlette lowercases). The body's audio field is
    # what actually routes the turn — a client may omit the header (the
    # /voicemode page does) — but when both speak, they must agree.
    declared_type = http_request.headers.get("x-content-type", "").strip().lower()
    if declared_type.startswith("audio/") and request.audio is None:
        raise ValidationError("X-Content-Type declares audio but the request carries no audio field")
    if request.audio is not None and declared_type and not declared_type.startswith("audio/"):
        raise ValidationError(
            f"request carries an audio field but X-Content-Type is {declared_type!r}, not an audio/* type"
        )

    handler = ChatEndpoint()
    response = handler.handle_request(
        user_id=current_user.user_id,
        message=request.message,
        audio=request.audio,
        audio_type=request.audio_type,
        image=request.image,
        image_type=request.image_type,
        document=request.document,
        document_type=request.document_type,
        include_thinking=request.include_thinking,
        show_cost=request.show_cost,
    )
    # A restart_mira request from this turn fires now, provided no other
    # turn is in flight (the gauge holds it back until quiescence — mechanism
    # owner: utils/self_restart.py). The response dict is built; hypercorn's
    # graceful shutdown drains this in-flight request before the process
    # exits. This is also the MCP check-in's turn end: /v1/mcp's check_in
    # tool rides this endpoint.
    trigger_restart_if_pending()
    return response.to_dict()
