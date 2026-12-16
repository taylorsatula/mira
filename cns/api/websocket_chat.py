"""Authenticated WebSocket connection and strict turn protocol for MIRA chat.

Every frame crossing this boundary in either direction is validated against a
Pydantic model that forbids unknown fields, so a malformed or unspeakable frame
fails loudly at the edge instead of being half-applied. One socket reader task
and one socket writer task own the connection for its lifetime; the message
loop never awaits ``websocket.receive_json()`` anywhere else — a second reader
would silently swallow frames.

``AuthFrame.token`` lets non-browser clients authenticate the socket with an
issued API token; ``ThinkingFrame``/``ModelErrorFrame`` forward ``thinking`` and
``model_error`` to the browser, and ``TurnCompleteFrame`` carries the fields the
UI reads to close a turn. Account-billing handshakes are not part of this
protocol.

Two ordering rules hold the turn together. The per-user turn lock is released
before the terminal frame is queued, so a client that watched a turn end can send
its next message immediately; earlier frames were queued while the lock was held,
so the order on the socket is unaffected. And streamed frames cross from the
orchestrator's worker thread to the event loop through ``stream_to_connection``,
which waits ``STREAM_SEND_TIMEOUT_SECONDS``: a wait that expires means the loop
is wedged, and the turn is cancelled with reason ``stall`` instead of pinning the
worker thread forever. A tool call's one-sentence display summary travels as a
separate ``tool_summary`` frame sent after the call's completing row, never
persisted and never seen by the model; the browser swaps it into the settled
card in place, so a slow summary never holds the stream. The TUI accepts the
frame and ignores it: an append-only display cannot re-render a settled row.

The proactive push path (``push_proactive_message_sync``) has two producers:
``cns/services/background_job_notice.py`` (a wake-up message when a detached
shell job exits) and ``cns/services/follow_up_service.py`` (a single short
nudge when the user has been silent for two minutes after a completed turn).
Both clients render the frame; anything else that wants to push builds on one
of those modules rather than calling the bridge directly.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import concurrent.futures
import contextvars
import json
import logging
import re
import threading
from collections.abc import Callable
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError as PydanticValidationError,
    model_validator,
)

from auth.service import get_auth_service
from auth.session import SessionManager
from auth.types import APITokenContext
from cns.core.continuum import Continuum
from cns.core.message import ContentBlock
from cns.infrastructure.continuum_pool import get_continuum_pool
from cns.infrastructure.continuum_repository import get_continuum_repository
from cns.services.orchestrator import get_orchestrator
from cns.services.tool_call_summary_service import is_summarizable, summarize_tool_call
from config.config_manager import config as app_config
from clients.llm.dialects.base import ProviderStallError
from utils.distributed_lock import UserRequestLock
from utils.self_restart import enter_turn, exit_turn, trigger_restart_if_pending
# Same structural turn bound as the HTTP path (cns/api/chat.py): both
# transports run the identical orchestrator tool loop, so the turn-lock TTL
# must exceed the worst legal turn plus margin. Shared, not re-derived, so the
# two paths cannot drift.
from .chat import _HTTP_TURN_LOCK_TTL_SECONDS as _TURN_LOCK_TTL_SECONDS
from utils.document_processing import (
    MAX_DOCUMENT_SIZE_MB,
    SUPPORTED_DOCUMENT_FORMATS,
    ProcessedDocument,
    process_document,
)
from utils.image_compression import CompressedImage, compress_image
from utils.text_sanitizer import sanitize_message_content
from utils.timezone_utils import utc_now
from utils.user_context import (
    CancelReason,
    clear_user_context,
    set_audio_screen_sink,
    set_cancel_event,
    set_cancel_reason,
    set_current_user_data,
    set_current_user_id,
)
from cns.api import voice as voice_api
from utils import voice_service

logger = logging.getLogger(__name__)
router = APIRouter()

SUPPORTED_IMAGE_FORMATS = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
MAX_IMAGE_SIZE_MB = 5
# Deliberately more permissive than the HTTP gate (MAX_TEXT_MESSAGE_LENGTH =
# 20_000 in cns/api/chat.py): a WS turn streams content continuously, while the
# HTTP endpoint must hold the connection open for the full synchronous request —
# the tighter HTTP bound protects request duration, not model input. Do not
# "fix" the inconsistency by aligning the gates.
MAX_CONTENT_LENGTH = 100_000

# Bounded wait for one streamed frame to cross the thread->asyncio bridge in
# ``stream_to_connection``. ``ChatConnection.send`` only validates a frame and
# ``put_nowait``()s it into an in-process queue — it never touches the network
# — so a healthy send needs a single event-loop turn, effectively instantly.
# The bound is therefore sized against the turn's structural envelope, not the
# send's: one turn is capped at MAX_LOCAL_TOOL_CALLS_PER_TURN local tool calls
# (orchestrator) at ~180s provider timeout apiece, and this
# per-chunk wait is a small fraction of that envelope while remaining orders of
# magnitude above any healthy loop's scheduling latency. A wait that exceeds it
# means the loop is wedged; the expiry path in ``stream_to_connection`` then
# aborts the turn via the halt signal instead of pinning the worker thread
# indefinitely (bounded waits at every boundary).
STREAM_SEND_TIMEOUT_SECONDS = 30.0


class ProtocolModel(BaseModel):
    """Strict base for every WebSocket frame."""

    model_config = ConfigDict(extra="forbid")


class AuthFrame(ProtocolModel):
    """Handshake frame.

    ``token`` lets server-to-server clients present an issued API token on the
    first frame instead of relying on a browser session cookie. Browsers send no
    token and fall through to the cookie rung; there is no static shared key.
    When present it wins over the cookie; when absent the cookie ladder runs.
    """

    type: Literal["auth"]
    token: str | None = None


class MessageFrame(ProtocolModel):
    """One user message accepted for turn processing. Text (content) or a voice
    clip (audio + audio_type) — never both; mirrors the HTTP ChatRequest gate."""

    type: Literal["message"]
    message_id: UUID
    content: str = Field(default="", max_length=MAX_CONTENT_LENGTH)
    include_thinking: bool = False
    audio: str | None = None
    audio_type: str | None = None
    image: str | None = None
    image_type: str | None = None
    document: str | None = None
    document_type: str | None = None

    @model_validator(mode="after")
    def validate_attachment_pairs(self) -> "MessageFrame":
        """Require each attachment body and MIME type together; audio XOR text."""
        if self.audio is not None:
            if self.content.strip():
                raise ValueError("one request may carry audio or message text, not both")
            if not self.audio_type:
                raise ValueError("audio_type is required when audio is provided")
            if self.image is not None or self.document is not None:
                raise ValueError("an audio request may not carry an image or a document")
        elif not self.content.strip():
            raise ValueError("one of message or audio is required")
        if (self.image is None) != (self.image_type is None):
            raise ValueError("image and image_type must be provided together")
        if (self.document is None) != (self.document_type is None):
            raise ValueError("document and document_type must be provided together")
        if self.image is not None and self.document is not None:
            raise ValueError("one message may contain an image or a document, not both")
        return self


class HaltFrame(ProtocolModel):
    """Stop the active server turn after any running tool returns."""

    type: Literal["halt"]
    turn_id: UUID
    message_id: UUID | None = None


class PingFrame(ProtocolModel):
    """Client keepalive."""

    type: Literal["ping"]


ClientFrame = Annotated[AuthFrame | MessageFrame | HaltFrame | PingFrame, Field(discriminator="type")]
CLIENT_FRAME_ADAPTER = TypeAdapter(ClientFrame)


class AuthSuccessFrame(ProtocolModel):
    type: Literal["auth_success"]
    user_id: str


class ServerShutdownFrame(ProtocolModel):
    type: Literal["server_shutdown"]
    # Machine-readable reason — the client rejects callbacks on data.code
    code: str = "SERVER_SHUTDOWN"
    message: str


class PongFrame(ProtocolModel):
    type: Literal["pong"]


class ProtocolErrorFrame(ProtocolModel):
    type: Literal["protocol_error"]
    code: str
    message: str
    # Lets the client attribute pre-turn_started errors (TURN_BUSY,
    # NO_MATCHING_ACTIVE_TURN) to the send that caused them.
    message_id: UUID | None = None


class TurnStartedFrame(ProtocolModel):
    type: Literal["turn_started"]
    turn_id: UUID
    message_id: UUID
    segment_id: UUID


class AssistantDeltaFrame(ProtocolModel):
    type: Literal["assistant_delta"]
    turn_id: UUID
    segment_id: UUID
    entry_id: UUID
    content: str


class ThinkingFrame(ProtocolModel):
    """Reasoning stream, forwarded only when the request asked for it."""

    type: Literal["thinking"]
    turn_id: UUID
    segment_id: UUID
    content: str


class ToolFrame(ProtocolModel):
    type: Literal["tool"]
    turn_id: UUID
    segment_id: UUID
    event: Literal["tool_detected", "tool_executing", "tool_completed", "tool_error", "tool_summary"]
    tool_name: str
    tool_id: str
    arguments: dict[str, object] | None = None
    result: object | None = None
    is_error: bool = False
    # Display-only fast-route description of the call, carried solely by the
    # tool_summary frame the browser swaps into the settled card; never
    # persisted, never seen by the model, and ignored by the TUI.
    summary: str | None = None

    @model_validator(mode="after")
    def validate_event_payload(self) -> "ToolFrame":
        """Require the payload owned by the selected lifecycle event."""
        if self.event == "tool_executing" and self.arguments is None:
            raise ValueError("tool_executing requires arguments")
        if self.event == "tool_completed" and self.result is None:
            raise ValueError("tool_completed requires a result")
        if self.event == "tool_error" and not self.is_error:
            raise ValueError("tool_error requires is_error=true")
        if self.event != "tool_error" and self.is_error:
            raise ValueError(f"{self.event} requires is_error=false")
        if self.event == "tool_summary":
            if self.summary is None:
                raise ValueError("tool_summary requires a summary")
            if self.arguments is not None or self.result is not None:
                raise ValueError("tool_summary carries no arguments or result")
        elif self.summary is not None:
            raise ValueError(f"{self.event} cannot carry a summary")
        return self


class ContextResetFrame(ProtocolModel):
    """Discard streamed-so-far text; the turn is regenerating from a reset."""

    type: Literal["context_reset"]
    turn_id: UUID
    segment_id: UUID


class ModelErrorFrame(ProtocolModel):
    """Notice that the model misused a tool and the turn is recovering."""

    type: Literal["model_error"]
    turn_id: UUID
    segment_id: UUID
    message: str


class ProviderNoticeFrame(ProtocolModel):
    """Transient provider retry/fallback status; rendered once, never persisted."""

    type: Literal["provider_notice"]
    turn_id: UUID
    segment_id: UUID
    message: str
    attempt: int
    retry_in_seconds: int
    using_fallback: bool = False


class TurnCompleteFrame(ProtocolModel):
    """Terminal frame for a successful turn.

    crm's version carries only ``turn_id`` and ``segment_id``, which the
    retained UI cannot close a turn with: it needs the continuum identity, the
    final text, and the tool/timing/emotion metadata. ``emotion`` stays
    because ``<mira:my_emotion>`` remains in the system prompt and
    ``orchestrator.process_message()`` still parses it.
    """

    type: Literal["turn_complete"]
    turn_id: UUID
    segment_id: UUID
    continuum_id: UUID
    response: str
    tools_used: list[str] = Field(default_factory=list)
    processing_time_ms: int = 0
    emotion: str | None = None


class TurnStoppedFrame(ProtocolModel):
    type: Literal["turn_stopped"]
    turn_id: UUID
    segment_id: UUID
    reason: CancelReason


class TurnErrorFrame(ProtocolModel):
    type: Literal["turn_error"]
    turn_id: UUID
    segment_id: UUID
    code: str
    message: str


class ProactiveMessageFrame(ProtocolModel):
    """Server-initiated assistant message with no client turn behind it.

    Pushed when a background worker produces a message an open client should
    see live instead of discovering it on the next history load.
    """

    type: Literal["proactive_message"]
    message_id: UUID
    turn_id: UUID | None = None
    content: str
    created_at: str


class AudioDeltaFrame(ProtocolModel):
    """One streamed chunk of spoken reply audio (raw PCM) for a voice turn."""

    type: Literal["audio_delta"]
    turn_id: UUID
    segment_id: UUID
    seq: int
    sample_rate: int = 24000
    channels: int = 1
    encoding: Literal["pcm_s16le"] = "pcm_s16le"
    data: str  # base64 PCM s16le


class ScreenFrame(ProtocolModel):
    """Watch-screen content pushed by display_audioscreen_tool (last call wins)."""

    type: Literal["screen"]
    turn_id: UUID
    segment_id: UUID
    text: str


ServerFrame = Annotated[
    AuthSuccessFrame
    | ServerShutdownFrame
    | PongFrame
    | ProtocolErrorFrame
    | TurnStartedFrame
    | AssistantDeltaFrame
    | ThinkingFrame
    | ToolFrame
    | ContextResetFrame
    | ModelErrorFrame
    | ProviderNoticeFrame
    | TurnCompleteFrame
    | TurnStoppedFrame
    | TurnErrorFrame
    | ProactiveMessageFrame
    | AudioDeltaFrame
    | ScreenFrame,
    Field(discriminator="type"),
]
SERVER_FRAME_ADAPTER = TypeAdapter(ServerFrame)


class _ScreenSink(list):
    """Turn-scoped audio-screen sink that streams each display_audioscreen_tool
    append to the watch as a screen frame. The tool appends on the orchestrator
    worker thread; the send is bridged to the event loop without blocking it."""

    def __init__(self, loop, connection, turn_id, segment_id, cancel_event):
        super().__init__()
        self._loop = loop
        self._connection = connection
        self._turn_id = turn_id
        self._segment_id = segment_id
        self._cancel_event = cancel_event

    def append(self, text):
        super().append(text)
        if self._cancel_event.is_set():
            return
        asyncio.run_coroutine_threadsafe(
            self._connection.send({
                "type": "screen",
                "turn_id": self._turn_id,
                "segment_id": self._segment_id,
                "text": text,
            }),
            self._loop,
        )


class VoiceReplyStream:
    """Sentence-level TTS for a voice turn. Text deltas feed a sentence buffer;
    completed sentences are synthesized off the event loop and emitted as ordered
    audio_delta frames. feed() runs on the orchestrator worker thread and must not
    block (the stall detector watches that path); Kokoro runs in the worker's
    threadpool. drain() completes before turn_complete so audio precedes it.

    Every word of prose is spoken, including text that display_audioscreen_tool
    also put on screen: the voice-mode skill makes the screen a verbatim subset
    of speech, so filtering screen text out of speech silenced whole replies."""

    _SENTENCE_END = re.compile(r"[.!?](?:\s|$)|\n|[,;:](?:\s)")
    _MAX_CHUNK = 160

    def __init__(self, loop, connection, turn_id, segment_id, cancel_event):
        self._loop = loop
        self._connection = connection
        self._turn_id = turn_id
        self._segment_id = segment_id
        self._cancel_event = cancel_event
        self._buffer = ""
        self._seq = 0
        self._queue: asyncio.Queue = asyncio.Queue()
        self._worker = asyncio.create_task(self._run())

    def feed(self, text: str) -> None:
        self._buffer += text
        sentences, self._buffer = self._split(self._buffer)
        for sentence in sentences:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, sentence)

    def flush(self) -> None:
        if self._buffer.strip():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, self._buffer)
            self._buffer = ""
        self._loop.call_soon_threadsafe(self._queue.put_nowait, None)

    @classmethod
    def _split(cls, buf: str):
        pieces = []
        last = 0
        for match in cls._SENTENCE_END.finditer(buf):
            piece = buf[last:match.end()].strip()
            if piece:
                pieces.append(piece)
            last = match.end()
        rest = buf[last:]
        # Cap long unbroken runs so first audio doesn't wait for a full sentence.
        while len(rest) > cls._MAX_CHUNK:
            cut = rest.rfind(" ", 0, cls._MAX_CHUNK)
            if cut <= 0:
                cut = cls._MAX_CHUNK
            pieces.append(rest[:cut].strip())
            rest = rest[cut:].lstrip()
        return pieces, rest

    async def _run(self) -> None:
        while True:
            sentence = await self._queue.get()
            if sentence is None:
                return
            if self._cancel_event.is_set() or not sentence.strip():
                continue
            try:
                pcm = await asyncio.to_thread(voice_service.synthesize_speech_pcm, sentence)
            except Exception:
                logger.warning("voice stream TTS failed for a sentence; skipping its audio", exc_info=True)
                continue
            if not pcm:
                continue  # tag-only / stripped chunk: nothing to speak
            if self._cancel_event.is_set():
                continue
            await self._connection.send({
                "type": "audio_delta",
                "turn_id": self._turn_id,
                "segment_id": self._segment_id,
                "seq": self._seq,
                "data": base64.b64encode(pcm).decode("ascii"),
            })
            self._seq += 1

    async def drain(self) -> None:
        await self._worker

    def cancel(self) -> None:
        if not self._worker.done():
            self._worker.cancel()


class ClientDisconnected:
    """Inbound sentinel emitted by the sole socket reader."""


class StopWriter:
    """Outbound sentinel consumed by the sole socket writer."""


class WebSocketAuthError(Exception):
    """Raised when WebSocket authentication fails."""


def validate_client_frame(value: object) -> ClientFrame:
    """Validate one untrusted client frame."""
    return CLIENT_FRAME_ADAPTER.validate_python(value)


def validate_server_frame(value: object) -> ServerFrame:
    """Validate one server frame before it reaches the writer queue."""
    return SERVER_FRAME_ADAPTER.validate_python(value)


def get_friendly_error_message(error: Exception) -> str:
    """Convert infrastructure/provider failures into stable user-facing copy."""
    if isinstance(error, ProviderStallError):
        return "The AI service stopped responding partway through this reply. Please try again."
    error_text = str(error).lower()
    if "usage limit" in error_text or "rate limit" in error_text:
        return (
            "I'm currently rate limited. Please try again in a few moments. "
            "If this persists, the API usage limits may have been reached."
        )
    if "authentication failed" in error_text or "401" in error_text:
        return "The API provider outside Mira had a problem. Please try again in a couple minutes."
    if "no allowed providers" in error_text or ("model" in error_text and "404" in error_text):
        return "The AI model I'm trying to use isn't available. Please contact support."
    if "connection" in error_text or "network" in error_text:
        return "I'm having trouble connecting to the AI service. Please try again."
    if "timeout" in error_text:
        return "The request took too long to process. Please try again with a simpler message."
    if any(code in error_text for code in ["500", "502", "503"]):
        return "The AI service is experiencing technical difficulties. Please try again in a few moments."
    return "I encountered an unexpected error while processing your message. Please try again."


class ChatConnection:
    """Own the only socket reader and writer tasks for one connection."""

    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        self.user_id: str | None = None  # stamped after auth; used by proactive push
        self.inbound: asyncio.Queue[ClientFrame | ClientDisconnected] = asyncio.Queue(maxsize=32)
        self.outbound: asyncio.Queue[ServerFrame | StopWriter] = asyncio.Queue(maxsize=128)
        self.reader_task: asyncio.Task[None] | None = None
        self.writer_task: asyncio.Task[None] | None = None
        self.active_turn_task: asyncio.Task[None] | None = None
        self.active_turn_id: UUID | None = None
        self.cancel_event: threading.Event | None = None
        self.accepts_output = True

    def start(self) -> None:
        self.reader_task = asyncio.create_task(self._read_frames())
        self.writer_task = asyncio.create_task(self._write_frames())

    async def send(self, frame: object) -> None:
        if not self.accepts_output:
            return
        validated = validate_server_frame(frame)
        try:
            self.outbound.put_nowait(validated)
        except asyncio.QueueFull:
            # A full queue means a dead client; a dropped terminal frame would strand a client promise forever.
            logger.warning("Outbound queue full; dropping frame and closing connection")
            self.accepts_output = False
            if self.writer_task is not None:
                self.writer_task.cancel()

    async def drain(self) -> None:
        await self.outbound.join()

    async def close(self) -> None:
        if self.reader_task is not None:
            self.reader_task.cancel()
            await asyncio.gather(self.reader_task, return_exceptions=True)
        if self.writer_task is not None and not self.writer_task.done():
            try:
                self.outbound.put_nowait(StopWriter())
            except asyncio.QueueFull:
                self.writer_task.cancel()
            else:
                try:
                    await asyncio.wait_for(self.writer_task, timeout=2)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    self.writer_task.cancel()
        try:
            await self.websocket.close()
        except RuntimeError:
            pass

    async def _read_frames(self) -> None:
        try:
            while True:
                # DECLINED-ALTERNATIVE: receive_json — it indexes message["text"], which raises outside these handlers on a binary frame.
                message = await self.websocket.receive()
                if message["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(message.get("code", 1000), message.get("reason"))
                text = message.get("text")
                if text is None:
                    await self.send({
                        "type": "protocol_error",
                        "code": "MALFORMED_FRAME",
                        "message": "Binary frames are not supported; send JSON as a text frame",
                    })
                    continue
                try:
                    frame = validate_client_frame(json.loads(text))
                except PydanticValidationError as error:
                    await self.send({
                        "type": "protocol_error",
                        "code": "MALFORMED_FRAME",
                        "message": _validation_message(error),
                    })
                    continue
                except ValueError as error:
                    # json.loads raises JSONDecodeError (a ValueError) on a
                    # non-JSON frame; one bad frame must not kill the reader.
                    await self.send({
                        "type": "protocol_error",
                        "code": "MALFORMED_FRAME",
                        "message": f"Frame is not valid JSON: {error}",
                    })
                    continue
                await self.inbound.put(frame)
        except (WebSocketDisconnect, RuntimeError):
            await self.inbound.put(ClientDisconnected())
        except asyncio.CancelledError:
            return

    async def _write_frames(self) -> None:
        try:
            while True:
                frame = await self.outbound.get()
                try:
                    if isinstance(frame, StopWriter):
                        return
                    await asyncio.wait_for(
                        self.websocket.send_json(frame.model_dump(mode="json", exclude_none=True)),
                        15,  # a stalled socket must not wedge the writer forever
                    )
                except asyncio.TimeoutError:
                    logger.warning("Writer send timed out; stopping writer for this connection")
                    return
                finally:
                    self.outbound.task_done()
        except (WebSocketDisconnect, RuntimeError):
            return
        except asyncio.CancelledError:
            return
        finally:
            self.accepts_output = False


_active_connections: dict[str, ChatConnection] = {}


async def close_all_connections() -> None:
    """Tell every active client about shutdown through its sole writer."""
    connections = list(_active_connections.values())
    for connection in connections:
        await connection.send({
            "type": "server_shutdown",
            "code": "SERVER_SHUTDOWN",
            "message": "Server is shutting down",
        })
    for connection in connections:
        try:
            await asyncio.wait_for(connection.drain(), timeout=2)
        except asyncio.TimeoutError:
            pass
        await connection.close()
    _active_connections.clear()


async def push_proactive_message(
    user_id: str,
    content: str,
    message_id: str | None,
    turn_id: str | None,
    created_at: str | None,
) -> int:
    """Push one server-initiated assistant message to a user's open clients.

    Returns the number of connections the frame was queued for; zero simply
    means no client is watching and the message remains visible via history
    on next load.
    """
    if not message_id:
        logger.warning("Proactive push for user %s skipped: no final message id", user_id)
        return 0
    frame = ProactiveMessageFrame(
        type="proactive_message",
        message_id=UUID(message_id),
        turn_id=UUID(turn_id) if turn_id else None,
        content=content,
        created_at=created_at or utc_now().isoformat(),
    )
    delivered = 0
    for connection in list(_active_connections.values()):
        if connection.user_id != user_id:
            continue
        try:
            await connection.send(frame)
            delivered += 1
        except Exception as e:
            logger.warning("Proactive push to one connection failed: %s", e)
    return delivered


# The event loop owning every ChatConnection's outbound queue: captured when a
# connection is accepted; off-loop callers cross to it via push_proactive_message_sync.
_main_event_loop: asyncio.AbstractEventLoop | None = None


def push_proactive_message_sync(
    user_id: str,
    content: str,
    message_id: str | None,
    turn_id: str | None,
    created_at: str | None,
) -> int:
    """Sync, thread-safe bridge for push_proactive_message.

    Background callers run synchronous on APScheduler threadpool workers,
    but the push is a coroutine that must touch the loop-owned connection
    queues. This crosses that boundary the same way stream_to_connection
    does: schedule on the captured main loop and wait with the same bounded
    STREAM_SEND_TIMEOUT_SECONDS. On expiry the frame is dropped — the message
    remains visible via history on next load per push_proactive_message's own
    contract — instead of pinning the tick thread. With no loop captured yet
    (no client ever connected) there is nothing to deliver to: return 0.
    """
    loop = _main_event_loop
    if loop is None or loop.is_closed() or not loop.is_running():
        # No live loop — nothing can be delivered: 0 keeps the message visible via history instead of pinning the caller's thread.
        return 0
    future = asyncio.run_coroutine_threadsafe(
        push_proactive_message(
            user_id=user_id,
            content=content,
            message_id=message_id,
            turn_id=turn_id,
            created_at=created_at,
        ),
        loop,
    )
    try:
        return future.result(timeout=STREAM_SEND_TIMEOUT_SECONDS)
    except concurrent.futures.TimeoutError:
        # Pull the loop-side future so a late send cannot deliver a stale frame; 0 keeps the message visible via history.
        future.cancel()
        logger.warning(
            "Proactive push bridge for user %s timed out after %.1fs; "
            "frame dropped (message remains visible via history)",
            user_id,
            STREAM_SEND_TIMEOUT_SECONDS,
        )
        return 0


class WebSocketChatHandler:
    """Authenticate and dispatch one connection's validated frames."""

    def __init__(self) -> None:
        self.orchestrator = get_orchestrator()
        self.continuum_pool = get_continuum_pool()
        self.continuum_repo = get_continuum_repository()
        self.auth_service = get_auth_service()
        self.session_manager = SessionManager()
        # TTL is a crash backstop derived from the structural max turn length (see chat.py); per-turn renewal keeps it refreshed.
        self.user_request_lock = UserRequestLock(ttl=_TURN_LOCK_TTL_SECONDS)

    async def authenticate(self, websocket: WebSocket, token: str | None) -> str:
        """Resolve an identity for this socket and install the user context.

        Credential ladder: the auth-frame token wins, a browser session cookie
        is the fallback, and an issued API token is the second rung. There is
        no static shared key: every mode authenticates against the session/API-
        token stack.

        Both the id and the full typed context are installed. The context is
        what lets WS-originated work call ``get_current_user()`` instead of
        raising.
        """
        credential = token or websocket.cookies.get("session")
        if not credential:
            raise WebSocketAuthError("Missing authentication token")

        session_data = await run_in_threadpool(self.session_manager.validate_session, credential)
        if not session_data:
            api_token_data = await run_in_threadpool(
                self.auth_service.validate_api_token, credential
            )
            if api_token_data:
                session_data = APITokenContext(
                    user_id=api_token_data["user_id"],
                    token_type="api_token",
                    token_id=api_token_data["id"],
                    subject_kind=api_token_data["subject_kind"],
                    demo_expires_at=(
                        api_token_data["demo_expires_at"].isoformat()
                        if api_token_data["demo_expires_at"] is not None
                        else None
                    ),
                )

        if not session_data:
            raise WebSocketAuthError("Invalid or expired session")

        set_current_user_id(session_data.user_id)
        set_current_user_data(session_data.model_dump())
        return session_data.user_id

    async def handle_connection(self, connection: ChatConnection) -> None:
        """Authenticate first, then dispatch message, halt, ping, and disconnect."""
        try:
            first = await asyncio.wait_for(connection.inbound.get(), timeout=10)
        except asyncio.TimeoutError:
            await connection.send({
                "type": "protocol_error",
                "code": "AUTH_TIMEOUT",
                "message": "Authentication timeout",
            })
            return

        if isinstance(first, ClientDisconnected):
            return
        if not isinstance(first, AuthFrame):
            await connection.send({
                "type": "protocol_error",
                "code": "AUTH_REQUIRED",
                "message": "First message must be authentication",
            })
            return

        try:
            user_id = await self.authenticate(connection.websocket, first.token)
        except WebSocketAuthError as error:
            await connection.send({
                "type": "protocol_error",
                "code": "AUTH_FAILED",
                "message": str(error),
            })
            return
        except Exception:
            # Auth infrastructure failed; a framed failure avoids the silent socket close, leaking no internal detail.
            await connection.send({
                "type": "protocol_error",
                "code": "AUTH_UNAVAILABLE",
                "message": "Authentication temporarily unavailable",
            })
            return

        connection.user_id = user_id  # stamped for proactive push fan-out
        await connection.send({"type": "auth_success", "user_id": user_id})
        try:
            await self._dispatch(connection, user_id)
        finally:
            if connection.active_turn_task is not None:
                if connection.cancel_event is not None:
                    set_cancel_reason("disconnect")
                    connection.cancel_event.set()
                await asyncio.gather(connection.active_turn_task, return_exceptions=True)
            clear_user_context()

    async def _dispatch(self, connection: ChatConnection, user_id: str) -> None:
        while True:
            frame = await connection.inbound.get()
            if isinstance(frame, ClientDisconnected):
                if connection.cancel_event is not None:
                    set_cancel_reason("disconnect")
                    connection.cancel_event.set()
                return
            if isinstance(frame, AuthFrame):
                await connection.send({
                    "type": "protocol_error",
                    "code": "ALREADY_AUTHENTICATED",
                    "message": "Authentication is already complete",
                })
                continue
            if isinstance(frame, PingFrame):
                await connection.send({"type": "pong"})
                continue
            if isinstance(frame, HaltFrame):
                if connection.active_turn_id != frame.turn_id or connection.cancel_event is None:
                    await connection.send({
                        "type": "protocol_error",
                        "code": "NO_MATCHING_ACTIVE_TURN",
                        "message": "Halt turn_id does not match the active turn",
                        "message_id": frame.message_id,
                    })
                    continue
                set_cancel_reason("halt")
                connection.cancel_event.set()
                continue
            if isinstance(frame, MessageFrame):
                if connection.active_turn_task is not None and not connection.active_turn_task.done():
                    await connection.send({
                        "type": "protocol_error",
                        "code": "TURN_BUSY",
                        "message": "A server turn is already active",
                        "message_id": frame.message_id,
                    })
                    continue
                turn_id = uuid4()
                cancel_event = threading.Event()
                set_cancel_event(cancel_event)
                set_cancel_reason("halt")
                connection.active_turn_id = turn_id
                connection.cancel_event = cancel_event
                task = asyncio.create_task(
                    self.process_turn(connection, user_id, frame, turn_id, cancel_event)
                )
                connection.active_turn_task = task
                task.add_done_callback(lambda completed: self._clear_turn(connection, completed))

    @staticmethod
    def _clear_turn(connection: ChatConnection, completed: asyncio.Task[None]) -> None:
        if connection.active_turn_task is completed:
            connection.active_turn_task = None
            connection.active_turn_id = None
            connection.cancel_event = None

    async def process_turn(
        self,
        connection: ChatConnection,
        user_id: str,
        message: MessageFrame,
        turn_id: UUID,
        cancel_event: threading.Event,
    ) -> None:
        """Validate attachments, run the orchestrator, commit, release the turn
        lock, then emit one terminal frame — in that order. The lock is freed
        before the terminal frame is queued, so a client that has watched the
        turn end can send its next message immediately: releasing after the
        frame left a window where that next message bounced TURN_BUSY against
        a turn the client had already seen complete. Frame order on the
        connection is unaffected — every earlier frame of the turn was queued
        while the lock was held."""
        segment_id: UUID | None = None
        start_time = utc_now()
        terminal_frame: dict[str, object] | None = None
        lock_token = await run_in_threadpool(self.user_request_lock.acquire, user_id)
        if lock_token is None:
            await connection.send({
                "type": "protocol_error",
                "code": "TURN_BUSY",
                "message": "Another turn is already active for this user",
                "message_id": message.message_id,
            })
            return

        # Renewal every TTL/3 keeps a legal turn safely inside its own lock; mirrors cns/api/chat.py.
        renewal_stop = self.user_request_lock.start_renewal(user_id, lock_token)
        enter_turn()

        # Per-turn summary tasks, defined before the try so the finally can
        # always reach them: a task starts at tool_executing and sends a late
        # tool_summary frame when its fast-route call resolves. Whatever is
        # still pending at turn end is cancelled; the asyncio cancellation
        # stops the delivery await while the in-flight provider call runs out
        # its own timeout in a thread and its result is discarded.
        pending_summaries: dict[str, concurrent.futures.Future[None]] = {}
        voice_stream: VoiceReplyStream | None = None

        try:
            if message.audio is not None:
                transcribed = await run_in_threadpool(
                    voice_api.transcribe_audio_clip, message.audio, message.audio_type
                )
                content = sanitize_message_content(transcribed.strip())
                if not content:
                    # Transport-neutral: the open-mic clients have no button to hold.
                    raise ValueError("No speech detected in the audio")
                content = f"<mira:sent_via_audio>{content}</mira:sent_via_audio>"
            else:
                content = sanitize_message_content(message.content.strip())
                if not content:
                    raise ValueError("Message cannot be empty")
            set_cancel_event(cancel_event)
            # Attachments decode and compress off the event loop, inside the copied context so RLS user scoping rides along.
            context = contextvars.copy_context()
            compressed = await run_in_threadpool(context.run, self._prepare_image, message)
            processed_document = await run_in_threadpool(context.run, self._prepare_document, message)
            if not app_config.system_prompt:
                raise RuntimeError("System prompt not configured")

            continuum = await run_in_threadpool(context.run, self._get_user_continuum)
            segment = await run_in_threadpool(
                context.run,
                self.continuum_pool.repository.increment_segment_turn,
                continuum.id,
                user_id,
            )
            segment_id = UUID(segment.segment_id)
            await connection.send({
                "type": "turn_started",
                "turn_id": turn_id,
                "message_id": message.message_id,
                "segment_id": segment_id,
            })

            loop = asyncio.get_running_loop()

            if message.audio is not None:
                screen_sink = _ScreenSink(loop, connection, turn_id, segment_id, cancel_event)
                context.run(set_audio_screen_sink, screen_sink)
                voice_stream = VoiceReplyStream(loop, connection, turn_id, segment_id, cancel_event)

            async def _summarize_and_send(
                tool_name: str,
                arguments: dict[str, object],
                tool_id: str,
                ctx: contextvars.Context,
            ) -> None:
                # The fast-route call runs off the orchestrator thread in the
                # turn's copied context; its result decorates the settled card
                # as a late frame, so a slow summary never holds the stream.
                try:
                    summary = await asyncio.to_thread(
                        ctx.run, summarize_tool_call, tool_name, arguments
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "tool summary generation failed; the tool row keeps "
                        "its raw arguments",
                        exc_info=True,
                    )
                    return
                if cancel_event.is_set():
                    return
                try:
                    await connection.send({
                        "type": "tool",
                        "turn_id": turn_id,
                        "segment_id": segment_id,
                        "event": "tool_summary",
                        "tool_name": tool_name,
                        "tool_id": tool_id,
                        "summary": summary,
                    })
                except Exception:
                    logger.warning(
                        "tool summary frame send failed; the tool row keeps "
                        "its raw arguments",
                        exc_info=True,
                    )

            def stream_to_connection(event: dict[str, object]) -> None:
                if voice_stream is not None and event.get("type") == "text":
                    voice_stream.feed(event.get("content", ""))
                frame = self._server_frame_for_event(event, turn_id, segment_id)
                if frame is None:
                    return
                # include_thinking must select the reasoning stream: a field the transport accepts and never reads lies to the client.
                if frame["type"] == "thinking" and not message.include_thinking:
                    return

                if frame["type"] == "tool" and event["event"] == "tool_executing":
                    # Eligibility is a pure decision over the arguments; the
                    # fast-route call runs off the orchestrator thread and its
                    # result arrives as a late tool_summary frame.
                    arguments = event.get("arguments")
                    if is_summarizable(arguments):
                        ctx = contextvars.copy_context()
                        pending_summaries[event["tool_id"]] = asyncio.run_coroutine_threadsafe(
                            _summarize_and_send(
                                event["tool_name"], arguments, event["tool_id"], ctx
                            ),
                            loop,
                        )

                async def send_frame() -> None:
                    # Check the halt signal on wake, or a stale delta lands after turn_stopped.
                    if cancel_event.is_set():
                        return
                    await connection.send(frame)

                future = asyncio.run_coroutine_threadsafe(send_frame(), loop)
                try:
                    # Bounded wait: an unbounded result() would pin this thread and make a user halt unreachable.
                    future.result(timeout=STREAM_SEND_TIMEOUT_SECONDS)
                except concurrent.futures.TimeoutError:
                    # The loop is wedged: pull the loop-side future so the send
                    # cannot linger, then abort via the halt path — the turn ends
                    # turn_stopped(stall). "stall", not "halt": the user asked for
                    # nothing; a wedged loop otherwise reads in the logs as users
                    # changing their minds.
                    future.cancel()
                    set_cancel_reason("stall")
                    cancel_event.set()
                    logger.error(
                        "Event loop failed to run a frame send within %.1fs "
                        "(turn %s): the loop is blocked by synchronous work "
                        "somewhere in this process — halting the turn with "
                        "reason 'stall'. Every concurrently-streaming turn "
                        "trips the same probe; hunt the blocking call, do not "
                        "read this as a user halt",
                        STREAM_SEND_TIMEOUT_SECONDS,
                        turn_id,
                    )
                    return
                except concurrent.futures.CancelledError:
                    # Loop-side cancellation (connection/loop teardown): route it into the turn's halt signal instead of leaking a bare cancellation.
                    set_cancel_reason("halt")
                    cancel_event.set()
                    return
                self.user_request_lock.renew(user_id, lock_token)

            result = await run_in_threadpool(
                context.run,
                self._process_with_orchestrator,
                continuum,
                content,
                compressed,
                processed_document,
                stream_to_connection,
                segment.turn_number,
                message.message_id,
                turn_id,
            )
            if voice_stream is not None:
                voice_stream.flush()
                await voice_stream.drain()
            processing_time_ms = int((utc_now() - start_time).total_seconds() * 1000)
            metadata = result["metadata"]
            if metadata.get("stopped"):
                terminal_frame = {
                    "type": "turn_stopped",
                    "turn_id": turn_id,
                    "segment_id": segment_id,
                    "reason": metadata["stop_reason"],
                }
            else:
                terminal_frame = {
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "segment_id": segment_id,
                    "continuum_id": result["continuum"].id,
                    "response": result["response"],
                    "tools_used": list(metadata.get("tools_used") or []),
                    "processing_time_ms": processing_time_ms,
                    "emotion": metadata.get("emotion"),
                }
        except (ValueError, PydanticValidationError) as error:
            if segment_id is None:
                terminal_frame = {
                    "type": "protocol_error",
                    "code": "INVALID_MESSAGE",
                    "message": str(error),
                }
            else:
                terminal_frame = {
                    "type": "turn_error",
                    "turn_id": turn_id,
                    "segment_id": segment_id,
                    "code": "TURN_VALIDATION_FAILED",
                    "message": get_friendly_error_message(error),
                }
        except Exception as error:
            logger.error("WebSocket turn failed for user %s: %s", user_id, error, exc_info=True)
            if segment_id is not None:
                terminal_frame = {
                    "type": "turn_error",
                    "turn_id": turn_id,
                    "segment_id": segment_id,
                    "code": "TURN_PROCESSING_FAILED",
                    "message": get_friendly_error_message(error),
                }
            else:
                terminal_frame = {
                    "type": "protocol_error",
                    "code": "TURN_SETUP_FAILED",
                    "message": get_friendly_error_message(error),
                }
        finally:
            renewal_stop.set()
            # A summary still pending at turn end has no live turn to decorate;
            # cancel its task. The chained future propagates the cancel to the
            # asyncio task, stopping the delivery await; an in-flight provider
            # call runs out its own timeout in a thread, result discarded.
            for summary_future in pending_summaries.values():
                summary_future.cancel()
            if voice_stream is not None:
                voice_stream.cancel()
            await run_in_threadpool(self.user_request_lock.release, user_id, lock_token)
            # A restart_mira request from this turn fires now, once no turn
            # is in flight: the terminal frame above is already delivered,
            # and the gauge holds the signal back while a concurrent
            # other-user turn is still streaming (mechanism owner:
            # utils/self_restart.py).
            exit_turn()
            trigger_restart_if_pending()

        # Outside the try: the lock must already be free when this frame is
        # queued; a send failure is logged only — this frame was the report.
        # terminal_frame is None only on task cancellation, which continues past here.
        if terminal_frame is not None:
            try:
                await connection.send(terminal_frame)
            except Exception:
                logger.error(
                    "Terminal frame send failed for user %s (turn %s) after lock release",
                    user_id, turn_id, exc_info=True,
                )

    def _prepare_image(self, message: MessageFrame) -> CompressedImage | None:
        if message.image is None:
            return None
        assert message.image_type is not None
        if message.image_type not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError(f"Unsupported image format: {message.image_type}")
        try:
            decoded = base64.b64decode(message.image, validate=True)
        except binascii.Error as error:
            raise ValueError(f"Invalid base64 image: {error}") from error
        if len(decoded) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
            raise ValueError(f"Image exceeds maximum size of {MAX_IMAGE_SIZE_MB}MB")
        try:
            return compress_image(decoded, message.image_type)
        except ValueError as error:
            raise ValueError(f"Image compression failed: {error}") from error

    def _prepare_document(self, message: MessageFrame) -> ProcessedDocument | None:
        if message.document is None:
            return None
        assert message.document_type is not None
        if message.document_type not in SUPPORTED_DOCUMENT_FORMATS:
            raise ValueError(
                "Unsupported document format. Supported: "
                + ", ".join(sorted(SUPPORTED_DOCUMENT_FORMATS))
            )
        try:
            decoded = base64.b64decode(message.document, validate=True)
        except binascii.Error as error:
            raise ValueError(f"Invalid base64 document: {error}") from error
        if len(decoded) > MAX_DOCUMENT_SIZE_MB * 1024 * 1024:
            raise ValueError(f"Document exceeds maximum size of {MAX_DOCUMENT_SIZE_MB}MB")
        return process_document(
            decoded,
            message.document_type,
            filename=f"document.{message.document_type.split('/')[-1]}",
        )

    @staticmethod
    def _server_frame_for_event(
        event: dict[str, object],
        turn_id: UUID,
        segment_id: UUID,
    ) -> dict[str, object] | None:
        """Translate one orchestrator stream event into a server frame.

        Forwards reasoning-stream, invalid-tool-call, and context-reset
        events in addition to the text and tool-event deltas — dropping any of
        these would lose the
        reasoning stream or the malformed-call signal.
        """
        event_type = event.get("type")
        if event_type == "text":
            return {
                "type": "assistant_delta",
                "turn_id": turn_id,
                "segment_id": segment_id,
                "entry_id": event["entry_id"],
                "content": event.get("content", ""),
            }
        if event_type == "thinking":
            return {
                "type": "thinking",
                "turn_id": turn_id,
                "segment_id": segment_id,
                "content": event.get("content", ""),
            }
        if event_type == "tool_event":
            frame: dict[str, object] = {
                "type": "tool",
                "turn_id": turn_id,
                "segment_id": segment_id,
                "event": event["event"],
                "tool_name": event["tool_name"],
                "tool_id": event["tool_id"],
            }
            for field_name in ("arguments", "result", "is_error"):
                if field_name in event:
                    frame[field_name] = event[field_name]
            return frame
        if event_type == "context_reset":
            return {
                "type": "context_reset",
                "turn_id": turn_id,
                "segment_id": segment_id,
            }
        if event_type == "model_error":
            return {
                "type": "model_error",
                "turn_id": turn_id,
                "segment_id": segment_id,
                "message": (
                    "The AI model made an invalid tool call. Attempting to recover..."
                ),
            }
        if event_type == "provider_notice":
            # Transient retry/fallback status from the provider boundary;
            # never persisted, rendered once by clients that know the type.
            return {
                "type": "provider_notice",
                "turn_id": turn_id,
                "segment_id": segment_id,
                "message": event.get("message", ""),
                "attempt": event.get("attempt", 0),
                "retry_in_seconds": event.get("retry_in_seconds", 0),
                "using_fallback": bool(event.get("using_fallback", False)),
            }
        return None

    def _process_with_orchestrator(
        self,
        continuum: Continuum,
        content: str,
        compressed: CompressedImage | None,
        processed_document: ProcessedDocument | None,
        stream_callback: Callable[[dict[str, object]], None],
        segment_turn_number: int,
        message_id: UUID,
        turn_id: UUID,
    ) -> dict[str, Any]:
        inference_content: str | list[ContentBlock]
        storage_content: str | list[ContentBlock] | None = None
        if compressed is not None:
            # Inference tier (1200px) for this call, storage tier (512px WebP)
            # for the durable row and every later turn.
            inference_content = [
                {"type": "text", "text": content},
                {"type": "image", "media_type": compressed.inference_media_type, "data": compressed.inference_base64},
            ]
            storage_content = [
                {"type": "text", "text": content},
                {"type": "image", "media_type": compressed.storage_media_type, "data": compressed.storage_base64},
            ]
        elif processed_document is not None:
            document_block: ContentBlock = {
                "type": "text",
                "text": f"[Document: {processed_document.media_type}]\n{processed_document.data}",
            }
            inference_content = [{"type": "text", "text": content}, document_block]
            storage_content = [{"type": "text", "text": content}, document_block]
        else:
            inference_content = content

        unit_of_work = self.continuum_pool.begin_work(continuum)
        try:
            continuum, response_text, metadata = self.orchestrator.process_message(
                continuum,
                inference_content,
                app_config.system_prompt,
                stream=True,
                stream_callback=stream_callback,
                unit_of_work=unit_of_work,
                storage_content=storage_content,
                segment_turn_number=segment_turn_number,
                message_id=message_id,
                turn_id=turn_id,
            )
        except Exception:
            # A failure after acceptance must still commit what the user was told
            # was received: commit the staged rows, then let the exception propagate.
            if unit_of_work.pending_messages:
                unit_of_work.commit()
            raise
        unit_of_work.commit()
        return {"continuum": continuum, "response": response_text, "metadata": metadata}

    def _get_user_continuum(self) -> Continuum:
        return self.continuum_pool.get_or_create()


def _validation_message(error: PydanticValidationError) -> str:
    first = error.errors(include_url=False)[0]
    location = ".".join(str(part) for part in first["loc"] if part not in {"auth", "message", "halt", "ping"})
    return f"Invalid {location or 'frame'}: {first['msg']}"


@router.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket) -> None:
    """Accept one connection and run its reader, writer, and dispatcher.

    Protocol (all frames reject unknown fields):

    * client ``{type:"auth", token?}`` -> ``{type:"auth_success", user_id}``
    * client ``{type:"message", message_id, content, include_thinking?, image?,
      image_type?, document?, document_type?}`` -> ``turn_started``, then
      ``assistant_delta`` / ``thinking`` / ``tool`` / ``model_error`` /
      ``provider_notice`` / ``context_reset``, then
      exactly one of ``turn_complete`` / ``turn_stopped`` / ``turn_error``
    * client ``{type:"halt", turn_id}`` -> the active turn ends in ``turn_stopped``
    * client ``{type:"ping"}`` -> ``{type:"pong"}``
    """
    global _main_event_loop
    _main_event_loop = asyncio.get_running_loop()
    await websocket.accept()
    connection_id = str(uuid4())
    connection = ChatConnection(websocket)
    _active_connections[connection_id] = connection
    connection.start()
    try:
        await WebSocketChatHandler().handle_connection(connection)
    finally:
        _active_connections.pop(connection_id, None)
        await connection.close()
