"""
Streaming HTTP voice turn: ``POST /v1/api/voice/stream``.

watchOS refuses WebSockets outside an audio-streaming session (Apple TN3135:
``URLSessionWebSocketTask`` is low-level networking there; plain URLSession
HTTP is not), so the Charm watch and phone clients carry each spoken utterance
as one HTTP request and read the turn back as NDJSON — one server frame per
line, the same frames, validated by the same models, that the WebSocket
transport emits (``turn_started``, ``assistant_delta``, ``tool``, ``screen``,
``audio_delta``, then exactly one of ``turn_complete`` / ``turn_stopped`` /
``turn_error`` / ``protocol_error``).

The turn is not reimplemented. The request drives
``WebSocketChatHandler.process_turn`` through a queue-backed connection — that
method reaches its transport only through ``connection.send(frame)`` — so the
turn lock, transcription, streamed TTS, screen sink, commit-on-failure and the
restart duty are identical on both transports.

Halting is explicit: ``POST /v1/api/voice/halt {message_id}`` fires the
turn's cancel event with reason ``halt`` — the HTTP twin of the WebSocket
``HaltFrame``. A client interrupting a reply calls it and then drops its
request. Closing the request alone is only a fallback: the two
``BaseHTTPMiddleware`` layers (security headers, perf) hold ``http.disconnect``
back from a streaming response and Hypercorn discards writes to a closed
socket, so a bare disconnect was measured taking ~20 s to reach the turn
against ~5 s for an explicit halt. Either way the turn task keeps running on
the loop until it has wound down and released the per-user lock. While the
turn produces nothing (model thinking), a ``pong`` line is written every
``KEEPALIVE_SECONDS`` so idle-timeout middleboxes on cellular paths see
traffic.

Async route, by the cns/api rule's own terms: it only awaits and schedules —
every blocking step of the turn already runs on the threadpool inside
``process_turn``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import Field

from auth.api import get_current_user
from auth.types import APITokenContext, SessionData
from utils.user_context import (
    set_cancel_event,
    set_cancel_reason,
    set_current_user_data,
    set_current_user_id,
    signal_cancel,
)

from .websocket_chat import (
    MessageFrame,
    ProtocolModel,
    WebSocketChatHandler,
    validate_server_frame,
)

logger = logging.getLogger(__name__)
router = APIRouter()

KEEPALIVE_SECONDS = 2.0
_TERMINAL_FRAMES = frozenset({"turn_complete", "turn_stopped", "turn_error", "protocol_error"})
_KEEPALIVE_LINE = b'{"type":"pong"}\n'

# Turn tasks outlive their response when the client disconnects; holding them
# here keeps the event loop's weak task reference from letting one be
# collected mid-turn.
_inflight_turns: set[asyncio.Task[None]] = set()

# (user_id, message_id) -> the turn's cancel signal, for /voice/halt. Keyed by
# user so one account can never halt another's turn.
_halt_signals: dict[tuple[str, UUID], threading.Event] = {}


class VoiceStreamRequest(ProtocolModel):
    """One spoken utterance. Mirrors MessageFrame's audio shape."""

    message_id: UUID
    audio: str = Field(min_length=1)
    audio_type: str = Field(min_length=1)


class VoiceHaltRequest(ProtocolModel):
    """Halt the in-flight voice turn started by this message."""

    message_id: UUID


class _QueueConnection:
    """Stand-in for ChatConnection: process_turn only ever calls send()."""

    def __init__(self) -> None:
        self.frames: asyncio.Queue[ProtocolModel] = asyncio.Queue()

    async def send(self, frame: object) -> None:
        self.frames.put_nowait(validate_server_frame(frame))


@router.post("/voice/stream")
async def voice_stream_endpoint(
    request: VoiceStreamRequest,
    current_user: SessionData | APITokenContext = Depends(get_current_user),
) -> StreamingResponse:
    message = MessageFrame(
        type="message",
        message_id=request.message_id,
        audio=request.audio,
        audio_type=request.audio_type,
    )
    user_id = current_user.user_id
    # The turn task copies this context at creation, so identity and the
    # cancel signal ride into every threadpool hop of process_turn.
    set_current_user_id(user_id)
    set_current_user_data(current_user.model_dump())
    cancel_event = threading.Event()
    set_cancel_event(cancel_event)
    set_cancel_reason("halt")

    connection = _QueueConnection()
    turn = asyncio.create_task(
        WebSocketChatHandler().process_turn(connection, user_id, message, uuid4(), cancel_event)
    )
    _inflight_turns.add(turn)
    turn.add_done_callback(_inflight_turns.discard)
    halt_key = (user_id, request.message_id)
    _halt_signals[halt_key] = cancel_event
    turn.add_done_callback(lambda _done: _halt_signals.pop(halt_key, None))

    async def frames() -> AsyncIterator[bytes]:
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(connection.frames.get(), KEEPALIVE_SECONDS)
                except asyncio.TimeoutError:
                    if turn.done() and connection.frames.empty():
                        # process_turn only ends without a terminal frame when
                        # its task was cancelled; there is nothing left to say.
                        return
                    yield _KEEPALIVE_LINE
                    continue
                payload = frame.model_dump(mode="json", exclude_none=True)
                yield (json.dumps(payload, separators=(",", ":")) + "\n").encode()
                if payload["type"] in _TERMINAL_FRAMES:
                    return
        finally:
            if not turn.done():
                # Client went away mid-turn (or the server is tearing the
                # response down): stop the turn so its lock frees promptly.
                signal_cancel(cancel_event, "disconnect")
                logger.info("Voice stream for user %s closed mid-turn; turn halted", user_id)

    return StreamingResponse(
        frames(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/voice/halt")
async def voice_halt_endpoint(
    request: VoiceHaltRequest,
    current_user: SessionData | APITokenContext = Depends(get_current_user),
) -> dict[str, object]:
    """Stop the caller's in-flight voice turn. Idempotent: a turn that already
    ended (or never started) reports ``halted: false`` rather than an error, so
    a client can fire this on every interrupt without tracking turn state."""
    cancel_event = _halt_signals.get((current_user.user_id, request.message_id))
    if cancel_event is None or cancel_event.is_set():
        return {"success": True, "data": {"halted": False}}
    signal_cancel(cancel_event, "halt")
    return {"success": True, "data": {"halted": True}}
