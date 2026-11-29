"""
Experimental voice endpoints for the /voicemode page: STT and TTS only.

The turn itself is not reimplemented here — the browser calls the existing
`POST /v1/api/chat` between the two calls this module serves, so MIRA's whole
turn pipeline (trinkets, memory, tool loop, turn lock, persistence) applies
unchanged. Both handlers are deliberately sync `def` so blocking
faster-whisper/Kokoro inference runs on Starlette's threadpool and never
blocks the WebSocket event loop.

Audio crosses the wire as base64 inside the JSON envelope in both directions,
because the browser client's one HTTP path is JSON-only. faster-whisper and
kokoro are optional packages (see utils/voice_service.py); when either is
absent the matching endpoint answers 503 with the install command.
"""
import base64
import binascii
import logging
import os
import tempfile

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from auth.api import get_current_user
from auth.types import SessionData, APITokenContext
from utils.user_context import set_current_user_id
from utils import voice_service
from utils.voice_service import VoiceUnavailableError

from .base import APIError, PropagatingHandler, ValidationError

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_AUDIO_BYTES = 10 * 1024 * 1024
# Bounds request duration, not correctness: Kokoro's pipeline chunks English
# internally at ~510 phonemes, so any text under this cap yields complete audio.
# Matches MAX_TEXT_MESSAGE_LENGTH in chat.py — a model whose input is capped
# there cannot emit a longer reply.
MAX_SYNTHESIZE_CHARS = 20000
# faster-whisper decodes through PyAV, which probes content rather than trusting
# the suffix; the suffix only names the temp file, so anything else is rejected.
AUDIO_SUFFIXES = {"webm", "ogg", "mp4", "m4a", "wav", "mp3", "mpeg", "flac"}


class TranscribeRequest(BaseModel):
    audio: str = Field(..., description="Base64-encoded audio (no data: prefix)")
    audio_type: str = Field(..., description="MIME type, e.g. audio/webm")


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Reply text to speak")


def _suffix_for(audio_type: str) -> str:
    base = (audio_type or "").split(";")[0].strip().lower()
    parts = base.split("/")
    if len(parts) != 2 or parts[0] != "audio" or parts[1] not in AUDIO_SUFFIXES:
        raise ValidationError(
            f"Unsupported audio type {audio_type!r}. Supported: audio/{', audio/'.join(sorted(AUDIO_SUFFIXES))}"
        )
    return f".{parts[1]}"


def _voice_unavailable(error: VoiceUnavailableError) -> APIError:
    return APIError("SERVICE_UNAVAILABLE", str(error), {"service": "voice"})


class TranscribeHandler(PropagatingHandler):
    def process_request(self, *, user_id: str, audio: str, audio_type: str) -> dict:
        set_current_user_id(user_id)
        try:
            decoded = base64.b64decode(audio, validate=True)
        except (binascii.Error, ValueError) as e:
            raise ValidationError(f"Invalid base64 audio: {e}")
        if not decoded:
            raise ValidationError("Audio payload is empty")
        if len(decoded) > MAX_AUDIO_BYTES:
            raise ValidationError(f"Audio exceeds maximum size of {MAX_AUDIO_BYTES // (1024 * 1024)}MB")
        suffix = _suffix_for(audio_type)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(decoded)
                tmp_path = tmp.name
            try:
                text = voice_service.transcribe_audio(tmp_path)
            except VoiceUnavailableError as e:
                raise _voice_unavailable(e)
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.warning("Could not delete temporary audio file %s", tmp_path)
        return {"text": text}


class SynthesizeHandler(PropagatingHandler):
    def process_request(self, *, user_id: str, text: str) -> dict:
        set_current_user_id(user_id)
        if len(text) > MAX_SYNTHESIZE_CHARS:
            raise ValidationError(f"Text exceeds maximum length of {MAX_SYNTHESIZE_CHARS} characters")
        try:
            wav_bytes = voice_service.synthesize_speech(text)
        except VoiceUnavailableError as e:
            raise _voice_unavailable(e)
        return {
            "audio": base64.b64encode(wav_bytes).decode("ascii"),
            "audio_type": "audio/wav",
            "sample_rate": voice_service.KOKORO_SAMPLE_RATE,
        }


@router.post("/voice/transcribe")
def transcribe_endpoint(
    request: TranscribeRequest,
    current_user: SessionData | APITokenContext = Depends(get_current_user),
):
    """Deliberately sync (not async def) so Starlette runs it in a threadpool
    instead of blocking the event loop during faster-whisper inference."""
    handler = TranscribeHandler()
    response = handler.handle_request(
        user_id=current_user.user_id,
        audio=request.audio,
        audio_type=request.audio_type,
    )
    return response.to_dict()


@router.post("/voice/synthesize")
def synthesize_endpoint(
    request: SynthesizeRequest,
    current_user: SessionData | APITokenContext = Depends(get_current_user),
):
    """Deliberately sync (not async def) so Starlette runs it in a threadpool
    instead of blocking the event loop during Kokoro inference."""
    handler = SynthesizeHandler()
    response = handler.handle_request(
        user_id=current_user.user_id,
        text=request.text,
    )
    return response.to_dict()
