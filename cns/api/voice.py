"""
Voice glue for the audio-carrying chat path: STT and TTS helpers only.

The watch client (and the /voicemode page) post audio to `POST /v1/api/chat`
and receive the spoken reply in the same response — one request, one turn.
This module holds the audio-specific validation and temp-file handling that
chat.py delegates to; there are no separate voice endpoints. The turn itself
is never reimplemented: chat.py transcribes before its normal flow and
synthesizes after its commit, so MIRA's whole turn pipeline (trinkets,
memory, tool loop, turn lock, persistence) applies unchanged.

Audio crosses the wire as base64 inside the JSON envelope in both directions.
faster-whisper and kokoro are optional packages (see utils/voice_service.py);
when either is absent the helper raises 503 naming the install command.
"""
import base64
import binascii
import logging
import os
import tempfile

from utils import voice_service
from utils.voice_service import VoiceUnavailableError

from .base import APIError, ValidationError

logger = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 10 * 1024 * 1024
# Bounds request duration, not correctness: Kokoro's pipeline chunks English
# internally at ~510 phonemes, so any text under this cap yields complete audio.
# Matches MAX_TEXT_MESSAGE_LENGTH in chat.py — a model whose input is capped
# there cannot emit a longer reply.
MAX_SYNTHESIZE_CHARS = 20000
# The one standardized request format: AAC-LC in an MP4-family container — the
# container the watch's AVAudioRecorder produces natively and recent browser
# MediaRecorder implementations record as "audio/mp4". Both wire spellings name
# that same container: the watch sends the bare token "m4a", the browser page
# the MIME type. No other container is accepted; a second format would mean a
# second decode path and a contract neither client exercises.
def _suffix_for(audio_type: str) -> str:
    """Validate an audio_type against the m4a standard and name the temp file.

    faster-whisper decodes through PyAV, which probes content rather than
    trusting the spelling; the suffix only names the temp file.
    """
    base = (audio_type or "").split(";")[0].strip().lower()
    token = base.split("/")[-1] if base.startswith("audio/") else base
    if token not in {"m4a", "mp4"}:
        raise ValidationError(
            f"Unsupported audio type {audio_type!r}. The request audio format is m4a (AAC-LC)."
        )
    return ".m4a"


def _voice_unavailable(error: VoiceUnavailableError) -> APIError:
    return APIError("SERVICE_UNAVAILABLE", str(error), {"service": "voice"})


def transcribe_audio_clip(audio: str, audio_type: str) -> str:
    """Decode a base64 audio clip and transcribe it; returns the spoken text.

    Raises ValidationError for bad base64, empty or oversized payloads, and
    unsupported types; APIError 503 when faster-whisper is not installed.
    The transcription may be empty — the caller decides what an empty
    utterance means to its client.
    """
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
            return voice_service.transcribe_audio(tmp_path)
        except VoiceUnavailableError as e:
            raise _voice_unavailable(e)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                logger.warning("Could not delete temporary audio file %s", tmp_path)


def synthesize_reply(text: str) -> str:
    """Synthesize a reply and return it as base64 m4a (AAC-LC — the standard
    reply format; self-describing, so clients with format auto-detection play
    it without a type field).

    Raises ValidationError when oversized; APIError 503 when kokoro is not
    installed. Never returns empty bytes — Kokoro producing nothing is a
    failure, not a silent text-only downgrade.
    """
    if len(text) > MAX_SYNTHESIZE_CHARS:
        raise ValidationError(f"Text exceeds maximum length of {MAX_SYNTHESIZE_CHARS} characters")
    try:
        wav_bytes = voice_service.synthesize_speech(text)
    except VoiceUnavailableError as e:
        raise _voice_unavailable(e)
    return base64.b64encode(wav_bytes).decode("ascii")