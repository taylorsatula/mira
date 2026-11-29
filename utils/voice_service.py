"""
Voice models for the experimental /voicemode page: faster-whisper STT and
Kokoro TTS, loaded lazily on first use.

Both packages are optional and deliberately absent from requirements.txt
(Kokoro pulls torch). Install on demand:

    pip install faster-whisper kokoro

Boot never imports either package. A missing package raises
VoiceUnavailableError, which cns/api/voice.py turns into a 503 naming the
install command — the failure is reported, never silently degraded.
"""
import io
import logging
import re
import threading
import wave

import numpy as np

logger = logging.getLogger(__name__)

WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
KOKORO_LANG_CODE = "a"
KOKORO_VOICE = "af_heart"
KOKORO_SAMPLE_RATE = 24000

_whisper_model = None
_whisper_lock = threading.Lock()
_kokoro_pipeline = None
_kokoro_lock = threading.Lock()


class VoiceUnavailableError(RuntimeError):
    """An optional voice dependency is not installed."""


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as e:
                    raise VoiceUnavailableError(
                        "faster-whisper is not installed. Install it with: pip install faster-whisper"
                    ) from e
                logger.info("Loading faster-whisper model %r (first use)", WHISPER_MODEL)
                _whisper_model = WhisperModel(
                    WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE
                )
    return _whisper_model


def get_kokoro_pipeline():
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        with _kokoro_lock:
            if _kokoro_pipeline is None:
                try:
                    from kokoro import KPipeline
                except ImportError as e:
                    raise VoiceUnavailableError(
                        "kokoro is not installed. Install it with: pip install kokoro"
                    ) from e
                logger.info("Loading Kokoro pipeline (first use)")
                _kokoro_pipeline = KPipeline(lang_code=KOKORO_LANG_CODE)
    return _kokoro_pipeline


def transcribe_audio(audio_path: str) -> str:
    model = get_whisper_model()
    segments, _info = model.transcribe(audio_path, beam_size=5)
    return " ".join(segment.text.strip() for segment in segments).strip()


def speakable_text(text: str) -> str:
    """Reduce markdown to what Kokoro can speak without reading syntax aloud."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def synthesize_speech(text: str) -> bytes:
    pipeline = get_kokoro_pipeline()
    spoken = speakable_text(text) or text
    chunks = []
    for _graphemes, _phonemes, audio in pipeline(spoken, voice=KOKORO_VOICE):
        chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
    if not chunks:
        raise RuntimeError("Kokoro produced no audio for the given text")
    samples = np.concatenate(chunks)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(KOKORO_SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()
