"""
Voice models for the experimental /voicemode page: faster-whisper STT and
Kokoro TTS, loaded lazily on first use.

Both packages are optional and deliberately absent from requirements.txt
(Kokoro pulls torch). Install on demand:

    pip install faster-whisper kokoro av==18.1.1

Boot never imports any of them: faster-whisper and kokoro load inside the
functions that use them, av loads inside _encode_m4a. A missing package raises
VoiceUnavailableError, which cns/api/voice.py turns into a 503 naming the
install command — the failure is reported, never silently degraded.
"""
import io
import logging
import re
import threading
from fractions import Fraction

import numpy as np

logger = logging.getLogger(__name__)

WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
KOKORO_LANG_CODE = "a"
KOKORO_VOICE = "af_heart"  # Kokoro's top-graded voice; af_bella read as wooden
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
    # language="en" skips whisper's language-detection pass (the voice pipeline is
    # English-only, KOKORO_VOICE af_bella); measured 1860->936 ms on a 3 s clip. Greedy
    # beam_size=1 and condition_on_previous_text=False suit short clips and curb silence loops.
    segments, _info = model.transcribe(
        audio_path, beam_size=1, language="en", condition_on_previous_text=False
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def speakable_text(text: str) -> str:
    """Reduce markdown to what Kokoro can speak without reading syntax aloud."""
    # Infrastructure tags (my_emotion, sent_via_audio, ...) are not speech.
    text = re.sub(r"<mira:[^>]*>.*?</mira:[^>]*>", " ", text, flags=re.DOTALL)
    text = re.sub(r"</?mira:[^>]*>", " ", text)
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def _synthesize_samples(text: str) -> np.ndarray:
    pipeline = get_kokoro_pipeline()
    spoken = speakable_text(text)
    if not spoken.strip():
        return np.zeros(0, dtype=np.float32)
    chunks = []
    for _graphemes, _phonemes, audio in pipeline(spoken, voice=KOKORO_VOICE):
        chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


def synthesize_speech(text: str) -> bytes:
    samples = _synthesize_samples(text)
    if samples.size == 0:
        return b""
    return _encode_m4a(samples)


def synthesize_speech_pcm(text: str) -> bytes:
    """Raw mono s16le PCM at KOKORO_SAMPLE_RATE for streaming playback — no container,
    so the watch schedules buffers directly without a decoder."""
    samples = _synthesize_samples(text)
    if samples.size == 0:
        return b""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    return pcm.tobytes()


def _encode_m4a(samples: np.ndarray) -> bytes:
    """AAC-encode mono float samples into an m4a container — the standardized
    reply format, matching the request side. Clients auto-detect the container
    from the bytes (AVAudioPlayer, browser Audio), so no type field is read.

    `av` is imported here rather than at module scope: it is not a
    requirements.txt dependency, and a module-level import would break the
    boot-time import chain through cns/api/voice.py into cns/api/chat.py on
    any install that never ran the voice install command.
    """
    try:
        import av
    except ImportError as error:
        raise VoiceUnavailableError(
            "m4a encoding needs the 'av' package: pip install av==18.1.1"
        ) from error

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="ipod") as container:
        stream = container.add_stream("aac", rate=KOKORO_SAMPLE_RATE)
        stream.layout = "mono"
        # The native AAC encoder consumes exactly codec frame sizes; the tail
        # chunk is zero-padded rather than dropped so the last words survive.
        frame_size = stream.codec_context.frame_size or 1024
        offset = 0
        total = len(pcm)
        while offset < total:
            chunk = pcm[offset:offset + frame_size]
            if len(chunk) < frame_size:
                chunk = np.pad(chunk, (0, frame_size - len(chunk)))
            frame = av.AudioFrame(format="s16", layout="mono", samples=frame_size)
            frame.planes[0].update(chunk.tobytes())
            frame.pts = offset
            frame.rate = KOKORO_SAMPLE_RATE
            frame.time_base = Fraction(1, KOKORO_SAMPLE_RATE)
            offset += frame_size
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buffer.getvalue()
