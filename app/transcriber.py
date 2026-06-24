import subprocess
import tempfile
import os
from pathlib import Path

from faster_whisper import WhisperModel

SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}

_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

_model = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(_MODEL_SIZE, device=_DEVICE, compute_type=_COMPUTE_TYPE)
    return _model


def _normalize_to_wav(input_path: str) -> str:
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)

    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ar", "16000", "-ac", "1", "-f", "wav",
        tmp_path,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        os.remove(tmp_path)
        raise RuntimeError(f"ffmpeg failed to normalize audio: {proc.stderr.decode(errors='ignore')}")

    return tmp_path


def transcribe_audio(audio_path: str) -> dict:
    ext = Path(audio_path).suffix.lower()
    normalized_path = audio_path if ext == ".wav" else _normalize_to_wav(audio_path)

    try:
        model = _get_model()
        segments_iter, info = model.transcribe(
            normalized_path,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        segments = [
            {"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()}
            for seg in segments_iter
        ]

        return {
            "language": info.language,
            "duration": round(info.duration, 2),
            "segments": segments,
        }
    finally:
        if normalized_path != audio_path:
            os.remove(normalized_path)
