"""Local speech-to-text service powered by faster-whisper."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path

import av
import numpy as np
from faster_whisper import WhisperModel
from pydantic import BaseModel

from app.schema_loader import STTConfig


class TranscriptionError(RuntimeError):
    """Raised when audio cannot be decoded or transcribed."""


class TranscriptionResult(BaseModel):
    """Output of a single-pass speech-to-text run."""

    transcript: str
    language: str | None = None
    model: str = ""
    duration_seconds: float = 0.0
    stt_time_ms: int = 0


_UNSET = object()


class Transcriber:
    """Thread-safe lazy wrapper around faster-whisper's WhisperModel."""

    def __init__(self, config: STTConfig) -> None:
        self.config = config
        self._model: WhisperModel | None = None
        self._loaded_model_name: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def active_model(self) -> str:
        return self._loaded_model_name or self.config.model

    def _get_model(self, model_name: str | None = None) -> WhisperModel:
        target = (model_name or self.config.model).strip()
        if self._model is None or self._loaded_model_name != target:
            with self._lock:
                if self._model is None or self._loaded_model_name != target:
                    self._model = WhisperModel(
                        target,
                        device=self.config.device,
                        compute_type=self.config.compute_type,
                    )
                    self._loaded_model_name = target
        return self._model

    @staticmethod
    def build_initial_prompt(vocabulary_hints: list[str]) -> str | None:
        if not vocabulary_hints:
            return None
        joined = ", ".join(hint.strip() for hint in vocabulary_hints if hint and hint.strip())
        if not joined:
            return None
        return f"Support call conversation mentioning: {joined}."

    @staticmethod
    def build_hotwords(vocabulary_hints: list[str]) -> str | None:
        if not vocabulary_hints:
            return None
        cleaned = [hint.strip() for hint in vocabulary_hints if hint and hint.strip()]
        if not cleaned:
            return None
        return ", ".join(cleaned)

    @staticmethod
    def _decode_audio(audio_path: str, sampling_rate: int = 16000) -> np.ndarray:
        """Decode any container/codec via PyAV into 16 kHz mono float32 PCM."""
        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=sampling_rate,
        )
        chunks: list[np.ndarray] = []
        with av.open(audio_path, mode="r") as container:
            if not container.streams.audio:
                raise TranscriptionError("No audio stream found in the uploaded file.")
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            # Flush any buffered samples in the resampler.
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))

        if not chunks:
            return np.zeros(0, dtype=np.float32)
        pcm_s16 = np.concatenate(chunks).astype(np.int16, copy=False)
        return pcm_s16.astype(np.float32) / 32768.0

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "recording.webm",
        vocabulary_hints: list[str] | None = None,
        model_name: str | None = None,
        language: str | None | object = _UNSET,
    ) -> TranscriptionResult:
        """Write uploaded audio bytes to a temporary file, transcribe, and clean up."""
        if not audio_bytes:
            raise ValueError("Audio payload is empty.")

        suffix = Path(filename or "recording.webm").suffix.lower() or ".webm"
        tmp_path: str | None = None
        target_model = (model_name or self.config.model).strip()

        if language is _UNSET:
            target_language: str | None = self.config.language
        elif language is None:
            target_language = None
        else:
            lang_str = str(language).strip()
            target_language = None if lang_str.lower() in {"", "auto"} else lang_str

        try:
            # Close handle immediately before passing path to PyAV on Windows.
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            started = time.perf_counter()
            audio_array = self._decode_audio(tmp_path, sampling_rate=16000)
            model = self._get_model(target_model)
            hints = vocabulary_hints or []
            initial_prompt = self.build_initial_prompt(hints)
            hotwords = self.build_hotwords(hints)

            segments, info = model.transcribe(
                audio_array,
                language=target_language,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                vad_filter=self.config.vad_filter,
                beam_size=5,
            )
            text_parts = [segment.text.strip() for segment in segments if segment.text and segment.text.strip()]
            transcript = " ".join(text_parts).strip()
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            return TranscriptionResult(
                transcript=transcript,
                language=getattr(info, "language", target_language),
                model=target_model,
                duration_seconds=round(float(getattr(info, "duration", 0.0) or 0.0), 2),
                stt_time_ms=elapsed_ms,
            )
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise TranscriptionError(f"Failed to transcribe audio: {exc}") from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
