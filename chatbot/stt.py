"""Speech-to-text using faster-whisper.

Runs locally, offline. The model is loaded lazily on first use to keep
Streamlit cold-start light. Audio bytes from the Streamlit mic recorder
are saved to a temporary file (faster-whisper accepts a path or file).
"""
from __future__ import annotations

import os
import tempfile
from typing import BinaryIO


class WhisperSTT:
    def __init__(self, model_size: str = "base", device: str = "auto", compute_type: str = "int8") -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self.model_size,
                device=self.device if self.device != "auto" else "cpu",
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe_bytes(self, audio_bytes: bytes, language: str | None = "en") -> str:
        if not audio_bytes:
            return ""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        try:
            return self.transcribe_file(tmp_path, language=language)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def transcribe_file(self, path: str, language: str | None = "en") -> str:
        model = self._ensure_model()
        segments, _info = model.transcribe(
            path,
            language=language,
            beam_size=1,
            vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()
