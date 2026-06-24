"""Text-to-speech using pyttsx3 (SAPI on Windows, NSSpeech on macOS, espeak on Linux).

pyttsx3 cannot stream audio bytes directly, so we synthesize to a temporary
WAV file and read it back. The WAV bytes are returned for Streamlit to play
with st.audio().
"""
from __future__ import annotations

import os
import tempfile
import threading


class Pyttsx3TTS:
    def __init__(self, rate: int = 175, volume: float = 1.0, voice_substr: str | None = None) -> None:
        self.rate = rate
        self.volume = volume
        self.voice_substr = voice_substr
        self._lock = threading.Lock()

    def _make_engine(self):
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        if self.voice_substr:
            for v in engine.getProperty("voices"):
                if self.voice_substr.lower() in (v.name or "").lower():
                    engine.setProperty("voice", v.id)
                    break
        return engine

    def synthesize(self, text: str) -> bytes:
        text = (text or "").strip()
        if not text:
            return b""
        # pyttsx3 engines are not safe to share across calls in some drivers;
        # build a fresh one per synthesis under a lock.
        with self._lock:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
            try:
                engine = self._make_engine()
                engine.save_to_file(text, tmp_path)
                engine.runAndWait()
                try:
                    engine.stop()
                except Exception:
                    pass
                with open(tmp_path, "rb") as f:
                    return f.read()
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
