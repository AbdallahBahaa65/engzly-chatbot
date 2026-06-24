"""
Engzly Chatbot — FastAPI
========================
Endpoints:
    POST   /chat                    <- رسالة نصية، رد نصي
    POST   /chat/voice              <- صوت، رد نصي + صوت
    POST   /chat/{session_id}/reset <- ريسيت المحادثة
    DELETE /chat/{session_id}       <- مسح السيشن
    GET    /topics                  <- التوبيكس في الـ KB
    GET    /health                  <- حالة السيرفر
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chatbot.chatbot import EngzlyChatbot
from chatbot.stt import WhisperSTT
from chatbot.tts import Pyttsx3TTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Engzly Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

KB_PATH = Path(__file__).parent / "data" / "engzly_kb.json"

_stt: WhisperSTT | None = None
_tts: Pyttsx3TTS | None = None


def get_stt() -> WhisperSTT:
    global _stt
    if _stt is None:
        _stt = WhisperSTT(model_size="base", device="auto", compute_type="int8")
    return _stt


def get_tts() -> Pyttsx3TTS:
    global _tts
    if _tts is None:
        _tts = Pyttsx3TTS(rate=175, volume=1.0)
    return _tts


sessions: dict[str, EngzlyChatbot] = {}


def get_session(session_id: str) -> EngzlyChatbot:
    if session_id not in sessions:
        sessions[session_id] = EngzlyChatbot(kb_path=KB_PATH, use_llm=False)
    return sessions[session_id]


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    kind: str
    session_id: str


class VoiceResponse(BaseModel):
    transcript: str
    reply: str
    kind: str
    session_id: str
    audio_base64: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/topics")
def get_topics():
    try:
        bot = get_session("__system__")
        return {
            "topics": bot.kb.topics(),
            "total_entries": len(bot.kb.entries),
        }
    except Exception as e:
        logger.error(f"Error fetching topics: {e}")
        raise HTTPException(status_code=500, detail="Could not read Knowledge Base.")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    bot = get_session(req.session_id)
    result = bot.respond(req.message)

    return ChatResponse(
        reply=result.get("reply", ""),
        kind=result.get("kind", "answer"),
        session_id=req.session_id,
    )


@app.post("/chat/voice", response_model=VoiceResponse)
async def chat_voice(
    audio: UploadFile = File(...),
    session_id: str = Form(default="default"),
    speak_reply: str = Form(default="true"),
):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty")

    try:
        transcript = get_stt().transcribe_bytes(audio_bytes, language="en")
    except Exception as e:
        logger.error(f"STT error: {e}")
        raise HTTPException(status_code=500, detail=f"Speech recognition failed: {str(e)}")

    if not transcript or not transcript.strip():
        raise HTTPException(status_code=422, detail="Could not transcribe audio.")

    bot = get_session(session_id)
    result = bot.respond(transcript)
    reply = result.get("reply", "")

    audio_base64: str | None = None
    if speak_reply.strip().lower() in ["true", "1", "yes"]:
        try:
            wav_bytes = get_tts().synthesize(reply)
            if wav_bytes:
                audio_base64 = base64.b64encode(wav_bytes).decode("utf-8")
        except Exception as e:
            logger.error(f"TTS error: {e}")

    return VoiceResponse(
        transcript=transcript,
        reply=reply,
        kind=result.get("kind", "answer"),
        session_id=session_id,
        audio_base64=audio_base64,
    )


@app.post("/chat/{session_id}/reset")
def reset_session(session_id: str):
    bot = get_session(session_id)
    bot.reset()
    return {"status": "reset", "session_id": session_id}


@app.delete("/chat/{session_id}")
def delete_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "deleted", "session_id": session_id}