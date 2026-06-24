"""Streamlit-native UI for the Engzly chatbot.

Regular Streamlit chat widgets, sidebar controls, faster-whisper STT
(server-side), pyttsx3 TTS with autoplay, and the EngzlyChatbot brain.

Run:
    python -m streamlit run app_streamlit.py

The Atlas component UI lives in app.py — `python -m streamlit run app.py`.
Both share the chatbot/ package and data/engzly_kb.json.
"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import streamlit as st

from chatbot import EngzlyChatbot
from chatbot.stt import WhisperSTT
from chatbot.tts import Pyttsx3TTS


KB_PATH = Path(__file__).parent / "data" / "engzly_kb.json"


st.set_page_config(
    page_title="Engzly Assistant",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>
.block-container { padding-top: 1.6rem; padding-bottom: 6rem; max-width: 920px; }
.ec-header {
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 50%, #2563eb 100%);
  color: white; padding: 1.2rem 1.4rem; border-radius: 14px;
  margin-bottom: 1rem; box-shadow: 0 6px 20px rgba(37, 99, 235, 0.18);
}
.ec-header h1 { margin: 0; font-size: 1.55rem; }
.ec-header p  { margin: 0.3rem 0 0; opacity: 0.92; font-size: 0.95rem; }
.ec-status { display:flex; gap:0.5rem; flex-wrap:wrap; margin-top:0.7rem; }
.ec-pill {
  background: rgba(255,255,255,0.15); padding: 0.2rem 0.65rem;
  border-radius: 999px; font-size: 0.78rem; font-weight: 500;
}
.ec-pill.green { background: rgba(34,197,94,0.30); }
.ec-pill.amber { background: rgba(245,158,11,0.30); }
.ec-pill.red   { background: rgba(239, 68, 68, 0.32); }
.stChatMessage { border-radius: 14px; }
.ec-meta { font-size: 0.75rem; color: #64748b; margin-top: 0.25rem; }
section[data-testid="stSidebar"] .stToggle { padding-bottom: 0.4rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --- session state -----------------------------------------------------------

def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "use_llm" not in st.session_state:
        st.session_state.use_llm = False
    if "speak" not in st.session_state:
        st.session_state.speak = False
    if "processed_audio" not in st.session_state:
        st.session_state.processed_audio = set()


@st.cache_resource(show_spinner=False)
def load_bot(use_llm: bool) -> EngzlyChatbot:
    return EngzlyChatbot(kb_path=KB_PATH, use_llm=use_llm)


@st.cache_resource(show_spinner=False)
def load_stt() -> WhisperSTT:
    return WhisperSTT(model_size="base", device="auto", compute_type="int8")


@st.cache_resource(show_spinner=False)
def load_tts() -> Pyttsx3TTS:
    return Pyttsx3TTS(rate=175, volume=1.0)


def autoplay_audio(wav_bytes: bytes) -> None:
    b64 = base64.b64encode(wav_bytes).decode()
    st.markdown(
        f'<audio autoplay style="display:none"><source src="data:audio/wav;base64,{b64}" type="audio/wav"></audio>',
        unsafe_allow_html=True,
    )


# --- sidebar -----------------------------------------------------------------

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        st.session_state.use_llm = st.toggle(
            "Enable local LLM",
            value=st.session_state.use_llm,
            help="Uses Qwen2.5-1.5B-Instruct locally (~3 GB download on first use). "
                 "Turn off for instant retrieval-only answers.",
        )
        st.session_state.speak = st.toggle(
            "Speak replies (TTS)",
            value=st.session_state.speak,
            help="Synthesize assistant replies to audio using pyttsx3.",
        )
        st.markdown("---")
        st.markdown("**Topics I can help with:**")
        st.markdown(
            "- Posting & managing tasks\n"
            "- Finding & matching helpers\n"
            "- Payments & escrow\n"
            "- Real-time tracking\n"
            "- Ratings & reviews\n"
            "- Disputes & resolutions\n"
            "- Account & verification"
        )
        st.markdown("---")
        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.processed_audio = set()
            st.rerun()


# --- header ------------------------------------------------------------------

def render_header(bot: EngzlyChatbot) -> None:
    llm_pill = (
        '<span class="ec-pill green">LLM on</span>'
        if bot.llm is not None
        else '<span class="ec-pill amber">Retrieval only</span>'
    )
    topics = bot.kb.topics()
    topics_pill = f'<span class="ec-pill">{len(topics)} topics · {len(bot.kb.entries)} Q&amp;As</span>'
    st.markdown(
        f"""
        <div class="ec-header">
          <h1>🤝 Engzly Assistant</h1>
          <p>Ask me anything about the Engzly platform — tasks, payments, helpers, tracking, and more.</p>
          <div class="ec-status">{llm_pill}{topics_pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- main --------------------------------------------------------------------

def main() -> None:
    init_state()
    render_sidebar()
    bot = load_bot(st.session_state.use_llm)
    render_header(bot)

    # Render existing conversation.
    for msg in st.session_state.messages:
        avatar = "🤝" if msg["role"] == "assistant" else "👤"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            meta = []
            if msg.get("time"):
                meta.append(msg["time"])
            if msg.get("engine"):
                meta.append(f"engine: {msg['engine']}")
            if msg.get("score") is not None:
                meta.append(f"score: {msg['score']:.2f}")
            if meta:
                st.markdown(f'<div class="ec-meta">{" · ".join(meta)}</div>', unsafe_allow_html=True)

    # Voice input.
    with st.expander("🎙️ Voice input", expanded=False):
        audio_bytes = st.audio_input("Record your question")
        if audio_bytes is not None:
            audio_hash = hashlib.md5(audio_bytes.getvalue()).hexdigest()
            if audio_hash not in st.session_state.processed_audio:
                st.session_state.processed_audio.add(audio_hash)
                stt = load_stt()
                with st.spinner("Transcribing…"):
                    transcript = stt.transcribe_bytes(audio_bytes.getvalue(), language="en")
                if transcript:
                    st.info(f"Heard: *{transcript}*")
                    _process_message(transcript, bot, via_voice=True)

    # Text input.
    if prompt := st.chat_input("Ask about tasks, payments, helpers, tracking…"):
        _process_message(prompt, bot, via_voice=False)


def _process_message(user_text: str, bot: EngzlyChatbot, via_voice: bool = False) -> None:
    from datetime import datetime

    def _now():
        return datetime.now().strftime("%I:%M %p").lstrip("0")

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_text)
    st.session_state.messages.append({
        "role": "user",
        "content": user_text,
        "time": _now(),
    })

    with st.chat_message("assistant", avatar="🤝"):
        with st.spinner("Thinking…"):
            result = bot.respond(user_text)
        reply = result.get("reply", "")
        st.markdown(reply)
        meta = [_now()]
        if result.get("engine"):
            meta.append(f"engine: {result['engine']}")
        if result.get("score") is not None:
            meta.append(f"score: {result['score']:.2f}")
        st.markdown(f'<div class="ec-meta">{" · ".join(meta)}</div>', unsafe_allow_html=True)

        if st.session_state.speak and reply:
            tts = load_tts()
            wav = tts.synthesize(reply)
            if wav:
                autoplay_audio(wav)

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "time": _now(),
        "engine": result.get("engine"),
        "score": result.get("score"),
    })


if __name__ == "__main__":
    main()