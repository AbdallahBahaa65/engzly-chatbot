"""Streamlit shell hosting the Engzly chatbot React component.

This file is the only Python that changes between design steps. It:
  1. Declares the Atlas component (a static frontend/ directory).
  2. Tracks conversation messages in st.session_state.
  3. On each rerun, hands the message list to the component as `args`.
  4. Reads any `pending_message` the component sent back, calls the
     EngzlyChatbot, appends both turns, marks the new bot message as
     `fresh` so the component animates it.

The chatbot package (chatbot/) is NOT modified beyond renaming.
We treat it as a black box exposing EngzlyChatbot.respond(text) -> {"reply": str, ...}.

Run:
    python -m streamlit run app.py
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from chatbot import EngzlyChatbot


KB_PATH = Path(__file__).parent / "data" / "engzly_kb.json"
FRONTEND_DIR = Path(__file__).parent / "frontend"


st.set_page_config(
    page_title="Engzly Assistant",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Strip Streamlit chrome — the component fills the viewport.
st.markdown(
    """
    <style>
      header[data-testid="stHeader"] { display: none; }
      [data-testid="stAppViewContainer"] > .main { padding: 0 !important; }
      .block-container { padding: 0 !important; max-width: 100% !important; }
      [data-testid="stToolbar"] { display: none; }
      iframe { border: none !important; width: 100% !important; }
      [data-testid="stDecoration"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- component declaration ---------------------------------------------------

_engzly_component = components.declare_component(
    "engzly",
    path=str(FRONTEND_DIR),
)


def engzly(args: dict, key: str = "engzly"):
    """Render the Engzly chatbot component. Returns whatever the iframe last sent back."""
    return _engzly_component(args=args, key=key, default=None)


# --- session state -----------------------------------------------------------

def _now() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "fresh_id" not in st.session_state:
        st.session_state.fresh_id = None
    if "last_nonce" not in st.session_state:
        st.session_state.last_nonce = None
    if "processing" not in st.session_state:
        st.session_state.processing = False


@st.cache_resource(show_spinner=False)
def load_bot() -> EngzlyChatbot:
    # use_llm=False keeps replies fast for the design build; flip to True later.
    return EngzlyChatbot(kb_path=KB_PATH, use_llm=False)


# --- main loop ---------------------------------------------------------------

def main() -> None:
    init_state()
    bot = load_bot()

    args = {
        "messages": st.session_state.messages,
        "processing": st.session_state.processing,
        "fresh_id": st.session_state.fresh_id,
    }
    incoming = engzly(args=args)

    if isinstance(incoming, dict):
        nonce = incoming.get("nonce")
        if nonce is not None and nonce != st.session_state.last_nonce:
            st.session_state.last_nonce = nonce

            if incoming.get("command") == "clear":
                st.session_state.messages = []
                st.session_state.fresh_id = None
                bot.reset()
                st.rerun()

            user_text = (incoming.get("pending_message") or "").strip()
            if user_text:
                via_voice = bool(incoming.get("viaVoice"))
                user_id = f"u_{uuid.uuid4().hex[:8]}"
                st.session_state.messages.append({
                    "id": user_id,
                    "role": "user",
                    "content": user_text,
                    "time": _now(),
                    "viaVoice": via_voice,
                })
                st.session_state.processing = True
                st.session_state.fresh_id = None
                t0 = time.time()
                result = bot.respond(user_text)
                _ = time.time() - t0
                bot_id = f"a_{uuid.uuid4().hex[:8]}"
                st.session_state.messages.append({
                    "id": bot_id,
                    "role": "bot",
                    "content": result.get("reply", ""),
                    "time": _now(),
                    "viaVoice": via_voice,
                    "kind": result.get("kind"),
                })
                st.session_state.fresh_id = bot_id
                st.session_state.processing = False
                st.rerun()


if __name__ == "__main__":
    main()