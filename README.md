<<<<<<< HEAD
# Engzly Assistant — AI-Powered Platform Chatbot (Local NLP)

A domain-restricted chatbot for the **Engzly** inter-city task platform, with text and voice interaction.
Everything runs locally — no LLM API keys required.

## Architecture

```
              +------------+        +---------------------------+
   user  -->  | Streamlit  |  -->   | EngzlyDomainClassifier    | -- out-of-scope --> polite refusal
              |  text /    |        | (keywords + semantic sim.) |
              |  voice     |  -->   +----------+----------------+
              +------------+                   |
                    ^                           v
                    |                +---------------------------+
                  TTS               | EngzlyKnowledgeBase        |
              (pyttsx3)             | (sentence-transformer RAG) |
                    ^                +----------+----------------+
                    |                           |
              STT (faster-whisper)              v
                                     +---------------------------+
                                     | Local LLM (optional)      |
                                     | Qwen2.5-1.5B-Instruct     |
                                     +---------------------------+
```

- **Domain classifier** (`chatbot/domain_classifier.py`) — Engzly keywords (task, helper, payment, escrow, tracking, rating, dispute…) pass through; off-topic queries (fitness, coding, politics, recipes…) are politely refused.
- **Knowledge base retrieval** (`chatbot/knowledge_base.py`) — `all-MiniLM-L6-v2` embeddings + cosine similarity over `data/engzly_kb.json` (44 curated Q&A entries across 9 topics).
- **Local LLM RAG** (`chatbot/llm.py`) — `Qwen/Qwen2.5-1.5B-Instruct` generates answers using top-k retrieved KB entries as authoritative context plus recent conversation history. Falls back to retrieval-only automatically if the model fails to load.
- **Chatbot orchestrator** (`chatbot/chatbot.py`) — handles greetings, follow-up stitching from prior topic, refusal templates.
- **STT** (`chatbot/stt.py`) — `faster-whisper` (`base`, int8, VAD filter). Unchanged.
- **TTS** (`chatbot/tts.py`) — `pyttsx3` (Windows SAPI / macOS NSSpeech / Linux espeak). Unchanged.
- **UI** (`app.py`) — Streamlit + Atlas React component. Text and voice share `st.session_state` history.

## Knowledge Base Topics

| Topic      | Entries | What it covers                                      |
|------------|---------|-----------------------------------------------------|
| tasks      | 7       | Creating, posting, editing, cancelling, completing  |
| helpers    | 6       | Registration, verification, accepting, proof upload |
| payments   | 6       | Escrow, refunds, service fees, security             |
| account    | 5       | Registration, OTP, verification, password, support  |
| general    | 5       | Platform overview, cities, security, fraud          |
| tracking   | 4       | GPS, ETA, notifications, in-app chat                |
| ratings    | 4       | Star ratings, reviews, AI sentiment, impact         |
| disputes   | 4       | Opening, resolution, timeline, appeals              |
| matching   | 3       | AI matching, choosing a helper, no-match case       |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On first run:
- `sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB).
- `faster-whisper` downloads the `base` model (~140 MB).
- The LLM (Qwen2.5-1.5B-Instruct) downloads on first message if enabled (~3 GB). Toggle off in the sidebar for retrieval-only.

### Linux note

```bash
sudo apt-get install espeak ffmpeg
```

## Run

**Atlas UI (React component, voice-mode orb)**
```powershell
python -m streamlit run app.py
```

**Legacy Streamlit UI (sidebar settings, server-side STT/TTS)**
```powershell
python -m streamlit run app_streamlit.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>).

## What's in scope

Tasks, helpers, payments, escrow, tracking, GPS, ETA, ratings, reviews,
disputes, account registration, identity verification, AI matching, fraud
detection, platform policies. Anything else gets a polite redirect.

## Extending the knowledge base

Add entries to `data/engzly_kb.json`:

```json
{ "topic": "payments", "question": "...", "answer": "..." }
```

Restart the app — embeddings rebuild automatically.

## Tuning

- **Domain strictness:** `threshold` in `EngzlyDomainClassifier` (`chatbot/domain_classifier.py`).
- **Retrieval confidence cutoff:** `retrieval_threshold` in `EngzlyChatbot.__init__` (`chatbot/chatbot.py`).
- **Whisper size:** `model_size` in `app.py` (`tiny`, `base`, `small`, `medium`, `large-v3`).
- **LLM:** swap `llm_model` in `EngzlyChatbot.__init__` for any HuggingFace chat model.
=======
# engzly-chatbot
>>>>>>> 189de5c2014f9d6eec0600656355850c39fb8dce
