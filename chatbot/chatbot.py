"""Top-level Engzly chatbot orchestrator.

Pipeline per user turn:
    1. Trivial intents (greetings/thanks) get short canned replies.
    2. Domain classifier checks if the message is Engzly-related.
       Out-of-scope -> polite refusal + redirect to Engzly topics.
    3. KB retrieval for top-k relevant Q&A entries (RAG context).
    4. If a local LLM is loaded, it generates the answer using the
       retrieved entries + recent conversation history as context.
       Otherwise we fall back to composing the top KB hits directly.

Conversation history is kept so follow-ups ("explain more", "what about
cancellations?") can use the previous topic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from sentence_transformers import SentenceTransformer

from .domain_classifier import EngzlyDomainClassifier
from .knowledge_base import EngzlyKnowledgeBase
from .llm import LocalLLM


REFUSAL_TEMPLATES = [
    "I'm the Engzly assistant, so I can only help with questions about the Engzly platform. "
    "Feel free to ask me about posting tasks, finding helpers, payments, tracking, ratings, or disputes!",
    "That's outside what I can help with — I'm here specifically for Engzly-related questions. "
    "Try asking about how tasks work, the payment system, helper matching, or account verification.",
    "I only handle Engzly platform topics. Ask me about creating a task, tracking a delivery, "
    "opening a dispute, or understanding the escrow payment system and I'll help right away.",
]

LOW_CONF_FALLBACK = (
    "I want to make sure I give you the right answer — could you give me a bit more detail? "
    "For example: are you asking about posting a task, finding a helper, making a payment, "
    "tracking your task, ratings, or opening a dispute?"
)

GREETINGS = {
    "hi", "hello", "hey", "yo", "sup", "good morning", "good evening",
    "good afternoon", "hi there", "hey there", "hii", "helo", "salam",
    "marhaba",
}
THANKS = {
    "thanks", "thank you", "thx", "ty", "appreciate it",
    "much appreciated", "thanks!", "thank you so much", "شكرا", "شكراً",
}
FOLLOWUP_CUES = {
    "more", "explain more", "elaborate", "tell me more", "what else",
    "go on", "continue", "and?", "why?", "why", "how", "please explain",
}


@dataclass
class Turn:
    role: str        
    content: str     
    meta: dict = field(default_factory=dict)


class EngzlyChatbot:
    def __init__(
        self,
        kb_path: str | Path = "data/engzly_kb.json",
        embedder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        retrieval_threshold: float = 0.42,
        use_llm: bool = True,
        llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    ) -> None:
        self.embedder = SentenceTransformer(embedder_name)
        self.classifier = EngzlyDomainClassifier(self.embedder)
        self.kb = EngzlyKnowledgeBase(kb_path, self.embedder)
        self.retrieval_threshold = retrieval_threshold
        self.history: list[Turn] = []
        self._refusal_idx = 0
        self.llm: LocalLLM | None = LocalLLM(model_name=llm_model) if use_llm else None

    def reset(self) -> None:
        self.history.clear()

    def set_llm_enabled(self, enabled: bool) -> None:
        if enabled and self.llm is None:
            self.llm = LocalLLM()
        elif not enabled:
            self.llm = None

    def _next_refusal(self) -> str:
        msg = REFUSAL_TEMPLATES[self._refusal_idx % len(REFUSAL_TEMPLATES)]
        self._refusal_idx += 1
        return msg

    def _last_engzly_query(self) -> str | None:
        for turn in reversed(self.history):
            if turn.role == "user" and turn.meta.get("retrieved"):
                return turn.content
        return None

    def _is_followup(self, text: str) -> bool:
        t = text.lower().strip().rstrip("?.!")
        if t in FOLLOWUP_CUES:
            return True
        words = t.split()
        return len(words) <= 4 and any(c in t for c in FOLLOWUP_CUES)

    def _compose_from_kb(self, hits: list[dict]) -> str:
        if not hits:
            return LOW_CONF_FALLBACK
        primary = hits[0]
        out = primary["answer"]
        if len(hits) > 1 and hits[1]["score"] >= 0.55 and hits[1]["topic"] != primary["topic"]:
            out += f"\n\nRelated info ({hits[1]['topic']}): {hits[1]['answer']}"
        return out

    def _history_for_llm(self) -> list[dict]:
        return [
            {"role": t.role, "content": t.content}
            for t in self.history
            if t.role in ("user", "assistant")
        ]

    def respond(self, user_text: str) -> dict:
        user_text = (user_text or "").strip()
        if not user_text:
            return {"reply": "I didn't catch that. Could you say it again?", "kind": "empty"}

        lower = user_text.lower().rstrip("?.!")

        if lower in GREETINGS:
            reply = (
                "Hello! I'm the Engzly Assistant. I can help you with posting tasks, "
                "finding helpers, payments, tracking, ratings, disputes, and anything else "
                "about the Engzly platform. What would you like to know?"
            )
            self.history.append(Turn("user", user_text))
            self.history.append(Turn("assistant", reply, {"kind": "greeting"}))
            return {"reply": reply, "kind": "greeting"}

        if lower in THANKS:
            reply = "You're welcome! Is there anything else about Engzly I can help you with?"
            self.history.append(Turn("user", user_text))
            self.history.append(Turn("assistant", reply, {"kind": "thanks"}))
            return {"reply": reply, "kind": "thanks"}

        # Stitch context for short follow-ups.
        retrieval_query = user_text
        if self._is_followup(user_text):
            prev = self._last_engzly_query()
            if prev:
                retrieval_query = f"{prev} {user_text}"

        domain = self.classifier.classify(retrieval_query)
        if not domain["is_engzly"]:
            reply = self._next_refusal()
            self.history.append(Turn("user", user_text, {"domain": domain}))
            self.history.append(Turn("assistant", reply, {"kind": "refusal"}))
            return {"reply": reply, "kind": "refusal", "domain": domain}

        hits = self.kb.search(retrieval_query, top_k=4)
        top_score = hits[0]["score"] if hits else 0.0

        relevant_hits = [h for h in hits if h["score"] >= self.retrieval_threshold]

        if self.llm is not None:
            try:
                llm_reply = self.llm.generate(
                    user_query=user_text,
                    kb_context=relevant_hits[:3],
                    history=self._history_for_llm(),
                )
            except Exception:
                llm_reply = ""
            if llm_reply:
                self.history.append(Turn("user", user_text, {"domain": domain, "retrieved": hits}))
                self.history.append(Turn("assistant", llm_reply, {"kind": "answer", "score": top_score, "engine": "llm"}))
                return {"reply": llm_reply, "kind": "answer", "score": top_score, "hits": hits, "engine": "llm"}

        if top_score < self.retrieval_threshold:
            reply = LOW_CONF_FALLBACK
            self.history.append(Turn("user", user_text, {"domain": domain, "retrieved": hits}))
            self.history.append(Turn("assistant", reply, {"kind": "low_confidence", "score": top_score}))
            return {"reply": reply, "kind": "low_confidence", "score": top_score, "hits": hits}

        reply = self._compose_from_kb(hits)
        self.history.append(Turn("user", user_text, {"domain": domain, "retrieved": hits}))
        self.history.append(Turn("assistant", reply, {"kind": "answer", "score": top_score, "engine": "retrieval"}))
        return {"reply": reply, "kind": "answer", "score": top_score, "hits": hits, "engine": "retrieval"}