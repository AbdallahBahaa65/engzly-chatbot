"""Engzly domain classifier.

Decides whether an incoming user message is related to the Engzly platform.
Uses two signals:
1. Keyword lexicon hit (high-precision on obvious cases — any single hit is enough).
2. Semantic similarity between the message and curated Engzly vs non-Engzly
   anchor sentences (sentence-transformer + cosine similarity).

The bar for "Engzly" is intentionally low so generic phrasings like
"how do I post a task?" or "I need help tracking my delivery" pass through.
The classifier mostly exists to filter clearly off-topic queries (fitness,
politics, coding, etc.) — anything ambiguous defaults to Engzly.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ENGZLY_KEYWORDS: tuple[str, ...] = (
    # Core platform concepts
    "task", "tasks", "post a task", "create a task", "task details",
    "helper", "helpers", "find a helper", "become a helper", "helper profile",
    "client", "clients",
    "engzly",
    # Payments & escrow
    "payment", "payments", "pay", "paid", "escrow", "refund", "refunds",
    "service fee", "fee", "fees", "withdraw", "wallet", "earnings",
    "transaction", "transactions", "charge", "charged", "billing",
    "pci", "checkout",
    # Booking & matching
    "book", "booking", "match", "matched", "matching", "recommend",
    "recommendation", "accept", "accepted", "assign", "assigned",
    "available", "availability",
    # Task lifecycle
    "post", "posted", "posting", "complete", "completed", "completion",
    "proof", "submit proof", "confirm", "confirmation", "cancel", "cancelled",
    "cancellation", "in progress", "pending", "open task", "closed task",
    "pickup", "drop-off", "dropoff", "deliver", "delivery", "delivered",
    # Tracking & GPS
    "track", "tracking", "real-time", "realtime", "live", "location",
    "gps", "map", "eta", "estimated time", "arrival", "notification",
    "notify", "notified", "alert",
    # Communication
    "chat", "message", "messaging", "contact", "in-app chat",
    "image", "share location",
    # Ratings & reviews
    "rating", "ratings", "rate", "rated", "review", "reviews",
    "feedback", "stars", "star rating", "score",
    # Disputes & support
    "dispute", "disputes", "open a dispute", "complaint", "issue",
    "resolution", "admin", "support", "appeal", "refund request",
    "problem with task", "wrong delivery",
    # Account & verification
    "account", "register", "registration", "login", "sign up", "sign in",
    "verify", "verification", "verified", "identity", "otp", "password",
    "reset password", "profile", "suspend", "suspended", "ban", "banned",
    "id upload", "national id",
    # General platform
    "platform", "app", "application", "inter-city", "intercity",
    "city", "cities", "local", "nearby", "distance",
    "fraud", "fraud detection", "suspicious", "duplicate account",
    "ai match", "ai recommendation",
)

NON_ENGZLY_BLOCKLIST: tuple[str, ...] = (
    "workout", "exercise", "gym", "fitness", "muscle", "weight loss",
    "squat", "deadlift", "bench press", "protein", "creatine",
    "calories", "cardio", "running", "yoga", "pilates",
    "politics", "election", "vote", "religion",
    "stock market", "crypto", "bitcoin", "investment",
    "write code", "fix my code", "javascript", "python script",
    "homework", "essay", "joke", "tell me a story",
    "weather", "recipe", "cooking",
    "movie recommendation", "tv show", "netflix",
    "relationship advice", "dating advice", "girlfriend", "boyfriend",
)

ENGZLY_PHRASES: tuple[str, ...] = (
    "post a task", "create a task", "find a helper", "accept a task",
    "track my task", "track my order", "open a dispute", "payment held",
    "escrow system", "proof of completion", "submit proof",
    "helper rating", "client rating", "task completion",
    "cancel my task", "refund my payment", "verify my account",
    "identity verification", "become a helper", "helper profile",
    "ai matching", "best helper", "task status", "task details",
    "in-app chat", "live tracking", "real-time tracking",
    "inter-city task", "local helper", "nearby helper",
    "service fee", "platform fee", "escrow payment",
    "dispute resolution", "admin review", "task cancelled",
    "helper accepted", "task assigned", "confirmation required",
    "proof uploaded", "payment released", "funds released",
    "gps tracking", "estimated arrival", "push notification",
)

ENGZLY_ANCHORS: tuple[str, ...] = (
    "How do I post a task on Engzly?",
    "How does the payment escrow work?",
    "How do I track my task in real time?",
    "How do I become a helper on Engzly?",
    "What happens if I cancel my task?",
    "How does Engzly match helpers to tasks?",
    "How do I open a dispute?",
    "When does the helper receive their payment?",
    "How do I verify my identity on Engzly?",
    "Can I communicate with my helper during the task?",
    "How does the rating system work?",
    "What kind of tasks can I post?",
    "What is the Engzly service fee?",
    "How do I submit proof of task completion?",
    "What if no helper accepts my task?",
    "How long does dispute resolution take?",
    "Is my payment information secure?",
    "How does real-time GPS tracking work?",
    "Can I work as both a client and a helper?",
    "How do I reset my password?",
    "What happens if the helper cannot complete the task?",
    "How does fraud detection work on Engzly?",
)

NON_ENGZLY_ANCHORS: tuple[str, ...] = (
    "Who is the president of France?",
    "Write a Python function to sort a list.",
    "What is the capital of Japan?",
    "Tell me a joke about cats.",
    "How does a blockchain work?",
    "Recommend a good movie to watch.",
    "What is the weather like tomorrow?",
    "How do I invest in the stock market?",
    "Translate hello to Spanish.",
    "Who painted the Mona Lisa?",
    "What is a good beginner workout routine?",
    "How many sets and reps should I do for muscle growth?",
    "How much protein do I need to build muscle?",
    "How do I lose body fat without losing muscle?",
    "What is HIIT cardio?",
    "How can I improve my squat form?",
    "Is creatine safe and effective?",
    "What should I eat before and after a workout?",
    "What's the best diet for weight loss?",
    "How do I fix a bug in my JavaScript code?",
    "What is the meaning of life?",
    "How do I cook pasta?",
    "Give me a recipe for chocolate cake.",
    "What is the best programming language?",
    "Explain quantum entanglement.",
)


class EngzlyDomainClassifier:
    def __init__(self, embedder: SentenceTransformer, threshold: float = 0.32) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self._engzly_embeds = self._encode(ENGZLY_ANCHORS)
        self._non_embeds = self._encode(NON_ENGZLY_ANCHORS)

        all_terms = sorted(set(ENGZLY_KEYWORDS) | set(ENGZLY_PHRASES), key=len, reverse=True)
        self._kw_pattern = re.compile(
            r"(?<![A-Za-z])(" + "|".join(re.escape(k) for k in all_terms) + r")(?![A-Za-z])",
            flags=re.IGNORECASE,
        )
        self._block_pattern = re.compile(
            r"(?<![A-Za-z])(" + "|".join(re.escape(b) for b in NON_ENGZLY_BLOCKLIST) + r")(?![A-Za-z])",
            flags=re.IGNORECASE,
        )

    def _encode(self, texts: Iterable[str]) -> np.ndarray:
        return self.embedder.encode(list(texts), normalize_embeddings=True)

    def keyword_hits(self, text: str) -> int:
        return len(self._kw_pattern.findall(text))

    def semantic_score(self, text: str) -> tuple[float, float]:
        emb = self._encode([text])
        engzly_sim = float(cosine_similarity(emb, self._engzly_embeds).max())
        non_sim = float(cosine_similarity(emb, self._non_embeds).max())
        return engzly_sim, non_sim

    def is_blocked(self, text: str) -> str | None:
        m = self._block_pattern.search(text)
        return m.group(1) if m else None

    def classify(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {"is_engzly": False, "reason": "empty input", "score": 0.0,
                    "non_score": 0.0, "keyword_hits": 0}

        blocked = self.is_blocked(text)
        kw = self.keyword_hits(text)
        engzly_sim, non_sim = self.semantic_score(text)

        if blocked:
            return {
                "is_engzly": False,
                "reason": f"blocklist hit: '{blocked}'",
                "score": engzly_sim,
                "non_score": non_sim,
                "keyword_hits": kw,
            }

        is_engzly = False
        reason = ""

        if kw >= 1 and non_sim >= engzly_sim + 0.05:
            reason = f"keyword present but semantically off-topic ({engzly_sim:.2f} < {non_sim:.2f})"
        elif kw >= 1:
            is_engzly = True
            reason = f"keyword match ({kw} hits, engzly_sim={engzly_sim:.2f})"
        elif engzly_sim >= self.threshold and engzly_sim >= non_sim - 0.02:
            is_engzly = True
            reason = f"semantic match ({engzly_sim:.2f} vs {non_sim:.2f})"
        else:
            reason = f"out-of-scope (engzly={engzly_sim:.2f}, non={non_sim:.2f}, kw={kw})"

        return {
            "is_engzly": is_engzly,
            "reason": reason,
            "score": engzly_sim,
            "non_score": non_sim,
            "keyword_hits": kw,
        }