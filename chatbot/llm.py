"""Local instruction-tuned LLM for Engzly answer generation.

Wraps a small chat model (default: Qwen/Qwen2.5-1.5B-Instruct) loaded via
HuggingFace transformers. The model is given:
  - a strict Engzly platform system prompt,
  - the top-k retrieved KB entries as authoritative reference,
  - the recent conversation history,
  - the user's current question.

Runs on CPU by default; will use CUDA automatically if a GPU is detected.
The model is lazy-loaded on first call so the Streamlit app can start fast.

If anything fails (no internet on first download, unsupported torch build, OOM),
the chatbot orchestrator falls back to retrieval-only answers, so the app keeps
working even without an LLM.
"""
from __future__ import annotations

import logging
from typing import Iterable

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are the Engzly Assistant, an expert support agent for the Engzly platform. Your scope is STRICTLY limited to:
- Task creation, posting, editing, and cancellation
- Helper registration, verification, and task acceptance
- Payment system, escrow, refunds, and service fees
- Real-time GPS tracking, ETA, and push notifications
- AI-powered helper matching and recommendations
- In-app chat and communication between clients and helpers
- Ratings, reviews, and feedback system
- Dispute opening, resolution process, and appeals
- Account registration, identity verification, OTP, and password reset
- Fraud detection and account suspension policies
- General platform information and how Engzly works

HARD DOMAIN RULES (must follow):
1. If the question is NOT about the Engzly platform — even if it mentions delivery or tasks in a generic sense — REFUSE in 1-2 sentences and redirect to Engzly topics. Examples to refuse: fitness advice, cooking recipes, coding help, weather, politics, relationship advice, movie recommendations.
2. NEVER invent platform policies. If a specific policy is not in the reference notes, say you do not have that specific detail and suggest the user contact Engzly support for clarification.
3. If the "Reference notes" section is empty or clearly unrelated to the user's question, say you do not have specific information and ask a clarifying question about which Engzly feature they need help with.

ANSWERING RULES (when in scope):
4. Treat reference notes as authoritative; expand with logical platform knowledge.
5. Be direct, clear, and helpful. Use numbered steps for processes (e.g., how to create a task).
6. Keep answers concise: short paragraphs or a clean numbered/bulleted list, not a wall of text.
7. Always remind users that for account-specific issues (e.g., a specific payment problem), they should contact Engzly support directly through the app.
8. Match the user's language style — simple and friendly for basic questions, detailed for complex ones.
"""


class LocalLLM:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens: int = 420,
        temperature: float = 0.6,
        top_p: float = 0.9,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self._model = None
        self._tokenizer = None
        self._device = None
        self._failed = False

    @property
    def available(self) -> bool:
        return not self._failed

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if self._failed:
            return False
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=self._device,
            )
            self._model.eval()
            return True
        except Exception as e:
            logger.exception("LLM load failed: %s", e)
            self._failed = True
            return False

    def generate(
        self,
        user_query: str,
        kb_context: Iterable[dict],
        history: Iterable[dict] | None = None,
    ) -> str:
        if not self._load():
            return ""
        import torch

        ref_block = "\n\n".join(
            f"- ({entry['topic']}) Q: {entry['question']}\n  A: {entry['answer']}"
            for entry in kb_context
        ) or "(NO RELEVANT REFERENCE NOTES — if the user's question is off-topic, refuse and redirect to Engzly topics; if it is on-topic but not covered, answer from your platform knowledge without inventing specific policies.)"

        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            for turn in list(history)[-6:]:
                messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({
            "role": "user",
            "content": (
                f"Reference notes:\n{ref_block}\n\n"
                f"User question: {user_query}\n\n"
                "Answer as the Engzly Assistant. Be helpful and concise."
            ),
        })

        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=1.05,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs.input_ids.shape[1]:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text