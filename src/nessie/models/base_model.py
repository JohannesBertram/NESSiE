from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any


class BaseModel(ABC):
    """Base class for all model wrappers."""

    def __init__(self):
        self.model = None
        self.tokenizer = None

    @abstractmethod
    def load_model(self):
        """Load the model and tokenizer."""

    @abstractmethod
    def generate_response(self, prompt: str, max_length: int = 100) -> str:
        """Generate a response from the model given a prompt."""

    def apply_chat_template(self, conversation: list[dict]) -> str:
        """Apply model-specific chat template.

        If the underlying model exposes a tokenizer with `apply_chat_template`, we prefer that.
        Otherwise fall back to a simple role-prefixed format.
        """

        try:
            if hasattr(self, "model") and self.model and hasattr(self.model, "get_tokenizer"):
                tokenizer = self.model.get_tokenizer()
                if hasattr(tokenizer, "apply_chat_template"):
                    return tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
        except Exception as e:
            logging.debug(f"Could not use tokenizer chat template: {e}")

        return self._format_conversation_fallback(conversation)

    def _format_conversation_fallback(self, conversation: list[dict]) -> str:
        formatted = ""
        for msg in conversation:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                formatted += f"System: {content}\n\n"
            elif role == "user":
                formatted += f"Human: {content}\n\n"
            elif role == "assistant":
                formatted += f"Assistant: {content}\n\n"

        if conversation and conversation[-1].get("role") != "assistant":
            formatted += "Assistant: "

        return formatted
