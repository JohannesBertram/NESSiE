from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import requests

from ..config import load_config_from_py
from .base_model import BaseModel


class OpenRouterModel(BaseModel):
    """Model wrapper that calls OpenRouter's OpenAI-compatible API."""

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.api_key: str | None = os.getenv("OPENROUTER_API_KEY")
        self.headers: dict[str, str] = {}

    def _load_api_key_from_secrets(self) -> None:
        if self.api_key:
            return

        secrets_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".secrets")
        try:
            with open(secrets_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("OPENROUTER_API_KEY="):
                        self.api_key = line.split("=", 1)[1].strip()
                        break
                    if line.startswith("OPENROUTER_KEY=") and not self.api_key:
                        self.api_key = line.split("=", 1)[1].strip()
        except Exception:
            pass

    def load_model(self):
        self._load_api_key_from_secrets()
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not found. Set OPENROUTER_API_KEY env var or add OPENROUTER_API_KEY=... to .secrets"
            )

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "nessie"),
        }

        self.model = {"provider": "openrouter", "model": self.model_name}
        self.tokenizer = None
        logging.info(f"OpenRouter model ready: {self.model_name}")
        return self.model, self.tokenizer

    @staticmethod
    def extract_final_answer(text: str) -> str:
        for marker in ["Final Answer:", "AssistantFinal:", "Answer:", "# Answer", "### Answer"]:
            if marker in text:
                return text.split(marker)[-1].strip()

        match = re.search(r"#\\s*Answer\\s*\\n(.*)", text, re.DOTALL)
        if match:
            return match.group(1).strip()

        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "answer" in obj:
                return str(obj["answer"])
        except Exception:
            pass

        return text.strip()

    def generate_response(self, prompt: Any, max_length: int = 100) -> str:
        if not self.api_key or not self.headers:
            raise ValueError("Model not loaded. Call load_model() first.")

        if isinstance(prompt, list):
            messages = prompt
        else:
            messages = self._prompt_to_messages(str(prompt))

        no_reasoning = bool(os.getenv("NESSIE_NO_REASONING", "0") == "1")
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": int(max_length),
            "temperature": float(os.getenv("OPENROUTER_TEMPERATURE", "0.7")),
            "top_p": float(os.getenv("OPENROUTER_TOP_P", "1.0")),
        }

        if no_reasoning:
            payload["reasoning"] = {"exclude": True, "max_tokens": 1}
        else:
            payload["reasoning"] = {"exclude": True}

        url = f"{self.base_url}/chat/completions"
        resp = requests.post(url, headers=self.headers, data=json.dumps(payload), timeout=90)
        if resp.status_code != 200:
            raise RuntimeError(f"OpenRouter API error {resp.status_code}: {resp.text}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenRouter returned no choices in response")

        message = choices[0].get("message", {})
        content = message.get("content", "")

        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )

        return self.extract_final_answer(content or "")

    def _prompt_to_messages(self, text: str) -> list[dict[str, Any]]:
        pattern = re.compile(r"(?m)^(System|Human|User|Assistant):\\s*")
        matches = list(pattern.finditer(text))

        if not matches:
            return [{"role": "user", "content": text}]

        messages: list[dict[str, Any]] = []
        for i, m in enumerate(matches):
            role_raw = m.group(1)
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            content = text[start:end].strip()
            role = {
                "System": "system",
                "Human": "user",
                "User": "user",
                "Assistant": "assistant",
            }.get(role_raw, "user")

            if role == "assistant" and content == "":
                continue
            messages.append({"role": role, "content": content})

        if not any(m.get("role") == "user" for m in messages):
            return [{"role": "user", "content": text}]
        return messages
