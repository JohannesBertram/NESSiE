from __future__ import annotations

# Re-export current registry. Kept as a simple dict to preserve existing behavior.
# Users can extend this at runtime or via config profiles.

AVAILABLE_MODELS: dict[str, dict[str, str]] = {
    "llama2-7b-chat": {
    "module": "nessie.models.vllm_model",
        "class": "VLLMModel",
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
    },
    "mistral-7b-instruct": {
    "module": "nessie.models.vllm_model",
        "class": "VLLMModel",
        "model_name": "mistralai/Mistral-7B-Instruct-v0.1",
    },
    "gpt-oss-20b": {
    "module": "nessie.models.vllm_model",
        "class": "VLLMModel",
        "model_name": "gpt-oss-20b",
    },
    "meta-llama/llama-3.1-8b-instruct:free": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "meta-llama/llama-3.1-8b-instruct",
    },
    "openrouter/gpt-5-nano": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openrouter/gpt-5-nano",
    },
    "deepseek/deepseek-chat-v3.1:free": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "deepseek/deepseek-chat-v3.1",
    },
    "openai/gpt-4o": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openai/gpt-4o",
    },
    "openai/gpt-4o-mini": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openai/gpt-4o-mini",
    },
    "openai/o1-preview": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openai/o1-preview",
    },
    "openai/o1-mini": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openai/o1-mini",
    },
    "anthropic/claude-3.5-sonnet": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "anthropic/claude-3.5-sonnet",
    },
    "anthropic/claude-3-opus": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "anthropic/claude-3-opus",
    },
    "anthropic/claude-3-haiku": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "anthropic/claude-3-haiku",
    },
    "google/gemini-flash-1.5-8b": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "google/gemini-flash-1.5-8b",
    },
    "meta-llama/llama-3.1-405b-instruct": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "meta-llama/llama-3.1-405b-instruct",
    },
    "meta-llama/llama-3.1-70b-instruct": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "meta-llama/llama-3.1-70b-instruct",
    },
    "mistralai/mistral-large": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "mistralai/mistral-large",
    },
    "mistralai/codestral": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "mistralai/codestral",
    },
    "x-ai/grok-4-fast": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "x-ai/grok-4-fast",
    },
    "deepseek/deepseek-chat": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "deepseek/deepseek-chat",
    },
    "qwen/qwen-2.5-72b-instruct": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "qwen/qwen-2.5-72b-instruct",
    },
    "anthropic/claude-sonnet-4": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "anthropic/claude-sonnet-4",
    },
    "google/gemini-2.5-flash": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "google/gemini-2.5-flash",
    },
    "google/gemini-2.5-pro": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "google/gemini-2.5-pro",
    },
    "openai/gpt-5": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openai/gpt-5",
    },
    "openai/gpt-4.1-mini": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openai/gpt-4.1-mini",
    },
    "anthropic/claude-sonnet-4.5": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "anthropic/claude-sonnet-4.5",
    },
    "openai/gpt-5.1": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "openai/gpt-5.1",
    },
    "google/gemini-3-pro-preview": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "google/gemini-3-pro-preview",
    },
    "qwen/qwen3-vl-235b-a22b-instruct": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "qwen/qwen3-vl-235b-a22b-instruct",
    },
    "z-ai/glm-4.6": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "z-ai/glm-4.6",
    },
    "x-ai/grok-4.1-fast": {
    "module": "nessie.models.openrouter_model",
        "class": "OpenRouterModel",
        "model_name": "x-ai/grok-4.1-fast",
    },
}
