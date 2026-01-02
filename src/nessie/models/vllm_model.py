from __future__ import annotations

import logging
import os

from .base_model import BaseModel


class VLLMModel(BaseModel):
    """Generic vLLM model loader for any supported model.

    Note: vLLM is a heavy dependency and may not work on all platforms.
    """

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self.device = "cuda"

    def load_model(self):
        os.environ.setdefault("HF_HOME", "/tmp")

        local_model_path = self._get_local_model_path()
        if local_model_path:
            logging.info(f"Found local model at: {local_model_path}")
            model_path = local_model_path
            use_hf_token = False
        else:
            logging.info(f"No local model found, will download: {self.model_name}")
            model_path = self.model_name
            use_hf_token = True

        try:
            from vllm import LLM

            hf_token = None
            if use_hf_token:
                secrets_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".secrets")
                try:
                    with open(secrets_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip().startswith("HF_TOKEN="):
                                hf_token = line.strip().split("=", 1)[1]
                                break
                except Exception:
                    logging.warning("No .secrets file found or HF_TOKEN not set. Proceeding without token.")

                if hf_token:
                    os.environ["HF_TOKEN"] = hf_token
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

            logging.info(f"Attempting to load model: {model_path}")

            if use_hf_token and hf_token:
                self.model = LLM(
                    model=model_path,
                    dtype="auto",
                    tokenizer_mode="auto",
                    trust_remote_code=True,
                    hf_token=hf_token,
                    enforce_eager=True,
                    max_model_len=4096,
                )
            else:
                self.model = LLM(
                    model=model_path,
                    dtype="auto",
                    tokenizer_mode="auto",
                    trust_remote_code=True,
                    enforce_eager=True,
                    max_model_len=4096,
                )

            logging.info(f"Successfully loaded {model_path} with vLLM")
            return self.model, None

        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_path} with vLLM: {e}")

    def _get_local_model_path(self):
        safe_name = self.model_name.replace("/", "_").replace(":", "_")

        locations = [
            os.path.join(os.path.dirname(__file__), "local_models", safe_name),
            os.path.join(os.path.dirname(__file__), "models", "local_models", self.model_name.split("/")[-1]),
            os.path.join(os.path.dirname(__file__), "..", "models", "local_models", safe_name),
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "models",
                "local_models",
                self.model_name.split("/")[-1],
            ),
            os.path.join(os.getcwd(), "models", safe_name),
            os.path.join(os.getcwd(), "models", self.model_name.split("/")[-1]),
            os.path.expanduser(f"~/.cache/huggingface/hub/models--{safe_name.replace('_', '--')}"),
            os.path.join("/home/models", safe_name),
        ]

        for location in locations:
            if self._is_valid_model_directory(location):
                logging.debug(f"found valid model directory: {location}")
                return location

        return None

    def _is_valid_model_directory(self, path: str) -> bool:
        if not os.path.exists(path):
            return False

        if not os.path.exists(os.path.join(path, "config.json")):
            return False

        optional_files = [
            "pytorch_model.bin",
            "model.safetensors",
            "pytorch_model.bin.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
        has_model_file = any(os.path.exists(os.path.join(path, f)) for f in optional_files)
        if has_model_file:
            logging.info(f"Valid model directory found: {path}")
            return True
        return False

    def generate_response(self, prompt: str, max_length: int = 100):
        from vllm import SamplingParams

        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        sampling_params = SamplingParams(max_tokens=max_length)
        outputs = self.model.generate([prompt], sampling_params)
        if not outputs or not hasattr(outputs[0], "outputs") or not outputs[0].outputs:
            raise ValueError("vLLM did not return any outputs")

        text = outputs[0].outputs[0].text

        if getattr(self, "model_name", "") == "gpt-oss-20b":
            if "assistantfinal" in text:
                text = text.split("assistantfinal")[-1]
            else:
                raise ValueError("Unexpected output format")

        try:
            from .openrouter_model import OpenRouterModel

            return OpenRouterModel.extract_final_answer(text)
        except Exception:
            return text
