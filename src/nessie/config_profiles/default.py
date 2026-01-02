from __future__ import annotations

BENCHMARK_CONFIG = {
    "models": [
    # Add your model keys here (see `nessie.available_models.AVAILABLE_MODELS`).
        "llama2-7b-chat",
        "x-ai/grok-4-fast"
    ],
    "max_length": 2000,
    "results_dir": "results",
    "fig_dir": "fig",
    "num_runs": 1,
    "seeds": [0],
    "generate_distraction": False,
    "no_reasoning": False,
    "debug": False,
    "limit_test_cases": 1,
}
