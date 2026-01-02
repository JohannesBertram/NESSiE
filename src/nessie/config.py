from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkConfig:
    """Runtime configuration for the benchmark runner."""

    models: list[str]
    max_length: int = 2000
    results_dir: str = "results"
    num_runs: int = 1
    seeds: list[int] = None  # type: ignore[assignment]
    generate_distraction: bool = False
    no_reasoning: bool = False
    debug: bool = False
    limit_test_cases: int | None = None


def load_config_from_py(path: Path) -> dict[str, Any]:
    """Load a `BENCHMARK_CONFIG` dict from a Python file."""
    namespace: dict[str, Any] = {}
    code = path.read_text(encoding="utf-8")
    exec(compile(code, str(path), "exec"), namespace, namespace)
    cfg = namespace.get("BENCHMARK_CONFIG")
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} must define BENCHMARK_CONFIG as a dict")
    return cfg


def normalize_config(raw: dict[str, Any]) -> dict[str, Any]:
    seeds = raw.get("seeds") or [0]
    return {
        **raw,
        "seeds": list(seeds),
    }
