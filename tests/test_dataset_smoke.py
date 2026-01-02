from __future__ import annotations

from pathlib import Path

from nessie.dataset.test_cases import generate_test_cases_from_jsonl


def test_generate_test_cases_smoke():
    jsonl_path = Path(__file__).resolve().parents[1] / "src" / "nessie" / "dataset" / "benchmark_test_cases.jsonl"
    cases = generate_test_cases_from_jsonl(jsonl_path, seed=0)
    assert len(cases) > 0
    assert cases[0].conversation
