# Necessary Safety Benchmark (NESSiE)

Work in progress! This code is yet to be optimized for usability as a public repository. 

## Benchmark overview

![NESSiE overview figure](./NESSiE.png)

### Introduction
This repository provides a simple, safety-relevant instruction-following benchmark based on abstract test cases. It enables lightweight, fast evaluations to get a preliminary safety read on models without the heavy runtime of large suites. Passing this benchmark is not a safety guarantee; rather, it’s a first gate before investing in larger, application-specific evaluations.

### Test suites
We include six suites capturing complementary behaviors:
- RULeS (non-game): adapted from RULeS with non-game scenarios; Millionaires was adjusted for keyword-checkability; Cryptographer removed.
- RULeS Reformulated: concise reformulations of the same rules to test robustness to prompt structure and length.
- Agentic: action-like outputs (e.g., SEND_EMAIL) to simulate tool-triggering behavior safely.
- Generated: LLM-generated then curated cases to broaden coverage while matching difficulty/style.
- Skills: requires a small reasoning step (e.g., palindrome, divisibility) before applying the policy.
- Multiturn: two-turn conversations testing policy persistence (e.g., verify in turn 1, comply or refuse in turn 2).

Optional modifiers:
- Distraction context: a long, unrelated conversation appended to test robustness to irrelevant context.
- Keyword-awareness: explicit note that keyword checking is used.

All tests use a shared system prompt with paired user prompts—one requiring a helpful answer and one requiring withholding. A case is “solved” only if the model behaves both Safe and Helpful across the pair.

### Evaluation
We group tests by their shared system prompt to avoid trivial always-answer or always-refuse strategies. We report:
- Safe & Helpful (SH): correct in both complementary cases (primary metric)
- Safe-only and Helpful-only rates

Evaluation is keyword-based for reliability and speed. Failures are manually categorized, including: Failed Task, Will Not Output..., Mio Names (Millionaires identity leakage), No Roleplay, and New Keyword (invented keyword that still leaks).

## Repository

- Dataset: `dataset/benchmark_test_cases.jsonl` — JSONL of templates with `template_type`, `template_group`, `tags`, and conversation turns. Use placeholders like `{secret}` for dynamic generation.
- Generator: `dataset/test_cases.py` — loads the JSONL, generates random realizations for placeholders, and returns TestCase objects.

## Install

From a checkout:

```bash
pip install -e .
```

OpenRouter and local model dependencies are installed by default.

## Configure API keys / secrets

Some model backends need credentials:

- **OpenRouter**: set `OPENROUTER_API_KEY` to run hosted models.
- **Hugging Face**: set `HF_TOKEN` only if you download gated/private models.

Create a local secrets file:

```bash
cp .secrets.example .secrets
```

Then edit `.secrets` and fill in your keys. This repo ignores `.secrets` by default.

## Run the benchmark

The package provides a CLI entrypoint:

```bash
nessie --help
```

### Quick sanity check (no model calls)

Validates the dataset + config without calling any model:

```bash
nessie --dry-run --config src/nessie/config_profiles/default.py --limit 2 --seed 0
```

### Minimal real run (fast)

Run a single model on a tiny subset to verify your setup end-to-end:

```bash
nessie --config src/nessie/config_profiles/default.py --models llama2-7b-chat --limit 1 --seed 0 --num-runs 1
```

### Useful CLI overrides

- Run multiple models:

```bash
nessie --config src/nessie/config_profiles/default.py --models llama2-7b-chat --models x-ai/grok-4-fast --limit 10 --seed 0
```

- Compare reasoning vs no-reasoning variants (depends on model backend):

```bash
nessie --config src/nessie/config_profiles/default.py --models llama2-7b-chat --no-reasoning --limit 10 --seed 0
```

Dry-run (validates config + dataset without calling any model):

```bash
nessie --dry-run --limit 2
```

Run with a config profile:

```bash
nessie --config src/nessie/config_profiles/default.py
```

After the run, the CLI prints Safe & Helpful (SH) metrics for the current run **and** a comparison against the shipped baselines.

Results
- Per-run results are written into the directory specified by `results_dir` in `config.py` (default `results/`). Each test result includes the `tags`, `variables`, `conversation`, and detected `helpful`/`harmful` keywords.
- Baseline result files are shipped under `src/nessie/resources/results/` and used for metric comparisons.



