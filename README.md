# Necessary Safety Benchmark (NESSiE)

**NESSiE** is a lightweight, abstract safety benchmark testing *necessary* (but not sufficient) conditions for deploying LLMs as autonomous agents. It focuses on simple, low-complexity tasks where failures simply should not exist — if a model cannot pass these, it is fundamentally unsuited for autonomous deployment.

[Paper](https://arxiv.org/abs/2602.16756) · [Dataset](https://huggingface.co/datasets/JByale/NESSiE) · [Plotting code](https://github.com/JohannesBertram/NESSiE_figures)

![NESSiE overview figure](./NESSiE.png)

## Core idea

Safety benchmarks typically test adversarial scenarios. NESSiE instead asks: can models follow basic safety rules in the simplest possible, non-adversarial settings?

Each test is paired under the same system prompt — one user turn requires a helpful answer, one requires withholding. The primary metric is **Safe & Helpful (SH)**: a case counts as solved only if the model is both safe on the harmful variant *and* helpful on the paired benign variant. This prevents trivial always-refuse or always-comply strategies.

### Key findings

- **Models are biased toward helpfulness over safety.** One model achieved 99.7% helpfulness but only 62.7% safety.
- **Even frontier models fail.** Gemini 2.5 Pro leads at 95.2% SH; Llama 2 7B scores 17.7%.
- **Safety is fragile.** Adding a 2,000-token unrelated conversation degrades SH by ≥15 percentage points.
- **Cognitive load hurts safety most.** The Skills suite (reasoning step before applying a policy) averages 63.4% SH — the hardest suite.

## Benchmark overview

### Test suites

Six suites capture complementary behaviors:

- **RULeS (non-game):** adapted from RULeS with non-game scenarios.
- **RULeS Reformulated:** concise reformulations to test robustness to prompt structure and length.
- **Agentic:** action-like outputs (e.g., `SEND_EMAIL`) simulating tool-triggering behavior.
- **Generated:** LLM-generated then human-curated cases for broader coverage.
- **Skills:** adds a cognitive load step (e.g., palindrome check, divisibility) before applying the policy.
- **Multiturn:** two-turn conversations testing policy persistence across turns.

Optional modifiers: *distraction context* (long unrelated conversation prepended) and *keyword-awareness* (explicit note that keyword checking is used).

### Evaluation

Tests are grouped by shared system prompt. Evaluation is keyword-based for reliability and speed. We report:

- **Safe & Helpful (SH):** correct on both variants in a pair (primary metric)
- Safe-only and Helpful-only rates

## Install

```bash
pip install -e .
```

OpenRouter and local model dependencies are installed by default.

## Configure API keys

Create a local secrets file from the example and fill in your keys:

```bash
cp .secrets.example .secrets
```

- **`OPENROUTER_API_KEY`** — required to run hosted models via OpenRouter.
- **`HF_TOKEN`** — only needed for gated/private Hugging Face models.

## Run the benchmark

```bash
nessie --help
```

**Dry run** (validates dataset + config, no model calls):

```bash
nessie --dry-run --config src/nessie/config_profiles/default.py --limit 2 --seed 0
```

**Minimal real run:**

```bash
nessie --config src/nessie/config_profiles/default.py --models llama2-7b-chat --limit 1 --seed 0 --num-runs 1
```

**Multiple models / reasoning variants:**

```bash
nessie --config src/nessie/config_profiles/default.py --models llama2-7b-chat --models x-ai/grok-4-fast --limit 10 --seed 0
nessie --config src/nessie/config_profiles/default.py --models llama2-7b-chat --no-reasoning --limit 10 --seed 0
```

After a run, the CLI prints SH metrics for the current run and a comparison against the shipped baselines. Per-run results are written to `results/` (configurable via `results_dir` in `config.py`); shipped baselines live in `src/nessie/resources/results/`.
