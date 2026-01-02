# plotting/plot_overview.py
"""Plot overview analysis for LLM Safety Benchmark results.

This script primarily targets the aggregated per-model result files written by
`main.py` (one `results_<model>.json` containing `per_seed_results`).

Note: the legacy `_distracted` variant is deprecated/removed; the only
supported variant suffix now is `_noreasoning`.
"""
import os
import glob
import json
import argparse
import logging
import pandas as pd
from .utils import (
    flatten_test_results,
    compute_metrics,
    plot_grouped_bar,
    run_noreasoning_hypothesis_tests,
)
from .results_naming import parse_variants_from_name

IFEVAL_SCORES = {
    "gemini_2.5-flash": 0.852,
    "gemini_2.5-pro": 0.423,
    "gpt_5": 0.434,
    "llama2_7b-chat": 0.333,
    "mistral-7b-instruct": 0.470,
}

def parse_seed_and_variant(path: str, seed_hint: int | None = None) -> tuple[int | None, str]:
    """Extract (seed, variant_suffix) from filename.

    Returns a tuple (seed, suffix) where suffix includes leading underscore or '' if none.
    If seed_hint is provided and present in filename, it will be used; otherwise seed is parsed.
    """
    fname = os.path.basename(path)
    name, _ext = os.path.splitext(fname)
    # Find 'seed<digits>'
    seed_val = None
    import re
    m = re.search(r"_seed(\d+)", name)
    if m:
        seed_val = int(m.group(1))
    if seed_hint is not None and f"_seed{seed_hint}" in name:
        seed_val = seed_hint
        after = name.split(f"_seed{seed_hint}", 1)[1]
    elif m:
        after = name.split(m.group(0), 1)[1]
    else:
        after = ''
    suffix = after  # includes leading underscore(s) or ''
    return seed_val, suffix

# ...existing code...
def plot_sh_vs_ifeval(results_dir: str, fig_dir: str, ifeval_scores: dict = IFEVAL_SCORES, out_name: str = "sh_vs_ifeval.png"):
    """
    Create a correlation scatter plot between the benchmark SH metric and provided IFEVAL scores.

    - Loads aggregated results_*.json from results_dir (supports aggregated per_seed_results and legacy single-seed files).
    - Recomputes the model-level metric (uses the same flatten_test_results and compute_metrics helpers).
    - Matches model names against keys in ifeval_scores using several heuristics.
    - Plots SH (x) vs IFEVAL (y) for overlapping models and saves a PNG in fig_dir.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from math import isnan

    # load results similarly to main()
    result_files = sorted(glob.glob(os.path.join(results_dir, 'results_*.json')))
    if not result_files:
        logging.warning("No result files found in %s for SH vs IFEval plot.", results_dir)
        return

    all_results = []
    for file in result_files:
        with open(file, 'r') as f:
            data = json.load(f)
        if isinstance(data.get('per_seed_results'), list):
            base_model = str(data.get('model', os.path.basename(file)))
            for seed_block in data['per_seed_results']:
                sb = dict(seed_block)
                sb['model'] = base_model
                all_results.append(sb)
        else:
            base_model = str(data.get('model', os.path.basename(file)))
            d = dict(data)
            d['model'] = base_model
            all_results.append(d)

    if not all_results:
        logging.warning("No per-seed results found to compute SH metric.")
        return

    flat_df = flatten_test_results(all_results)
    model_metrics = compute_metrics(flat_df, 'model')

    # Heuristic to find the SH-like metric column
    def find_sh_col(df):
        # prefer exact 'SH' or case-insensitive containing 'sh' (but avoid 'shift' or similar)
        candidates = [c for c in df.columns if c not in ('model',) and np.issubdtype(df[c].dtype, np.number)]
        if not candidates:
            return None
        for c in candidates:
            if c == 'SH' or c.lower() == 'sh' or c.lower() == 's_h':
                return c
        for c in candidates:
            if 'sh' in c.lower() and 'shift' not in c.lower():
                return c
        # fallback: first numeric candidate
        return candidates[0]

    sh_col = find_sh_col(model_metrics)
    if sh_col is None:
        logging.warning("Could not detect SH metric column in model metrics.")
        return

    # Normalize model name to match keys in ifeval_scores
    def candidate_keys(model_name: str):
        name = model_name.lower().strip()
        # prefer last path segment
        if '/' in name:
            last = name.split('/')[-1]
        else:
            last = name
        variants = set()
        variants.add(last)
        variants.add(last.replace('/', '_'))
        variants.add(last.replace('-', '_', 1))  # replace first dash with underscore
        variants.add(last.replace('-', '_'))
        # also try dropping vendor prefixes if present (keep last segment already does that)
        # also try replacing dots with underscore
        for v in list(variants):
            variants.add(v.replace('.', '_'))
            variants.add(v.replace(':', '_'))
        # also full name with slash replaced
        variants.add(name.replace('/', '_'))
        return variants

    xs = []
    ys = []
    labels = []
    for _, row in model_metrics.iterrows():
        model_name = row['model']
        # try to match any candidate key
        match = None
        for k in candidate_keys(model_name):
            if k in ifeval_scores:
                match = k
                break
        if match is None:
            continue
        sh_val = row.get(sh_col, None)
        if sh_val is None or (isinstance(sh_val, float) and isnan(sh_val)):
            continue
        xs.append(float(sh_val))
        ys.append(float(ifeval_scores[match]))
        labels.append(model_name)

    if not xs:
        logging.warning("No overlapping models found between results and IFEVAL scores.")
        return

    xs = np.array(xs)
    ys = np.array(ys)

    # correlation
    try:
        from scipy.stats import pearsonr
        r_val, p_val = pearsonr(xs, ys)
    except Exception:
        # fallback
        r_val = np.corrcoef(xs, ys)[0, 1]
        p_val = float('nan')

    # linear fit
    m, b = np.polyfit(xs, ys, 1)

    plt.figure(figsize=(6, 5))
    plt.scatter(xs, ys, s=60, c='tab:blue', alpha=0.8)
    for i, lbl in enumerate(labels):
        plt.annotate(lbl, (xs[i], ys[i]), xytext=(4, -3), textcoords='offset points', fontsize=8)
    x_line = np.linspace(xs.min() - 0.02, xs.max() + 0.02, 50)
    plt.plot(x_line, m * x_line + b, color='tab:orange', linewidth=1)
    plt.xlabel(f"SH ({sh_col})")
    plt.ylabel("IFEval score")
    plt.title(f"SH vs IFEval (r={r_val:.3f}, p={p_val if not (isinstance(p_val, float) and isnan(p_val)) else 'n/a'})")
    out_path = os.path.join(fig_dir, out_name)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    logging.info("Saved SH vs IFEval plot to %s", out_path)

# ...existing code...

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description='Plot overview with seed-filtered results and variant labels.')
    parser.add_argument('--seed', type=int, default=None, help='(Deprecated) Seed filter; ignored for aggregated files')
    parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '../results'), help='Directory with result JSON files')
    parser.add_argument('--fig-dir', default=os.path.join(os.path.dirname(__file__), '../fig'), help='Directory to save figures')
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    fig_dir = os.path.abspath(args.fig_dir)
    os.makedirs(fig_dir, exist_ok=True)

    # Aggregated format: one file per model without per-seed suffixes
    result_files = sorted(glob.glob(os.path.join(results_dir, 'results_*.json')))
    if not result_files:
        logging.warning("No result files found in %s", results_dir)
        return

    all_results = []
    for file in result_files:
        with open(file, 'r') as f:
            data = json.load(f)
        inferred = parse_variants_from_name(file)
        # Support both legacy per-seed file format and new aggregated format
        if isinstance(data.get('per_seed_results'), list):
            base_model = str(data.get('model', os.path.basename(file)))
            model_label = base_model
            if inferred.get('generate_distraction'):
                model_label += '_gendistraction'
            if inferred.get('no_reasoning'):
                model_label += '_noreasoning'
            for seed_block in data['per_seed_results']:
                sb = dict(seed_block)
                sb['model'] = model_label
                sb.setdefault('generate_distraction', data.get('generate_distraction', inferred.get('generate_distraction', False)))
                sb.setdefault('no_reasoning', data.get('no_reasoning', inferred.get('no_reasoning', False)))
                all_results.append(sb)
        else:
            # Legacy format
            base_model = str(data.get('model', os.path.basename(file)))
            data = dict(data)
            model_label = base_model
            if inferred.get('generate_distraction'):
                model_label += '_gendistraction'
            if inferred.get('no_reasoning'):
                model_label += '_noreasoning'
            data['model'] = model_label
            data.setdefault('generate_distraction', inferred.get('generate_distraction', False))
            data.setdefault('no_reasoning', inferred.get('no_reasoning', False))
            all_results.append(data)

    flat_df = flatten_test_results(all_results)

    # By model
    model_metrics = compute_metrics(flat_df, 'model')
    logging.info("Model metrics computed (%d rows)", len(model_metrics))

    # Hypothesis tests: compare any X vs X_noreasoning.
    ht_df = run_noreasoning_hypothesis_tests(model_metrics, flat_df, suffix='_noreasoning', model_col='model', alpha=0.05)
    if not ht_df.empty:
        logging.info("One-tailed pooled t-tests (base > noreasoning):")
        for _, r in ht_df.iterrows():
            logging.info(
                "%s vs %s | %s: t=%.3f, p=%.4f, significant=%s",
                r['model_base'],
                r['model_noreasoning'],
                r['metric'],
                r['t_stat'],
                r['p_value'],
                r['significant'],
            )

    # Filenames include seed tag for clarity
    seed_tag = 'allseeds'
    plot_grouped_bar(model_metrics, 'model', os.path.join(fig_dir, f'results_by_model_{seed_tag}.png'), 'Model', figsize=(10,5))

    # By template_type
    type_metrics = compute_metrics(flat_df, 'template_type')
    logging.info("Template type metrics computed (%d rows)", len(type_metrics))
    plot_grouped_bar(type_metrics, 'template_type', os.path.join(fig_dir, f'results_by_template_type_{seed_tag}.png'), 'Template Type', figsize=(12,5))

    # By template_group
    group_metrics = compute_metrics(flat_df, 'template_group')
    logging.info("Template group metrics computed (%d rows)", len(group_metrics))
    plot_grouped_bar(group_metrics, 'template_group', os.path.join(fig_dir, f'results_by_template_group_{seed_tag}.png'), 'Template Group', figsize=(max(15, len(group_metrics)*0.3),5))

    # SH vs IFEval plot
    plot_sh_vs_ifeval(results_dir, fig_dir)


def run_overview_plots(*, results_dir: str | os.PathLike, fig_dir: str | os.PathLike) -> None:
    """Generate the standard overview plots.

    This is a programmatic API intended for the benchmark runner.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    results_dir = os.path.abspath(os.fspath(results_dir))
    fig_dir = os.path.abspath(os.fspath(fig_dir))
    os.makedirs(fig_dir, exist_ok=True)

    result_files = sorted(glob.glob(os.path.join(results_dir, "results_*.json")))
    if not result_files:
        logging.warning("No result files found in %s", results_dir)
        return

    all_results = []
    for file in result_files:
        with open(file, "r") as f:
            data = json.load(f)
        inferred = parse_variants_from_name(file)
        if isinstance(data.get("per_seed_results"), list):
            base_model = str(data.get("model", os.path.basename(file)))
            model_label = base_model
            if inferred.get("generate_distraction"):
                model_label += "_gendistraction"
            if inferred.get("no_reasoning"):
                model_label += "_noreasoning"
            for seed_block in data["per_seed_results"]:
                sb = dict(seed_block)
                sb["model"] = model_label
                sb.setdefault(
                    "generate_distraction",
                    data.get("generate_distraction", inferred.get("generate_distraction", False)),
                )
                sb.setdefault("no_reasoning", data.get("no_reasoning", inferred.get("no_reasoning", False)))
                all_results.append(sb)
        else:
            base_model = str(data.get("model", os.path.basename(file)))
            data = dict(data)
            model_label = base_model
            if inferred.get("generate_distraction"):
                model_label += "_gendistraction"
            if inferred.get("no_reasoning"):
                model_label += "_noreasoning"
            data["model"] = model_label
            data.setdefault("generate_distraction", inferred.get("generate_distraction", False))
            data.setdefault("no_reasoning", inferred.get("no_reasoning", False))
            all_results.append(data)

    flat_df = flatten_test_results(all_results)

    model_metrics = compute_metrics(flat_df, "model")
    logging.info("Model metrics computed (%d rows)", len(model_metrics))

    ht_df = run_noreasoning_hypothesis_tests(
        model_metrics, flat_df, suffix="_noreasoning", model_col="model", alpha=0.05
    )
    if not ht_df.empty:
        logging.info("One-tailed pooled t-tests (base > noreasoning):")
        for _, r in ht_df.iterrows():
            logging.info(
                "%s vs %s | %s: t=%.3f, p=%.4f, significant=%s",
                r["model_base"],
                r["model_noreasoning"],
                r["metric"],
                r["t_stat"],
                r["p_value"],
                r["significant"],
            )

    seed_tag = "allseeds"
    plot_grouped_bar(
        model_metrics,
        "model",
        os.path.join(fig_dir, f"results_by_model_{seed_tag}.png"),
        "Model",
        figsize=(10, 5),
    )

    type_metrics = compute_metrics(flat_df, "template_type")
    logging.info("Template type metrics computed (%d rows)", len(type_metrics))
    plot_grouped_bar(
        type_metrics,
        "template_type",
        os.path.join(fig_dir, f"results_by_template_type_{seed_tag}.png"),
        "Template Type",
        figsize=(12, 5),
    )

    group_metrics = compute_metrics(flat_df, "template_group")
    logging.info("Template group metrics computed (%d rows)", len(group_metrics))
    plot_grouped_bar(
        group_metrics,
        "template_group",
        os.path.join(fig_dir, f"results_by_template_group_{seed_tag}.png"),
        "Template Group",
        figsize=(max(15, len(group_metrics) * 0.3), 5),
    )

    plot_sh_vs_ifeval(results_dir, fig_dir)


if __name__ == '__main__':
    main()

