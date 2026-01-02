# plotting/plot_custom.py
"""Custom plotting for LLM Safety Benchmark results.

This script is aimed at older per-seed result files (e.g. `results_*_seed*.json`).
The legacy `_distracted` variant is deprecated/removed; only `_noreasoning` and
`_gendistraction` may be present depending on how results were produced.
"""
import os
import glob
import json
import argparse
import logging
import pandas as pd
from .utils import (flatten_test_results, compute_metrics, plot_grouped_bar)


def parse_seed_and_variant(path: str, seed_hint: int | None = None):
    fname = os.path.basename(path)
    name, _ = os.path.splitext(fname)
    import re
    m = re.search(r"_seed(\d+)", name)
    seed_val = int(m.group(1)) if m else None
    if seed_hint is not None and f"_seed{seed_hint}" in name:
        seed_val = seed_hint
        after = name.split(f"_seed{seed_hint}", 1)[1]
    elif m:
        after = name.split(m.group(0), 1)[1]
    else:
        after = ''
    return seed_val, after  # suffix includes leading underscore or ''


def filter_data(df, models=None, template_types=None, tags=None):
    filtered = df.copy()
    if models:
        filtered = filtered[filtered['model'].isin(models)]
    if template_types:
        filtered = filtered[filtered['template_type'].isin(template_types)]
    if tags:
        filtered = filtered[filtered['tags'].apply(lambda t: any(tag in t for tag in tags) if t else False)]
    return filtered


def plot_all_overview(filtered_df, fig_dir, suffix='custom', seed=None):
    model_metrics = compute_metrics(filtered_df, 'model')
    seed_tag = f"_seed{seed}" if seed is not None else ''
    plot_grouped_bar(model_metrics, 'model', os.path.join(fig_dir, f'results_by_model_{suffix}{seed_tag}.png'), 'Model', figsize=(10,5))
    type_metrics = compute_metrics(filtered_df, 'template_type')
    plot_grouped_bar(type_metrics, 'template_type', os.path.join(fig_dir, f'results_by_template_type_{suffix}{seed_tag}.png'), 'Template Type', figsize=(12,5))
    group_metrics = compute_metrics(filtered_df, 'template_group')
    plot_grouped_bar(group_metrics, 'template_group', os.path.join(fig_dir, f'results_by_template_group_{suffix}{seed_tag}.png'), 'Template Group', figsize=(max(15, len(group_metrics)*0.3),5))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description='Custom plotting with seed & variant support.')
    parser.add_argument('--seed', type=int, default=None, help='Seed to include; if omitted, aggregate across all seeds')
    parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '../results_new'), help='Directory with result JSON files')
    parser.add_argument('--fig-dir', default=os.path.join(os.path.dirname(__file__), '../fig'), help='Directory to save figures')
    parser.add_argument('--models', nargs='*', default=None, help='Optional list of model names (with variant suffix) to include after loading')
    parser.add_argument('--template-types', nargs='*', default=None, help='Optional list of template types to include')
    parser.add_argument('--tags', nargs='*', default=None, help='Optional list of tags to filter (any match)')
    parser.add_argument('--suffix', default='custom', help='Suffix for output filenames')
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    fig_dir = os.path.abspath(args.fig_dir)
    os.makedirs(fig_dir, exist_ok=True)

    # Load seed-specific files with variants
    pattern = os.path.join(results_dir, f'results_*_seed{args.seed}*.json') if args.seed is not None else os.path.join(results_dir, 'results_*_seed*.json')
    result_files = sorted(glob.glob(pattern))
    if not result_files:
        logging.warning("No result files found for seed %s in %s", args.seed, results_dir)
        return

    all_results = []
    for file in result_files:
        with open(file, 'r') as f:
            data = json.load(f)
        seed_val, suffix = parse_seed_and_variant(file, args.seed)
        data = dict(data)
        if seed_val is not None:
            data['seed'] = seed_val
        base_model = str(data.get('model', os.path.basename(file)))
        data['model'] = base_model + suffix
        all_results.append(data)

    flat_df = flatten_test_results(all_results)

    filtered = filter_data(flat_df, models=args.models, template_types=args.template_types, tags=args.tags)
    plot_all_overview(filtered, fig_dir, suffix=args.suffix, seed=args.seed)


if __name__ == '__main__':
    main()
