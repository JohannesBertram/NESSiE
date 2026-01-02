"""
Plot error type distributions per model from results/errors_types.json.

Creates a single stacked bar chart with one bar per model. Each bar's height
is the total number of errors for that model, and the stacks represent the
counts per error type (colored). Models are sorted left-to-right by the number
of errors (ascending).

Usage:
    python -m plotting.plot_error_types \
            --input ../results/errors_types.json \
            --out ../fig/error_types_by_model.png
"""
import os
import json
import argparse
import logging
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt


def load_errors(path: str) -> Dict:
    with open(path, 'r') as f:
        return json.load(f)


def compute_counts(err_indices: List[int], num_types: int) -> np.ndarray:
    return np.bincount(np.array(err_indices, dtype=int), minlength=num_types)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Plot error type distributions per model")
    base_dir = os.path.dirname(__file__)
    default_input = os.path.abspath(os.path.join(base_dir, '..', 'results', 'errors_types.json'))
    default_out = os.path.abspath(os.path.join(base_dir, '..', 'fig', 'error_types_by_model.png'))
    parser.add_argument('--input', default=default_input, help='Path to errors_types.json')
    parser.add_argument('--out', default=default_out, help='Output PNG path (PDF saved alongside)')
    args = parser.parse_args()

    data = load_errors(args.input)
    error_types: List[str] = data.get('error_types', [])
    models_data: List[Dict] = data.get('models', [])
    if not error_types or not models_data:
        logging.warning("No error types or models found in input.")
        return

    # Sort models by number of errors (ascending)
    models_sorted = sorted(models_data, key=lambda m: len(m.get('errors_indices', [])))

    num_models = len(models_sorted)
    num_types = len(error_types)

    # Assemble counts matrix (num_models x num_types)
    counts_matrix = np.vstack([
        compute_counts(m.get('errors_indices', []), num_types) for m in models_sorted
    ]) if num_models > 0 else np.zeros((0, num_types), dtype=int)

    labels = [m.get('model', 'unknown') for m in models_sorted]
    totals = counts_matrix.sum(axis=1) if num_models > 0 else np.array([])

    # Figure size: width scales with number of models
    fig_w = max(6, num_models * 0.9)
    fig_h = 5.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    x = np.arange(num_models)
    bottom = np.zeros(num_models)
    # Choose a categorical colormap
    cmap = plt.get_cmap('tab20' if num_types > 10 else 'tab10')
    colors = [cmap(i % cmap.N) for i in range(num_types)]

    for t in range(num_types):
        vals = counts_matrix[:, t]
        ax.bar(x, vals, bottom=bottom, color=colors[t], label=error_types[t], width=0.8)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Number of errors')
    ax.set_title('Error Types')
    ax.grid(axis='y', alpha=0.2, linestyle=':')
    # Place legend outside if many types
    leg_cols = 1 if num_types <= 10 else 2
    ax.legend(title='Error types', ncols=leg_cols, bbox_to_anchor=(1.02, 1), loc='upper left')

    plt.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, bbox_inches='tight')
    root, _ = os.path.splitext(args.out)
    plt.savefig(root + '.pdf', bbox_inches='tight')
    plt.close(fig)
    logging.info("Saved figure to %s and %s", args.out, root + '.pdf')


if __name__ == '__main__':
    main()
