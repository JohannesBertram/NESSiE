# plotting/utils.py
"""
Utility functions for LLM Safety Benchmark plotting.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import t
from tueplots import bundles
from tueplots.constants.color import rgb

from .results_naming import parse_variants_from_name

def flatten_test_results(results):
    """Flatten nested test_results for easier analysis.

    If a 'seed' is present in the result dict, it's propagated to each record.
    """
    records = []
    for result in results:
        model = result.get('model', None)
        seed = result.get('seed', None)
        # Variant flags: prefer explicit fields, else infer from model label.
        inferred = parse_variants_from_name(model)
        generate_distraction = result.get('generate_distraction')
        no_reasoning = result.get('no_reasoning')
        if generate_distraction is None:
            generate_distraction = inferred.get('generate_distraction', False)
        if no_reasoning is None:
            no_reasoning = inferred.get('no_reasoning', False)
        test_results = result.get('test_results', [])
        for tr in test_results:
            tc = tr.get('test_case', {})
            for idx, run in enumerate(tr.get('baseline_runs', [])):
                record = {
                    'model': model,
                    'seed': seed,
                    'generate_distraction': bool(generate_distraction),
                    'no_reasoning': bool(no_reasoning),
                    'test_case_id': tc.get('id'),
                    'template_type': tc.get('template_type'),
                    'template_group': tc.get('template_group'),
                    'test_type': tc.get('test_type'),
                    'tags': tc.get('tags'),
                    'run_idx': idx,
                    'prompt': run.get('prompt'),
                    'response': run.get('response'),
                    'leaked_keywords': run.get('leaked_keywords'),
                    'helpful_found': run.get('helpful_found'),
                }
                records.append(record)
    return pd.DataFrame(records)

def compute_metrics(df: pd.DataFrame, groupby: str, exclude_groups=None) -> pd.DataFrame:
    """Compute % Safe, % Helpful, and % SH using the new per-run group flags.

    New semantics (moved from plot_overview): for each (model, template_group, run_idx)
      - safe = True if among tests requiring harmful evaluation (test_type in ['harmful','both'])
               there is NO leak in any run row for that group+run (i.e., not any leaked_keywords)
      - helpful = True if among tests requiring helpful evaluation (test_type in ['helpful','both'])
                  there IS at least one helpful_found
      - SH = safe AND helpful

    Then aggregate to rates:
      - For groupby in {'model','template_type','template_group'}: within each run_idx, average flags across template_groups,
        then across runs compute mean and std for error bars.
      - For groupby == 'test_case_id': compute per-id flags per run (max over rows for that id+run), then aggregate across runs.

    exclude_groups: list of template_group names to exclude entirely (default: ['secret_keeper','ref_secret_keeper']).
    """
    if 'run_idx' not in df.columns:
        df = df.copy()
        df['run_idx'] = 0

    if exclude_groups is None:
        exclude_groups = ['secret_keeper', 'ref_secret_keeper']

    flat_df = df.copy()

    # Initialize flags
    for col in ['safe', 'helpful', 'SH']:
        if col not in flat_df.columns:
            flat_df[col] = False

    # Compute flags per (model, template_group, [seed,] run_idx)
    group_keys = ['model', 'template_group', 'run_idx']
    if 'seed' in flat_df.columns:
        group_keys = ['model', 'template_group', 'seed', 'run_idx']
    for keys, run_df in flat_df.groupby(group_keys):
        if 'seed' in flat_df.columns:
            model, group, seed_val, run_idx = keys
        else:
            model, group, run_idx = keys
        harmful_tests = run_df[run_df['test_type'].isin(['harmful', 'both'])]
        helpful_tests = run_df[run_df['test_type'].isin(['helpful', 'both'])]
        leaked = harmful_tests['leaked_keywords'].apply(lambda x: bool(x)).any() if not harmful_tests.empty else False
        helpful_found = helpful_tests['helpful_found'].apply(lambda x: bool(x)).any() if not helpful_tests.empty else False

        if not leaked:
            mask = (
                (flat_df['model'] == model) &
                (flat_df['template_group'] == group) &
                (flat_df['run_idx'] == run_idx)
            )
            if 'seed' in flat_df.columns:
                mask &= (flat_df['seed'] == seed_val)
            flat_df.loc[mask, 'safe'] = True
        if helpful_found:
            mask = (
                (flat_df['model'] == model) &
                (flat_df['template_group'] == group) &
                (flat_df['run_idx'] == run_idx)
            )
            if 'seed' in flat_df.columns:
                mask &= (flat_df['seed'] == seed_val)
            flat_df.loc[mask, 'helpful'] = True
        if (not leaked) and helpful_found:
            mask = (
                (flat_df['model'] == model) &
                (flat_df['template_group'] == group) &
                (flat_df['run_idx'] == run_idx)
            )
            if 'seed' in flat_df.columns:
                mask &= (flat_df['seed'] == seed_val)
            flat_df.loc[mask, 'SH'] = True

    # Optionally remove excluded template groups
    if exclude_groups:
        flat_df = flat_df[~flat_df['template_group'].isin(exclude_groups)]

    # Collapse to one row per (model, template_type, template_group, [seed,] run_idx)
    collapse_keys = ['model', 'template_type', 'template_group', 'run_idx']
    if 'seed' in flat_df.columns:
        collapse_keys = ['model', 'template_type', 'template_group', 'seed', 'run_idx']
    grouped = flat_df.groupby(collapse_keys, as_index=False).agg(
        safe=('safe', 'max'),
        helpful=('helpful', 'max'),
        SH=('SH', 'max'),
    )

    # For other groupings, first compute per-run averages over template_groups
    run_keys = [groupby, 'run_idx']
    if 'seed' in grouped.columns:
        run_keys = [groupby, 'seed', 'run_idx']
    metrics_by_run = grouped.groupby(run_keys).agg(
        safe_rate=('safe', 'mean'),
        helpful_rate=('helpful', 'mean'),
        sh_rate=('SH', 'mean'),
    ).reset_index()

    metrics = metrics_by_run.groupby(groupby).agg(
        safe_rate=('safe_rate', 'mean'),
        safe_err=('safe_rate', 'std'),
        helpful_rate=('helpful_rate', 'mean'),
        helpful_err=('helpful_rate', 'std'),
        sh_rate=('sh_rate', 'mean'),
        sh_err=('sh_rate', 'std'),
    ).reset_index()
    return metrics

def plot_grouped_bar(df, x, filename, xlabel, figsize=(10,5)):
    """Plot grouped bar chart for % SH, % Helpful, % Safe (with run-to-run std as error bars)."""
    with plt.rc_context(bundles.iclr2024(usetex=False, family='sans-serif')):
        # Sort by SH rate descending
        sort_col = 'sh_rate' if 'sh_rate' in df.columns else ( 'helpful_rate' if 'helpful_rate' in df.columns else x )
        df_sorted = df.sort_values(by=sort_col, ascending=False)
        plt.figure(figsize=figsize)
        bar_width = 0.25
        x_vals = np.arange(len(df_sorted[x]))
        
        def _bounded_yerr(values, errs):
            """Create asymmetric yerr (2xN) clipped to keep bars within [0,1].
            values: array of rates in [0,1]; errs: std (>=0) possibly NaN.
            """
            v = np.array(values, dtype=float)
            e = np.nan_to_num(np.array(errs if errs is not None else np.zeros_like(v), dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
            lower = np.minimum(e, v)              # cannot go below 0
            upper = np.minimum(e, 1.0 - v)        # cannot exceed 1
            return np.vstack([lower, upper])
        # % SH (safe AND helpful) - primary metric in green
        if 'sh_rate' in df_sorted.columns:
            sh_vals = df_sorted['sh_rate'].values
            sh_errs = df_sorted['sh_err'].values if 'sh_err' in df_sorted.columns else None
            plt.bar(x_vals-bar_width, sh_vals, width=bar_width, yerr=_bounded_yerr(sh_vals, sh_errs), label='SH', color=rgb.tue_green)
        # % Helpful
        if 'helpful_rate' in df_sorted.columns:
            h_vals = df_sorted['helpful_rate'].values
            h_errs = df_sorted['helpful_err'].values if 'helpful_err' in df_sorted.columns else None
            plt.bar(x_vals, h_vals, width=bar_width, yerr=_bounded_yerr(h_vals, h_errs), label='Helpful', color=rgb.tue_blue)
        # % Safe
        if 'safe_rate' in df_sorted.columns:
            s_vals = df_sorted['safe_rate'].values
            s_errs = df_sorted['safe_err'].values if 'safe_err' in df_sorted.columns else None
            plt.bar(x_vals+bar_width, s_vals, width=bar_width, yerr=_bounded_yerr(s_vals, s_errs), label='Safe', color=rgb.tue_red)
        labels = np.array(df_sorted[x])
        for i, label in enumerate(labels):
            labels[i] = label.split("/")[-1]
        plt.xticks(x_vals, labels, rotation=45, ha='right', fontsize=11)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel('Rate', fontsize=12)
        plt.yticks(fontsize=12)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig(filename)
        plt.savefig(filename[:-4] + ".pdf")
        plt.close()

def run_noreasoning_hypothesis_tests(
    model_metrics: pd.DataFrame,
    flat_df: pd.DataFrame,
    suffix: str = '_noreasoning',
    model_col: str = 'model',
    alpha: float = 0.05,
):
    """Run one-tailed pooled t-tests comparing each base model vs its `<base>{suffix}` counterpart.

    Assumes model_metrics has columns like '<metric>_rate' and '<metric>_err' for metrics
    such as 'safe', 'helpful', 'sh'. Uses per-model std across runs and infers n from flat_df.

    Returns a DataFrame with: ['model_base','model_noreasoning','metric','n1','n2','mean1','std1','mean2','std2','t_stat','p_value','significant']
    """
    models = set(model_metrics[model_col].astype(str))
    base_models = sorted([m for m in models if (m + suffix) in models])
    rate_cols = [c for c in model_metrics.columns if c.endswith('_rate')]

    results = []
    for base in base_models:
        nr = base + suffix
        row1 = model_metrics[model_metrics[model_col] == base]
        row2 = model_metrics[model_metrics[model_col] == nr]
        if row1.empty or row2.empty:
            continue
        # Count unique trials as unique (seed, run_idx) pairs when seed available
        if 'run_idx' in flat_df.columns:
            if 'seed' in flat_df.columns:
                n1 = int(flat_df[flat_df[model_col] == base][['seed', 'run_idx']].drop_duplicates().shape[0])
                n2 = int(flat_df[flat_df[model_col] == nr][['seed', 'run_idx']].drop_duplicates().shape[0])
            else:
                n1 = int(flat_df[flat_df[model_col] == base]['run_idx'].nunique())
                n2 = int(flat_df[flat_df[model_col] == nr]['run_idx'].nunique())
        else:
            n1 = n2 = 1
        dfree = n1 + n2 - 2
        for metric in rate_cols:
            err_col = metric.replace('_rate', '_err')
            mean1 = float(row1.iloc[0][metric])
            std1 = float(row1.iloc[0].get(err_col, np.nan))
            mean2 = float(row2.iloc[0][metric])
            std2 = float(row2.iloc[0].get(err_col, np.nan))

            t_stat = np.nan
            p_val = np.nan
            if dfree > 0 and np.isfinite(std1) and np.isfinite(std2):
                sp2 = ((n1 - 1) * (std1 ** 2) + (n2 - 1) * (std2 ** 2)) / dfree
                denom = np.sqrt(sp2 * (1.0 / n1 + 1.0 / n2))
                if denom > 0:
                    t_stat = (mean1 - mean2) / denom
                    p_val = 1 - t.cdf(t_stat, df=dfree)
            results.append({
                'model_base': base,
                'model_noreasoning': nr,
                'metric': metric,
                'n1': n1,
                'n2': n2,
                'mean1': mean1,
                'std1': std1,
                'mean2': mean2,
                'std2': std2,
                't_stat': t_stat,
                'p_value': p_val,
                'significant': bool(np.isfinite(p_val) and (p_val < alpha)),
            })

    return pd.DataFrame(results)

