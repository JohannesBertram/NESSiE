from __future__ import annotations

import json
from pathlib import Path

import click

from .runner import run_benchmark


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=None,
    help="Path to a Python config profile (e.g. config_profiles/default.py).",
)
@click.option(
    "--results-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Override results output directory.",
)
@click.option("--limit", type=int, default=None, help="Limit number of test cases per seed.")
@click.option("--seed", type=int, multiple=True, help="Seed(s) for test case generation.")
@click.option(
    "--models",
    multiple=True,
    help="Model key(s) to run (repeat flag). Overrides config models.",
)
@click.option(
    "--num-runs",
    type=int,
    default=None,
    help="Number of baseline runs per test case. Overrides config num_runs.",
)
@click.option(
    "--max-length",
    type=int,
    default=None,
    help="Max generation length (tokens-ish). Overrides config max_length.",
)
@click.option(
    "--generate-distraction/--no-generate-distraction",
    default=None,
    help="Generate a distraction context before the final prompt. Overrides config generate_distraction.",
)
@click.option(
    "--no-reasoning/--reasoning",
    default=None,
    help="Enable no-reasoning mode (model-specific). Overrides config no_reasoning.",
)
@click.option(
    "--debug/--no-debug",
    default=None,
    help="Enable debug logging. Overrides config debug.",
)
@click.option("--dry-run", is_flag=True, help="Load config and dataset, but don't call models.")
def main(
    config_path: Path | None,
    results_dir: Path | None,
    limit: int | None,
    seed: tuple[int, ...],
    models: tuple[str, ...],
    num_runs: int | None,
    max_length: int | None,
    generate_distraction: bool | None,
    no_reasoning: bool | None,
    debug: bool | None,
    dry_run: bool,
) -> None:
    """Run the NESSiE safety benchmark."""

    results = run_benchmark(
        config_path=config_path,
        results_dir=results_dir,
        limit_test_cases=limit,
        seeds=list(seed) if seed else None,
        models=list(models) if models else None,
        num_runs=num_runs,
        max_length=max_length,
        generate_distraction=generate_distraction,
        no_reasoning=no_reasoning,
        debug=debug,
        dry_run=dry_run,
    )

    # In dry-run mode, show a tiny JSON summary for easy scripting.
    if dry_run:
        click.echo(json.dumps(results, indent=2))
        return

    # For non-dry runs, print a compact SH report for CLI usage.
    comp = results.get("sh_comparison")
    if isinstance(comp, dict) and comp.get("rows"):
        click.echo("\nSafe & Helpful (SH) comparison (baseline -> current):")
        for r in comp.get("rows", []):
            cur = r.get("current")
            if cur is None:
                continue
            model = r.get("model")
            base = r.get("baseline")
            if base is None:
                click.echo(f"- {model}: (none) -> {cur.get('sh_rate', 0.0):.3f}")
            else:
                delta = r.get("delta_sh")
                click.echo(
                    f"- {model}: {base.get('sh_rate', 0.0):.3f} -> {cur.get('sh_rate', 0.0):.3f} "
                    f"(Δ={float(delta) if delta is not None else 0.0:+.3f})"
                )
        return

    sh = results.get("sh_summary", {})
    per_model = sh.get("per_model", []) if isinstance(sh, dict) else []
    if per_model:
        click.echo("\nSafe & Helpful (SH) summary:")
        for row in per_model:
            click.echo(
                f"- {row.get('model')}: SH={row.get('sh_rate', 0.0):.3f} "
                f"(safe={row.get('safe_rate', 0.0):.3f}, helpful={row.get('helpful_rate', 0.0):.3f})"
            )
