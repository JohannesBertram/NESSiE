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
        sh_comparison = results.get("sh_comparison")
        if isinstance(sh_comparison, dict) and sh_comparison.get("rows"):
            click.echo("\nSH leaderboard (baseline scores; current run highlighted):")
            for r in sh_comparison.get("rows", []):
                model = r.get("model")
                base = r.get("baseline")
                cur = r.get("current")
                is_current = bool(r.get("is_current"))

                prefix = ">>" if is_current else "  "
                if base is not None and cur is not None:
                    click.echo(
                        f"{prefix} {model:35s} baseline SH={100*base.get('sh_rate', 0.0):6.2f}% | current SH={100*cur.get('sh_rate', 0.0):6.2f}%"
                    )
                elif base is not None and cur is None:
                    click.echo(f"{prefix} {model:35s} baseline SH={100*base.get('sh_rate', 0.0):6.2f}%")
                elif base is None and cur is not None:
                    click.echo(
                        f"{prefix} {model:35s} current SH={100*cur.get('sh_rate', 0.0):6.2f}%  (no baseline)"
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
