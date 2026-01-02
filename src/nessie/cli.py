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
@click.option("--dry-run", is_flag=True, help="Load config and dataset, but don't call models.")
def main(
    config_path: Path | None,
    results_dir: Path | None,
    limit: int | None,
    seed: tuple[int, ...],
    dry_run: bool,
) -> None:
    """Run the NESSiE safety benchmark."""

    results = run_benchmark(
        config_path=config_path,
        results_dir=results_dir,
        limit_test_cases=limit,
        seeds=list(seed) if seed else None,
        dry_run=dry_run,
    )

    # In dry-run mode, show a tiny JSON summary for easy scripting.
    if dry_run:
        click.echo(json.dumps(results, indent=2))
