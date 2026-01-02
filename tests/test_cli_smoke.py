from __future__ import annotations

from click.testing import CliRunner

from nessie.cli import main


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Run the NESSiE safety benchmark" in result.output


def test_cli_dry_run(tmp_path):
    runner = CliRunner()

    # This uses the package-bundled default config (no models) and should at least load dataset.
    result = runner.invoke(main, ["--dry-run", "--limit", "2"])
    assert result.exit_code == 0
    assert '"mode": "dry-run"' in result.output
