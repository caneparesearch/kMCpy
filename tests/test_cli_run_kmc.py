import pytest

from kmcpy.cli import run_kmc as run_kmc_module
from kmcpy.cli.main import main as kmcpy_main


@pytest.mark.unit
def test_run_kmc_help_mentions_modern_workflow(capsys):
    with pytest.raises(SystemExit) as exc_info:
        run_kmc_module.main(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "kmcpy init --output input.yaml" in output
    assert "kmcpy sample all --output-dir kmcpy_sample" in output
    assert "kmcpy convert" in output
    assert "--output" in output
    # Runs are described by input files only.
    assert "--structure_file" not in output and "--kmc_passes" not in output


@pytest.mark.unit
def test_kmcpy_run_alias_dispatches_to_run_kmc(monkeypatch):
    captured = {}

    def fake_run_kmc(args):
        captured["input"] = args.input
        captured["command"] = args.command

    monkeypatch.setattr("kmcpy.cli.main.run_kmc", fake_run_kmc)

    exit_code = kmcpy_main(["run", "--input", "input.yaml"])

    assert exit_code == 0
    assert captured == {"input": "input.yaml", "command": "run"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv",
    [
        ["--input", "input.yaml", "--cluster_expansion_file", "legacy.json"],
        ["--input", "input.yaml", "--output_dir", "results"],
        ["--structure_file", "x.cif", "--model_file", "model.json"],
    ],
)
def test_run_kmc_cli_rejects_removed_flags(argv):
    with pytest.raises(SystemExit) as exc_info:
        run_kmc_module.main(argv)

    assert exc_info.value.code == 2
