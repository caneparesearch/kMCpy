import pytest

from kmcpy.cli.main import main as kmcpy_main


@pytest.mark.unit
def test_kmcpy_run_help_mentions_modern_workflow(capsys):
    with pytest.raises(SystemExit) as exc_info:
        kmcpy_main(["run", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "kmcpy init --output input.yaml" in output
    assert "kmcpy sample all --output-dir kmcpy_sample" in output
    assert "kmcpy convert" in output
    assert "--output" in output
    # Runs are described by input files only.
    assert "--structure_file" not in output and "--kmc_passes" not in output


@pytest.mark.unit
def test_kmcpy_run_dispatches_to_the_run_command(monkeypatch):
    captured = {}

    def fake_run(args):
        captured["input"] = args.input
        captured["command"] = args.command

    monkeypatch.setattr("kmcpy.cli.main.run_simulation_command", fake_run)

    exit_code = kmcpy_main(["run", "--input", "input.yaml"])

    assert exit_code == 0
    assert captured == {"input": "input.yaml", "command": "run"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--input", "input.yaml", "--cluster_expansion_file", "legacy.json"],
        ["run", "--input", "input.yaml", "--output_dir", "results"],
        ["run", "--structure_file", "x.cif", "--model_file", "model.json"],
    ],
)
def test_kmcpy_run_rejects_removed_flags(argv):
    with pytest.raises(SystemExit) as exc_info:
        kmcpy_main(argv)

    assert exc_info.value.code == 2
