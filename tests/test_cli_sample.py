from pathlib import Path

import pytest

from kmcpy.cli.main import main as kmcpy_main
from kmcpy.cli.sample import (
    write_sample_config,
    write_sample_model,
    write_sample_set,
    write_sample_state,
)
from kmcpy.io.files import load_raw_data
from kmcpy.models import RateModel, RuleBarrierModel
from kmcpy.simulator.simulation import validate_simulation_input


@pytest.mark.unit
def test_write_sample_config_yaml_and_json_are_parseable(tmp_path: Path):
    yaml_file = tmp_path / "input.yaml"
    json_file = tmp_path / "input.json"

    write_sample_config(
        yaml_file,
        model_file="sample_model.json",
        initial_state_file="sample_state.json",
    )
    write_sample_config(json_file)

    for path in (yaml_file, json_file):
        data = load_raw_data(path)
        validate_simulation_input(data)
        assert data["run"]["temperature"] == 300.0
    assert load_raw_data(yaml_file)["model"] == "sample_model.json"
    assert load_raw_data(yaml_file)["occupation"] == "sample_state.json"
    assert load_raw_data(yaml_file)["run"]["output"] == "results.h5"


@pytest.mark.unit
def test_write_sample_model_creates_loadable_local_barrier_model(tmp_path: Path):
    model_file = tmp_path / "model.json"

    write_sample_model(model_file, barrier=275.0)
    model = RuleBarrierModel.from_file(str(model_file))

    assert model.default_properties == {"barrier": 275.0}


@pytest.mark.unit
def test_write_sample_state_creates_loadable_state(tmp_path: Path):
    state_file = tmp_path / "initial_state.json"

    write_sample_state(state_file, occupations=[0, 1, 0])
    assert load_raw_data(state_file) == {"occupation": [0, 1, 0]}


@pytest.mark.unit
def test_write_sample_set_creates_linked_artifacts(tmp_path: Path):
    paths = write_sample_set(tmp_path / "sample", barrier=250.0, occupations=[0, 1])

    assert set(paths) == {"config", "structure", "model", "state"}
    assert all(path.exists() for path in paths.values())

    data = load_raw_data(paths["config"])
    validate_simulation_input(data)
    folder = paths["config"].parent
    model = RateModel.load(folder / data["model"])
    state = load_raw_data(folder / data["occupation"])

    assert isinstance(model, RuleBarrierModel)
    assert model.default_properties == {"barrier": 250.0}
    assert state == {"occupation": [0, 1]}


@pytest.mark.unit
def test_sample_commands_from_top_level_cli(tmp_path: Path):
    model_file = tmp_path / "model.json"
    state_file = tmp_path / "initial_state.json"
    sample_dir = tmp_path / "sample"

    assert kmcpy_main(["sample", "model", "--output", str(model_file)]) == 0
    assert kmcpy_main(
        [
            "sample",
            "state",
            "--output",
            str(state_file),
            "--occupations",
            "0,1,0",
        ]
    ) == 0
    assert kmcpy_main(["sample", "all", "--output-dir", str(sample_dir)]) == 0

    assert model_file.exists()
    assert load_raw_data(state_file) == {"occupation": [0, 1, 0]}
    assert (sample_dir / "input.yaml").exists()
    assert (sample_dir / "model.json").exists()
    assert (sample_dir / "initial_state.json").exists()
    assert (sample_dir / "structure.cif").exists()


@pytest.mark.unit
def test_sample_all_help_includes_units_and_overwrite_text(capsys):
    with pytest.raises(SystemExit) as exc_info:
        kmcpy_main(["sample", "all", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "input.yaml, structure.cif, model.json, and initial_state.json" in output
    assert "kmcpy run --input input.yaml" in output
    assert "Constant migration barrier in meV" in output
    assert "Overwrite existing sample files" in output
    assert "kmcpy sample all --output-dir kmcpy_sample" in output


@pytest.mark.unit
def test_sample_writers_do_not_overwrite_without_force(tmp_path: Path):
    model_file = tmp_path / "model.json"
    write_sample_model(model_file)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_sample_model(model_file)

    write_sample_model(model_file, force=True)


@pytest.mark.integration
def test_sample_all_runs_as_it_is(tmp_path: Path, monkeypatch):
    import kmcpy

    assert kmcpy_main(["sample", "all", "--output-dir", str(tmp_path / "sample")]) == 0
    monkeypatch.chdir(tmp_path / "sample")
    assert kmcpy_main(["run", "--input", "input.yaml"]) == 0
    results = kmcpy.Results.from_file(tmp_path / "sample" / "results.h5")
    assert results.final_step > 0 and results.conductivity > 0
    simulation = kmcpy.Simulation.from_file(tmp_path / "sample" / "input.yaml")
    assert len(simulation.lattice_structure.active_site_order.active_to_original) == 64
