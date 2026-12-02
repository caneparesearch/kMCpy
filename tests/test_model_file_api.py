import json
from pathlib import Path

import pytest

from kmcpy.models.lce_barrier_model import LCEBarrierModel
from kmcpy.models.fitting.fitter import LCEFitter
from kmcpy.models.rule_barrier_model import RuleBarrierModel
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.external_delta_e import ExternalDeltaEModel
from kmcpy.models.base import RateModel


def _load_lce_with_latest_fit(lce_file: Path, fit_file: Path) -> LocalClusterExpansion:
    model = LocalClusterExpansion.from_file(str(lce_file))
    model.set_parameters(LCEFitter.from_file(str(fit_file)).model_parameters)
    return model


@pytest.mark.unit
def test_composite_model_file_validation_error(tmp_path: Path):
    invalid = tmp_path / "invalid_model_file.json"
    invalid.write_text(
        '{"filetype": "wrong", "model_type": "composite_lce"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="kmcpy.model_file"):
        LCEBarrierModel.from_file(str(invalid))


@pytest.mark.unit
def test_composite_lce_model_joins_prepared_lce_models():
    root = Path(__file__).parent / "files" / "input"

    kra_model = _load_lce_with_latest_fit(
        root / "lce.json",
        root / "fitting_results.json",
    )
    delta_e_model = _load_lce_with_latest_fit(
        root / "lce_site.json",
        root / "fitting_results_site.json",
    )
    delta_e_model.target = "delta_e"
    model = LCEBarrierModel(delta_e_model=delta_e_model, kra_model=kra_model)
    model_data = model.as_dict()

    assert model_data["filetype"] == "kmcpy.model_file"
    assert model_data["model_type"] == "lce_barrier"
    assert model_data["kra"]["parameters"]["keci"]
    assert model_data["delta_e"]["parameters"]["empty_cluster"] is not None


@pytest.mark.unit
def test_lce_model_type_uses_model_file_directly():
    root = Path(__file__).parent / "files" / "input"
    model = RateModel.load(root / "lce.json", model_type="lce")
    assert isinstance(model, LocalClusterExpansion)


@pytest.mark.unit
def test_local_barrier_model_type_is_inferred_from_model_file(tmp_path: Path):
    model_file = tmp_path / "local_barrier.json"
    RuleBarrierModel.constant_barrier(300.0).to(str(model_file))
    payload = json.loads(model_file.read_text(encoding="utf-8"))
    assert payload["@class"] == "RuleBarrierModel"
    assert "filetype" not in payload
    model = RateModel.load(model_file)
    assert isinstance(model, RuleBarrierModel)


@pytest.mark.unit
def test_external_delta_e_model_direct_callable_type_is_inferred_from_model_file(tmp_path: Path):
    model_file = tmp_path / "direct_site_energy.json"
    ExternalDeltaEModel(
        delta_ref="kmcpy.models.external_delta_e:constant_delta_e",
        delta_kwargs={"value": 10.0},
    ).to(str(model_file))
    payload = json.loads(model_file.read_text(encoding="utf-8"))
    assert payload["@class"] == "ExternalDeltaEModel"
    assert "filetype" not in payload
    model = RateModel.load(model_file)
    assert isinstance(model, ExternalDeltaEModel)


@pytest.mark.unit
def test_external_delta_e_model_mapped_type_is_inferred_from_model_file(tmp_path: Path):
    model_file = tmp_path / "site_energy_with_mapping.json"
    ExternalDeltaEModel(
        delta_ref="tests.test_external_delta_e_model:smol_runtime_delta",
        delta_kwargs={"coefficients": [1.0]},
        state_mapping={0: 0, 1: 1},
    ).to(str(model_file))
    payload = json.loads(model_file.read_text(encoding="utf-8"))
    assert payload["@class"] == "ExternalDeltaEModel"
    assert "filetype" not in payload
    model = RateModel.load(model_file)
    assert isinstance(model, ExternalDeltaEModel)


@pytest.mark.unit
def test_local_barrier_exact_rules_reject_duplicate_entries():
    entries = [
        {
            "mobile_site_indices": [0, 1],
            "local_site_indices": [1, 2, 3],
            "occupations": [1, 0, 1, 0],
            "properties": {"barrier": 100.0},
        },
        {
            "mobile_site_indices": [0, 1],
            "local_site_indices": [1, 2, 3],
            "occupations": [1, 0, 1, 0],
            "properties": {"barrier": 110.0},
        },
    ]

    with pytest.raises(
        ValueError, match="Duplicate exact local-barrier rule"
    ):
        RuleBarrierModel.from_exact_entries(entries=entries)
