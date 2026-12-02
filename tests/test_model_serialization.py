import json
from pathlib import Path

import numpy as np
import pytest

import kmcpy.models as model_module
from kmcpy.models.lce_barrier_model import LCEBarrierModel
from kmcpy.models.rule_barrier_model import RuleBarrierModel
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.external_delta_e import (
    ExternalDeltaEModel,
)
from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
from pymatgen.core import Lattice, Structure


def test_local_cluster_expansion_from_file_sets_name():
    root = Path(__file__).parent / "files" / "input"
    model = LocalClusterExpansion.from_file(str(root / "lce.json"))

    payload = model.as_dict()

    assert model.name == "LocalClusterExpansion"
    assert payload["name"] == "LocalClusterExpansion"


def test_local_cluster_expansion_from_file_is_repeatable():
    root = Path(__file__).parent / "files" / "input"
    first_model = LocalClusterExpansion.from_file(str(root / "lce.json"))
    second_model = LocalClusterExpansion.from_file(str(root / "lce.json"))

    assert first_model.as_dict() == second_model.as_dict()


def test_local_cluster_expansion_serializes_local_site_order():
    structure = Structure(
        Lattice.cubic(20.0),
        ["Na", "Na", "Si"],
        [[5, 5, 5], [6, 5, 5], [7, 5, 5]],
        coords_are_cartesian=True,
    )
    local_lattice = LocalLatticeStructure(
        template_structure=structure,
        site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
        center=0,
        cutoff=3.0,
        local_site_order="nasicon_nat_commun_2022",
    )
    model = LocalClusterExpansion()
    model.build(local_lattice, cutoff_cluster=[3.0, 3.0, 0.0])

    payload = model.as_dict()
    reloaded = LocalClusterExpansion.from_dict(payload)

    assert payload["local_site_order"]["name"] == "nasicon_nat_commun_2022"
    assert "local_environment_hash" in payload
    assert reloaded.local_site_order.name == "nasicon_nat_commun_2022"


def test_lce_fit_writes_local_environment_hash_not_local_site_order(tmp_path):
    structure = Structure(
        Lattice.cubic(20.0),
        ["Na", "Na", "Si"],
        [[5, 5, 5], [6, 5, 5], [7, 5, 5]],
        coords_are_cartesian=True,
    )
    local_lattice = LocalLatticeStructure(
        template_structure=structure,
        site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
        center=0,
        cutoff=3.0,
        local_site_order="nasicon_nat_commun_2022",
    )
    model = LocalClusterExpansion()
    model.build(local_lattice, cutoff_cluster=[3.0, 3.0, 0.0])
    orbit_fingerprints = model.get_orbit_fingerprints()
    assert orbit_fingerprints

    n_features = len(orbit_fingerprints)
    n_samples = max(4, n_features + 2)
    correlation_matrix = np.array(
        [
            [
                ((sample + 1) * (feature + 2)) % 7 + 0.1 * feature
                for feature in range(n_features)
            ]
            for sample in range(n_samples)
        ],
        dtype=float,
    )
    coefficients = np.linspace(0.1, 0.2, n_features)
    e_kra = correlation_matrix @ coefficients + 0.3
    weight = np.ones(n_samples)

    corr_file = tmp_path / "correlation_matrix.txt"
    ekra_file = tmp_path / "e_kra.txt"
    weight_file = tmp_path / "weight.txt"
    keci_file = tmp_path / "keci.txt"
    fit_results_file = tmp_path / "fitting_results.json"
    params_file = tmp_path / "lce_params.json"

    np.savetxt(corr_file, correlation_matrix)
    np.savetxt(ekra_file, e_kra)
    np.savetxt(weight_file, weight)

    params, _, _ = model.fit(
        alpha=1e-8,
        max_iter=10000,
        ekra_fname=str(ekra_file),
        keci_fname=str(keci_file),
        weight_fname=str(weight_file),
        corr_fname=str(corr_file),
        fit_results_fname=str(fit_results_file),
        lce_params_fname=str(params_file),
        lce_params_history_fname=None,
        normalize=False,
    )

    assert params.local_environment_hash == model.local_environment_hash
    assert params.orbit_fingerprints == orbit_fingerprints
    assert params.local_site_order is None

    params_payload = json.loads(params_file.read_text(encoding="utf-8"))
    assert params_payload["local_environment_hash"] == model.local_environment_hash
    assert params_payload["orbit_fingerprints"] == orbit_fingerprints
    assert "local_site_order" not in params_payload

    fit_results_payload = json.loads(fit_results_file.read_text(encoding="utf-8"))
    latest_row = fit_results_payload[max(fit_results_payload, key=int)]
    assert latest_row["local_environment_hash"] == model.local_environment_hash
    assert latest_row["orbit_fingerprints"] == orbit_fingerprints
    assert "local_site_order" not in latest_row


def test_lce_parameters_are_bound_to_orbit_fingerprints():
    structure = Structure(
        Lattice.cubic(20.0),
        ["Na", "Na", "Si"],
        [[5, 5, 5], [6, 5, 5], [7, 5, 5]],
        coords_are_cartesian=True,
    )
    local_lattice = LocalLatticeStructure(
        template_structure=structure,
        site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
        center=0,
        cutoff=3.0,
    )
    model = LocalClusterExpansion()
    model.build(local_lattice, cutoff_cluster=[3.0, 3.0, 0.0])
    orbit_fingerprints = model.get_orbit_fingerprints()

    parameter_payload = {
        "keci": [0.0] * len(orbit_fingerprints),
        "empty_cluster": 0.0,
        "orbit_fingerprints": orbit_fingerprints,
        "local_environment_hash": model.local_environment_hash,
        "local_site_order": model.local_site_order.as_dict(),
    }
    model.set_parameters(parameter_payload)

    assert model.parameter_orbit_fingerprints == orbit_fingerprints
    assert model.parameter_local_environment_hash == model.local_environment_hash

    with pytest.warns(UserWarning, match="missing orbit_fingerprints"):
        model.set_parameters(
            {
                "keci": [0.0] * len(orbit_fingerprints),
                "empty_cluster": 0.0,
            }
        )

    short_keci = [0.0] * max(len(orbit_fingerprints) - 1, 0)
    with pytest.raises(ValueError, match="keci length"):
        model.set_parameters({"keci": short_keci, "empty_cluster": 0.0})

    wrong_fingerprints = list(orbit_fingerprints)
    wrong_fingerprints[0] = "wrong"
    with pytest.raises(ValueError, match="orbit_fingerprints"):
        bad_fingerprint_payload = dict(parameter_payload)
        bad_fingerprint_payload["orbit_fingerprints"] = wrong_fingerprints
        model.set_parameters(bad_fingerprint_payload)

    with pytest.raises(ValueError, match="local_environment_hash"):
        bad_hash_payload = dict(parameter_payload)
        bad_hash_payload["local_environment_hash"] = "wrong"
        model.set_parameters(bad_hash_payload)


def test_composite_lce_model_as_dict_uses_model_file_payload():
    root = Path(__file__).parent / "files" / "input"
    model = LCEBarrierModel.from_file(str(root / "model.json"))

    payload = model.as_dict()

    assert payload["filetype"] == "kmcpy.model_file"
    assert payload["model_type"] == "lce_barrier"
    assert payload["delta_e"]["lce"]["name"] == "LocalClusterExpansion"
    assert payload["delta_e"]["lce"]["target"] == "delta_e"
    assert payload["kra"]["lce"]["name"] == "LocalClusterExpansion"


def test_composite_lce_model_from_dict_reconstructs_submodels():
    root = Path(__file__).parent / "files" / "input"
    model = LCEBarrierModel.from_file(str(root / "model.json"))

    reloaded = LCEBarrierModel.from_dict(model.as_dict())

    assert isinstance(reloaded.kra_model, LocalClusterExpansion)
    assert isinstance(reloaded.delta_e_model, LocalClusterExpansion)
    assert reloaded.kra_model.name == "LocalClusterExpansion"
    assert reloaded.delta_e_model.name == "LocalClusterExpansion"


def test_composite_lce_model_from_file_is_repeatable():
    root = Path(__file__).parent / "files" / "input"
    first_model = LCEBarrierModel.from_file(str(root / "model.json"))
    second_model = LCEBarrierModel.from_file(str(root / "model.json"))

    assert first_model.kra_model is not None
    assert second_model.kra_model is not None
    assert first_model.delta_e_model is not None
    assert second_model.delta_e_model is not None
    assert first_model.kra_model.name == second_model.kra_model.name
    assert first_model.delta_e_model.name == second_model.delta_e_model.name


def test_composite_lce_model_from_model_file_without_site(tmp_path):
    root = Path(__file__).parent / "files" / "input"
    lce_payload = json.loads((root / "lce.json").read_text(encoding="utf-8"))
    lce_model = LocalClusterExpansion.from_dict(lce_payload)
    orbit_fingerprints = lce_model.get_orbit_fingerprints()
    parameters = {
        "keci": [0.0] * len(orbit_fingerprints),
        "empty_cluster": 0.0,
        "orbit_fingerprints": orbit_fingerprints,
        "local_environment_hash": lce_model.local_environment_hash,
    }
    model_data = {
        "filetype": "kmcpy.model_file",
        "model_type": "composite_lce",
        "kra": {
            "lce": lce_payload,
            "parameters": parameters,
            "fit_metadata": {"time_stamp": 1.0, "time": "now"},
        },
    }
    model_data_file = tmp_path / "model_file_no_site.json"
    model_data_file.write_text(json.dumps(model_data), encoding="utf-8")

    model = LCEBarrierModel.from_file(str(model_data_file))
    assert model.kra_model is not None
    assert model.delta_e_model is None


def test_composite_lce_model_to_is_model_file_compatible(tmp_path):
    root = Path(__file__).parent / "files" / "input"
    model = LCEBarrierModel.from_file(str(root / "model.json"))

    output_model_file = tmp_path / "saved_model_file.json"
    model.to(str(output_model_file))

    loaded_model_data = json.loads(output_model_file.read_text(encoding="utf-8"))
    reloaded = LCEBarrierModel.from_file(str(output_model_file))

    assert loaded_model_data["filetype"] == "kmcpy.model_file"
    assert "orbit_fingerprints" in loaded_model_data["kra"]["parameters"]
    assert "local_environment_hash" in loaded_model_data["kra"]["parameters"]
    assert "local_site_order" not in loaded_model_data["kra"]["parameters"]
    assert "local_site_order" in loaded_model_data["kra"]["lce"]
    assert reloaded.kra_model is not None
    assert (
        loaded_model_data["kra"]["parameters"]["orbit_fingerprints"]
        == reloaded.kra_model.get_orbit_fingerprints()
    )
    assert (
        loaded_model_data["kra"]["parameters"]["local_environment_hash"]
        == reloaded.kra_model.local_environment_hash
    )


def test_lce_barrier_model_serializes_an_external_delta_e_model():
    root = Path(__file__).parent / "files" / "input"
    model = LCEBarrierModel.from_file(str(root / "model.json"))
    model.delta_e_model = ExternalDeltaEModel(
        delta_ref="kmcpy.models.external_delta_e:constant_delta_e",
        units="eV",
        delta_kwargs={"value": 0.04},
    )

    payload = model.as_dict()
    reloaded = LCEBarrierModel.from_dict(payload)

    assert payload["delta_e"]["model_type"] == "external_delta_e"
    assert payload["delta_e"]["delta_convention"] == "after_minus_before"
    assert isinstance(reloaded.delta_e_model, ExternalDeltaEModel)
    assert reloaded.delta_e_model.units == "eV"
    assert reloaded.delta_e_model.delta_kwargs == {"value": 0.04}


def test_local_barrier_model_from_file_is_repeatable(tmp_path):
    model_file = tmp_path / "local_barrier.json"
    RuleBarrierModel.constant_barrier(300.0).to(str(model_file))
    first_model = RuleBarrierModel.from_file(str(model_file))
    second_model = RuleBarrierModel.from_file(str(model_file))

    assert first_model.as_dict() == second_model.as_dict()
    assert first_model.name == "ConstantBarrierModel"


def test_exported_concrete_models_expose_pymatgen_style_constructors():
    concrete_models = [
        model_module.LocalClusterExpansion,
        model_module.LCEBarrierModel,
        model_module.RuleBarrierModel,
        model_module.ExternalDeltaEModel,
    ]
    for model_cls in concrete_models:
        assert callable(getattr(model_cls, "from_dict"))
        assert callable(getattr(model_cls, "from_file"))
        assert callable(getattr(model_cls, "to"))


def test_local_cluster_expansion_declares_unset_fields():
    model = LocalClusterExpansion()

    assert model.orbits is None
    assert model.cluster_site_indices is None
    assert not model.has_parameters()
    assert model.get_orbit_fingerprints() == []
    assert repr(model) == "LocalClusterExpansion(orbits=0, sites=0)"
    assert "Number of orbits: 0" in str(model)


def test_local_cluster_expansion_payload_migration():
    root = Path(__file__).parent / "files" / "input"
    payload = json.loads((root / "lce.json").read_text())
    reference = LocalClusterExpansion.from_dict(payload).as_dict()

    legacy = dict(payload)
    legacy["MigrationUnit_structure"] = legacy.pop("migration_unit_structure", None) or legacy.pop(
        "MigrationUnit_structure"
    )
    legacy["clusters"] = [{"unused": True}]
    assert LocalClusterExpansion.from_dict(legacy).as_dict() == reference

    with pytest.warns(UserWarning, match=r"unknown LocalClusterExpansion payload keys: \['surprise'\]"):
        model = LocalClusterExpansion.from_dict({**payload, "surprise": 1})
    assert not hasattr(model, "surprise")
