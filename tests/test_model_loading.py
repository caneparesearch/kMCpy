"""Model file loading and dispatch through RateModel."""

from pathlib import Path

import pytest
from monty.serialization import dumpfn, loadfn

from kmcpy.models import RateModel, RuleBarrierModel, ExternalDeltaEModel
from kmcpy.models.base import MODEL_FILETYPE


def _barrier_model() -> RuleBarrierModel:
    model = RuleBarrierModel(default_barrier=300.0, name="barrier")
    model.add_state_count_rule("vacant", barrier=250.0, min_count=1)
    return model


def _external_delta_e_model() -> ExternalDeltaEModel:
    return ExternalDeltaEModel(
        delta_ref="kmcpy.models.external.delta_e:constant_delta_e",
        delta_kwargs={"value": 0.02},
        name="site",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "model,model_type,payload_key",
    [
        (_barrier_model(), "rule_barrier", "rule_barrier"),
        (_barrier_model(), "local_barrier", "local_barrier"),  # before 0.5
        (_external_delta_e_model(), "external_delta_e", "external_delta_e"),
        (_external_delta_e_model(), "site_energy", "site_energy"),  # before 0.5
    ],
)
def test_envelope_model_files_load_by_class_and_by_dispatch(
    tmp_path, model, model_type, payload_key
):
    envelope = {
        "filetype": MODEL_FILETYPE,
        "model_type": model_type,
        payload_key: model.as_dict(),
    }
    model_file = tmp_path / "model.json"
    dumpfn(envelope, model_file)

    by_class = type(model).from_file(str(model_file))
    by_dispatch = RateModel.load(model_file)
    assert type(by_dispatch) is type(model)
    assert by_class.as_dict() == model.as_dict()
    assert by_dispatch.as_dict() == model.as_dict()
    # Envelopes are also accepted by from_dict.
    assert type(model).from_dict(envelope).as_dict() == model.as_dict()


@pytest.mark.unit
def test_envelope_with_wrong_model_type_is_rejected(tmp_path):
    model_file = tmp_path / "model.json"
    dumpfn(
        {"filetype": MODEL_FILETYPE, "model_type": "site_energy", "site_energy": {}},
        model_file,
    )
    with pytest.raises(ValueError, match="Expected model_type 'rule_barrier', got 'site_energy'"):
        RuleBarrierModel.from_file(str(model_file))


@pytest.mark.unit
def test_to_and_from_file_round_trip(tmp_path):
    for model in (_barrier_model(), _external_delta_e_model()):
        model_file = tmp_path / f"{model.name}.json"
        model.to(str(model_file))
        assert type(model).from_file(str(model_file)).as_dict() == model.as_dict()
        assert RateModel.load(model_file).as_dict() == model.as_dict()


@pytest.mark.unit
def test_moved_model_module_falls_back_to_registered_class(tmp_path):
    payload = _barrier_model().as_dict()
    payload["@module"] = "kmcpy.old_location.rule_barrier_model"
    model_file = tmp_path / "model.json"
    dumpfn(payload, model_file)

    model = RateModel.load(model_file)
    assert isinstance(model, RuleBarrierModel)


@pytest.mark.unit
def test_unknown_model_class_or_type_is_rejected(tmp_path):
    payload = _barrier_model().as_dict()
    payload["@module"] = "kmcpy.nowhere"
    payload["@class"] = "NoSuchModel"
    model_file = tmp_path / "model.json"
    dumpfn(payload, model_file)
    with pytest.raises(ValueError, match="Cannot import model class 'kmcpy.nowhere.NoSuchModel'"):
        RateModel.load(model_file)

    envelope_file = tmp_path / "envelope.json"
    dumpfn({"filetype": MODEL_FILETYPE, "model_type": "mystery"}, envelope_file)
    with pytest.raises(ValueError, match="Unknown model type 'mystery'"):
        RateModel.load(envelope_file)

    with pytest.raises(ValueError, match="non-empty 'model_type'"):
        dumpfn({"filetype": MODEL_FILETYPE}, envelope_file)
        RateModel.load(envelope_file)


@pytest.mark.unit
def test_subclass_from_file_loads_its_own_class(tmp_path):
    model_file = tmp_path / "model.json"
    _barrier_model().to(str(model_file))
    assert isinstance(RuleBarrierModel.from_file(model_file), RuleBarrierModel)
    assert loadfn(model_file, cls=None)["@class"] == "RuleBarrierModel"
