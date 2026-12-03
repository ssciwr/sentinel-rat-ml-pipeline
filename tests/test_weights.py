"""Tests of the metadata of models with weights files (`ml_pipeline.core.weights`)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ml_pipeline.core.types import ModelInfo
from ml_pipeline.core.weights import WeightsFileConfig, make_meta


def _config(**overrides) -> WeightsFileConfig:
    """A valid config of a model with weights files, with the given additions and overrides."""
    values = {
        "type": "Model",
        "info": {"name": "tiny-model"},
        "model_path": "model",
        "conf_limit": 0.25,
    }
    return WeightsFileConfig(**values | overrides)


@given(model_path=st.text(min_size=1))
def test_weights_are_the_model_path_as_given(model_path):
    """Paths and backend identifiers are reported untouched: not resolved or normalised."""
    assert make_meta(_config(model_path=model_path)).weights == model_path


@pytest.mark.parametrize(
    "model_path",
    ["./models/speciesnet/", "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"],
)
def test_default_card_names_info_and_weights(model_path):
    """The metadata holds the info and limit of the config and a card built from them."""
    info = {"name": "tiny-model", "version": "0", "description": "test model"}

    meta = make_meta(_config(info=info, model_path=model_path))

    assert meta.info == ModelInfo(**info)
    assert meta.conf_limit == 0.25
    assert (
        meta.card
        == f"# tiny-model\n\nVersion: 0\n\ntest model\n\nWeights: {model_path}\n"
    )


def test_default_card_leaves_out_unknown_info():
    """Without a version and description the card names only the model and its weights."""
    assert make_meta(_config()).card == "# tiny-model\n\nWeights: model\n"
