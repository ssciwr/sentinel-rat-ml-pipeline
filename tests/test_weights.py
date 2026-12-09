"""Tests of the weights of the models that load them from a path or a Hub file
(`ml_pipeline.core.weights`): `resolve_weights` and the metadata describing them."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.core.types import ModelInfo
from ml_pipeline.core.weights import WeightsFileConfig, make_meta, resolve_weights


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


@pytest.mark.parametrize(
    ("revision", "weights"),
    [
        (None, "hf:org/rodent-models/cls.pt"),
        ("v1.2", "hf:org/rodent-models/cls.pt@v1.2"),
    ],
)
def test_hub_weights_are_named_by_repo_file_and_revision(hub_stub, revision, weights):
    """Describing Hub weights names their source without downloading them."""
    config = _config(
        model_path=None,
        hf_repo="org/rodent-models",
        hf_filename="cls.pt",
        hf_revision=revision,
    )

    meta = make_meta(config)

    assert meta.weights == weights
    assert meta.card.endswith(f"Weights: {weights}\n")
    assert hub_stub == []


def test_failing_hub_download_raises_weights_download_error(monkeypatch):
    """A failing Hub download surfaces from resolve_weights as WeightsDownloadError (the error
    mapping itself is covered in test_hub.py)."""

    def failing_hf_hub_download(repo_id, filename, revision=None, **kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr("ml_pipeline.core.hub.hf_hub_download", failing_hf_hub_download)
    with pytest.raises(WeightsDownloadError, match="org/rodent-models"):
        resolve_weights(None, "org/rodent-models", "cls.pt", None)


@pytest.mark.parametrize("revision", [None, "v1.2"])
def test_hf_download_uses_configured_repo_file_and_revision(
    hub_stub, tmp_path, revision
):
    """File downloads forward the configured repository, filename and revision."""
    path = resolve_weights(None, "org/rodent-models", "weights/classifier.pt", revision)
    assert hub_stub == [
        {
            "repo_id": "org/rodent-models",
            "filename": "weights/classifier.pt",
            "revision": revision,
        }
    ]
    assert path == tmp_path / "weights/classifier.pt"


@pytest.mark.parametrize(
    "model_path",
    [
        "yolo26n.pt",
        "./models/speciesnet/",
        "kaggle:google/speciesnet/pyTorch/v4.0.3a/1",
    ],
)
def test_local_weights_are_passed_through_untouched(hub_stub, model_path):
    """Paths and backend identifiers are returned as given, without contacting the Hub."""
    assert resolve_weights(model_path, None, None, None) == model_path
    assert hub_stub == []
