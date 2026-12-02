"""Tests of `resolve_weights` (`ml_pipeline.core.weights`) and its Hugging Face Hub downloads."""

import pytest

from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.core.weights import resolve_weights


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
    """Legacy file downloads forward the configured repository, filename and revision."""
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
