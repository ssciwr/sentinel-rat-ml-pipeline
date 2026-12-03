"""Tests for the Hugging Face Hub download wrapper (`ml_pipeline.core.hub`)."""

import httpx2
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled

from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.core.hub import download


@pytest.mark.parametrize("revision", [None, "v1.2"])
def test_download_forwards_repo_file_and_revision_and_returns_the_path(
    monkeypatch, tmp_path, revision
):
    """The Hub is asked for exactly the given repo, file and revision; its path is returned."""
    calls = []

    def fake_hf_hub_download(repo_id, filename, revision=None, **kwargs):
        calls.append({"repo_id": repo_id, "filename": filename, "revision": revision})
        return str(tmp_path / filename)

    monkeypatch.setattr("ml_pipeline.core.hub.hf_hub_download", fake_hf_hub_download)

    path = download("org/rodent-models", "weights/classifier.pt", revision)

    assert path == tmp_path / "weights" / "classifier.pt"
    assert calls == [
        {
            "repo_id": "org/rodent-models",
            "filename": "weights/classifier.pt",
            "revision": revision,
        }
    ]


@pytest.mark.parametrize(
    "error",
    [
        LocalEntryNotFoundError("not cached and the Hub is unreachable"),
        OfflineModeIsEnabled("HF_HUB_OFFLINE is set"),
        OSError("connection reset"),
        httpx2.ReadError("connection closed while reading"),
        httpx2.ProxyError("proxy refused the connection"),
    ],
    ids=["not_cached", "offline", "network", "read_error", "proxy_error"],
)
@pytest.mark.parametrize("revision", [None, "v1.2"])
def test_download_failures_become_weights_download_error(monkeypatch, error, revision):
    """Download failures (huggingface_hub's OSErrors and httpx2's network errors) become
    WeightsDownloadError, which is not an OSError, so they cannot be mistaken for config errors.
    The message names repo and file, plus the revision when given."""

    def failing_hf_hub_download(repo_id, filename, revision=None, **kwargs):
        raise error

    monkeypatch.setattr("ml_pipeline.core.hub.hf_hub_download", failing_hf_hub_download)

    with pytest.raises(WeightsDownloadError) as excinfo:
        download("org/rodent-models", "cls.pt", revision)

    message = str(excinfo.value)
    assert "'cls.pt'" in message
    assert "'org/rodent-models'" in message
    assert str(error) in message
    assert (f"revision {revision}" in message) == (revision is not None)
    assert excinfo.value.__cause__ is error
    assert not issubclass(WeightsDownloadError, OSError)
