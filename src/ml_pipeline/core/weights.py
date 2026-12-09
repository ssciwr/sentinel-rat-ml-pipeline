"""Weights of the models that load them from a path or a Hub file: their config keys, their
location and the metadata describing them."""

from pathlib import Path

from ml_pipeline.core import hub
from ml_pipeline.core.config import InfoConfig, ModelConfig
from ml_pipeline.core.types import ModelInfo, ModelMeta


class WeightsFileConfig(ModelConfig):
    """The keys of the backends (YOLO, SpeciesNet) that are described by their config and load
    weights from a path or a Hub file.

    Attributes:
        info: Name, version and description of the model.
        model_path: Local weights or a backend identifier.
        hf_repo: Hugging Face Hub repository with the weights.
        hf_filename: File in `hf_repo`.
        hf_revision: Optional revision of `hf_repo`.
    """

    info: InfoConfig
    model_path: str | Path | None = None
    hf_repo: str | None = None
    hf_filename: str | None = None
    hf_revision: str | None = None


def resolve_weights(
    model_path: str | Path | None,
    hf_repo: str | None,
    hf_filename: str | None,
    hf_revision: str | None,
) -> str | Path:
    """Return the location of the model weights, downloading them from the HF Hub if configured.

    A local `model_path` is returned untouched: it is not resolved, normalised or checked for
    existence, so backend-specific identifiers (YOLO asset names, SpeciesNet `kaggle:` ids)
    keep their meaning. Each backend's loader reports missing files. That the arguments name
    exactly one complete source is checked by the backend's config.

    Args:
        model_path: Local weights (or a backend identifier).
        hf_repo: Hugging Face Hub repository id, if there is no `model_path`.
        hf_filename: File inside `hf_repo`.
        hf_revision: Optional branch, tag or commit of `hf_repo`.

    Returns:
        `model_path` unchanged, or the local path of the downloaded Hub file.

    Raises:
        WeightsDownloadError: The Hub file could not be downloaded.
    """
    if model_path is not None:
        return model_path
    else:
        return hub.download(hf_repo, hf_filename, hf_revision)


def _describe_weights(
    model_path: str | Path | None,
    hf_repo: str | None,
    hf_filename: str | None,
    hf_revision: str | None,
) -> str:
    """Name where a model's weights come from: the `model_path` as given, or `hf:<repo>/<file>[@<revision>]`."""
    if model_path is not None:
        return str(model_path)
    elif hf_revision is None:
        return f"hf:{hf_repo}/{hf_filename}"
    else:
        return f"hf:{hf_repo}/{hf_filename}@{hf_revision}"


def _default_card(info: ModelInfo, weights: str) -> str:
    """A simple model card text for models without a bundle README: name, version, description, weights."""
    lines = [f"# {info.name}"]
    if info.version is not None:
        lines.append(f"Version: {info.version}")
    if info.description is not None:
        lines.append(info.description)
    lines.append(f"Weights: {weights}")
    return "\n\n".join(lines) + "\n"


def make_meta(config: WeightsFileConfig) -> ModelMeta:
    """Describe a model with weights files: its info and weights source, with a default card.

    Args:
        config: The parsed config of the model.

    Returns:
        The model's metadata.
    """
    info = config.info.to_model_info()
    weights = _describe_weights(
        config.model_path, config.hf_repo, config.hf_filename, config.hf_revision
    )
    return ModelMeta(
        info=info,
        conf_limit=config.conf_limit,
        weights=weights,
        card=_default_card(info, weights),
    )
