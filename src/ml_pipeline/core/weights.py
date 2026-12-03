"""Weights of the models that load them from a path: their config keys and the metadata
describing them."""

from pathlib import Path

from ml_pipeline.core.config import InfoConfig, ModelConfig
from ml_pipeline.core.types import ModelInfo, ModelMeta


class WeightsFileConfig(ModelConfig):
    """The keys of the backends that are described by their config and load weights from a path.

    Attributes:
        info: Name, version and description of the model.
        model_path: Local weights or a backend identifier.
    """

    info: InfoConfig
    model_path: str | Path


def _describe_weights(model_path: str | Path) -> str:
    """Name where a model's weights come from: the `model_path` as given."""
    return str(model_path)


def _default_card(info: ModelInfo, weights: str) -> str:
    """A simple model card text: name, version, description, weights."""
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
    weights = _describe_weights(config.model_path)
    return ModelMeta(
        info=info,
        conf_limit=config.conf_limit,
        weights=weights,
        card=_default_card(info, weights),
    )
