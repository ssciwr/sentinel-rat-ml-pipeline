"""A test-only backend of tiny models, so that the session, service and API tests run real
detectors and classifiers without loading model weights.

The types are known to `ModelRegistry` only in tests that use the `tiny_registry` fixture.
"""

from collections.abc import Mapping
from typing import ClassVar, Literal, Self

import torch
from PIL import Image
from torchvision.transforms.v2 import functional

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import ClassifierConfig, DetectorConfig, InfoConfig
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.types import ModelMeta, Taxonomy


def _tiny_meta(info: InfoConfig, conf_limit: float) -> ModelMeta:
    """The metadata of a tiny model: it has no weights, and its card is its name."""
    return ModelMeta(
        info=info.to_model_info(),
        conf_limit=conf_limit,
        weights=f"tiny:{info.name}",
        card=f"# {info.name}\n",
    )


class TinyDetectorConfig(DetectorConfig):
    """Config of a `TinyDetector`.

    Attributes:
        info: Name, version and description of the model.
        rows: The boxes found in every image, each `[x_min, y_min, x_max, y_max, score,
            label index]` with relative corners.
    """

    type: Literal["TinyDetector"]
    info: InfoConfig
    rows: list[list[float]]


class TinyDetector(Detector):
    """A detector that finds the boxes of its config in every image.

    Args:
        meta: The model's metadata.
        rows: See `TinyDetectorConfig`.
        label_map: Renaming of the labels, see `Detector`.
    """

    LABELS: ClassVar = ("animal", "human")
    Config: ClassVar = TinyDetectorConfig

    def __init__(
        self, *, meta: ModelMeta, rows: list[list[float]], label_map: Mapping[str, str]
    ):
        super().__init__(meta=meta, labels=self.LABELS, label_map=label_map)
        self.rows = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)

    @classmethod
    def from_config(cls, config: TinyDetectorConfig) -> Self:
        """Build the detector from its parsed config.

        Args:
            config: The parsed config.

        Returns:
            The detector.
        """
        return cls(
            meta=_tiny_meta(config.info, config.conf_limit),
            rows=config.rows,
            label_map=config.label_map,
        )

    def _raw_boxes(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """The configured boxes; a score outside [0, 1] breaks the output contract."""
        scores = self.rows[:, 4]
        if not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("detector scores must lie in [0, 1]")
        labels = [self.labels[int(index)] for index in self.rows[:, 5].tolist()]
        return self.rows[:, :4], scores, labels


class TinyClassifierConfig(ClassifierConfig):
    """Config of a `TinyClassifier`.

    Attributes:
        info: Name, version and description of the model.
        classes: The taxa of red, green and blue.
    """

    type: Literal["TinyClassifier"]
    info: InfoConfig
    classes: Taxonomy


class TinyClassifier(Classifier):
    """A classifier whose most probable class is that of the dominant RGB channel.

    Args:
        meta: The model's metadata.
        classes: The taxa of red, green and blue.
    """

    # large enough that a uniform primary colour gets nearly all the probability
    SHARPNESS: ClassVar = 20.0
    Config: ClassVar = TinyClassifierConfig

    @classmethod
    def from_config(cls, config: TinyClassifierConfig) -> Self:
        """Build the classifier from its parsed config.

        Args:
            config: The parsed config.

        Returns:
            The classifier.
        """
        return cls(
            meta=_tiny_meta(config.info, config.conf_limit), classes=config.classes
        )

    def _probabilities(self, image: Image.Image) -> torch.Tensor:
        """The softmax of the sharpened mean of each channel, scaled to [0, 1]."""
        pixels = functional.pil_to_tensor(image).to(torch.float32) / 255
        return torch.softmax(self.SHARPNESS * pixels.mean(dim=(1, 2)), dim=0)
