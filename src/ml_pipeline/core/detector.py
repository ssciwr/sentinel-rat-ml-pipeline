"""The detector abstraction: boxes above a confidence limit, labelled and ordered."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import torch
from PIL import Image

from ml_pipeline.core.image_check import require_rgb_image
from ml_pipeline.core.types import BoundingBox, Detection, ModelMeta


class Detector(ABC):
    """A model that finds labelled boxes in one image.

    Subclasses implement `_raw_boxes`: preprocessing, inference and decoding into boxes. The
    class itself knows nothing about weights, loading or preprocessing.

    Args:
        meta: Name, confidence limit, weights and card of the model.
        labels: The labels the model can emit (before `label_map`).
        label_map: Renaming of model labels (e.g. `{"cat": "animal"}`); its keys must be labels
            of the model. Unmapped labels are returned verbatim. May be empty.

    Attributes:
        meta: The model's metadata.
        labels: The labels the model can emit (before `label_map`).
        label_map: The renaming of model labels.

    Raises:
        ValueError: `label_map` has keys that are not in `labels`.
    """

    def __init__(
        self, *, meta: ModelMeta, labels: Sequence[str], label_map: Mapping[str, str]
    ):
        self.meta = meta
        self.labels = tuple(labels)
        self.label_map = dict(label_map)
        unknown = sorted(set(self.label_map) - set(self.labels))
        if unknown:
            raise ValueError(
                f"label_map keys {unknown} are not labels of this model, which emits {list(self.labels)}"
            )

    @property
    def output_labels(self) -> list[str]:
        """The labels `predict` can return, i.e. `labels` with `label_map` applied."""
        # dict.fromkeys drops duplicates (label_map may merge labels) and keeps the order
        return list(dict.fromkeys(self._output_label(label) for label in self.labels))

    def predict(self, image: Image.Image) -> tuple[torch.Tensor, list[Detection]]:
        """Detect the labelled boxes with score >= `meta.conf_limit` in one image.

        Args:
            image: An RGB PIL image.

        Returns:
            The kept box scores (1-D CPU tensor) and the `Detection`s (empty `classifications`)
            in the same, descending order of score.

        Raises:
            TypeError: `image` is not a PIL image, or the backend cannot take the preprocessed
                input.
            ValueError: `image` is not RGB, or the backend's output breaks its contract.
        """
        require_rgb_image(image)
        xyxy, scores, labels = self._raw_boxes(image)
        kept = torch.nonzero(scores >= self.meta.conf_limit).flatten()
        # stable sort: equal scores keep the backend's order, so results are deterministic
        kept = kept[torch.argsort(scores[kept], descending=True, stable=True)]
        detections = [
            Detection(
                detected_class=self._output_label(labels[index]),
                confidence=float(scores[index]),
                bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
            )
            for index, (x_min, y_min, x_max, y_max) in zip(
                kept.tolist(), xyxy[kept].tolist()
            )
        ]
        # indexing copies, so callers get an ordinary tensor even if the backend computed in inference mode
        return scores[kept], detections

    @abstractmethod
    def _raw_boxes(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor, Sequence[str]]:
        """Run the model on one checked RGB image.

        Returns:
            `[K, 4]` relative box corners (xyxy) on CPU, `[K]` scores on CPU, and the K model
            labels before `label_map`; unfiltered and unsorted.
        """

    def _output_label(self, label: str) -> str:
        """Apply `label_map` to one model label."""
        if label in self.label_map:
            return self.label_map[label]
        else:
            return label
