"""The ONNX detector and classifier."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Literal, Self

import torch
from PIL import Image
from pydantic import model_validator

from ml_pipeline.backends.onnx.bundle import OnnxBundle
from ml_pipeline.backends.onnx.manifest import BoxCoordinates
from ml_pipeline.backends.onnx.runtime import OnnxRunner
from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import (
    ClassifierConfig,
    DetectorConfig,
    ModelConfig,
    NonEmptyStr,
)
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.types import ModelInfo, ModelMeta, Taxonomy


def _outside_unit_interval(values: torch.Tensor) -> torch.Tensor:
    """Elementwise test for values outside [0, 1]; NaN counts as outside."""
    return ~((values >= 0) & (values <= 1))


def _load_onnx_bundle(
    role: Literal["classifier", "detector"], config: "_OnnxConfig"
) -> tuple[ModelMeta, OnnxBundle]:
    """Load the configured bundle and take the model's metadata from it."""
    bundle = OnnxBundle.load(
        role,
        bundle_path=config.bundle_path,
        hf_repo=config.hf_repo,
        hf_revision=config.hf_revision,
    )
    # The serving manifest owns the model's identity, weights location and card. Its info type
    # is stricter than the API's, so the values are copied into a plain `ModelInfo`.
    meta = ModelMeta(
        info=ModelInfo(**bundle.manifest.info.model_dump()),
        conf_limit=config.conf_limit,
        weights=bundle.weights,
        card=bundle.card,
    )
    return meta, bundle


class _OnnxConfig(ModelConfig):
    """The keys both ONNX roles share: exactly one bundle source. Everything else about the model
    is in the bundle's manifest."""

    bundle_path: str | Path | None = None
    hf_repo: NonEmptyStr | None = None
    hf_revision: str | None = None

    @model_validator(mode="after")
    def _require_one_bundle_source(self) -> Self:
        """A local bundle, or a Hub repository pinned to a full immutable commit."""
        if self.bundle_path is not None and (
            self.hf_repo is not None or self.hf_revision is not None
        ):
            raise ValueError(
                "give either bundle_path or hf_repo and hf_revision, not both"
            )
        elif self.bundle_path is None and self.hf_repo is None:
            raise ValueError("give bundle_path or hf_repo and hf_revision")
        elif self.hf_repo is not None and (
            self.hf_revision is None
            or re.fullmatch(r"[0-9a-fA-F]{40}", self.hf_revision) is None
        ):
            raise ValueError(
                "hf_revision must be a full 40-character Hugging Face commit hash"
            )
        return self


class OnnxDetectorConfig(_OnnxConfig, DetectorConfig):
    """Config of an `OnnxDetector`.

    Attributes:
        bundle_path: Local directory containing the model bundle.
        hf_repo: Hugging Face repository containing the bundle, instead of `bundle_path`.
        hf_revision: Full commit hash when using `hf_repo`.
    """

    type: Literal["OnnxDetector"]


class OnnxClassifierConfig(_OnnxConfig, ClassifierConfig):
    """Config of an `OnnxClassifier`.

    Attributes:
        bundle_path: Local directory containing the model bundle.
        hf_repo: Hugging Face repository containing the bundle, instead of `bundle_path`.
        hf_revision: Full commit hash when using `hf_repo`.
    """

    type: Literal["OnnxClassifier"]


class OnnxClassifier(Classifier):
    """Classifier that reads the graph's normalized probabilities in manifest class order.

    Build it from a bundle with `from_config`. The runner holds the bundle's compiled
    preprocessing, which the manifest owns completely.

    Args:
        meta: The model's metadata.
        runner: The prepared ONNX session and preprocessing.
        classes: The manifest's taxa in output order.
    """

    Config: ClassVar[type[ModelConfig]] = OnnxClassifierConfig

    def __init__(self, *, meta: ModelMeta, runner: OnnxRunner, classes: Taxonomy):
        super().__init__(meta=meta, classes=classes)
        self.runner = runner

    @classmethod
    def from_config(cls, config: OnnxClassifierConfig) -> Self:
        """Build the classifier from its parsed config, loading the bundle.

        Args:
            config: The parsed config.

        Returns:
            The classifier.

        Raises:
            ValueError: The bundle is invalid or no classifier.
            FileNotFoundError: A local bundle file is missing.
            WeightsDownloadError: A bundle file could not be downloaded from the Hub.
        """
        meta, bundle = _load_onnx_bundle("classifier", config)
        return cls(
            meta=meta,
            runner=OnnxRunner(bundle.graph_path, bundle.manifest),
            classes=bundle.manifest.classes,
        )

    def _probabilities(self, image: Image.Image) -> torch.Tensor:
        """Check the graph's already-normalized output and return it."""
        probabilities = self.runner.run(self.runner.transform(image))[0]
        if _outside_unit_interval(probabilities).any():
            raise ValueError("ONNX classifier probabilities must lie in [0, 1]")
        if not torch.isclose(
            probabilities.sum(), probabilities.new_tensor(1.0), atol=1e-4
        ):
            raise ValueError("ONNX classifier probabilities must sum to 1")
        return probabilities


class OnnxDetector(Detector):
    """Detector with decoded `[1, K, 6]` rows of xyxy, probability and class index.

    The manifest declares the corners as relative (0-1) to the original image, whose geometry the
    graph and preprocessing must then preserve or account for, or as pixels of the tensor fed to
    the graph, whose preprocessing must then not crop, pad or flip. Rows with a score of zero
    are padding. Class indices index the manifest labels. Build it from a bundle with
    `from_config`.

    Args:
        meta: The model's metadata.
        runner: The prepared ONNX session and preprocessing.
        labels: The manifest labels in class index order.
        box_coordinates: Units of the graph's box corners, as declared by the manifest.
        label_map: Renaming of the labels, see `Detector`.
    """

    Config: ClassVar[type[ModelConfig]] = OnnxDetectorConfig

    def __init__(
        self,
        *,
        meta: ModelMeta,
        runner: OnnxRunner,
        labels: Sequence[str],
        box_coordinates: BoxCoordinates,
        label_map: Mapping[str, str],
    ):
        super().__init__(meta=meta, labels=labels, label_map=label_map)
        self.runner = runner
        self.box_coordinates = box_coordinates

    @classmethod
    def from_config(cls, config: OnnxDetectorConfig) -> Self:
        """Build the detector from its parsed config, loading the bundle.

        Args:
            config: The parsed config.

        Returns:
            The detector.

        Raises:
            ValueError: The bundle is invalid or no detector, or `label_map` has keys that are
                no labels of the bundle.
            FileNotFoundError: A local bundle file is missing.
            WeightsDownloadError: A bundle file could not be downloaded from the Hub.
        """
        meta, bundle = _load_onnx_bundle("detector", config)
        return cls(
            meta=meta,
            runner=OnnxRunner(bundle.graph_path, bundle.manifest),
            labels=bundle.manifest.classes,
            box_coordinates=bundle.manifest.output.box_coordinates,
            label_map=config.label_map,
        )

    def _raw_boxes(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Detect boxes in one image and check the graph's output."""
        tensor = self.runner.transform(image)
        rows = self.runner.run(tensor)[0]
        if _outside_unit_interval(rows[:, 4]).any():
            raise ValueError("ONNX detector scores must lie in [0, 1]")
        # Mask computed once: padding (score 0) and rows below conf_limit are dropped here, and
        # only kept rows must carry valid boxes and class indices.
        kept = rows[(rows[:, 4] > 0) & (rows[:, 4] >= self.meta.conf_limit)]
        # checked on the graph's own values: clipping would hide reversed corners
        self._check_kept_rows(kept)
        xyxy = self._relative_corners(kept[:, :4], tensor.shape[-2:])
        labels = [self.labels[int(class_index)] for class_index in kept[:, 5].tolist()]
        return xyxy, kept[:, 4], labels

    def _check_kept_rows(self, rows: torch.Tensor) -> None:
        """Raise ValueError for kept rows with reversed corners or invalid class indices."""
        xyxy, class_index = rows[:, :4], rows[:, 5]
        if (xyxy[:, 0] > xyxy[:, 2]).any() or (xyxy[:, 1] > xyxy[:, 3]).any():
            raise ValueError("detector boxes must have x1 <= x2 and y1 <= y2")
        # NaN fails the integer test, so it is rejected, too
        invalid = (
            (class_index != torch.round(class_index))
            | (class_index < 0)
            | (class_index >= len(self.labels))
        )
        if invalid.any():
            raise ValueError(
                f"detector class indices must be integers in [0, {len(self.labels)})"
            )

    def _relative_corners(
        self, xyxy: torch.Tensor, input_size: Sequence[int]
    ) -> torch.Tensor:
        """Check `[K, 4]` corners in the manifest's units and return them relative (0-1).
        `input_size` is the (height, width) of the tensor fed to the graph."""
        if self.box_coordinates == "relative":
            if _outside_unit_interval(xyxy).any():
                raise ValueError(
                    "detector box corners must lie in [0, 1] (relative coordinates)"
                )
            return xyxy
        elif self.box_coordinates == "input_pixels":
            if xyxy.isnan().any():
                raise ValueError("detector box corners must not be NaN")
            height, width = input_size
            # Clipped, not rejected: raw exports do not clip their boxes, so a corner may lie
            # just beyond the input (e.g. 640.70 in an input 640 wide).
            return (xyxy / xyxy.new_tensor([width, height, width, height])).clamp(0, 1)
        else:
            raise ValueError(f"unknown box coordinates {self.box_coordinates!r}")
