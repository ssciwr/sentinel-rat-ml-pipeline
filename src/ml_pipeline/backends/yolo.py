"""The Ultralytics YOLO backend: detector and classifier."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import torch
from PIL import Image
from pydantic import field_validator, model_validator
from torchvision.transforms import v2
from ultralytics import YOLO
from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import (
    ClassifierConfig,
    DetectorConfig,
    EmptyIfNone,
    ModelConfig,
)
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.transforms import build_pipeline, resolve_transform
from ml_pipeline.core.types import DEVICE, ModelMeta, Taxonomy
from ml_pipeline.core.weights import WeightsFileConfig, make_meta, resolve_weights


def _load_yolo(weights: str | Path, task: str, model_class: type) -> YOLO:
    """Load a YOLO model; known asset names (e.g. `yolo26n.pt`) are downloaded by ultralytics.

    If the file does not exist and its basename is an asset name, ultralytics downloads the
    pretrained weights to that path, so a mistyped `models/custom/yolo26n.pt` gets the stock
    weights: that is ultralytics' own behaviour.

    Raises:
        FileNotFoundError: The path does not exist and is no ultralytics asset name.
        ValueError: The weights are for another task (e.g. classifier weights for a detector).
    """
    path = Path(weights)
    # Without this check ultralytics would query the GitHub API (30 s timeout) before failing.
    if not path.exists() and path.name not in GITHUB_ASSETS_NAMES:
        raise FileNotFoundError(f"YOLO weights not found: {weights}")
    model = YOLO(str(weights), task=task)
    # ultralytics takes the task from the checkpoint, ignoring `task=`; a mismatch would only
    # fail later, on every predict call
    if model.task != task:
        raise ValueError(
            f"{weights} is a YOLO '{model.task}' model; {model_class.__name__} needs '{task}'"
        )
    return model


def _run_yolo(
    model: YOLO, transform: v2.Transform, image: Image.Image, **predict_kwargs
) -> Any:
    """Preprocess one image and run ultralytics on it (it letterboxes and normalises itself).

    Raises:
        TypeError: The configured preprocessing did not keep a PIL image.
    """
    preprocessed = transform(image)
    if not isinstance(preprocessed, Image.Image):
        raise TypeError(
            f"YOLO models need PIL images; preprocessing produced {type(preprocessed).__name__} "
            "(remove tensor-producing transforms such as pil_to_tensor)"
        )
    return model.predict(
        source=preprocessed, device=DEVICE, verbose=False, **predict_kwargs
    )[0]


def _build_preprocessing(
    preprocessing: Mapping[str, Mapping[str, Any]],
) -> v2.Transform:
    """Build the pipeline of a `preprocessing` node, which maps transform names to keyword
    arguments in application order, e.g. `{"resize": {"size": [448, 448], "antialias": True}}`.

    The node's structure and names are checked when the config is parsed; only the transforms
    themselves can check their arguments, which happens here.
    """
    return build_pipeline((name, (), kwargs) for name, kwargs in preprocessing.items())


class _YoloConfig(WeightsFileConfig):
    """The keys both YOLO roles share: preprocessing and exactly one weights source."""

    preprocessing: EmptyIfNone[dict[str, dict[str, Any]]]

    @field_validator("preprocessing")
    @classmethod
    def _reject_unknown_transforms(
        cls, preprocessing: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Names are checked here, so a typo fails before the weights are downloaded."""
        for name in preprocessing:
            resolve_transform(name)
        return preprocessing

    @model_validator(mode="after")
    def _require_one_weights_source(self) -> Self:
        """Exactly one of `model_path` and `hf_repo` + `hf_filename`; no stray Hub keys."""
        if self.model_path is not None and self.hf_repo is not None:
            raise ValueError("give either model_path or hf_repo, not both")
        elif self.model_path is None and self.hf_repo is None:
            raise ValueError(
                "no weights source: give model_path or hf_repo (+ hf_filename)"
            )
        elif self.hf_repo is not None and self.hf_filename is None:
            raise ValueError(
                "hf_repo needs hf_filename: the file to download from the repository"
            )
        elif self.model_path is not None and (
            self.hf_filename is not None or self.hf_revision is not None
        ):
            raise ValueError(
                "hf_filename / hf_revision are only valid together with hf_repo"
            )
        return self


class YoloDetectorConfig(_YoloConfig, DetectorConfig):
    """Config of a `YoloDetector`.

    Attributes:
        info: Name, version and description of the model.
        preprocessing: torchvision v2 transforms, see `core.transforms`; may be empty.
        model_path: Local weights or ultralytics asset name such as `yolo26n.pt`.
        hf_repo: Hugging Face Hub repository with the weights (instead of `model_path`).
        hf_filename: File in `hf_repo`.
        hf_revision: Optional revision of `hf_repo`.
    """

    type: Literal["YoloDetector"]


class YoloClassifierConfig(_YoloConfig, ClassifierConfig):
    """Config of a `YoloClassifier`.

    Attributes:
        info: Name, version and description of the model.
        preprocessing: torchvision v2 transforms, see `core.transforms`; may be empty.
        classes: One taxonomy entry per model output index, in order.
        model_path: Local weights or ultralytics asset name such as `yolo26n-cls.pt`.
        hf_repo: Hugging Face Hub repository with the weights (instead of `model_path`).
        hf_filename: File in `hf_repo`.
        hf_revision: Optional revision of `hf_repo`.
    """

    type: Literal["YoloClassifier"]
    classes: Taxonomy


class YoloDetector(Detector):
    """Ultralytics YOLO detector. All boxes are kept and labelled with the model's class names.

    Boxes are relative to the preprocessed image, so they match the original image only if
    preprocessing does not crop, pad or flip. Ultralytics keeps at most 300 boxes per image
    (`max_det` default) and drops boxes whose score equals `conf_limit` exactly (it filters
    with `>`). Build it from a config with `from_config`.

    Args:
        meta: The model's metadata.
        model: The loaded YOLO detection model.
        transform: The configured preprocessing; it must keep a PIL image.
        label_map: Renaming of the model's class names, see `Detector`.
    """

    TASK = "detect"
    Config: ClassVar[type[ModelConfig]] = YoloDetectorConfig

    def __init__(
        self,
        *,
        meta: ModelMeta,
        model: YOLO,
        transform: v2.Transform,
        label_map: Mapping[str, str],
    ):
        # labels come from the weights, so the label_map check can only run once they are loaded
        super().__init__(
            meta=meta, labels=tuple(model.names.values()), label_map=label_map
        )
        self.model = model
        self.transform = transform

    @classmethod
    def from_config(cls, config: YoloDetectorConfig) -> Self:
        """Build the detector from its parsed config, loading its weights.

        Args:
            config: The parsed config; `model_path` may be an ultralytics asset name (see
                `_load_yolo`).

        Returns:
            The detector.

        Raises:
            ValueError: A transform rejects its arguments, the weights are for another task, or
                `label_map` has keys that are no class names of the model.
            FileNotFoundError: The weights do not exist and are no ultralytics asset name.
            WeightsDownloadError: The weights could not be downloaded from the Hub.
        """
        # Build the transform before resolving weights: bad arguments fail before a download.
        transform = _build_preprocessing(config.preprocessing)
        weights = resolve_weights(
            config.model_path, config.hf_repo, config.hf_filename, config.hf_revision
        )
        return cls(
            meta=make_meta(config),
            model=_load_yolo(weights, cls.TASK, cls),
            transform=transform,
            label_map=config.label_map,
        )

    def _raw_boxes(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Detect boxes in one PIL image."""
        boxes = _run_yolo(
            self.model, self.transform, image, conf=self.meta.conf_limit
        ).boxes
        labels = [
            self.model.names[int(class_index)] for class_index in boxes.cls.tolist()
        ]
        return boxes.xyxyn.cpu(), boxes.conf.cpu(), labels


class YoloClassifier(Classifier):
    """Ultralytics YOLO classifier. Build it from a config with `from_config`.

    Args:
        meta: The model's metadata.
        model: The loaded YOLO classification model.
        transform: The configured preprocessing; it must keep a PIL image.
        classes: One taxon per model output index, in order.

    Raises:
        ValueError: The number of classes differs from the model's.
    """

    TASK = "classify"
    Config: ClassVar[type[ModelConfig]] = YoloClassifierConfig

    def __init__(
        self,
        *,
        meta: ModelMeta,
        model: YOLO,
        transform: v2.Transform,
        classes: Taxonomy,
    ):
        super().__init__(meta=meta, classes=classes)
        if len(self.classes) != len(model.names):
            raise ValueError(
                f"{len(self.classes)} taxonomy entries for a model with {len(model.names)} classes"
            )
        self.model = model
        self.transform = transform

    @classmethod
    def from_config(cls, config: YoloClassifierConfig) -> Self:
        """Build the classifier from its parsed config, loading its weights.

        Args:
            config: The parsed config; `model_path` may be an ultralytics asset name.

        Returns:
            The classifier.

        Raises:
            ValueError: A transform rejects its arguments, the weights are for another task, or
                the number of classes differs from the model's.
            FileNotFoundError: The weights do not exist and are no ultralytics asset name.
            WeightsDownloadError: The weights could not be downloaded from the Hub.
        """
        transform = _build_preprocessing(config.preprocessing)
        weights = resolve_weights(
            config.model_path, config.hf_repo, config.hf_filename, config.hf_revision
        )
        return cls(
            meta=make_meta(config),
            model=_load_yolo(weights, cls.TASK, cls),
            transform=transform,
            classes=config.classes,
        )

    def _probabilities(self, image: Image.Image) -> torch.Tensor:
        """Classify one PIL image."""
        # clone: ultralytics computes under inference mode; callers get an ordinary tensor
        result = _run_yolo(self.model, self.transform, image)
        return result.probs.data.cpu().float().clone()
