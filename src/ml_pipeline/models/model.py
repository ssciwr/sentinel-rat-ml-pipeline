"""Model handling: build detectors and classifiers from configs and run them on one image.

Every model follows one contract:

- each backend class is a `core.Detector` or `core.Classifier` built from loaded artifacts by its
  keyword-only constructor. Its `Config` class validates a config once, when it is parsed
  (`parse_config`); its `from_config` classmethod only loads the artifacts the parsed config
  names and calls the constructor. `build_model` does this for a parsed config (`read_config`
  reads a config mapping from a YAML file, `load_model` reads, parses and builds);
- `meta` (`ModelMeta`: info, confidence limit, weights, card) names the model in API responses;
- model artifacts come from a local path or the Hugging Face Hub. ONNX uses a bundle with a
  versioned serving manifest; the other backends use their existing weights and config;
- each backend preprocesses inside its raw hook with the model's torchvision v2 transforms or its
  own built-in transforms;
- `predict(image)` takes one RGB PIL image (loading files is the caller's job) and returns
  `(probabilities, payload)`: detectors return box scores and labelled `Detection`s,
  classifiers return the full probability vector and `Classification`s (of the classes that
  reach the confidence limit or, if none does, of higher taxa, see `core.rollup`).

There is no batching: every call processes one image. All inference runs on CPU.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import torch
import yaml
from PIL import Image
from pydantic import field_validator, model_validator
from speciesnet.classifier import SpeciesNetClassifier
from speciesnet.detector import SpeciesNetDetector
from speciesnet.utils import BBox
from torchvision.transforms import v2
from ultralytics import YOLO
from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

from ml_pipeline.core import hub
from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import (
    ClassifierConfig,
    DetectorConfig,
    EmptyIfNone,
    InfoConfig,
    ModelConfig,
    NonEmptyStr,
)
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.types import ModelInfo, ModelMeta, Taxon, Taxonomy

# Type checkers need the runner type without importing the native runtime at startup.
if TYPE_CHECKING:
    from ml_pipeline.models.onnx_bundle import OnnxBundle
    from ml_pipeline.models.onnx_runtime import OnnxRunner

DEVICE = "cpu"  # all inference runs on CPU: the inference server has no GPU

# ------------------------------------------------------------------ module helpers


def build_transform(
    preprocessing: Mapping[str, Mapping[str, Any]] | None,
) -> v2.Transform:
    """Build a torchvision v2 pipeline from a `preprocessing` config node.

    The node maps transform names to keyword arguments, in application order, e.g.
    `{"resize": {"size": [448, 448], "antialias": True}}`. Names are matched case- and
    underscore-insensitively against the `v2.Transform` subclasses, so `random_horizontal_flip`
    resolves to `RandomHorizontalFlip` and `pil_to_tensor` to `PILToTensor`. Transforms whose
    arguments YAML cannot express (`ToDtype`, `Compose`, `RandomApply`, `Lambda`, ...) are not
    supported.

    The node's structure and names are checked when the config is parsed; only the transforms
    themselves can check their arguments, which happens here.

    Args:
        preprocessing: The parsed node; an empty mapping or `None` means no transform.

    Returns:
        The composed transform, or `v2.Identity()` for an empty node.

    Raises:
        TypeError, ValueError: A transform rejects its arguments.
    """
    if not preprocessing:
        # v2.Compose([]) raises, so an empty node needs its own explicit identity
        return v2.Identity()
    available = _available_transforms()
    return v2.Compose(
        [
            available[_normalise_name(name)](**kwargs)
            for name, kwargs in preprocessing.items()
        ]
    )


def _available_transforms() -> dict[str, type[v2.Transform]]:
    """Map normalised names to the concrete `v2.Transform` subclasses of torchvision."""
    return {
        _normalise_name(name): obj
        for name, obj in vars(v2).items()
        # the abstract base class itself is not a usable transform
        if isinstance(obj, type)
        and issubclass(obj, v2.Transform)
        and obj is not v2.Transform
    }


def _normalise_name(name: str) -> str:
    """Lower-case a transform name and drop underscores, for name matching."""
    return name.replace("_", "").lower()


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


def _outside_unit_interval(values: torch.Tensor) -> torch.Tensor:
    """Elementwise test for values outside [0, 1]; NaN counts as outside."""
    return ~((values >= 0) & (values <= 1))


def _make_meta(config: "_WeightsFileConfig") -> ModelMeta:
    """Describe a model with weights files: its info and weights source, with a default card."""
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


# -------------------------------------------------- configs of models with weights files


class _WeightsFileConfig(ModelConfig):
    """The keys of the backends (YOLO, SpeciesNet) that are described by their config and load
    weights from a path or a Hub file."""

    info: InfoConfig
    model_path: str | Path | None = None
    hf_repo: str | None = None
    hf_filename: str | None = None
    hf_revision: str | None = None


# --------------------------------------------------------------------------- YOLO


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


class _YoloConfig(_WeightsFileConfig):
    """The keys both YOLO roles share: preprocessing and exactly one weights source."""

    preprocessing: EmptyIfNone[dict[str, dict[str, Any]]]

    @field_validator("preprocessing")
    @classmethod
    def _reject_unknown_transforms(
        cls, preprocessing: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Names are checked here, so a typo fails before the weights are downloaded."""
        available = _available_transforms()
        unknown = [
            name for name in preprocessing if _normalise_name(name) not in available
        ]
        if unknown:
            raise ValueError(
                f"unknown torchvision v2 transforms in preprocessing: {unknown}"
            )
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
        preprocessing: torchvision v2 transforms, see `build_transform`; may be empty.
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
        preprocessing: torchvision v2 transforms, see `build_transform`; may be empty.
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
            TypeError, ValueError: A transform rejects its arguments, the weights are for
                another task, or `label_map` has keys that are no class names of the model.
            FileNotFoundError: The weights do not exist and are no ultralytics asset name.
            WeightsDownloadError: The weights could not be downloaded from the Hub.
        """
        # Build the transform before resolving weights: bad arguments fail before a download.
        transform = build_transform(config.preprocessing)
        weights = resolve_weights(
            config.model_path, config.hf_repo, config.hf_filename, config.hf_revision
        )
        return cls(
            meta=_make_meta(config),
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
            TypeError, ValueError: A transform rejects its arguments, the weights are for
                another task, or the number of classes differs from the model's.
            FileNotFoundError: The weights do not exist and are no ultralytics asset name.
            WeightsDownloadError: The weights could not be downloaded from the Hub.
        """
        transform = build_transform(config.preprocessing)
        weights = resolve_weights(
            config.model_path, config.hf_repo, config.hf_filename, config.hf_revision
        )
        return cls(
            meta=_make_meta(config),
            model=_load_yolo(weights, cls.TASK, cls),
            transform=transform,
            classes=config.classes,
        )

    def _probabilities(self, image: Image.Image) -> torch.Tensor:
        """Classify one PIL image."""
        # clone: ultralytics computes under inference mode; callers get an ordinary tensor
        result = _run_yolo(self.model, self.transform, image)
        return result.probs.data.cpu().float().clone()


# --------------------------------------------------------------------------- ONNX


def _onnx_types() -> tuple[type["OnnxBundle"], type["OnnxRunner"]]:
    """Load ONNX classes on demand; Python caches the modules across calls."""
    # ONNX Runtime initializes native code on import, so defer it until an ONNX model is selected.
    from ml_pipeline.models.onnx_bundle import OnnxBundle
    from ml_pipeline.models.onnx_runtime import OnnxRunner

    return OnnxBundle, OnnxRunner


def _load_onnx_bundle(
    role: Literal["classifier", "detector"], config: "_OnnxConfig"
) -> tuple[ModelMeta, "OnnxBundle"]:
    """Load the configured bundle and take the model's metadata from it."""
    OnnxBundle, _ = _onnx_types()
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


def _build_onnx_runner(bundle: "OnnxBundle") -> "OnnxRunner":
    """Prepare the CPU session and validate the graph against its manifest."""
    _, OnnxRunner = _onnx_types()
    return OnnxRunner(Path(bundle.graph_path), bundle.manifest)


class _OnnxConfig(ModelConfig):
    """The keys both ONNX roles share: exactly one bundle source. Everything else about the model
    is in the bundle's manifest. It lives here, not with the bundle, so that parsing a config
    does not import ONNX Runtime."""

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

    def __init__(self, *, meta: ModelMeta, runner: "OnnxRunner", classes: Taxonomy):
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
            runner=_build_onnx_runner(bundle),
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

    The graph and preprocessing must preserve box coordinates normalized to the original
    image. Rows with a score of zero are padding. Class indices index the manifest labels.
    Build it from a bundle with `from_config`.

    Args:
        meta: The model's metadata.
        runner: The prepared ONNX session and preprocessing.
        labels: The manifest labels in class index order.
        label_map: Renaming of the labels, see `Detector`.
    """

    Config: ClassVar[type[ModelConfig]] = OnnxDetectorConfig

    def __init__(
        self,
        *,
        meta: ModelMeta,
        runner: "OnnxRunner",
        labels: Sequence[str],
        label_map: Mapping[str, str],
    ):
        super().__init__(meta=meta, labels=labels, label_map=label_map)
        self.runner = runner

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
            runner=_build_onnx_runner(bundle),
            labels=bundle.manifest.classes,
            label_map=config.label_map,
        )

    def _raw_boxes(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Detect boxes in one image and check the graph's output."""
        rows = self.runner.run(self.runner.transform(image))[0]
        if _outside_unit_interval(rows[:, 4]).any():
            raise ValueError("ONNX detector scores must lie in [0, 1]")
        # Mask computed once: padding (score 0) and rows below conf_limit are dropped here, and
        # only kept rows must carry valid boxes and class indices.
        kept = rows[(rows[:, 4] > 0) & (rows[:, 4] >= self.meta.conf_limit)]
        self._check_kept_rows(kept)
        labels = [self.labels[int(class_index)] for class_index in kept[:, 5].tolist()]
        return kept[:, :4], kept[:, 4], labels

    def _check_kept_rows(self, rows: torch.Tensor) -> None:
        """Raise ValueError for kept rows with invalid boxes or class indices."""
        xyxy, class_index = rows[:, :4], rows[:, 5]
        if _outside_unit_interval(xyxy).any():
            raise ValueError(
                "detector box corners must lie in [0, 1] (relative coordinates)"
            )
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


# --------------------------------------------------------------------- SpeciesNet

# The SDK's predict only echoes its filepath into the result; models never see paths.
SDK_FILEPATH_PLACEHOLDER = "<in-memory image>"


def _construct_sdk(sdk_class: type, weights: str | Path, **kwargs) -> Any:
    """Construct an SDK component for a model folder or id.

    Callers pass the SDK class they look up at call time, so tests can replace it.

    Raises:
        ValueError: A local model folder's info.json lacks an entry.
    """
    try:
        return sdk_class(str(weights), **kwargs)
    except KeyError as error:
        # anticipated: a local model folder whose info.json lacks an entry
        raise ValueError(
            f"SpeciesNet model {weights}: info.json lacks {error}"
        ) from error


class _SpeciesnetConfig(_WeightsFileConfig):
    """The keys both SpeciesNet roles share. The SDK preprocesses images itself and loads a model
    folder, so `preprocessing` must be empty and single-file Hub weights are refused."""

    preprocessing: EmptyIfNone[dict[str, Any]]
    model_path: str | Path

    @field_validator("preprocessing")
    @classmethod
    def _require_empty(cls, preprocessing: dict[str, Any]) -> dict[str, Any]:
        """The key is required like for YOLO, but must not name transforms."""
        if preprocessing:
            raise ValueError(
                "SpeciesNet preprocesses images itself; its preprocessing node must be empty"
            )
        return preprocessing

    @model_validator(mode="after")
    def _refuse_hub_file(self) -> Self:
        """The Hub keys are declared only to explain why they cannot be used, which an
        "unknown key" error would not."""
        if self.hf_repo is not None:
            raise ValueError(
                "hf_repo + hf_filename fetch a single file, but a SpeciesNet model is a folder; "
                "use model_path with a local model folder, a kaggle: id or an hf: id instead"
            )
        elif self.hf_filename is not None or self.hf_revision is not None:
            raise ValueError(
                "hf_filename / hf_revision are only valid together with hf_repo"
            )
        return self


class SpeciesnetDetectorConfig(_SpeciesnetConfig, DetectorConfig):
    """Config of a `SpeciesnetDetector`.

    Attributes:
        info: Name, version and description of the model.
        preprocessing: Must be empty (`{}` or `None`).
        model_path: Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an
            `hf:` id; the SDK downloads and caches remote models. Defaults to v4.0.3b.
        hf_repo: Not supported; use an `hf:` id as `model_path` instead.
        hf_filename: Not supported, like `hf_repo`.
        hf_revision: Not supported, like `hf_repo`.
    """

    DEFAULT_MODEL_PATH: ClassVar[str] = "kaggle:google/speciesnet/pyTorch/v4.0.3b/1"
    MIN_CONF_LIMIT: ClassVar[float] = 0.01  # the SDK's fixed DETECTION_THRESHOLD

    type: Literal["SpeciesnetDetector"]
    model_path: str | Path = DEFAULT_MODEL_PATH

    @field_validator("conf_limit")
    @classmethod
    def _require_sdk_floor(cls, conf_limit: float) -> float:
        """A lower limit would silently have no effect."""
        if conf_limit < cls.MIN_CONF_LIMIT:
            raise ValueError(
                f"SpeciesNet drops boxes below {cls.MIN_CONF_LIMIT}; conf_limit must be >= that"
            )
        return conf_limit


class SpeciesnetClassifierConfig(_SpeciesnetConfig, ClassifierConfig):
    """Config of a `SpeciesnetClassifier`.

    Attributes:
        info: Name, version and description of the model.
        preprocessing: Must be empty (`{}` or `None`).
        model_path: Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an
            `hf:` id; the SDK downloads and caches remote models. Defaults to v4.0.3a.
        hf_repo: Not supported; use an `hf:` id as `model_path` instead.
        hf_filename: Not supported, like `hf_repo`.
        hf_revision: Not supported, like `hf_repo`.
    """

    DEFAULT_MODEL_PATH: ClassVar[str] = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"

    type: Literal["SpeciesnetClassifier"]
    model_path: str | Path = DEFAULT_MODEL_PATH


class SpeciesnetDetector(Detector):
    """SpeciesNet's detector component (MegaDetector), returning all boxes with their SDK label.

    Labels are `animal`, `human` and `vehicle`. SpeciesNet preprocesses images itself
    (letterbox to 1280). The SDK drops boxes below 0.01, so `conf_limit` must be >= 0.01 (checked
    by `SpeciesnetDetectorConfig`).

    Kaggle models are downloaded and cached by the SDK (`kagglehub`). If the model's `info.json`
    lists the detector weights as a URL (as v4.0.3b does: MegaDetector v5a on GitHub), the SDK
    also downloads that file with `requests` on first use. Importing the SDK makes Pillow load
    truncated images process-wide (`PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True`).

    Args:
        meta: The model's metadata.
        sdk: The loaded SDK detector, already on the CPU.
        label_map: Renaming of the labels, see `Detector`; keys must be in `LABELS`.
    """

    LABELS = ("animal", "human", "vehicle")  # speciesnet.constants.Detection
    Config: ClassVar[type[ModelConfig]] = SpeciesnetDetectorConfig

    def __init__(
        self, *, meta: ModelMeta, sdk: SpeciesNetDetector, label_map: Mapping[str, str]
    ):
        super().__init__(meta=meta, labels=self.LABELS, label_map=label_map)
        self.sdk = sdk

    @classmethod
    def from_config(cls, config: SpeciesnetDetectorConfig) -> Self:
        """Build the detector from its parsed config, loading the SDK model on the CPU.

        Args:
            config: The parsed config.

        Returns:
            The detector.

        Raises:
            ValueError: A model folder whose info.json lacks an entry, or `label_map` has keys
                that are not in `LABELS`.
        """
        sdk = _construct_sdk(SpeciesNetDetector, config.model_path)
        # The SDK picks cuda/mps/cpu itself and has no device argument; `predict` reads these
        # instance attributes, so setting them is how inference is kept on the CPU. (On a GPU
        # host the checkpoint is briefly loaded onto the GPU before this move.)
        sdk.device = DEVICE
        sdk.model.to(DEVICE)
        return cls(meta=_make_meta(config), sdk=sdk, label_map=config.label_map)

    def _raw_boxes(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Run the SDK on one image and convert its boxes to relative xyxy corners."""
        # `predict` only accepts RGB PIL images, so `preprocess` never returns None here and the
        # SDK's "failures" result (which has no "detections") cannot occur.
        prediction = self.sdk.predict(
            SDK_FILEPATH_PLACEHOLDER, self.sdk.preprocess(image)
        )
        detections = prediction["detections"]
        xyxy = torch.tensor(
            [
                [x, y, x + width, y + height]
                for x, y, width, height in (d["bbox"] for d in detections)
            ],
            dtype=torch.float32,
        ).reshape(-1, 4)
        scores = torch.tensor([d["conf"] for d in detections], dtype=torch.float32)
        return xyxy, scores, [d["label"] for d in detections]


class SpeciesnetClassifier(Classifier):
    """SpeciesNet's classifier component on a crop, without SpeciesNet's geofencing and rollup.

    Only crop classifiers (`always_crop` models such as v4.0.3a) are accepted: the pipeline
    hands over the crop of one detection, which the SDK resizes to 480x480 itself. The taxonomy
    of each class comes from the model's label file (`uuid;class;order;family;genus;species;common
    name`); empty label fields become `None`. Only the simple rollup of `Classifier` applies.
    Inference runs on CPU.

    Kaggle models are downloaded and cached by the SDK (`kagglehub`); as for the detector, the
    SDK also fetches the MegaDetector weights listed in the model's `info.json` on first use.

    Args:
        meta: The model's metadata.
        sdk: The loaded SDK classifier, on the CPU.

    Raises:
        ValueError: The model is not a crop classifier, a label line is not a taxonomy, has a
            taxonomy gap, or the label lines are not unique.
    """

    CROP_MODEL_TYPE = "always_crop"  # the SDK's model type of crop classifiers
    Config: ClassVar[type[ModelConfig]] = SpeciesnetClassifierConfig

    def __init__(self, *, meta: ModelMeta, sdk: SpeciesNetClassifier):
        model_type = sdk.model_info.type_
        if model_type != self.CROP_MODEL_TYPE:
            raise ValueError(
                f"{meta.weights} is a '{model_type}' SpeciesNet model; classifying crops needs an "
                f"'{self.CROP_MODEL_TYPE}' model such as "
                f"{SpeciesnetClassifierConfig.DEFAULT_MODEL_PATH}"
            )
        # by index, not dict order: label line i belongs to model output i
        label_lines = [sdk.labels[index] for index in range(len(sdk.labels))]
        # The SDK reports classes by label line, sorted by score, so lines must be unique (each
        # starts with its uuid; several taxa do occur twice with different uuids).
        self._label_index = {line: index for index, line in enumerate(label_lines)}
        if len(self._label_index) != len(label_lines):
            raise ValueError(
                f"the label lines of SpeciesNet model {meta.weights} are not unique"
            )
        super().__init__(
            meta=meta,
            classes=Taxonomy([_taxon_from_label(line) for line in label_lines]),
        )
        self.sdk = sdk

    @classmethod
    def from_config(cls, config: SpeciesnetClassifierConfig) -> Self:
        """Build the classifier from its parsed config, loading the SDK model on the CPU.

        Args:
            config: The parsed config.

        Returns:
            The classifier.

        Raises:
            ValueError: A model folder whose info.json lacks an entry, or an invalid model (see
                the class).
        """
        sdk = _construct_sdk(SpeciesNetClassifier, config.model_path, device=DEVICE)
        return cls(meta=_make_meta(config), sdk=sdk)

    def _probabilities(self, image: Image.Image) -> torch.Tensor:
        """Classify the whole crop and return the probabilities in label order."""
        # The whole crop is the only box: the pipeline already cut the detection out.
        crops = self.sdk.preprocess(
            image,
            bboxes=[BBox(xmin=0.0, ymin=0.0, width=1.0, height=1.0)],
        )
        prediction = self.sdk.predict(SDK_FILEPATH_PLACEHOLDER, crops, num_classes=None)
        (classification,) = prediction["classifications_list"]
        probabilities = torch.zeros(len(self._label_index))
        for line, score in zip(classification["classes"], classification["scores"]):
            probabilities[self._label_index[line]] = score
        return probabilities


def _taxon_from_label(line: str) -> Taxon:
    """Turn a SpeciesNet label line (`uuid;class;order;family;genus;species;common name`) into a
    Taxon; empty fields become None, kingdom and phylum are not part of the label.

    Raises:
        ValueError: The line does not have the seven fields.
    """
    fields = line.split(";")
    if len(fields) != 7:
        raise ValueError(
            f"SpeciesNet label lines have 7 ';'-separated fields, got {line!r}"
        )
    _, class_name, order, family, genus, species, common_name = (
        field or None for field in fields
    )
    return Taxon(
        class_name=class_name,
        order=order,
        family=family,
        genus=genus,
        species=species,
        common_name=common_name,
    )


# ---------------------------------------------------------------------- config files


def read_config(path: str | Path) -> dict[str, Any]:
    """Read a model config file.

    Args:
        path: The YAML config file.

    Returns:
        Its top-level mapping, including the `type` key.

    Raises:
        FileNotFoundError: The config file does not exist.
        UnicodeDecodeError: The file is not UTF-8 text.
        yaml.YAMLError: The file is not valid YAML.
        TypeError: The file's top level is not a mapping.
    """
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, Mapping):
        raise TypeError(f"config {path} must contain a mapping at the top level")
    return dict(config)


def parse_config(values: Mapping[str, Any]) -> ModelConfig:
    """Validate a model config, without loading anything.

    Args:
        values: The config mapping, e.g. from `read_config` or uploaded by a client. Its
            required `type` key names the model class. It is not changed.

    Returns:
        The config, an instance of that class' `Config`.

    Raises:
        TypeError: `values` is not a mapping.
        ValueError: `type` is missing or names no model class.
        pydantic.ValidationError: A key is missing, unknown or has an invalid value.
    """
    return model_class_of(values).Config.model_validate(values)


def build_model(config: ModelConfig) -> Detector | Classifier:
    """Build the model a parsed config describes, loading its artifacts.

    Args:
        config: The config, from `parse_config`.

    Returns:
        The model.

    Raises:
        TypeError, ValueError: The loaded artifacts do not fit the config (see the class'
            `from_config`).
        OSError, ImportError, RuntimeError: The weights cannot be loaded.
        WeightsDownloadError: Weights could not be downloaded from the Hugging Face Hub.
    """
    return model_class_of({"type": config.type}).from_config(config)


def model_class_of(
    config: Mapping[str, Any],
) -> type[Detector] | type[Classifier]:
    """The model class a config's `type` key names, without building the model.

    Args:
        config: A config mapping.

    Returns:
        The model class.

    Raises:
        TypeError: `config` is not a mapping.
        ValueError: `type` is missing or names no model class.
    """
    if not isinstance(config, Mapping):
        raise TypeError(
            f"a model config must be a mapping, got {type(config).__name__}"
        )
    model_type = config.get("type")
    match model_type:
        case "YoloDetector":
            return YoloDetector
        case "SpeciesnetDetector":
            return SpeciesnetDetector
        case "OnnxDetector":
            return OnnxDetector
        case "YoloClassifier":
            return YoloClassifier
        case "SpeciesnetClassifier":
            return SpeciesnetClassifier
        case "OnnxClassifier":
            return OnnxClassifier
        case _:
            raise ValueError(
                "config key `type` must be one of YoloDetector, SpeciesnetDetector, OnnxDetector, "
                f"YoloClassifier, SpeciesnetClassifier, OnnxClassifier; got {model_type!r}"
            )


def load_model(path: str | Path) -> Detector | Classifier:
    """Build a model from a YAML config file.

    Args:
        path: The YAML config file.

    Returns:
        The model.

    Raises:
        See `read_config`, `parse_config` and `build_model`.
    """
    return build_model(parse_config(read_config(path)))
