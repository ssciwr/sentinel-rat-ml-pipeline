"""Model handling: build detectors and classifiers from configs and run them on one image.

Every model follows one contract:

- each backend class is a `core.Detector` or `core.Classifier` built from loaded artifacts by its
  keyword-only constructor; its `from_config` classmethod validates a config's keys, loads the
  artifacts and calls it. `build_model` does this for a config mapping with a `type` key naming
  the class (`read_config` reads such a mapping from a YAML file, `load_model` does both);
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

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import torch
import yaml
from PIL import Image
from speciesnet.classifier import SpeciesNetClassifier
from speciesnet.detector import SpeciesNetDetector
from speciesnet.utils import BBox
from torchvision.transforms import v2
from ultralytics import YOLO
from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

from ml_pipeline.core import hub
from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.rollup import TaxonomyRollup
from ml_pipeline.core.types import ModelInfo, ModelMeta, Taxon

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

    Args:
        preprocessing: The node; an empty mapping or `None` (a bare YAML key) means no transform.

    Returns:
        The composed transform, or `v2.Identity()` for an empty node.

    Raises:
        TypeError: The node or a transform's kwargs are not mappings, or a name is not a string.
        ValueError: A name does not match a concrete v2 transform.
    """
    if preprocessing is None:
        return v2.Identity()
    if not isinstance(preprocessing, Mapping):
        raise TypeError(
            f"preprocessing must be a mapping of transform names to kwargs, got {preprocessing!r}"
        )

    available = _available_transforms()
    transforms = []
    for name, kwargs in preprocessing.items():
        if not isinstance(name, str):
            raise TypeError(
                f"transform names in preprocessing must be strings, got {name!r}"
            )
        transform_class = available.get(_normalise_name(name))
        if transform_class is None:
            raise ValueError(
                f"unknown torchvision v2 transform in preprocessing: {name!r}"
            )
        if not isinstance(kwargs, Mapping):
            raise TypeError(
                f"kwargs of transform {name!r} must be a mapping, got {kwargs!r}"
            )
        transforms.append(transform_class(**kwargs))

    if not transforms:
        # v2.Compose([]) raises, so an empty node needs its own explicit identity
        return v2.Identity()
    return v2.Compose(transforms)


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
    keep their meaning. Each backend's loader reports missing files.

    Args:
        model_path: Local weights (or a backend identifier).
        hf_repo: Hugging Face Hub repository id.
        hf_filename: File inside `hf_repo`; required with `hf_repo`.
        hf_revision: Optional branch, tag or commit of `hf_repo`.

    Returns:
        `model_path` unchanged, or the local path of the downloaded Hub file.

    Raises:
        ValueError: Not exactly one weights source, or incomplete/stray Hub arguments.
        WeightsDownloadError: The Hub file could not be downloaded.
    """
    if model_path is not None and hf_repo is not None:
        raise ValueError("give either model_path or hf_repo, not both")
    elif model_path is None and hf_repo is None:
        raise ValueError(
            "no weights source: give model_path or hf_repo (+ hf_filename)"
        )
    elif model_path is not None:
        if hf_filename is not None or hf_revision is not None:
            raise ValueError(
                "hf_filename / hf_revision are only valid together with hf_repo"
            )
        return model_path
    else:
        if hf_filename is None:
            raise ValueError(
                "hf_repo needs hf_filename: the file to download from the repository"
            )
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


def _validate_conf_limit(conf_limit: Any) -> None:
    """Reject non-numeric confidence limits and values outside [0, 1] (including NaN)."""
    if isinstance(conf_limit, bool) or not isinstance(conf_limit, (int, float)):
        raise TypeError(f"conf_limit must be a number, got {conf_limit!r}")
    if not 0.0 <= conf_limit <= 1.0:
        raise ValueError(f"conf_limit must be in [0, 1], got {conf_limit}")


def _validated_info(info: Any) -> ModelInfo:
    """Validate a model's `info`; misspelled keys are errors, not silently dropped.

    The check is done here rather than with `extra="forbid"` on `ModelInfo`, so the API schema
    stays unchanged.
    """
    if isinstance(info, Mapping):
        unknown = sorted(
            set(info) - set(ModelInfo.model_fields), key=str
        )  # YAML keys may be non-strings
        if unknown:
            raise ValueError(
                f"unknown info keys {unknown}; allowed: {list(ModelInfo.model_fields)}"
            )
    return ModelInfo.model_validate(info)


def _validated_label_map(label_map: Any) -> dict[str, str]:
    """Check a `label_map` node: a mapping of non-empty label strings; `None` means no renaming."""
    if label_map is None:
        return {}
    if not isinstance(label_map, Mapping):
        raise TypeError(
            f"label_map must be a mapping of model labels to output labels, got {label_map!r}"
        )
    for source, target in label_map.items():
        if not isinstance(source, str) or not isinstance(target, str):
            raise TypeError(
                f"label_map entries must map strings to strings, got {source!r}: {target!r}"
            )
        if source == "" or target == "":
            raise ValueError(
                f"label_map entries must not be empty strings, got {source!r}: {target!r}"
            )
    return dict(label_map)


def _validated_labels(labels: Any) -> tuple[str, ...]:
    """Check detector labels: a non-empty sequence of unique, non-empty strings."""
    if isinstance(labels, str) or not isinstance(labels, Sequence):
        raise TypeError(f"labels must be a list of label strings, got {labels!r}")
    if not all(isinstance(label, str) for label in labels):
        raise TypeError(f"labels must be strings, got {labels!r}")
    if len(labels) == 0:
        raise ValueError("labels must name at least one class")
    if any(label == "" for label in labels):
        raise ValueError(f"labels must not be empty strings, got {labels!r}")
    if len(set(labels)) != len(labels):
        raise ValueError(f"labels must be unique, got {labels!r}")
    return tuple(labels)


def _outside_unit_interval(values: torch.Tensor) -> torch.Tensor:
    """Elementwise test for values outside [0, 1]; NaN counts as outside."""
    return ~((values >= 0) & (values <= 1))


def _make_meta(
    info: Any,
    conf_limit: Any,
    model_path: str | Path | None,
    hf_repo: str | None,
    hf_filename: str | None,
    hf_revision: str | None,
) -> ModelMeta:
    """Validate `info` and `conf_limit` and describe the weights source, with a default card."""
    validated_info = _validated_info(info)
    _validate_conf_limit(conf_limit)
    weights = _describe_weights(model_path, hf_repo, hf_filename, hf_revision)
    return ModelMeta(
        info=validated_info,
        conf_limit=conf_limit,
        weights=weights,
        card=_default_card(validated_info, weights),
    )


def _validated_classes(classes: Any) -> list[Taxon]:
    """Validate a `classes` config node: a non-empty list of taxonomy entries.

    Raises:
        TypeError: `classes` is not a list.
        ValueError: `classes` is empty or an entry is invalid.
    """
    if isinstance(classes, (str, Mapping)) or not isinstance(classes, Sequence):
        raise TypeError(f"classes must be a list of taxonomy entries, got {classes!r}")
    if len(classes) == 0:
        raise ValueError("classes must have one taxonomy entry per model output")
    taxa = [Taxon.model_validate(entry) for entry in classes]
    # Building the rollup (and discarding it) rejects taxonomy gaps before any weights are loaded
    # or downloaded; phase 4 moves this check to config parsing.
    TaxonomyRollup(taxa)
    return taxa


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
    def from_config(
        cls,
        *,
        info: ModelInfo | Mapping[str, Any],
        preprocessing: Mapping[str, Mapping[str, Any]] | None,
        conf_limit: float,
        model_path: str | Path | None = None,
        hf_repo: str | None = None,
        hf_filename: str | None = None,
        hf_revision: str | None = None,
        label_map: Mapping[str, str] | None = None,
    ) -> Self:
        """Build the detector from config keys, loading its weights.

        `model_path` may be an ultralytics asset name such as `yolo26n.pt` (see `_load_yolo`).

        Args:
            info: Name, version and description of the model (a `ModelInfo` or its mapping).
            preprocessing: torchvision v2 transforms, see `build_transform`; may be empty.
            conf_limit: Minimum confidence in [0, 1] of returned boxes.
            model_path: Local weights or ultralytics asset name.
            hf_repo: Hugging Face Hub repository with the weights (instead of `model_path`).
            hf_filename: File in `hf_repo`.
            hf_revision: Optional revision of `hf_repo`.
            label_map: Optional renaming of the model's class names.

        Returns:
            The detector.

        Raises:
            TypeError: An argument has the wrong type.
            ValueError: An argument is invalid, the weights are for another task, or `label_map`
                has keys that are no class names of the model.
            FileNotFoundError: The weights do not exist and are no ultralytics asset name.
        """
        validated_label_map = _validated_label_map(label_map)
        meta = _make_meta(
            info, conf_limit, model_path, hf_repo, hf_filename, hf_revision
        )
        # Build the transform before resolving weights: a config typo fails before a download.
        transform = build_transform(preprocessing)
        weights = resolve_weights(model_path, hf_repo, hf_filename, hf_revision)
        return cls(
            meta=meta,
            model=_load_yolo(weights, cls.TASK, cls),
            transform=transform,
            label_map=validated_label_map,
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
        ValueError: See `Classifier`, or the number of classes differs from the model's.
    """

    TASK = "classify"

    def __init__(
        self,
        *,
        meta: ModelMeta,
        model: YOLO,
        transform: v2.Transform,
        classes: Sequence[Taxon],
    ):
        super().__init__(meta=meta, classes=classes)
        if len(self.classes) != len(model.names):
            raise ValueError(
                f"{len(self.classes)} taxonomy entries for a model with {len(model.names)} classes"
            )
        self.model = model
        self.transform = transform

    @classmethod
    def from_config(
        cls,
        *,
        info: ModelInfo | Mapping[str, Any],
        preprocessing: Mapping[str, Mapping[str, Any]] | None,
        conf_limit: float,
        classes: Sequence[Mapping[str, Any]],
        model_path: str | Path | None = None,
        hf_repo: str | None = None,
        hf_filename: str | None = None,
        hf_revision: str | None = None,
    ) -> Self:
        """Build the classifier from config keys, loading its weights.

        `model_path` may be an ultralytics asset name such as `yolo26n-cls.pt`.

        Args:
            info: Name, version and description of the model (a `ModelInfo` or its mapping).
            preprocessing: torchvision v2 transforms, see `build_transform`; may be empty.
            conf_limit: Minimum confidence in [0, 1] of returned classifications.
            classes: One taxonomy mapping (fields of `Taxon`) per model output index, in order.
            model_path: Local weights or ultralytics asset name.
            hf_repo: Hugging Face Hub repository with the weights (instead of `model_path`).
            hf_filename: File in `hf_repo`.
            hf_revision: Optional revision of `hf_repo`.

        Returns:
            The classifier.

        Raises:
            TypeError: `classes` is not a list, or another argument has the wrong type.
            ValueError: An argument is invalid, `classes` has an invalid entry or a taxonomy
                gap, the weights are for another task, or the number of classes differs from the
                model's.
            FileNotFoundError: The weights do not exist and are no ultralytics asset name.
        """
        validated_classes = _validated_classes(classes)
        meta = _make_meta(
            info, conf_limit, model_path, hf_repo, hf_filename, hf_revision
        )
        transform = build_transform(preprocessing)
        weights = resolve_weights(model_path, hf_repo, hf_filename, hf_revision)
        return cls(
            meta=meta,
            model=_load_yolo(weights, cls.TASK, cls),
            transform=transform,
            classes=validated_classes,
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
    role: Literal["classifier", "detector"],
    conf_limit: Any,
    bundle_path: str | Path | None,
    hf_repo: str | None,
    hf_revision: str | None,
) -> tuple[ModelMeta, "OnnxBundle"]:
    """Validate `conf_limit`, resolve the bundle and take the model's metadata from it."""
    _validate_conf_limit(conf_limit)
    OnnxBundle, _ = _onnx_types()
    bundle = OnnxBundle.load(
        role, bundle_path=bundle_path, hf_repo=hf_repo, hf_revision=hf_revision
    )
    # The serving manifest owns the model's identity, weights location and card.
    meta = ModelMeta(
        info=_validated_info(bundle.manifest.info.model_dump()),
        conf_limit=conf_limit,
        weights=bundle.weights,
        card=bundle.card,
    )
    return meta, bundle


def _build_onnx_runner(bundle: "OnnxBundle") -> "OnnxRunner":
    """Prepare the CPU session and validate the graph against its manifest."""
    _, OnnxRunner = _onnx_types()
    return OnnxRunner(Path(bundle.graph_path), bundle.manifest)


class OnnxClassifier(Classifier):
    """Classifier that reads the graph's normalized probabilities in manifest class order.

    Build it from a bundle with `from_config`. The runner holds the bundle's compiled
    preprocessing, which the manifest owns completely.

    Args:
        meta: The model's metadata.
        runner: The prepared ONNX session and preprocessing.
        classes: The manifest's taxa in output order.
    """

    def __init__(
        self, *, meta: ModelMeta, runner: "OnnxRunner", classes: Sequence[Taxon]
    ):
        super().__init__(meta=meta, classes=classes)
        self.runner = runner

    @classmethod
    def from_config(
        cls,
        *,
        conf_limit: float,
        bundle_path: str | Path | None = None,
        hf_repo: str | None = None,
        hf_revision: str | None = None,
    ) -> Self:
        """Build the classifier from a local or Hub bundle.

        Args:
            conf_limit: Minimum score for returned classifications.
            bundle_path: Local directory containing the model bundle.
            hf_repo: Hugging Face repository containing the bundle, instead of bundle_path.
            hf_revision: Full commit hash when using hf_repo.

        Returns:
            The classifier.

        Raises:
            TypeError: An argument has the wrong type.
            ValueError: An argument or the bundle is invalid, or the bundle is no classifier.
            FileNotFoundError: A local bundle file is missing.
        """
        meta, bundle = _load_onnx_bundle(
            "classifier", conf_limit, bundle_path, hf_repo, hf_revision
        )
        classes = _validated_classes(bundle.manifest.classes)
        return cls(meta=meta, runner=_build_onnx_runner(bundle), classes=classes)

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
    def from_config(
        cls,
        *,
        conf_limit: float,
        bundle_path: str | Path | None = None,
        hf_repo: str | None = None,
        hf_revision: str | None = None,
        label_map: Mapping[str, str] | None = None,
    ) -> Self:
        """Build the detector from a local or Hub bundle.

        Args:
            conf_limit: Minimum score for returned detections.
            bundle_path: Local directory containing the model bundle.
            hf_repo: Hugging Face repository containing the bundle, instead of bundle_path.
            hf_revision: Full commit hash when using hf_repo.
            label_map: Optional mapping from graph labels to detection labels.

        Returns:
            The detector.

        Raises:
            TypeError: An argument has the wrong type.
            ValueError: An argument or the bundle is invalid, or the bundle is no detector.
            FileNotFoundError: A local bundle file is missing.
        """
        validated_label_map = _validated_label_map(label_map)
        meta, bundle = _load_onnx_bundle(
            "detector", conf_limit, bundle_path, hf_repo, hf_revision
        )
        labels = _validated_labels(bundle.manifest.classes)
        return cls(
            meta=meta,
            runner=_build_onnx_runner(bundle),
            labels=labels,
            label_map=validated_label_map,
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


def _check_speciesnet_args(hf_repo: str | None, preprocessing: Any) -> None:
    """Reject arguments the SpeciesNet SDK models cannot use, before anything is loaded.

    Raises:
        NotImplementedError: `hf_repo` was given (it fetches one file; a SpeciesNet model is a folder).
        TypeError: `preprocessing` is not a mapping.
        ValueError: `preprocessing` is not empty (the SDK preprocesses images itself).
    """
    if hf_repo is not None:
        raise NotImplementedError(
            "hf_repo + hf_filename fetch a single file, but a SpeciesNet model is a folder; use "
            "model_path with a local model folder, a kaggle: id or an hf: id instead"
        )
    if preprocessing is not None and not isinstance(preprocessing, Mapping):
        raise TypeError(
            f"preprocessing must be a mapping of transform names to kwargs, got {preprocessing!r}"
        )
    if preprocessing is not None and len(preprocessing) != 0:
        raise ValueError(
            "SpeciesNet preprocesses images itself; its preprocessing node must be empty"
        )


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


class SpeciesnetDetector(Detector):
    """SpeciesNet's detector component (MegaDetector), returning all boxes with their SDK label.

    Labels are `animal`, `human` and `vehicle`. SpeciesNet preprocesses images itself
    (letterbox to 1280). The SDK drops boxes below 0.01, so `conf_limit` must be >= 0.01 (checked
    by `from_config`).

    Kaggle models are downloaded and cached by the SDK (`kagglehub`). If the model's `info.json`
    lists the detector weights as a URL (as v4.0.3b does: MegaDetector v5a on GitHub), the SDK
    also downloads that file with `requests` on first use. Importing the SDK makes Pillow load
    truncated images process-wide (`PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True`).

    Args:
        meta: The model's metadata.
        sdk: The loaded SDK detector, already on the CPU.
        label_map: Renaming of the labels, see `Detector`; keys must be in `LABELS`.
    """

    DEFAULT_MODEL_PATH = "kaggle:google/speciesnet/pyTorch/v4.0.3b/1"
    LABELS = ("animal", "human", "vehicle")  # speciesnet.constants.Detection
    MIN_CONF_LIMIT = 0.01  # the SDK's fixed DETECTION_THRESHOLD

    def __init__(
        self, *, meta: ModelMeta, sdk: SpeciesNetDetector, label_map: Mapping[str, str]
    ):
        super().__init__(meta=meta, labels=self.LABELS, label_map=label_map)
        self.sdk = sdk

    @classmethod
    def from_config(
        cls,
        *,
        info: ModelInfo | Mapping[str, Any],
        preprocessing: Mapping[str, Mapping[str, Any]] | None,
        conf_limit: float,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        hf_repo: str | None = None,
        hf_filename: str | None = None,
        hf_revision: str | None = None,
        label_map: Mapping[str, str] | None = None,
    ) -> Self:
        """Build the detector from config keys, loading the SDK model on the CPU.

        Args:
            info: Name, version and description of the model (a `ModelInfo` or its mapping).
            preprocessing: Must be empty (`{}` or `None`).
            conf_limit: Minimum box score, in [0.01, 1].
            model_path: Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an
                `hf:` id; the SDK downloads and caches remote models. Defaults to v4.0.3b.
            hf_repo: Not supported: it fetches one file, but a SpeciesNet model is a folder (use
                an `hf:` id as `model_path` instead).
            hf_filename: Only valid with `hf_repo`.
            hf_revision: Only valid with `hf_repo`.
            label_map: Optional renaming of `LABELS`.

        Returns:
            The detector.

        Raises:
            NotImplementedError: `hf_repo` was given.
            TypeError: `preprocessing` is not a mapping, or `conf_limit` is not a number.
            ValueError: Non-empty preprocessing, `conf_limit` < 0.01, an invalid `label_map`, or
                a model folder whose info.json lacks an entry.
        """
        _check_speciesnet_args(hf_repo, preprocessing)
        _validate_conf_limit(
            conf_limit
        )  # type check first, so the comparison below is safe
        if conf_limit < cls.MIN_CONF_LIMIT:
            raise ValueError(
                f"SpeciesNet drops boxes below {cls.MIN_CONF_LIMIT}; conf_limit must be >= that"
            )
        validated_label_map = _validated_label_map(label_map)
        meta = _make_meta(
            info, conf_limit, model_path, hf_repo, hf_filename, hf_revision
        )
        weights = resolve_weights(model_path, hf_repo, hf_filename, hf_revision)
        sdk = _construct_sdk(SpeciesNetDetector, weights)
        # The SDK picks cuda/mps/cpu itself and has no device argument; `predict` reads these
        # instance attributes, so setting them is how inference is kept on the CPU. (On a GPU
        # host the checkpoint is briefly loaded onto the GPU before this move.)
        sdk.device = DEVICE
        sdk.model.to(DEVICE)
        return cls(meta=meta, sdk=sdk, label_map=validated_label_map)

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

    DEFAULT_MODEL_PATH = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"
    CROP_MODEL_TYPE = "always_crop"  # the SDK's model type of crop classifiers

    def __init__(self, *, meta: ModelMeta, sdk: SpeciesNetClassifier):
        model_type = sdk.model_info.type_
        if model_type != self.CROP_MODEL_TYPE:
            raise ValueError(
                f"{meta.weights} is a '{model_type}' SpeciesNet model; classifying crops needs an "
                f"'{self.CROP_MODEL_TYPE}' model such as {self.DEFAULT_MODEL_PATH}"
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
            meta=meta, classes=[_taxon_from_label(line) for line in label_lines]
        )
        self.sdk = sdk

    @classmethod
    def from_config(
        cls,
        *,
        info: ModelInfo | Mapping[str, Any],
        preprocessing: Mapping[str, Mapping[str, Any]] | None,
        conf_limit: float,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        hf_repo: str | None = None,
        hf_filename: str | None = None,
        hf_revision: str | None = None,
    ) -> Self:
        """Build the classifier from config keys, loading the SDK model on the CPU.

        Args:
            info: Name, version and description of the model (a `ModelInfo` or its mapping).
            preprocessing: Must be empty (`{}` or `None`).
            conf_limit: Minimum confidence of a classification, in [0, 1].
            model_path: Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an
                `hf:` id; the SDK downloads and caches remote models. Defaults to v4.0.3a.
            hf_repo: Not supported: it fetches one file, but a SpeciesNet model is a folder (use
                an `hf:` id as `model_path` instead).
            hf_filename: Only valid with `hf_repo`.
            hf_revision: Only valid with `hf_repo`.

        Returns:
            The classifier.

        Raises:
            NotImplementedError: `hf_repo` was given.
            TypeError: `preprocessing` is not a mapping, or `conf_limit` is not a number.
            ValueError: Non-empty preprocessing, `conf_limit` outside [0, 1], a model folder
                whose info.json lacks an entry, or an invalid model (see the class).
        """
        _check_speciesnet_args(hf_repo, preprocessing)
        meta = _make_meta(
            info, conf_limit, model_path, hf_repo, hf_filename, hf_revision
        )
        weights = resolve_weights(model_path, hf_repo, hf_filename, hf_revision)
        sdk = _construct_sdk(SpeciesNetClassifier, weights, device=DEVICE)
        return cls(meta=meta, sdk=sdk)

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


def build_model(config: Mapping[str, Any]) -> Detector | Classifier:
    """Build a model from a config mapping.

    The required `type` key names the model class; all other keys are its constructor arguments,
    so missing required keys and unknown keys raise. `config` itself is not changed.

    Args:
        config: The config, e.g. from `read_config` or uploaded by a client.

    Returns:
        The model.

    Raises:
        TypeError: `config` is not a mapping, or it has missing/unknown keys.
        ValueError: `type` is missing or names no model class, or an argument is invalid.
    """
    model_class = model_class_of(config)
    kwargs = {key: value for key, value in config.items() if key != "type"}
    return model_class.from_config(**kwargs)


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
    """Build a model from a YAML config file (`build_model(read_config(path))`).

    Raises:
        See `read_config` and `build_model`.
    """
    return build_model(read_config(path))
