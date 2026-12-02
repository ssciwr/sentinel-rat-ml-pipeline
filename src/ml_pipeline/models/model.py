"""Model handling: build detectors and classifiers from configs and run them on one image.

Every model follows one contract:

- it is built from keyword arguments or, equivalently, from a config mapping with the same keys
  plus a `type` key naming the model class (`build_model`; `read_config` reads such a mapping
  from a YAML file, `load_model` does both);
- `info` (name, version, description) names the model in API responses;
- model artifacts come from a local path or the Hugging Face Hub. ONNX uses a bundle with a
  versioned serving manifest; the other backends use their existing weights and config;
- preprocessing uses the model's torchvision v2 transforms or the backend's built-in transforms;
- `predict(image)` takes one RGB PIL image (loading files is the caller's job), preprocesses it,
  runs the model and returns `(probabilities, payload)`: detectors return box scores and labelled
  `Detection`s, classifiers return the full probability vector and `Classification`s (of the
  classes that reach the confidence limit or, if none does, of higher taxa, see `models.rollup`).

There is no batching: every call processes one image. All inference runs on CPU.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

# httpx2 is huggingface_hub's HTTP client (a dependency of it); its network errors are no OSErrors
import httpx2
import torch
import yaml
from huggingface_hub import hf_hub_download
from PIL import Image
from speciesnet.classifier import SpeciesNetClassifier
from speciesnet.detector import SpeciesNetDetector
from speciesnet.utils import BBox
from torchvision.transforms import v2
from ultralytics import YOLO
from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

from ml_pipeline.models.artifacts import WeightsDownloadError
from ml_pipeline.models.rollup import TaxonomyRollup
from ml_pipeline.schemas.analysis import (
    BoundingBox,
    Classification,
    Detection,
    ModelInfo,
    Taxon,
)

# Type checkers need the runner type without importing the native runtime at startup.
if TYPE_CHECKING:
    from ml_pipeline.models.onnx_bundle import OnnxBundle
    from ml_pipeline.models.onnx_runtime import OnnxRunner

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
        try:
            return Path(
                hf_hub_download(
                    repo_id=hf_repo, filename=hf_filename, revision=hf_revision
                )
            )
        except (OSError, httpx2.HTTPError) as error:
            # huggingface_hub reports HTTP and cache failures as OSError subclasses (like a missing
            # local file) and lets httpx2's network errors through; a separate type lets callers
            # tell download failures from config errors
            raise WeightsDownloadError(
                f"cannot download {hf_filename!r} from HF Hub repo {hf_repo!r}: {error}"
            ) from error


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


# --------------------------------------------------------------------- base classes


class ModelBase[T](ABC):
    """Common construction and `predict` flow of all models.

    Subclasses implement `_load_model` (backend loading) and `_infer` (one preprocessed image to
    its result). Subclasses with extra arguments validate them before calling `super().__init__`,
    so configuration errors surface before any download.

    Args:
        info: Name, version and description of the model (a `ModelInfo` or its mapping).
        preprocessing: torchvision v2 transforms, see `build_transform`. Required; may be empty.
        conf_limit: Minimum confidence in [0, 1] of returned boxes / classifications.
        model_path: Local weights or backend identifier.
        hf_repo: Hugging Face Hub repository with the weights (instead of `model_path`).
        hf_filename: File in `hf_repo`.
        hf_revision: Optional revision of `hf_repo`.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: An argument has an invalid value (including an invalid `info`).
    """

    DEVICE = "cpu"  # all inference runs on CPU: the inference server has no GPU

    def __init__(
        self,
        *,
        info: ModelInfo | Mapping[str, Any],
        preprocessing: Mapping[str, Mapping[str, Any]] | None,
        conf_limit: float,
        model_path: str | Path | None = None,
        hf_repo: str | None = None,
        hf_filename: str | None = None,
        hf_revision: str | None = None,
    ):
        self.info = _validated_info(info)
        _validate_conf_limit(conf_limit)
        self.conf_limit = conf_limit
        # Build the transform before resolving weights: a config typo fails before a download.
        self.transform = build_transform(preprocessing)
        weights = resolve_weights(model_path, hf_repo, hf_filename, hf_revision)
        self.weights = _describe_weights(model_path, hf_repo, hf_filename, hf_revision)
        self.card = _default_card(self.info, self.weights)
        self.model = self._load_model(weights)

    def predict(self, image: Image.Image) -> tuple[torch.Tensor, list[T]]:
        """Run the model on one image.

        Args:
            image: An RGB PIL image.

        Returns:
            `(probabilities, payload)` with CPU tensors. Detectors: 1-D tensor of the kept box
            scores and the `Detection` list in the same (descending) order. Classifiers: the full
            probability vector and the `Classification` list, descending, of the classes with
            probability >= `conf_limit` or, if there are none, of the higher taxa whose summed
            probability reaches it (see `TaxonomyRollup`).

        Raises:
            TypeError: `image` is not a PIL image, or the preprocessing produced inputs the
                backend cannot take.
            ValueError: `image` is not RGB, or the model's output breaks its contract.
        """
        if not isinstance(image, Image.Image):
            raise TypeError(f"predict takes one PIL image, got {type(image).__name__}")
        if image.mode != "RGB":
            raise ValueError(f"predict takes RGB images, got mode {image.mode!r}")
        return self._infer(self._preprocess(image))

    def _preprocess(self, image: Image.Image) -> Any:
        """Apply the configured transforms to the image."""
        return self.transform(image)

    @abstractmethod
    def _load_model(self, weights: str | Path) -> Any:
        """Load the backend model from the resolved weights location."""

    @abstractmethod
    def _infer(self, preprocessed: Any) -> tuple[torch.Tensor, list[T]]:
        """Run the model on one preprocessed image; return its (CPU tensor, payload) pair."""


class DetectorBase(ModelBase[Detection]):
    """Detectors: `predict` returns box scores and labelled, not yet classified `Detection`s.

    Args:
        label_map: Optional renaming of model labels (e.g. `{"cat": "animal"}`); its keys must be
            labels the model can emit. Unmapped labels are returned verbatim.
        **kwargs: See `ModelBase`.

    Raises:
        TypeError: `label_map` is not a mapping of strings to strings.
        ValueError: `label_map` has empty strings or keys the loaded model does not emit.
    """

    def __init__(self, *, label_map: Mapping[str, str] | None = None, **kwargs):
        self.label_map = _validated_label_map(label_map)
        super().__init__(**kwargs)
        # Checked after loading, because YOLO's label set comes from the weights.
        unknown = sorted(set(self.label_map) - set(self.labels))
        if unknown:
            raise ValueError(
                f"label_map keys {unknown} are not labels of this model, which emits {list(self.labels)}"
            )

    @property
    @abstractmethod
    def labels(self) -> tuple[str, ...]:
        """The labels the loaded model can emit (before `label_map`)."""

    @property
    def output_labels(self) -> list[str]:
        """The labels `predict` can return, i.e. `labels` with `label_map` applied."""
        # dict.fromkeys drops duplicates (label_map may merge labels) and keeps the order
        return list(dict.fromkeys(self._output_label(label) for label in self.labels))

    def _make_detections(
        self, xyxy: torch.Tensor, scores: torch.Tensor, labels: Sequence[str]
    ) -> tuple[torch.Tensor, list[Detection]]:
        """Keep boxes with score >= conf_limit, sort them by descending score and label them.

        Args:
            xyxy: `[K, 4]` relative box corners on CPU.
            scores: `[K]` box scores on CPU.
            labels: K model labels, before `label_map`.

        Returns:
            The kept scores and their `Detection`s (empty `classifications`), in the same order.
        """
        kept = torch.nonzero(scores >= self.conf_limit).flatten()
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

    def _output_label(self, label: str) -> str:
        """Apply `label_map` to one model label."""
        if label in self.label_map:
            return self.label_map[label]
        else:
            return label


class ClassifierBase(ModelBase[Classification]):
    """Classifiers: `predict` returns probability vectors and taxonomy-carrying classifications.

    If no single class reaches `conf_limit`, the classifications are the higher taxa whose summed
    probability does (see `TaxonomyRollup`); the probability vector is not changed by this.

    `classes` holds one `Taxon` per model output index. Subclasses set it with `_set_classes`:
    from their config before loading (YOLO, ONNX), or from the loaded model (SpeciesNet, whose
    label file carries the taxonomy). See `ModelBase` for the arguments.
    """

    classes: list[Taxon]

    def _set_classes(self, classes: Sequence[Mapping[str, Any] | Taxon]) -> None:
        """Validate and store the taxonomy of each model output index.

        Raises:
            TypeError: `classes` is not a list.
            ValueError: `classes` is empty, or a taxonomy entry is invalid or has a gap (an
                unknown rank between two known ranks).
        """
        if isinstance(classes, (str, Mapping)) or not isinstance(classes, Sequence):
            raise TypeError(
                f"classes must be a list of taxonomy entries, got {classes!r}"
            )
        if len(classes) == 0:
            raise ValueError("classes must have one taxonomy entry per model output")
        self.classes = [Taxon.model_validate(entry) for entry in classes]
        self._taxon_fields = [taxon.model_dump() for taxon in self.classes]
        self._rollup = TaxonomyRollup(self.classes)

    def _make_classifications(
        self, probabilities: torch.Tensor
    ) -> list[Classification]:
        """Turn one `[C]` probability vector into classifications >= conf_limit, descending: the
        classes that reach it or, only if none does, the rolled-up higher taxa."""
        kept = torch.nonzero(probabilities >= self.conf_limit).flatten()
        if len(kept) == 0:
            return [
                Classification(**taxon.model_dump(), confidence=confidence)
                for taxon, confidence in self._rollup.apply(
                    probabilities, self.conf_limit
                )
            ]
        else:
            # stable sort: equal probabilities keep class-index order, so results are deterministic
            kept = kept[
                torch.argsort(probabilities[kept], descending=True, stable=True)
            ]
            return [
                Classification(**self._taxon_fields[index], confidence=confidence)
                for index, confidence in zip(
                    kept.tolist(), probabilities[kept].tolist()
                )
            ]


# --------------------------------------------------------------------------- YOLO


class _UltralyticsMixin:
    """Shared loading and calling of ultralytics YOLO models (`task` set by the subclass)."""

    task: str

    def _load_model(self, weights: str | Path) -> YOLO:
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
        model = YOLO(str(weights), task=self.task)
        # ultralytics takes the task from the checkpoint, ignoring `task=`; a mismatch would only
        # fail later, on every predict call
        if model.task != self.task:
            raise ValueError(
                f"{weights} is a YOLO '{model.task}' model; {type(self).__name__} needs '{self.task}'"
            )
        return model

    def _run_yolo(self, preprocessed: Any, **predict_kwargs) -> Any:
        """Run ultralytics on one PIL image (it letterboxes and normalises itself); return its result.

        Raises:
            TypeError: The configured preprocessing did not keep a PIL image.
        """
        if not isinstance(preprocessed, Image.Image):
            raise TypeError(
                f"YOLO models need PIL images; preprocessing produced {type(preprocessed).__name__} "
                "(remove tensor-producing transforms such as pil_to_tensor)"
            )
        return self.model.predict(
            source=preprocessed,
            device=self.DEVICE,
            verbose=False,
            **predict_kwargs,
        )[0]


class YoloDetector(_UltralyticsMixin, DetectorBase):
    """Ultralytics YOLO detector. All boxes are kept and labelled with the model's class names.

    Boxes are relative to the preprocessed image, so they match the original image only if
    preprocessing does not crop, pad or flip. `model_path` may be an ultralytics asset name such
    as `yolo26n.pt` (see `_UltralyticsMixin._load_model`). Ultralytics keeps at most 300 boxes
    per image (`max_det` default) and drops boxes whose score equals `conf_limit` exactly (it
    filters with `>`). See `DetectorBase` / `ModelBase` for the arguments.
    """

    task = "detect"

    @property
    def labels(self) -> tuple[str, ...]:
        """The class names stored in the YOLO weights."""
        return tuple(self.model.names.values())

    def _infer(self, preprocessed: Any) -> tuple[torch.Tensor, list[Detection]]:
        """Detect and label boxes in one PIL image."""
        boxes = self._run_yolo(preprocessed, conf=self.conf_limit).boxes
        labels = [
            self.model.names[int(class_index)] for class_index in boxes.cls.tolist()
        ]
        return self._make_detections(boxes.xyxyn.cpu(), boxes.conf.cpu(), labels)


class YoloClassifier(_UltralyticsMixin, ClassifierBase):
    """Ultralytics YOLO classifier.

    `model_path` may be an ultralytics asset name such as `yolo26n-cls.pt` (see
    `_UltralyticsMixin._load_model`).

    Args:
        classes: One taxonomy mapping (fields of `Taxon`) per model output index, in order.
        **kwargs: See `ModelBase`.

    Raises:
        TypeError: `classes` is not a list.
        ValueError: `classes` is empty, has an invalid entry or a taxonomy gap, or its length
            differs from the model's number of classes.
    """

    task = "classify"

    def __init__(self, *, classes: Sequence[Mapping[str, Any]], **kwargs):
        self._set_classes(classes)
        super().__init__(**kwargs)
        if len(self.classes) != len(self.model.names):
            raise ValueError(
                f"{len(self.classes)} taxonomy entries for a model with {len(self.model.names)} classes"
            )

    def _infer(self, preprocessed: Any) -> tuple[torch.Tensor, list[Classification]]:
        """Classify one PIL image."""
        # clone: ultralytics computes under inference mode; callers get an ordinary tensor
        probabilities = self._run_yolo(preprocessed).probs.data.cpu().float().clone()
        return probabilities, self._make_classifications(probabilities)


# --------------------------------------------------------------------------- ONNX


def _onnx_types() -> tuple[type["OnnxBundle"], type["OnnxRunner"]]:
    """Load ONNX classes on demand; Python caches the modules across calls."""
    # ONNX Runtime initializes native code on import, so defer it until an ONNX model is selected.
    from ml_pipeline.models.onnx_bundle import OnnxBundle
    from ml_pipeline.models.onnx_runtime import OnnxRunner

    return OnnxBundle, OnnxRunner


class _OnnxModelMixin:
    """Load a shared bundle and expose its compiled preprocessing to model adapters."""

    _role: Literal["classifier", "detector"]
    model: "OnnxRunner"

    def __init__(
        self,
        *,
        conf_limit: float,
        bundle_path: str | Path | None = None,
        hf_repo: str | None = None,
        hf_revision: str | None = None,
        **kwargs,
    ):
        """Resolve a manifest and let the base construct the model from its local graph."""
        _validate_conf_limit(conf_limit)
        OnnxBundle, _ = _onnx_types()
        bundle = OnnxBundle.load(
            self._role,
            bundle_path=bundle_path,
            hf_repo=hf_repo,
            hf_revision=hf_revision,
        )
        self._manifest = bundle.manifest
        self._set_manifest_classes(self._manifest.classes)
        super().__init__(
            info=self._manifest.info.model_dump(),
            preprocessing=None,
            conf_limit=conf_limit,
            model_path=bundle.graph_path,
            **kwargs,
        )
        # The serving manifest owns the complete preprocessing recipe and artifact identity.
        self.transform = self.model.transform
        self.weights = bundle.weights
        self.card = bundle.card

    def _load_model(self, weights: str | Path) -> "OnnxRunner":
        """Prepare the CPU session and validate the graph against its manifest."""
        _, OnnxRunner = _onnx_types()
        return OnnxRunner(Path(weights), self._manifest)

    @abstractmethod
    def _set_manifest_classes(self, classes: list[Taxon] | list[str]) -> None:
        """Map the manifest classes to this adapter's output labels."""


class OnnxClassifier(_OnnxModelMixin, ClassifierBase):
    """Classifier that reads the graph's normalized probabilities in manifest class order.

    Args:
        conf_limit: Minimum score for returned classifications.
        bundle_path: Local directory containing the model bundle.
        hf_repo: Hugging Face repository containing the bundle, instead of bundle_path.
        hf_revision: Full commit hash when using hf_repo.
    """

    _role = "classifier"

    def _set_manifest_classes(self, classes: list[Taxon] | list[str]) -> None:
        """Configure the taxonomy entries in output order."""
        self._set_classes(classes)

    def _infer(
        self, preprocessed: torch.Tensor
    ) -> tuple[torch.Tensor, list[Classification]]:
        """Check the graph's already-normalized output and map scores to taxa."""
        probabilities = self.model.run(preprocessed)[0]
        if _outside_unit_interval(probabilities).any():
            raise ValueError("ONNX classifier probabilities must lie in [0, 1]")
        if not torch.isclose(
            probabilities.sum(), probabilities.new_tensor(1.0), atol=1e-4
        ):
            raise ValueError("ONNX classifier probabilities must sum to 1")
        return probabilities, self._make_classifications(probabilities)


class OnnxDetector(_OnnxModelMixin, DetectorBase):
    """Detector with decoded `[1, K, 6]` rows of xyxy, probability and class index.

    The graph and preprocessing must preserve box coordinates normalized to the original
    image. Rows with a score of zero are padding. Class indices index the manifest labels.

    Args:
        conf_limit: Minimum score for returned detections.
        bundle_path: Local directory containing the model bundle.
        hf_repo: Hugging Face repository containing the bundle, instead of bundle_path.
        hf_revision: Full commit hash when using hf_repo.
        label_map: Optional mapping from graph labels to detection labels.
    """

    _role = "detector"

    def _set_manifest_classes(self, classes: list[Taxon] | list[str]) -> None:
        """Configure the detector labels in class index order."""
        self._labels = _validated_labels(classes)

    @property
    def labels(self) -> tuple[str, ...]:
        """The configured labels, indexed by the output's class column."""
        return self._labels

    def _infer(
        self, preprocessed: torch.Tensor
    ) -> tuple[torch.Tensor, list[Detection]]:
        """Detect and label boxes in one preprocessed tensor."""
        rows = self.model.run(preprocessed)[0]
        if _outside_unit_interval(rows[:, 4]).any():
            raise ValueError("ONNX detector scores must lie in [0, 1]")
        # Mask computed once: padding (score 0) and rows below conf_limit are dropped here, and
        # only kept rows must carry valid boxes and class indices.
        kept = rows[(rows[:, 4] > 0) & (rows[:, 4] >= self.conf_limit)]
        self._check_kept_rows(kept)
        labels = [self._labels[int(class_index)] for class_index in kept[:, 5].tolist()]
        return self._make_detections(kept[:, :4], kept[:, 4], labels)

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
            | (class_index >= len(self._labels))
        )
        if invalid.any():
            raise ValueError(
                f"detector class indices must be integers in [0, {len(self._labels)})"
            )


# --------------------------------------------------------------------- SpeciesNet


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


class _SpeciesnetSdkMixin:
    """Shared by the models wrapping a SpeciesNet SDK component."""

    # The SDK's predict only echoes its filepath into the result; models never see paths.
    SDK_FILEPATH_PLACEHOLDER = "<in-memory image>"

    @staticmethod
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


class SpeciesnetDetector(_SpeciesnetSdkMixin, DetectorBase):
    """SpeciesNet's detector component (MegaDetector), returning all boxes with their SDK label.

    Labels are `animal`, `human` and `vehicle`. SpeciesNet preprocesses images itself
    (letterbox to 1280), so `preprocessing` must be present but empty. The SDK drops boxes
    below 0.01, so `conf_limit` must be >= 0.01.

    Kaggle models are downloaded and cached by the SDK (`kagglehub`). If the model's `info.json`
    lists the detector weights as a URL (as v4.0.3b does: MegaDetector v5a on GitHub), the SDK
    also downloads that file with `requests` on first use. Importing the SDK makes Pillow load
    truncated images process-wide (`PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True`).

    Args:
        info: See `ModelBase`.
        model_path: Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an `hf:` id;
            the SDK downloads and caches remote models. Defaults to SpeciesNet v4.0.3b.
        preprocessing: Must be empty (`{}` or `None`).
        conf_limit: Minimum box score, in [0.01, 1].
        hf_repo: Not supported: it fetches one file, but a SpeciesNet model is a folder (use an
            `hf:` id as `model_path` instead).
        hf_filename: Only valid with `hf_repo`.
        hf_revision: Only valid with `hf_repo`.
        label_map: See `DetectorBase`; keys must be in `LABELS`.

    Raises:
        NotImplementedError: `hf_repo` was given.
        TypeError: `preprocessing` is not a mapping, or `conf_limit` is not a number.
        ValueError: Non-empty preprocessing, or `conf_limit` < 0.01.
    """

    DEFAULT_MODEL_PATH = "kaggle:google/speciesnet/pyTorch/v4.0.3b/1"
    LABELS = ("animal", "human", "vehicle")  # speciesnet.constants.Detection
    MIN_CONF_LIMIT = 0.01  # the SDK's fixed DETECTION_THRESHOLD

    def __init__(
        self,
        *,
        info: ModelInfo | Mapping[str, Any],
        preprocessing: Mapping[str, Mapping[str, Any]] | None,
        conf_limit: float,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        hf_repo: str | None = None,
        hf_filename: str | None = None,
        hf_revision: str | None = None,
        label_map: Mapping[str, str] | None = None,
    ):
        _check_speciesnet_args(hf_repo, preprocessing)
        _validate_conf_limit(
            conf_limit
        )  # type check first, so the comparison below is safe
        if conf_limit < self.MIN_CONF_LIMIT:
            raise ValueError(
                f"SpeciesNet drops boxes below {self.MIN_CONF_LIMIT}; conf_limit must be >= that"
            )
        super().__init__(
            info=info,
            preprocessing=preprocessing,
            conf_limit=conf_limit,
            model_path=model_path,
            hf_filename=hf_filename,
            hf_revision=hf_revision,
            label_map=label_map,
        )

    @property
    def labels(self) -> tuple[str, ...]:
        """SpeciesNet's fixed detector labels."""
        return self.LABELS

    def _load_model(self, weights: str | Path) -> SpeciesNetDetector:
        """Load the SDK detector and force it onto the CPU."""
        detector = self._construct_sdk(SpeciesNetDetector, weights)
        # The SDK picks cuda/mps/cpu itself and has no device argument; `predict` reads these
        # instance attributes, so setting them is how inference is kept on the CPU. (On a GPU
        # host the checkpoint is briefly loaded onto the GPU before this move.)
        detector.device = self.DEVICE
        detector.model.to(self.DEVICE)
        return detector

    def _infer(self, preprocessed: Image.Image) -> tuple[torch.Tensor, list[Detection]]:
        """Run the SDK on one image and convert its boxes to relative xyxy corners."""
        # `predict` only accepts RGB PIL images, so `preprocess` never returns None here and the
        # SDK's "failures" result (which has no "detections") cannot occur.
        prediction = self.model.predict(
            self.SDK_FILEPATH_PLACEHOLDER, self.model.preprocess(preprocessed)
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
        return self._make_detections(xyxy, scores, [d["label"] for d in detections])


class SpeciesnetClassifier(_SpeciesnetSdkMixin, ClassifierBase):
    """SpeciesNet's classifier component on a crop, without SpeciesNet's geofencing and rollup.

    Only crop classifiers (`always_crop` models such as v4.0.3a) are accepted: the pipeline
    hands over the crop of one detection, which the SDK resizes to 480x480 itself, so
    `preprocessing` must be present but empty. The taxonomy of each class comes from the
    model's label file (`uuid;class;order;family;genus;species;common name`), so there is no
    `classes` argument; empty label fields become `None`. Only the simple rollup of
    `ClassifierBase` applies. Inference runs on CPU.

    Kaggle models are downloaded and cached by the SDK (`kagglehub`); as for the detector, the
    SDK also fetches the MegaDetector weights listed in the model's `info.json` on first use.

    Args:
        info: See `ModelBase`.
        model_path: Local SpeciesNet model folder (with `info.json`), a `kaggle:` id or an `hf:` id;
            the SDK downloads and caches remote models. Defaults to SpeciesNet v4.0.3a.
        preprocessing: Must be empty (`{}` or `None`).
        conf_limit: Minimum confidence of a classification, in [0, 1].
        hf_repo: Not supported: it fetches one file, but a SpeciesNet model is a folder (use an
            `hf:` id as `model_path` instead).
        hf_filename: Only valid with `hf_repo`.
        hf_revision: Only valid with `hf_repo`.

    Raises:
        NotImplementedError: `hf_repo` was given.
        TypeError: `preprocessing` is not a mapping.
        ValueError: Non-empty preprocessing, a label line that is not a taxonomy or whose
            taxonomy has a gap, or a model that is not a crop classifier.
    """

    DEFAULT_MODEL_PATH = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"
    CROP_MODEL_TYPE = "always_crop"  # the SDK's model type of crop classifiers

    def __init__(
        self,
        *,
        info: ModelInfo | Mapping[str, Any],
        preprocessing: Mapping[str, Mapping[str, Any]] | None,
        conf_limit: float,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        hf_repo: str | None = None,
        hf_filename: str | None = None,
        hf_revision: str | None = None,
    ):
        _check_speciesnet_args(hf_repo, preprocessing)
        super().__init__(
            info=info,
            preprocessing=preprocessing,
            conf_limit=conf_limit,
            model_path=model_path,
            hf_filename=hf_filename,
            hf_revision=hf_revision,
        )
        # by index, not dict order: label line i belongs to model output i
        label_lines = [
            self.model.labels[index] for index in range(len(self.model.labels))
        ]
        self._set_classes([_taxon_from_label(line) for line in label_lines])
        # The SDK reports classes by label line, sorted by score, so lines must be unique (each
        # starts with its uuid; several taxa do occur twice with different uuids).
        self._label_index = {line: index for index, line in enumerate(label_lines)}
        if len(self._label_index) != len(label_lines):
            raise ValueError(
                f"the label lines of SpeciesNet model {self.weights} are not unique"
            )

    def _load_model(self, weights: str | Path) -> SpeciesNetClassifier:
        """Load the SDK classifier on the CPU and check that it classifies crops.

        Raises:
            ValueError: The model is not a crop classifier (e.g. the `full_image` v4.0.3b).
        """
        classifier = self._construct_sdk(
            SpeciesNetClassifier, weights, device=self.DEVICE
        )
        model_type = classifier.model_info.type_
        if model_type != self.CROP_MODEL_TYPE:
            raise ValueError(
                f"{weights} is a '{model_type}' SpeciesNet model; classifying crops needs an "
                f"'{self.CROP_MODEL_TYPE}' model such as {self.DEFAULT_MODEL_PATH}"
            )
        return classifier

    def _infer(
        self, preprocessed: Image.Image
    ) -> tuple[torch.Tensor, list[Classification]]:
        """Classify the whole crop and return the probabilities in label order."""
        # The whole crop is the only box: the pipeline already cut the detection out.
        crops = self.model.preprocess(
            preprocessed,
            bboxes=[BBox(xmin=0.0, ymin=0.0, width=1.0, height=1.0)],
        )
        prediction = self.model.predict(
            self.SDK_FILEPATH_PLACEHOLDER, crops, num_classes=None
        )
        (classification,) = prediction["classifications_list"]
        probabilities = torch.zeros(len(self._label_index))
        for line, score in zip(classification["classes"], classification["scores"]):
            probabilities[self._label_index[line]] = score
        return probabilities, self._make_classifications(probabilities)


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


def build_model(config: Mapping[str, Any]) -> ModelBase:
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
    return model_class(**kwargs)


def model_class_of(config: Mapping[str, Any]) -> type[ModelBase]:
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


def load_model(path: str | Path) -> ModelBase:
    """Build a model from a YAML config file (`build_model(read_config(path))`).

    Raises:
        See `read_config` and `build_model`.
    """
    return build_model(read_config(path))
