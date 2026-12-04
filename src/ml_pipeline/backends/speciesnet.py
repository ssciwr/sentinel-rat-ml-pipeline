"""The SpeciesNet backend: its detector and crop classifier components."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

# the clients of the SDK's downloads: requests (Kaggle, GitHub) and httpx2 (Hugging Face Hub)
import httpx2
import requests
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from kagglehub.exceptions import DataCorruptionError
from PIL import Image
from pydantic import field_validator, model_validator
from speciesnet.classifier import SpeciesNetClassifier
from speciesnet.detector import SpeciesNetDetector
from speciesnet.utils import BBox

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import (
    ClassifierConfig,
    DetectorConfig,
    EmptyIfNone,
    ModelConfig,
)
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.errors import WeightsDownloadError
from ml_pipeline.core.types import DEVICE, ModelMeta, Taxon, Taxonomy
from ml_pipeline.core.weights import WeightsFileConfig, make_meta

# The SDK's predict only echoes its filepath into the result; models never see paths.
SDK_FILEPATH_PLACEHOLDER = "<in-memory image>"


def _construct_sdk(sdk_class: type, weights: str | Path, **kwargs) -> Any:
    """Construct an SDK component for a model folder or id.

    Callers pass the SDK class they look up at call time, so tests can replace it.

    Raises:
        ValueError: A local model folder's info.json lacks an entry.
        WeightsDownloadError: A download inside the SDK failed.
    """
    try:
        return sdk_class(str(weights), **kwargs)
    except KeyError as error:
        # anticipated: a local model folder whose info.json lacks an entry
        raise ValueError(
            f"SpeciesNet model {weights}: info.json lacks {error}"
        ) from error
    except (
        requests.RequestException,
        httpx2.HTTPError,
        LocalEntryNotFoundError,
        DataCorruptionError,
    ) as error:
        # anticipated: a download failed. Listed one by one because other OSErrors, such as a
        # file missing in a local model folder, are config errors; LocalEntryNotFoundError
        # (an `hf:` id that is neither reachable nor cached) is no httpx2 error
        raise WeightsDownloadError(
            f"cannot download SpeciesNet model {weights}: {error}"
        ) from error


class _SpeciesnetConfig(WeightsFileConfig):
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
            WeightsDownloadError: A download inside the SDK failed.
        """
        sdk = _construct_sdk(SpeciesNetDetector, config.model_path)
        # The SDK picks cuda/mps/cpu itself and has no device argument; `predict` reads these
        # instance attributes, so setting them is how inference is kept on the CPU. (On a GPU
        # host the checkpoint is briefly loaded onto the GPU before this move.)
        sdk.device = DEVICE
        sdk.model.to(DEVICE)
        return cls(meta=make_meta(config), sdk=sdk, label_map=config.label_map)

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
            WeightsDownloadError: A download inside the SDK failed.
        """
        sdk = _construct_sdk(SpeciesNetClassifier, config.model_path, device=DEVICE)
        return cls(meta=make_meta(config), sdk=sdk)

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
