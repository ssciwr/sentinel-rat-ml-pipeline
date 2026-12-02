"""The session: the running detector and classifier, with the configs they were built from."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import read_config
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.model_type import ModelType
from ml_pipeline.core.types import CLASSIFIED_LABEL
from ml_pipeline.session.schemas import ClassifierCard, DetectorCard, SessionInfo


class SessionConfigError(Exception):
    """A session could not be built because a config is missing or invalid."""


@dataclass(frozen=True)
class ConfigSource:
    """A model config mapping and where it came from.

    Attributes:
        values: The config mapping (the YAML keys, including `type`).
        source: The config file path, or `"request"` for a config uploaded by the client.
    """

    values: dict[str, Any]
    source: str

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        """Read a config file.

        Args:
            path: The YAML config file.

        Returns:
            Its config, with the path as source.

        Raises:
            FileNotFoundError: The file does not exist.
            UnicodeDecodeError: The file is not UTF-8 text.
            yaml.YAMLError: The file is not valid YAML.
            TypeError: The file's top level is not a mapping.
        """
        return cls(values=read_config(path), source=str(path))

    @classmethod
    def from_request(cls, values: Mapping[str, Any]) -> Self:
        """Take a config uploaded by the client.

        Args:
            values: The uploaded config mapping.

        Returns:
            A copy of it, with `"request"` as source.
        """
        return cls(values=dict(values), source="request")


@dataclass(frozen=True)
class Session:
    """The running detector and classifier, the configs they were built from, and when.

    Built with `build`; a new session replaces the old one as a whole.

    Attributes:
        detector: The running detector.
        classifier: The running classifier.
        detector_config: The config the detector was built from.
        classifier_config: The config the classifier was built from.
        created_at: When the session was built (UTC).
    """

    detector: Detector
    classifier: Classifier
    detector_config: ConfigSource
    classifier_config: ConfigSource
    created_at: datetime

    @classmethod
    def build(
        cls,
        detector_config: ConfigSource,
        classifier_config: ConfigSource,
        lookup: Callable[[Mapping[str, Any]], ModelType],
    ) -> Self:
        """Build both models.

        The roles of both types are checked before a backend is imported, and both configs are
        parsed before either model is loaded, so a swapped or invalid config fails before a
        possibly large download. The detector is built next and must be able to output the
        `animal` label (only those detections are classified); this is checked before the
        classifier is built, so a bad detector fails before the classifier's download.

        Args:
            detector_config: Config of the detector.
            classifier_config: Config of the classifier.
            lookup: Names the model type of a config mapping, e.g. `ModelRegistry.lookup`.

        Returns:
            The new session, created now (UTC).

        Raises:
            ValueError: A config is invalid (`pydantic.ValidationError` or an unknown `type`), or
                the detector's output labels (with `label_map` applied) lack `animal`.
            TypeError: A config names a model of the other kind.
            ValueError, TypeError, OSError, ImportError, RuntimeError: A backend cannot be
                imported or the weights of a model cannot be loaded (see the model class'
                `from_config`).
            WeightsDownloadError: Weights could not be downloaded from the Hugging Face Hub.
        """
        detector_type = lookup(detector_config.values)
        classifier_type = lookup(classifier_config.values)
        _check_role(detector_config, detector_type, Detector, "detector")
        _check_role(classifier_config, classifier_type, Classifier, "classifier")
        detector_class = detector_type.load()
        classifier_class = classifier_type.load()
        detector_settings = detector_class.Config.model_validate(detector_config.values)
        classifier_settings = classifier_class.Config.model_validate(
            classifier_config.values
        )
        detector = detector_class.from_config(detector_settings)
        if CLASSIFIED_LABEL not in detector.output_labels:
            raise ValueError(
                f"the detector must output the {CLASSIFIED_LABEL!r} label, because only those "
                f"detections are classified; its labels are {detector.output_labels}"
            )
        classifier = classifier_class.from_config(classifier_settings)
        return cls(
            detector=detector,
            classifier=classifier,
            detector_config=detector_config,
            classifier_config=classifier_config,
            created_at=datetime.now(UTC),
        )

    def info(self) -> SessionInfo:
        """Describe the session for the API.

        Returns:
            The session's creation time and the model cards of its detector and classifier.
        """
        detector_card = DetectorCard(
            role="detector",
            type=type(self.detector).__name__,
            info=self.detector.meta.info,
            source=self.detector_config.source,
            conf_limit=self.detector.meta.conf_limit,
            weights=self.detector.meta.weights,
            card=self.detector.meta.card,
            labels=self.detector.output_labels,
        )
        classifier_card = ClassifierCard(
            role="classifier",
            type=type(self.classifier).__name__,
            info=self.classifier.meta.info,
            source=self.classifier_config.source,
            conf_limit=self.classifier.meta.conf_limit,
            weights=self.classifier.meta.weights,
            card=self.classifier.meta.card,
            num_classes=len(self.classifier.classes),
        )
        return SessionInfo(
            created_at=self.created_at, models=[detector_card, classifier_card]
        )


def _check_role(
    config: ConfigSource,
    model_type: ModelType,
    required: type[Detector] | type[Classifier],
    role: str,
) -> None:
    """Raise TypeError unless the config's model type fills the required role."""
    if model_type.role is not required:
        raise TypeError(
            f"the {role} config names a {config.values['type']}, which is not a {role}"
        )


def build_session(
    detector: ConfigSource,
    classifier: ConfigSource,
    lookup: Callable[[Mapping[str, Any]], ModelType],
) -> Session:
    """Build a session, turning invalid configs into a `SessionConfigError`.

    Args:
        detector: Config of the detector.
        classifier: Config of the classifier.
        lookup: Names the model type of a config mapping, see `Session.build`.

    Returns:
        The new session.

    Raises:
        SessionConfigError: A config is invalid, its local weights cannot be loaded, or the
            detector cannot output `animal`; the message names the error.
        WeightsDownloadError: Weights could not be downloaded from the Hugging Face Hub.
    """
    try:
        return Session.build(detector, classifier, lookup)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as error:
        # anticipated: every way a config can be invalid (ValueError, including pydantic's
        # ValidationError, or TypeError) or point at unusable weights, including download
        # failures inside the SpeciesNet SDK (OSErrors), bad transform arguments (TypeError)
        # and missing or failing backend libraries (ImportError, RuntimeError).
        # WeightsDownloadError is none of these and passes through for its own handling.
        raise SessionConfigError(f"{type(error).__name__}: {error}") from error
