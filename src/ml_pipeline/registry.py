"""The model registry: which class a config's `type` names. It imports no backend."""

from collections.abc import Mapping
from typing import Any, ClassVar

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.model_type import ModelType


class ModelRegistry:
    """The static table of the model types, keyed by the config key `type`.

    Attributes:
        TYPES: Every known model type.
    """

    # module names as strings: each backend is imported only when one of its models is loaded
    TYPES: ClassVar[Mapping[str, ModelType]] = {
        "YoloDetector": ModelType(
            "ml_pipeline.backends.yolo", "YoloDetector", Detector
        ),
        "SpeciesnetDetector": ModelType(
            "ml_pipeline.backends.speciesnet", "SpeciesnetDetector", Detector
        ),
        "OnnxDetector": ModelType(
            "ml_pipeline.backends.onnx.models", "OnnxDetector", Detector
        ),
        "YoloClassifier": ModelType(
            "ml_pipeline.backends.yolo", "YoloClassifier", Classifier
        ),
        "SpeciesnetClassifier": ModelType(
            "ml_pipeline.backends.speciesnet", "SpeciesnetClassifier", Classifier
        ),
        "OnnxClassifier": ModelType(
            "ml_pipeline.backends.onnx.models", "OnnxClassifier", Classifier
        ),
    }

    @classmethod
    def lookup(cls, values: Mapping[str, Any]) -> ModelType:
        """The model type a config's `type` key names, without importing its backend.

        Args:
            values: A config mapping.

        Returns:
            The model type.

        Raises:
            TypeError: `values` is not a mapping.
            ValueError: `type` is missing or names no model class.
        """
        if not isinstance(values, Mapping):
            raise TypeError(
                f"a model config must be a mapping, got {type(values).__name__}"
            )
        name = values.get("type")
        # uploaded configs can hold anything, also unhashable values, which a dict cannot test
        if not isinstance(name, str) or name not in cls.TYPES:
            raise ValueError(
                f"config key `type` must be one of {', '.join(cls.TYPES)}; got {name!r}"
            )
        return cls.TYPES[name]
