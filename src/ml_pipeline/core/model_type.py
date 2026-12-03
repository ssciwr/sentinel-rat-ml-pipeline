"""A model type: what is known about the class a config's `type` names before importing it."""

import importlib
from dataclasses import dataclass

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.detector import Detector


@dataclass(frozen=True)
class ModelType:
    """Where a model class lives and which role it fills.

    Knowing the role without importing the module lets a caller reject a wrong model before the
    backend's libraries are loaded.

    Attributes:
        module: Dotted name of the module that defines the class.
        class_name: Name of the class in that module.
        role: `Detector` or `Classifier`, the abstraction the class implements.
    """

    module: str
    class_name: str
    role: type[Detector] | type[Classifier]

    def load(self) -> type[Detector] | type[Classifier]:
        """Import the module and take the class from it.

        Returns:
            The model class.

        Raises:
            ImportError: The module or one of the libraries it needs cannot be imported.
        """
        return getattr(importlib.import_module(self.module), self.class_name)
