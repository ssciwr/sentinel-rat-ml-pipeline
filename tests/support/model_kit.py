"""Model builders and config files for the tests of every backend."""

from pathlib import Path
from typing import ClassVar

import yaml

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import ModelConfig, read_config
from ml_pipeline.core.detector import Detector
from ml_pipeline.registry import ModelRegistry


class ModelKit:
    """Turns config mappings of every backend into models, from memory or from a file."""

    INFO: ClassVar = {"name": "tiny-model", "version": "0", "description": "test model"}

    @staticmethod
    def parse(config: dict) -> ModelConfig:
        """Validate a config mapping against the `Config` of the class its `type` names."""
        return ModelRegistry.lookup(config).load().Config.model_validate(config)

    @staticmethod
    def build(config: dict) -> Detector | Classifier:
        """Build the model a config mapping describes: look up its class, parse, then load."""
        model_class = ModelRegistry.lookup(config).load()
        return model_class.from_config(model_class.Config.model_validate(config))

    def build_from_file(self, path: Path) -> Detector | Classifier:
        """Build the model a YAML config file describes."""
        return self.build(read_config(path))

    @staticmethod
    def write_config(path: Path, config) -> Path:
        """Dump a config object to a YAML file."""
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return path
