"""The tiny detector and classifier of the service and API tests."""

from pathlib import Path
from typing import ClassVar

from tests.support.model_kit import ModelKit
from tests.support.onnx_bundles import OnnxBundles


class TinyService:
    """Tiny-model setup shared by the service and API tests.

    The detector always returns two boxes, an `animal` box over the left half of the image
    and a `human` box over the right half. The classifier classifies by dominant colour. On
    the two-colour test image (left half red, right half blue) a correct crop of the animal
    box therefore classifies as the red taxon only, while the whole image would split
    between red and blue.
    """

    DETECTOR_INFO: ClassVar = {
        "name": "tiny-detector",
        "version": "1",
        "description": "fixed animal and human boxes",
    }
    CLASSIFIER_INFO: ClassVar = {
        "name": "tiny-classifier",
        "version": "2",
        "description": "dominant colour",
    }

    DETECTOR_LABELS: ClassVar = ["animal", "human"]
    ANIMAL_BOX: ClassVar = {"x_min": 0.0, "y_min": 0.0, "x_max": 0.5, "y_max": 1.0}
    HUMAN_BOX: ClassVar = {"x_min": 0.5, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}
    DETECTOR_ROWS: ClassVar = [
        [*ANIMAL_BOX.values(), 0.9, 0.0],
        [*HUMAN_BOX.values(), 0.8, 1.0],
    ]
    COLOUR_TAXA: ClassVar = [
        {"genus": "Rattus", "species": "rubrum", "common_name": "red rat"},
        {"genus": "Mus", "species": "viridis", "common_name": "green mouse"},
        {"genus": "Microtus", "species": "caeruleus", "common_name": "blue vole"},
    ]
    RED_TAXON = COLOUR_TAXA[0]

    def __init__(self, bundles: OnnxBundles) -> None:
        """Write the service bundles with `bundles`."""
        self._bundles = bundles

    def write_configs(self, directory: Path) -> tuple[Path, Path]:
        """Build tiny ONNX detector and classifier bundles and their deployment configs.

        Args:
            directory: Where the bundles and deployment configs are written.

        Returns:
            The detector config path and the classifier config path.
        """
        detector = self.write_detector_config(
            directory / "detector", self.DETECTOR_ROWS
        )
        classifier = self._bundles.write_colour_classifier(
            directory / "classifier",
            info=self.CLASSIFIER_INFO,
            classes=self.COLOUR_TAXA,
        )
        return detector, ModelKit.write_config(
            directory / "classifier.yaml",
            self._bundles.deployment(classifier, "classifier", 0.05),
        )

    def write_detector_config(self, path: Path, rows: list[list[float]]) -> Path:
        """Write a detector bundle emitting the decoded rows, and its deployment config.

        Args:
            path: Bundle directory; the config is written next to it as `<path>.yaml`.
            rows: Rows the graph returns for every image.

        Returns:
            The deployment config path.
        """
        bundle = self._bundles.write_constant_bundle(
            path,
            role="detector",
            info=self.DETECTOR_INFO,
            classes=self.DETECTOR_LABELS,
            output=[rows],
        )
        return ModelKit.write_config(
            path.with_suffix(".yaml"),
            self._bundles.deployment(bundle, "detector", 0.5),
        )
