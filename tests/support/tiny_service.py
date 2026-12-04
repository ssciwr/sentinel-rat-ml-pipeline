"""The tiny detector and classifier of the service and API tests."""

from pathlib import Path
from typing import ClassVar

from tests.support.model_kit import ModelKit


class TinyService:
    """Tiny-model setup shared by the service and API tests.

    The detector always returns two boxes, an `animal` box over the left half of the image
    and a `human` box over the right half. The classifier classifies by dominant colour. On
    the two-colour test image (left half red, right half blue) a correct crop of the animal
    box therefore classifies as the red taxon only, while the whole image would split
    between red and blue. The models are those of `tests.support.tiny_models`.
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

    def write_configs(self, directory: Path) -> tuple[Path, Path]:
        """Write the configs of the tiny detector and classifier.

        Args:
            directory: Where the configs are written.

        Returns:
            The detector config path and the classifier config path.
        """
        detector = self.write_detector_config(
            directory / "detector", self.DETECTOR_ROWS
        )
        classifier = {
            "type": "TinyClassifier",
            "info": self.CLASSIFIER_INFO,
            "classes": self.COLOUR_TAXA,
            "conf_limit": 0.05,
        }
        return detector, ModelKit.write_config(
            directory / "classifier.yaml", classifier
        )

    def write_detector_config(self, path: Path, rows: list[list[float]]) -> Path:
        """Write the config of a tiny detector finding the rows' boxes.

        Args:
            path: The config is written to `<path>.yaml`.
            rows: Boxes the detector finds in every image, see `TinyDetectorConfig`.

        Returns:
            The config path.
        """
        detector = {
            "type": "TinyDetector",
            "info": self.DETECTOR_INFO,
            "rows": rows,
            "conf_limit": 0.5,
        }
        return ModelKit.write_config(path.with_suffix(".yaml"), detector)
