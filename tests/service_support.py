"""Tiny-model setup shared by the service and API tests.

The detector always returns two boxes, an `animal` box over the left half of the image
and a `human` box over the right half. The classifier classifies by dominant colour. On
the two-colour test image (left half red, right half blue) a correct crop of the animal
box therefore classifies as the red taxon only, while the whole image would split
between red and blue.
"""

import io
import shutil
from pathlib import Path

import yaml
from PIL import Image

from tests import tiny_models

DETECTOR_INFO = {
    "name": "tiny-detector",
    "version": "1",
    "description": "fixed animal and human boxes",
}
CLASSIFIER_INFO = {
    "name": "tiny-classifier",
    "version": "2",
    "description": "dominant colour",
}

DETECTOR_LABELS = ["animal", "human"]
ANIMAL_BOX = {"x_min": 0.0, "y_min": 0.0, "x_max": 0.5, "y_max": 1.0}
HUMAN_BOX = {"x_min": 0.5, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}
DETECTOR_ROWS = [
    [*ANIMAL_BOX.values(), 0.9, 0.0],
    [*HUMAN_BOX.values(), 0.8, 1.0],
]

COLOUR_TAXA = [
    {"genus": "Rattus", "species": "rubrum", "common_name": "red rat"},
    {"genus": "Mus", "species": "viridis", "common_name": "green mouse"},
    {"genus": "Microtus", "species": "caeruleus", "common_name": "blue vole"},
]
RED_TAXON = COLOUR_TAXA[0]

# Size of the two-colour image; small enough to stay below lowered decompression-bomb limits.
IMAGE_SIZE = (16, 8)


def config_values(path: Path) -> dict:
    """The mapping of a YAML config file, e.g. to upload it or to change a copy of it."""
    return yaml.safe_load(path.read_text())


def write_service_configs(directory: Path) -> tuple[Path, Path]:
    """Build tiny ONNX detector and classifier bundles and their deployment configs.

    Args:
        directory: Where the bundles and deployment configs are written.

    Returns:
        The detector config path and the classifier config path.
    """
    detector = _detector_bundle(directory / "detector", DETECTOR_ROWS)
    classifier = tiny_models.write_colour_classifier(
        directory / "classifier", info=CLASSIFIER_INFO, classes=COLOUR_TAXA
    )
    return (
        _write_deployment(directory / "detector.yaml", detector, "OnnxDetector", 0.5),
        _write_deployment(
            directory / "classifier.yaml", classifier, "OnnxClassifier", 0.05
        ),
    )


def write_broken_detector_config(directory: Path) -> Path:
    """Write a config whose detector breaks the output contract with a score above 1.

    Args:
        directory: Where the ONNX bundle and deployment config are written.

    Returns:
        The deployment config path.
    """
    broken_rows = [[*ANIMAL_BOX.values(), 1.5, 0.0]]
    bundle = _detector_bundle(directory / "broken_detector", broken_rows)
    return _write_deployment(
        directory / "broken_detector.yaml", bundle, "OnnxDetector", 0.5
    )


def _detector_bundle(path: Path, rows: list[list[float]]) -> Path:
    """Write a detector graph emitting the supplied decoded rows."""
    return tiny_models.write_constant_bundle(
        path,
        role="detector",
        info=DETECTOR_INFO,
        classes=DETECTOR_LABELS,
        output=[rows],
    )


def _write_deployment(
    path: Path, bundle: Path, model_type: str, conf_limit: float
) -> Path:
    """Write the local deployment selector for an ONNX bundle."""
    path.write_text(
        yaml.safe_dump(
            {"type": model_type, "bundle_path": str(bundle), "conf_limit": conf_limit}
        ),
        encoding="utf-8",
    )
    return path


def renamed_deployment(config: Path, bundle: Path, name: str) -> dict:
    """Copy a bundle and return a config that selects it with new model identity.

    Args:
        config: Deployment selector of the original bundle.
        bundle: Directory for the copy.
        name: New model name written to the copy's manifest.

    Returns:
        Selector for the renamed copy.
    """
    deployment = config_values(config)
    shutil.copytree(deployment["bundle_path"], bundle)
    manifest = bundle / "config.yaml"
    values = config_values(manifest)
    values["info"]["name"] = name
    manifest.write_text(yaml.safe_dump(values), encoding="utf-8")
    return deployment | {"bundle_path": str(bundle)}


def write_truncated_jpeg(path: Path) -> Path:
    """Save a noisy 64x48 JPEG cut off halfway through its image data.

    Noise keeps the file large, so the cut truncates image data rather than the header.

    Args:
        path: Target file.

    Returns:
        `path`.
    """
    buffer = io.BytesIO()
    Image.effect_noise((64, 48), 50).convert("RGB").save(
        buffer, format="JPEG", quality=95
    )
    data = buffer.getvalue()
    path.write_bytes(data[: len(data) // 2])
    return path


def write_non_image(path: Path) -> Path:
    """Write a text file (typically with an image suffix).

    Args:
        path: Target file.

    Returns:
        `path`.
    """
    path.write_text("not an image")
    return path


def write_two_colour_image(path: Path) -> Path:
    """Save an RGB image whose left half is red and right half is blue.

    Args:
        path: Target file; the suffix selects the format.

    Returns:
        `path`.
    """
    width, height = IMAGE_SIZE
    image = Image.new("RGB", IMAGE_SIZE, (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, width // 2, height))
    image.save(path)
    return path
