"""Run detection and species classification on a list of images, one at a time."""

import logging
from pathlib import Path

from PIL import Image

from ml_pipeline.core.types import Detection
from ml_pipeline.schemas.analysis import AnalyzeResponse, ImageResult
from ml_pipeline.services.classification import classify_species
from ml_pipeline.services.detection import detect_animals
from ml_pipeline.services.images import crop, load_image
from ml_pipeline.services.session import Session

logger = logging.getLogger(__name__)

# only detections of this class are passed to species classification
CLASSIFIED_CLASS = "animal"


def analyze_images(
    image_paths: list[str], session: Session, watch_folder: Path
) -> AnalyzeResponse:
    """Analyse each image: detect objects, then classify the species of every animal.

    Args:
        image_paths: Image paths relative to the watch folder.
        session: The session whose detector and classifier run.
        watch_folder: The folder that image paths are relative to.

    Returns:
        One result per image that could be read, in request order. An image that cannot be
        loaded is logged and left out; the other images are analysed normally.
    """
    results = []
    for image_path in image_paths:
        try:
            image = load_image(watch_folder, image_path)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            # anticipated: the path is invalid or outside the folder, or the file is missing,
            # unreadable, not an image or too large. Model errors are outside the try and propagate.
            logger.error("Skipping %s: %s", image_path, error)
            continue
        results.append(
            ImageResult(
                image_path=image_path,
                detection_model=session.detector.info,
                classification_model=session.classifier.info,
                detections=_detect_and_classify(image, session),
            )
        )
    return AnalyzeResponse(results=results)


def _detect_and_classify(image: Image.Image, session: Session) -> list[Detection]:
    """Detect objects in a loaded image and classify the crop of each animal detection."""
    detections = detect_animals(session.detector, image)
    for detection in detections:
        if detection.detected_class == CLASSIFIED_CLASS:
            detection.classifications = classify_species(
                session.classifier, crop(image, detection.bbox)
            )
    return detections
