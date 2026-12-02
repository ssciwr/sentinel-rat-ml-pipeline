"""Run detection and species classification on a list of images, one at a time."""

import logging
from pathlib import Path

from PIL import Image

from ml_pipeline.analysis.images import crop, load_image
from ml_pipeline.analysis.schemas import AnalyzeResponse, ImageResult
from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.detector import Detector
from ml_pipeline.core.types import CLASSIFIED_LABEL, Detection

logger = logging.getLogger(__name__)


def analyze_images(
    image_paths: list[str],
    detector: Detector,
    classifier: Classifier,
    watch_folder: Path,
) -> AnalyzeResponse:
    """Analyse each image: detect objects, then classify the species of every animal.

    Args:
        image_paths: Image paths relative to the watch folder.
        detector: The detector to run on each image.
        classifier: The classifier to run on each animal crop.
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
                detection_model=detector.meta.info,
                classification_model=classifier.meta.info,
                detections=_detect_and_classify(image, detector, classifier),
            )
        )
    return AnalyzeResponse(results=results)


def _detect_and_classify(
    image: Image.Image, detector: Detector, classifier: Classifier
) -> list[Detection]:
    """Detect objects in a loaded image and classify the crop of each animal detection."""
    _, detections = detector.predict(image)
    for detection in detections:
        if detection.detected_class == CLASSIFIED_LABEL:
            _, detection.classifications = classifier.predict(
                crop(image, detection.bbox)
            )
    return detections
