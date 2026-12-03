"""Load requested images and cut detection crops for the classifier."""

import math
from pathlib import Path

from PIL import Image, ImageFile, ImageOps

from ml_pipeline.core.types import BoundingBox


def load_image(watch_folder: Path, image_path: str) -> Image.Image:
    """Load an image from the watch folder as RGB, with its EXIF orientation applied.

    The RGB conversion decodes the whole file, so files that are not images fail here. Truncated
    images load as far as they decode (this function sets `PIL.ImageFile.LOAD_TRUNCATED_IMAGES`
    process-wide), so a partly written camera-trap image is still analysed.

    Args:
        watch_folder: The folder that image paths are relative to.
        image_path: Path of the image file, relative to the watch folder.

    Returns:
        The decoded RGB image.

    Raises:
        ValueError: The path is absolute, contains a NUL byte or resolves (`..`, symlinks)
            to a location outside the watch folder.
        OSError: The file is missing, unreadable, a directory or not an image
            (`FileNotFoundError`, `PIL.UnidentifiedImageError`, ...).
        PIL.Image.DecompressionBombError: The image exceeds Pillow's pixel limit.
    """
    # Pillow raises on truncated files by default; camera-trap images may be cut off while
    # still being written, so decode what is there. Set here, not relied on from an SDK import.
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    if "\x00" in image_path:
        raise ValueError("image path must not contain NUL bytes")
    if Path(image_path).is_absolute():
        raise ValueError("image path must be relative to the watch folder")
    root = watch_folder.resolve()
    # resolve() follows symlinks, so a link pointing outside is caught; one staying inside is fine
    resolved = (root / image_path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("image path must stay inside the watch folder")
    with Image.open(resolved) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def crop(image: Image.Image, bbox: BoundingBox) -> Image.Image:
    """Cut the region of a relative bounding box out of an image.

    The box is widened outward to whole pixels and clamped to the image; a zero-area box still
    yields one pixel. No margin is added.

    Args:
        image: The full image.
        bbox: Box with corners relative to the image size (0-1).

    Returns:
        The cropped region, at least 1x1 pixels.
    """
    width, height = image.size
    left, right = _pixel_span(bbox.x_min, bbox.x_max, width)
    top, bottom = _pixel_span(bbox.y_min, bbox.y_max, height)
    return image.crop((left, top, right, bottom))


def _pixel_span(low: float, high: float, size: int) -> tuple[int, int]:
    """Map a relative [low, high] span to pixels [start, end): floor/ceil outward, clamped to
    [0, size], at least one pixel wide."""
    start = min(max(math.floor(low * size), 0), size - 1)
    end = min(max(math.ceil(high * size), start + 1), size)
    return start, end
