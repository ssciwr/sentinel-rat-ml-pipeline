"""The input check shared by all models' `predict`."""

from PIL import Image


def require_rgb_image(image: object) -> None:
    """Check that `image` is one RGB PIL image, the only input models take.

    Loading files and converting modes is the caller's job.

    Args:
        image: The object passed to `predict`.

    Raises:
        TypeError: `image` is not a PIL image.
        ValueError: `image` is not in RGB mode.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"predict takes one PIL image, got {type(image).__name__}")
    if image.mode != "RGB":
        raise ValueError(f"predict takes RGB images, got mode {image.mode!r}")
