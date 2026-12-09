"""Writers of test image files."""

import io
from pathlib import Path

from PIL import Image


class ImageFiles:
    """Writers of the image files the loading, analysis and API tests read."""

    # Size of the two-colour image; small enough to stay below lowered decompression-bomb limits.
    IMAGE_SIZE = (16, 8)

    @staticmethod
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

    @staticmethod
    def write_non_image(path: Path) -> Path:
        """Write a text file (typically with an image suffix).

        Args:
            path: Target file.

        Returns:
            `path`.
        """
        path.write_text("not an image")
        return path

    def write_two_colour_image(self, path: Path) -> Path:
        """Save an RGB image whose left half is red and right half is blue.

        Args:
            path: Target file; the suffix selects the format.

        Returns:
            `path`.
        """
        width, height = self.IMAGE_SIZE
        image = Image.new("RGB", self.IMAGE_SIZE, (0, 0, 255))
        image.paste((255, 0, 0), (0, 0, width // 2, height))
        image.save(path)
        return path
