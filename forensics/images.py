"""In-memory image loading. Uploaded bytes are never written to disk."""
from __future__ import annotations

import io

from PIL import Image, ImageOps

SUPPORTED_FORMATS = ("JPEG", "PNG")


class UnsupportedImage(ValueError):
    pass


def load_image(data: bytes) -> Image.Image:
    """Decode JPEG/PNG bytes, apply EXIF orientation, return RGB."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # PIL raises several exception types for corrupt files
        raise UnsupportedImage(f"cannot decode image: {exc}") from exc
    if image.format not in SUPPORTED_FORMATS:
        raise UnsupportedImage(f"unsupported format {image.format}; use JPEG or PNG")
    return ImageOps.exif_transpose(image).convert("RGB")
