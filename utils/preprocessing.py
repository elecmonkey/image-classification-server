"""Utilities for preparing images before inference."""

from __future__ import annotations

import io
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError


class ImageDecodingError(RuntimeError):
    """Raised when the incoming image payload cannot be decoded."""


def load_image(source: bytes | BinaryIO) -> Image.Image:
    """Decode an image payload into a RGB PIL Image.

    Parameters
    ----------
    source:
        Raw image bytes or a file-like object positioned at the start.

    Returns
    -------
    Image.Image
        A Pillow image converted to RGB colour space.

    Raises
    ------
    ImageDecodingError
        If the input cannot be decoded as an image.
    """

    if isinstance(source, (bytes, bytearray)):
        stream = io.BytesIO(source)
    else:
        stream = source
        stream.seek(0)

    try:
        image = Image.open(stream)
    except (UnidentifiedImageError, OSError) as exc:  # Pillow wraps decoder failures in OSError
        raise ImageDecodingError("Invalid image payload") from exc

    return image.convert("RGB")
