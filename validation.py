"""Validation helpers for uploaded images and face embeddings."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from config import Settings


async def read_validated_upload(file: UploadFile, settings: Settings) -> tuple[bytes, str]:
    """Read an uploaded image with strict MIME-type and size checks.

    Never logs raw file contents or sensitive request data.
    """
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in settings.allowed_mime_types:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported image type. Allowed types: "
                + ", ".join(settings.allowed_mime_types)
            ),
        )

    # Read up to max_upload_bytes + 1 so oversized uploads are rejected without
    # buffering arbitrarily large bodies in memory.
    max_bytes = settings.max_upload_bytes
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024

    while True:
        chunk = await file.read(min(chunk_size, (max_bytes - total) + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds maximum size of {max_bytes} bytes",
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    return b"".join(chunks), content_type


def decode_image(image_bytes: bytes, max_dimension: int = 4096) -> np.ndarray:
    """Decode raw bytes into a valid OpenCV BGR image within dimension limits."""
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise HTTPException(status_code=400, detail="Invalid image file")

    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise HTTPException(status_code=400, detail="Invalid image dimensions")

    if height > max_dimension or width > max_dimension:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions exceed maximum allowed size ({max_dimension}px)",
        )

    return image


def validate_embedding(
    raw_embedding: Sequence[float] | np.ndarray,
    expected_dim: int = 512,
) -> np.ndarray:
    """Validate that an embedding is 1D float32, expected_dim long, finite, and non-zero.

    Raises ValueError with a safe message (never containing embedding values).
    """
    if raw_embedding is None:
        raise ValueError("Face embedding is missing")

    try:
        arr = np.asarray(raw_embedding, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Face embedding must contain numeric values") from exc

    if arr.ndim != 1 or arr.shape != (expected_dim,):
        raise ValueError(f"Face embedding must have exactly {expected_dim} dimensions")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Face embedding contains non-finite values")

    if float(np.linalg.norm(arr)) == 0.0:
        raise ValueError("Face embedding norm must be greater than zero")

    return arr
