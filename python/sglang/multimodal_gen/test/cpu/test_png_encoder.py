# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for zero-scan stored PNG encoding."""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from sglang.multimodal_gen.runtime.postprocess.png_encoder import (
    _encode_png_stored,
    encode_png,
)


def _parse_png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert isinstance(data, bytes)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks: list[tuple[bytes, bytes]] = []
    offset = 8
    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        tag = data[offset + 4 : offset + 8]
        body = data[offset + 8 : offset + 8 + length]
        (crc,) = struct.unpack(">I", data[offset + 8 + length : offset + 12 + length])
        assert crc == zlib.crc32(tag + body), f"CRC mismatch for chunk {tag!r}"
        chunks.append((tag, body))
        offset += 12 + length
    assert offset == len(data)
    return chunks


def _assert_valid_stored_png(frame: np.ndarray, data: bytes) -> None:
    chunks = _parse_png_chunks(data)
    assert [tag for tag, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    idat = chunks[1][1]
    raw = zlib.decompress(idat)
    height, width = frame.shape[:2]
    channels = 1 if frame.ndim == 2 else frame.shape[2]
    assert len(raw) == height * (1 + width * channels)

    decoded = np.asarray(Image.open(io.BytesIO(data)))
    expected = frame[..., 0] if (frame.ndim == 3 and frame.shape[-1] == 1) else frame
    np.testing.assert_array_equal(decoded, expected)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 3),
        (13, 17),
        (13, 17, 1),
        (13, 17, 2),
        (13, 17, 3),
        (13, 17, 4),
        (5, 4096, 3),  # exact rows_per_block multiple (5 rows = 61445 B <= 65535)
        (6, 4096, 3),  # full block + 1 remainder row
        (1, 21844, 3),  # row_bytes = 65533 <= 65535
        (1, 21845, 3),  # row_bytes = 65536 > 65535 (ultra-wide fallback)
        (2, 21845, 3),  # multi-row ultra-wide fallback
        (2, 22000, 3),  # multi-block ultra-wide fallback
    ],
)
def test_encode_png_stored_shapes_and_boundaries(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(20261220)
    frame = rng.integers(0, 256, size=shape, dtype=np.uint8)
    data = _encode_png_stored(frame)
    _assert_valid_stored_png(frame, data)


@pytest.mark.parametrize("pattern", ["zeros", "ones", "gradient"])
def test_encode_png_stored_patterns(pattern: str) -> None:
    if pattern == "zeros":
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
    elif pattern == "ones":
        frame = np.full((64, 96, 3), 255, dtype=np.uint8)
    else:
        ys = np.arange(64, dtype=np.uint8)[:, None]
        xs = np.arange(96, dtype=np.uint8)[None, :]
        frame = np.stack(
            np.broadcast_arrays(ys + xs, xs * np.uint8(2), ys * np.uint8(3)),
            axis=-1,
        )
    _assert_valid_stored_png(frame, _encode_png_stored(frame))


def test_encode_png_stored_non_contiguous_and_negative_strides() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, size=(33, 65, 3), dtype=np.uint8)
    neg_view = base[::-1, ::2]
    assert not neg_view.flags.c_contiguous
    _assert_valid_stored_png(neg_view, _encode_png_stored(neg_view))

    gray_view = base[:, :, 0].T
    assert not gray_view.flags.c_contiguous
    _assert_valid_stored_png(gray_view, _encode_png_stored(gray_view))


@pytest.mark.parametrize("output_compression", [None, 0, 75])
def test_public_encode_png_uses_stored_path(output_compression: int | None) -> None:
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    data = encode_png(frame, output_compression=output_compression)
    _assert_valid_stored_png(frame, data)
