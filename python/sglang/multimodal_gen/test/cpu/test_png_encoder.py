# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for zero-scan stored PNG encoding."""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from sglang.multimodal_gen.runtime.postprocess import png_encoder
from sglang.multimodal_gen.runtime.postprocess.png_encoder import (
    _crc32_combine,
    _encode_png_stored,
    _encode_png_stored_parallel,
    _stored_blocks,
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


def test_crc32_combine_matches_zlib_across_boundaries() -> None:
    rng = np.random.default_rng(19)
    chunks = [
        b"",
        b"x",
        b"IDAT\x78\x01",
        rng.bytes(17),
        rng.bytes(4096),
        rng.bytes(65537),
        rng.bytes(13),
    ]
    combined = 0
    for chunk in chunks:
        combined = _crc32_combine(
            crc1=combined, crc2=zlib.crc32(chunk), len2=len(chunk)
        )
    assert combined == zlib.crc32(b"".join(chunks))


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
def test_encode_png_stored_parallel_matches_zlib_exact(workers: int) -> None:
    rng = np.random.default_rng(31)
    base = rng.integers(0, 256, size=(97, 131, 3), dtype=np.uint8)
    frame = base[::-1, ::-1]  # non-contiguous negative strides
    rows = np.zeros((97, 1 + 131 * 3), dtype=np.uint8)
    rows[:, 1:] = frame.reshape(97, -1)
    ref_payload = zlib.compress(rows, 0)
    blocks = _stored_blocks(ref_payload, rows.nbytes)
    assert blocks

    data = _encode_png_stored_parallel(frame, 131, 97, 3, blocks, workers)
    _assert_valid_stored_png(frame, data)
    chunks = _parse_png_chunks(data)
    assert chunks[1][1] == ref_payload


def test_encode_png_stored_parallel_subrow_blocks_boundary_rows() -> None:
    """Exercise synthetic blocks smaller than a single scanline (r_start >= r_stop)."""
    rng = np.random.default_rng(37)
    frame = rng.integers(0, 256, size=(5, 40, 3), dtype=np.uint8)
    row_bytes = 1 + 40 * 3
    raw_len = 5 * row_bytes
    # Split raw stream into 37-byte stored blocks (< row_bytes = 121)
    blocks_list: list[tuple[bytes, int]] = []
    pos = 0
    while pos < raw_len:
        blen = min(37, raw_len - pos)
        end = pos + blen
        hdr = struct.pack("<BHH", int(end == raw_len), blen, blen ^ 0xFFFF)
        blocks_list.append((hdr, end))
        pos = end
    data = _encode_png_stored_parallel(frame, 40, 5, 3, tuple(blocks_list), 8)
    _assert_valid_stored_png(frame, data)


def test_encode_png_stored_parallel_routing_cold_then_warm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(png_encoder, "_stored_layout", (0, ()))
    monkeypatch.setattr(png_encoder, "_thread_count", lambda: 4)
    monkeypatch.setattr(
        png_encoder.envs, "SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG", False
    )
    rng = np.random.default_rng(41)
    frame = rng.integers(0, 256, size=(2048, 3072, 3), dtype=np.uint8)
    rows = np.zeros((2048, 1 + 3072 * 3), dtype=np.uint8)
    rows[:, 1:] = frame.reshape(2048, -1)
    ref_payload = zlib.compress(rows, 0)

    cold = _encode_png_stored(frame)
    warm = _encode_png_stored(frame)
    assert cold == warm
    _assert_valid_stored_png(frame, warm)
    assert _parse_png_chunks(warm)[1][1] == ref_payload
