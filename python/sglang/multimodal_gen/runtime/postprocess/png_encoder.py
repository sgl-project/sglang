# SPDX-License-Identifier: Apache-2.0
"""Lossless PNG output encoding, including parallel deflate for large frames.

Each strip is filtered (PNG filter 2, Up), deflated as raw blocks ending in a
full flush, and written as its own IDAT chunk. The concatenated chunks form one
zlib stream whose Adler-32 is combined from the per-strip checksums, so no
step touches the whole image on one thread.
"""

import io
import os
import struct
import zlib
from concurrent.futures import Executor, ThreadPoolExecutor

import numpy as np
from PIL import Image

from sglang.multimodal_gen import envs

# Measured at level 1 on 2048x2048 RGB: Pillow's single-threaded encoder is ~18x
# slower than this path; below 4 MiB it costs only tens of ms.
PARALLEL_PNG_MIN_BYTES = 4 << 20
# Arbitrary; keeps each strip large enough to amortize the thread hand-off.
_MIN_STRIP_BYTES = 1 << 20
_MAX_THREADS = 32

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_FILTER_UP = 2
# Channels -> PNG color type (grayscale, RGB, RGBA).
_COLOR_TYPE = {1: 0, 3: 2, 4: 6}
_ADLER_BASE = 65521

_executor: ThreadPoolExecutor | None = None


# PNG color type by channel count: gray, gray + alpha, RGB, RGBA
_PNG_COLOR_TYPES = {1: 0, 2: 4, 3: 2, 4: 6}


def _png_chunk(tag: bytes, data) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(tag))
    return b"".join((struct.pack(">I", len(data)), tag, data, struct.pack(">I", crc)))


# Cache only the last frame size and its stored block headers. A concurrent
# size change just causes a miss. No frame data is kept between requests.
_stored_layout: tuple[int, tuple[tuple[bytes, int], ...]] = (0, ())


def _stored_blocks(payload: bytes, size: int) -> tuple[tuple[bytes, int], ...]:
    """Learn this zlib's level-zero block boundaries from an ordinary encode."""
    if payload[:2] != b"\x78\x01":
        return ()
    offset = 2
    end = 0
    blocks = []
    while offset + 5 <= len(payload) - 4:
        tag, length, inverse = struct.unpack_from("<BHH", payload, offset)
        if tag > 1 or length + inverse != 65535:
            return ()
        end += length
        blocks.append((payload[offset : offset + 5], end))
        offset += 5 + length
        if tag:
            if end == size and offset == len(payload) - 4:
                return tuple(blocks)
            break
    return ()


def _write_png_stored_header(
    buf: bytearray,
    mv: memoryview,
    width: int,
    height: int,
    channels: int,
    idat_len: int,
) -> None:
    mv[:8] = _PNG_SIGNATURE
    struct.pack_into(
        ">I4sIIBBBBB",
        buf,
        8,
        13,
        b"IHDR",
        width,
        height,
        8,
        _PNG_COLOR_TYPES[channels],
        0,
        0,
        0,
    )
    struct.pack_into(">I", buf, 29, zlib.crc32(mv[12:29]))
    struct.pack_into(">I4sBB", buf, 33, idat_len, b"IDAT", 0x78, 0x01)


def _encode_png_stored_wide(
    src: np.ndarray, width: int, height: int, channels: int
) -> bytes:
    """Fallback for ultra-wide rows (>65535 bytes/row) using a single-row buffer."""
    row_bytes = 1 + width * channels
    raw_len = height * row_bytes
    n_blocks = (raw_len + 65534) // 65535
    idat_len = 2 + raw_len + 5 * n_blocks + 4
    buf = bytearray(8 + 25 + 12 + idat_len + 12)
    mv = memoryview(buf)
    row_buf = np.empty(row_bytes, dtype=np.uint8)
    row_buf[0] = 0
    row_mv = memoryview(row_buf)
    try:
        _write_png_stored_header(buf, mv, width, height, channels, idat_len)
        pos = 43
        adler = 1
        written = 0
        rem_in_block = 0
        for r in range(height):
            row_buf[1:] = src[r]
            adler = zlib.adler32(row_mv, adler)
            off = 0
            while off < row_bytes:
                if rem_in_block == 0:
                    cnt = min(65535, raw_len - written)
                    struct.pack_into(
                        "<BHH",
                        buf,
                        pos,
                        int(written + cnt == raw_len),
                        cnt,
                        cnt ^ 0xFFFF,
                    )
                    pos += 5
                    rem_in_block = cnt
                take = min(rem_in_block, row_bytes - off)
                mv[pos : pos + take] = row_mv[off : off + take]
                pos += take
                off += take
                written += take
                rem_in_block -= take

        struct.pack_into(">I", buf, pos, adler)
        struct.pack_into(
            ">II4sI",
            buf,
            pos + 4,
            zlib.crc32(mv[37 : pos + 4]),
            0,
            b"IEND",
            zlib.crc32(b"IEND"),
        )
    finally:
        row_mv.release()
        mv.release()
    return bytes(buf)


def _encode_png_stored_single(
    frame: np.ndarray, width: int, height: int, channels: int
) -> bytes:
    """Write a stored PNG directly into a single pre-sized buffer."""
    row_data_bytes = width * channels
    row_bytes = 1 + row_data_bytes
    if frame.ndim == 2:
        src = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
    elif frame.flags.c_contiguous:
        src = frame.reshape(height, row_data_bytes)
    else:
        src = np.ascontiguousarray(frame).reshape(height, row_data_bytes)

    if row_bytes > 65535:
        return _encode_png_stored_wide(src, width, height, channels)

    rows_per_block = 65535 // row_bytes
    n_full, rem_rows = divmod(height, rows_per_block)
    n_blocks = n_full + (1 if rem_rows else 0)
    raw_len = height * row_bytes
    idat_len = 2 + raw_len + 5 * n_blocks + 4
    buf = bytearray(8 + 25 + 12 + idat_len + 12)
    mv = memoryview(buf)
    try:
        _write_png_stored_header(buf, mv, width, height, channels, idat_len)
        pos = 43
        adler = 1
        if n_full:
            block_payload = rows_per_block * row_bytes
            block_stride = 5 + block_payload
            blocks = np.frombuffer(
                buf, dtype=np.uint8, count=n_full * block_stride, offset=pos
            ).reshape(n_full, block_stride)
            hdr = np.frombuffer(
                struct.pack("<BHH", 0, block_payload, block_payload ^ 0xFFFF),
                dtype=np.uint8,
            )
            blocks[:, :5] = hdr
            if rem_rows == 0:
                blocks[-1, 0] = 1
            payload_3d = blocks[:, 5:].reshape(n_full, rows_per_block, row_bytes)
            payload_3d[:, :, 0] = 0
            payload_3d[:, :, 1:] = src[: n_full * rows_per_block].reshape(
                n_full, rows_per_block, row_data_bytes
            )
            for i in range(n_full):
                b0 = pos + i * block_stride + 5
                adler = zlib.adler32(mv[b0 : b0 + block_payload], adler)
            pos += n_full * block_stride

        if rem_rows:
            rem_payload = rem_rows * row_bytes
            struct.pack_into("<BHH", buf, pos, 1, rem_payload, rem_payload ^ 0xFFFF)
            rem_2d = np.frombuffer(
                buf, dtype=np.uint8, count=rem_payload, offset=pos + 5
            ).reshape(rem_rows, row_bytes)
            rem_2d[:, 0] = 0
            rem_2d[:, 1:] = src[n_full * rows_per_block :]
            adler = zlib.adler32(mv[pos + 5 : pos + 5 + rem_payload], adler)
            pos += 5 + rem_payload

        struct.pack_into(">I", buf, pos, adler)
        struct.pack_into(
            ">II4sI",
            buf,
            pos + 4,
            zlib.crc32(mv[37 : pos + 4]),
            0,
            b"IEND",
            zlib.crc32(b"IEND"),
        )
    finally:
        mv.release()
    return bytes(buf)


def _encode_png_stored_parallel(
    frame: np.ndarray,
    width: int,
    height: int,
    channels: int,
    blocks: tuple[tuple[bytes, int], ...],
    count: int,
) -> bytes:
    """Pack rows, Adler-32, and IDAT CRC-32 in one parallel pass and join PNG once."""
    row_bytes = 1 + width * channels
    raw_len = height * row_bytes
    rows = np.empty((height, row_bytes), np.uint8)
    n_blocks = len(blocks)
    workers = min(count, n_blocks)

    # Assign strictly disjoint interior rows to each worker; fill the <= (workers - 1)
    # rows straddling block boundaries up front so workers never write overlapping rows.
    ranges: list[tuple[int, int, int, int, int, int]] = []
    prev_stop = 0
    for i in range(workers):
        b0 = i * n_blocks // workers
        b1 = (i + 1) * n_blocks // workers
        raw0 = 0 if b0 == 0 else blocks[b0 - 1][1]
        raw1 = blocks[b1 - 1][1]
        r_start = (raw0 + row_bytes - 1) // row_bytes
        r_stop = raw1 // row_bytes
        if r_start < r_stop:
            if prev_stop < r_start:
                rows[prev_stop:r_start, 0] = 0
                rows[prev_stop:r_start, 1:] = frame[prev_stop:r_start].reshape(
                    r_start - prev_stop, -1
                )
            prev_stop = r_stop
            ranges.append((b0, b1, raw0, raw1, r_start, r_stop))
        else:
            ranges.append((b0, b1, raw0, raw1, 0, 0))
    if prev_stop < height:
        rows[prev_stop:height, 0] = 0
        rows[prev_stop:height, 1:] = frame[prev_stop:height].reshape(
            height - prev_stop, -1
        )

    raw = memoryview(rows).cast("B")
    try:

        def pack_and_hash(index: int) -> tuple[int, int, int, int]:
            b0, b1, raw0, raw1, r_start, r_stop = ranges[index]
            if r_start < r_stop:
                strip = rows[r_start:r_stop]
                strip[:, 0] = 0
                strip[:, 1:] = frame[r_start:r_stop].reshape(r_stop - r_start, -1)
            chunk_adler = zlib.adler32(raw[raw0:raw1])
            chunk_crc = 0
            cur = raw0
            for block_hdr, end in blocks[b0:b1]:
                chunk_crc = zlib.crc32(block_hdr, chunk_crc)
                chunk_crc = zlib.crc32(raw[cur:end], chunk_crc)
                cur = end
            return (
                chunk_adler,
                raw1 - raw0,
                chunk_crc,
                (raw1 - raw0) + 5 * (b1 - b0),
            )

        adler = 1
        crc = zlib.crc32(b"IDAT\x78\x01")
        for s_adler, s_raw_len, s_crc, s_out_len in png_encoder_executor().map(
            pack_and_hash, range(workers)
        ):
            adler = _adler32_combine(adler1=adler, adler2=s_adler, len2=s_raw_len)
            crc = _crc32_combine(crc1=crc, crc2=s_crc, len2=s_out_len)

        adler_bytes = struct.pack(">I", adler)
        crc = zlib.crc32(adler_bytes, crc)
        idat_len = 2 + raw_len + 5 * n_blocks + 4
        header = struct.pack(
            ">IIBBBBB", width, height, 8, _PNG_COLOR_TYPES[channels], 0, 0, 0
        )
        parts: list[bytes | memoryview] = [
            _PNG_SIGNATURE,
            _png_chunk(b"IHDR", header),
            struct.pack(">I4sBB", idat_len, b"IDAT", 0x78, 0x01),
        ]
        start = 0
        for block_hdr, end in blocks:
            parts.append(block_hdr)
            parts.append(raw[start:end])
            start = end
        parts.append(adler_bytes)
        parts.append(struct.pack(">I", crc))
        parts.append(_png_chunk(b"IEND", b""))
        return b"".join(parts)
    finally:
        raw.release()


def _encode_png_stored(frame: np.ndarray) -> bytes:
    """An 8-bit PNG of frame with unfiltered rows in stored (uncompressed) deflate blocks.

    PIL still filters every row at compress_level 0, which cannot shrink stored
    blocks; skipping the filter and avoiding full-frame intermediate payload copies
    writes the same pixels faster with lower peak memory.
    """
    height, width = frame.shape[:2]
    channels = 1 if frame.ndim == 2 else frame.shape[2]
    raw_len = height * (1 + width * channels)
    global _stored_layout
    workers = 1
    if (
        16 << 20 <= frame.nbytes <= 64 << 20
        and not envs.SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG
    ):
        workers = min(8, parallel_png_strip_count(frame))
    size, blocks = _stored_layout
    if workers > 1 and size == raw_len and blocks:
        return _encode_png_stored_parallel(
            frame, width, height, channels, blocks, workers
        )
    if workers > 1 and size != raw_len:
        rows = np.empty((height, 1 + width * channels), np.uint8)
        rows[:, 0] = 0
        rows[:, 1:] = frame.reshape(height, width * channels)
        payload = zlib.compress(rows, 0)
        del rows
        _stored_layout = (raw_len, _stored_blocks(payload, raw_len))
        crc = zlib.crc32(payload, zlib.crc32(b"IDAT"))
        header = struct.pack(
            ">IIBBBBB", width, height, 8, _PNG_COLOR_TYPES[channels], 0, 0, 0
        )
        return b"".join(
            (
                _PNG_SIGNATURE,
                _png_chunk(b"IHDR", header),
                struct.pack(">I4s", len(payload), b"IDAT"),
                payload,
                struct.pack(">I", crc),
                _png_chunk(b"IEND", b""),
            )
        )
    return _encode_png_stored_single(frame, width, height, channels)


def encode_png(frame: np.ndarray, output_compression: int | None) -> bytes:
    # zlib level 0 skips compression: several times faster, ~3x the bytes, same pixels
    compress_level = 0
    if output_compression is not None and output_compression != 75:
        compress_level = max(0, min(9, round(output_compression / 100 * 9)))
    if frame.ndim == 3 and frame.shape[-1] == 1:
        frame = frame[..., 0]
    if compress_level == 0 and frame.dtype == np.uint8:
        return _encode_png_stored(frame)
    if (
        frame.dtype == np.uint8
        and (frame.ndim == 2 or (frame.ndim == 3 and frame.shape[-1] in (3, 4)))
        and frame.nbytes >= PARALLEL_PNG_MIN_BYTES
        and not envs.SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG
    ):
        return encode_png_parallel(
            frame,
            compress_level=compress_level,
            num_strips=parallel_png_strip_count(frame),
            executor=png_encoder_executor(),
        )
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()


def _thread_count() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(1, min(_MAX_THREADS, cpus))


def png_encoder_executor() -> Executor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=_thread_count(), thread_name_prefix="png-encode"
        )
    return _executor


def parallel_png_strip_count(frame: np.ndarray) -> int:
    return max(
        1, min(_thread_count(), frame.nbytes // _MIN_STRIP_BYTES, frame.shape[0])
    )


def encode_png_parallel(
    frame: np.ndarray, *, compress_level: int, num_strips: int, executor: Executor
) -> bytes:
    """Encode an 8-bit HxW, HxWx1, HxWx3 or HxWx4 array as a PNG."""
    if frame.dtype != np.uint8:
        raise ValueError(f"PNG encoder expects uint8 pixels, got {frame.dtype}")
    channels = 1 if frame.ndim == 2 else frame.shape[-1]
    if frame.ndim not in (2, 3) or channels not in _COLOR_TYPE:
        raise ValueError(f"unsupported PNG frame shape {frame.shape}")
    height, width = frame.shape[:2]
    rows = np.ascontiguousarray(frame).reshape(height, width * channels)
    bounds = np.linspace(0, height, min(num_strips, height) + 1).astype(int)
    strips = list(zip(bounds[:-1].tolist(), bounds[1:].tolist()))
    last = len(strips) - 1

    futures = [
        executor.submit(
            _encode_strip,
            rows,
            start=start,
            stop=stop,
            compress_level=compress_level,
            is_first=index == 0,
            is_last=index == last,
        )
        for index, (start, stop) in enumerate(strips)
    ]
    encoded = [future.result() for future in futures]

    adler = 1
    for _, _, strip_adler, strip_len in encoded:
        adler = _adler32_combine(adler1=adler, adler2=strip_adler, len2=strip_len)
    ihdr = _ihdr(width=width, height=height, channels=channels)
    chunks = [_PNG_SIGNATURE, _chunk(tag=b"IHDR", data=ihdr)]
    for index, (payload, payload_crc, _, _) in enumerate(encoded):
        if index == last:
            trailer = struct.pack(">I", adler)
            payload += trailer
            payload_crc = zlib.crc32(trailer, payload_crc)
        chunks.append(_chunk_with_crc(tag=b"IDAT", data=payload, crc=payload_crc))
    chunks.append(_chunk(tag=b"IEND", data=b""))
    return b"".join(chunks)


# Returns (IDAT payload, its chunk CRC, Adler-32 and length of the filtered rows).
def _encode_strip(
    rows: np.ndarray,
    *,
    start: int,
    stop: int,
    compress_level: int,
    is_first: bool,
    is_last: bool,
) -> tuple[bytes, int, int, int]:
    filtered = np.empty((stop - start, rows.shape[1] + 1), dtype=np.uint8)
    filtered[:, 0] = _PNG_FILTER_UP
    previous = rows[start - 1] if start > 0 else 0
    np.subtract(rows[start], previous, out=filtered[0, 1:], casting="unsafe")
    np.subtract(rows[start + 1 : stop], rows[start : stop - 1], out=filtered[1:, 1:])

    compressor = zlib.compressobj(compress_level, zlib.DEFLATED, -zlib.MAX_WBITS)
    payload = compressor.compress(filtered) + compressor.flush(
        zlib.Z_FINISH if is_last else zlib.Z_FULL_FLUSH
    )
    if is_first:
        payload = _zlib_header(compress_level) + payload
    return (
        payload,
        zlib.crc32(payload, zlib.crc32(b"IDAT")),
        zlib.adler32(filtered),
        filtered.nbytes,
    )


def _zlib_header(compress_level: int) -> bytes:
    # RFC 1950: 32K-window deflate. FLEVEL (0-3) is informational: fastest, fast,
    # default, best; FCHECK makes the 16-bit header divisible by 31.
    if compress_level < 2:
        flevel = 0
    elif compress_level < 6:
        flevel = 1
    elif compress_level == 6:
        flevel = 2
    else:
        flevel = 3
    cmf = 0x78
    flg = flevel << 6
    flg |= 31 - ((cmf << 8 | flg) % 31)
    return bytes((cmf, flg))


def _adler32_combine(*, adler1: int, adler2: int, len2: int) -> int:
    # Port of zlib's adler32_combine, which Python's zlib module does not expose.
    rem = len2 % _ADLER_BASE
    sum1 = adler1 & 0xFFFF
    sum2 = (rem * sum1) % _ADLER_BASE
    sum1 = (sum1 + (adler2 & 0xFFFF) + _ADLER_BASE - 1) % _ADLER_BASE
    sum2 = (sum2 + (adler1 >> 16) + (adler2 >> 16) + _ADLER_BASE - rem) % _ADLER_BASE
    return sum2 << 16 | sum1


def _gf2_matrix_times(mat: list[int], vec: int) -> int:
    acc = 0
    idx = 0
    while vec:
        if vec & 1:
            acc ^= mat[idx]
        vec >>= 1
        idx += 1
    return acc


def _gf2_matrix_square(square: list[int], mat: list[int]) -> None:
    for i in range(32):
        square[i] = _gf2_matrix_times(mat, mat[i])


def _crc32_combine(*, crc1: int, crc2: int, len2: int) -> int:
    # Port of zlib's crc32_combine, which Python's zlib module does not expose.
    if len2 <= 0:
        return crc1 & 0xFFFFFFFF
    odd = [0] * 32
    even = [0] * 32
    odd[0] = 0xEDB88320
    row = 1
    for i in range(1, 32):
        odd[i] = row
        row <<= 1
    _gf2_matrix_square(even, odd)
    _gf2_matrix_square(odd, even)
    while len2:
        _gf2_matrix_square(even, odd)
        if len2 & 1:
            crc1 = _gf2_matrix_times(even, crc1)
        len2 >>= 1
        if len2 == 0:
            break
        _gf2_matrix_square(odd, even)
        if len2 & 1:
            crc1 = _gf2_matrix_times(odd, crc1)
        len2 >>= 1
    return (crc1 ^ crc2) & 0xFFFFFFFF


def _ihdr(*, width: int, height: int, channels: int) -> bytes:
    # 8-bit depth, deflate, adaptive filtering method 0, no interlace.
    return struct.pack(">IIBBBBB", width, height, 8, _COLOR_TYPE[channels], 0, 0, 0)


def _chunk(*, tag: bytes, data: bytes) -> bytes:
    return _chunk_with_crc(tag=tag, data=data, crc=zlib.crc32(data, zlib.crc32(tag)))


def _chunk_with_crc(*, tag: bytes, data: bytes, crc: int) -> bytes:
    return (
        struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc & 0xFFFFFFFF)
    )
