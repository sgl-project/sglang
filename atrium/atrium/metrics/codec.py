"""Binary chunk container of a metrics file (one file per process, append-only, readable up to a torn tail).

    chunk  = magic b"ATM1" | u8 kind | u8 comp | u16 0 | u32 header bytes | u32 payload bytes | header | payload
    kind   0: meta (header = JSON object; payload empty); 1: table (header = {"tb", "n", "cols": [[name, dtype]..]})
    comp   0: none; 1: zstd (the payload only)
    payload: the columns one after another; int64 / float64 little-endian; text: u32 offsets[n + 1] then UTF-8.

zstd comes from the standard library (Python >= 3.14, ``compression.zstd``) or the ``zstandard`` package; without
either, chunks are written uncompressed. Each chunk is compressed on its own, so a file cut short by a crash is
readable up to its last complete chunk.
"""
import json
import struct

import numpy as np

MAGIC = b"ATM1"
HDR = struct.Struct("<4sBBHII")
KIND_META, KIND_TABLE = 0, 1
T_NONE = float(-2 ** 63)  # stored value of a missing timestamp


def _zstd():
    try:
        from compression import zstd  # Python >= 3.14

        return (lambda b: zstd.compress(b, level=3)), zstd.decompress
    except ImportError:
        pass
    try:
        import zstandard

        c, d = zstandard.ZstdCompressor(level=3), zstandard.ZstdDecompressor()
        return c.compress, (lambda b: d.decompress(b, max_output_size=1 << 34))
    except ImportError:
        return None, None


_COMPRESS, _DECOMPRESS = _zstd()
HAVE_ZSTD = _COMPRESS is not None


def _int_col(col):
    try:
        return np.asarray(col, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        a = np.asarray([float("nan") if x is None else x for x in col], dtype=np.float64)
        return np.where(np.isfinite(a), a, -1).astype(np.int64)


def _text(col):
    bs = [b"" if x is None else (x if isinstance(x, bytes) else str(x).encode()) for x in col]
    off = np.zeros(len(bs) + 1, np.uint32)
    if bs:
        np.cumsum([len(b) for b in bs], out=off[1:])
    return off.tobytes() + b"".join(bs)


def encode_columns(names, types, columns):
    """(header cols, payload bytes) for columns (sequences) of the given schema types."""
    cols, parts = [], []
    for name, typ, col in zip(names, types, columns):
        if typ == "ref":
            try:  # ints stay int64; anything else is text
                a = np.asarray(col)
                typ = "i8" if a.dtype.kind in "iu" else "str"
            except (TypeError, ValueError, OverflowError):
                typ = "str"
        if typ == "t":  # seconds on the writer's clock -> int64 ns (NaN -> INT64_MIN)
            a = np.asarray(col, dtype=np.float64) * 1e9
            parts.append(np.where(np.isfinite(a), np.round(a), T_NONE).astype(np.int64).tobytes())
        elif typ in ("i8", "dev"):
            parts.append(_int_col(col).tobytes())
        elif typ == "f8":
            parts.append(np.asarray(col, dtype=np.float64).tobytes())
        else:
            parts.append(_text(col))
            typ = "str"
        cols.append([name, typ])
    return cols, b"".join(parts)


def chunk(kind, header, payload=b"", compress=True):
    comp = 0
    if payload and compress and HAVE_ZSTD and len(payload) > 256:
        payload = _COMPRESS(payload)
        comp = 1
    h = json.dumps(header, separators=(",", ":"), default=str).encode()
    return HDR.pack(MAGIC, kind, comp, 0, len(h), len(payload)) + h + payload


def table_chunk(name, names, types, rows_or_columns, columnar=False, compress=True):
    columns = rows_or_columns if columnar else list(zip(*rows_or_columns))
    n = len(columns[0]) if columns else 0
    cols, payload = encode_columns(names, types, columns)
    header = {"tb": name, "n": n, "cols": cols}
    return chunk(KIND_TABLE, header, payload, compress)


def decode_payload(header, payload):
    """{column: numpy array (numbers) or list of str} of a table chunk."""
    n = header["n"]
    out = {}
    pos = 0
    mv = memoryview(payload)
    for name, typ in header["cols"]:
        if typ in ("i8", "t", "dev"):
            out[name] = np.frombuffer(mv[pos:pos + 8 * n], dtype=np.int64)
            pos += 8 * n
        elif typ == "f8":
            out[name] = np.frombuffer(mv[pos:pos + 8 * n], dtype=np.float64)
            pos += 8 * n
        else:
            off = np.frombuffer(mv[pos:pos + 4 * (n + 1)], dtype=np.uint32)
            pos += 4 * (n + 1)
            blob = bytes(mv[pos:pos + int(off[-1])])
            pos += int(off[-1])
            o = off.tolist()
            out[name] = [blob[o[i]:o[i + 1]].decode() for i in range(n)]
    return out


def read_chunks(path):
    """Yield (kind, header dict, payload bytes) of every complete chunk of a file; stops at a torn tail."""
    with open(path, "rb") as f:
        data = f.read()
    pos, end = 0, len(data)
    while pos + HDR.size <= end:
        magic, kind, comp, _, hl, pl = HDR.unpack_from(data, pos)
        if magic != MAGIC or pos + HDR.size + hl + pl > end:
            break
        p = pos + HDR.size
        header = json.loads(data[p:p + hl])
        payload = data[p + hl:p + hl + pl]
        if comp == 1:
            if _DECOMPRESS is None:
                raise RuntimeError(f"{path}: zstd-compressed chunk, but neither compression.zstd nor zstandard "
                                   "is importable")
            payload = _DECOMPRESS(payload)
        yield kind, header, payload
        pos = p + hl + pl
