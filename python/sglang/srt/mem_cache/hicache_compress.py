"""Lossless compressed HiCache host tier for FP8 KV and the QSA indexer (default off).

Switch: ``SGLANG_HICACHE_COMPRESS=kv,idx`` (``kv`` alone keeps the stock indexer host pool).
The device pools stay as they are; only the host (L2) copy is entropy coded, and every byte
round-trips exactly. Format (shared by the write path in ``pool_host/compressed.py`` and the
read path in ``sglang.kernels.ops.kvcache.hicache_compress_load``):

- Code: per pool a static canonical Huffman code per channel group (MSB-first, lengths 1..LMAX,
  all 256 symbols coded, so any input encodes). A block is coded by one warp: lane ``l`` owns the
  channel quads ``l, l + 32, ...`` and codes its symbols row by row; the 32 lane streams are
  interleaved in 32-bit words in the order the decoder consumes them (KSTEP symbols per step, a
  lane below T buffered bits takes the next word, ranks by lane id).
- KV: block ``b = 2 * layer + kv`` (K 0, V 1) = one device layer page ``[64 tok][512 B]``. One
  fixed-size slot per host page: a 64 B header (27 u16 block offsets in 16 B units from the slot
  base, table tag, flags, tail id), then the blocks, each 16 B aligned.
- Indexer: one block per page = ``[13 layers][16][128]`` (the FP8 indexer page), same header.
- A page whose code does not fit its slot is stored raw: ``raw[0, P)`` in the slot payload and
  ``raw[P, RAW)`` in a tail entry reserved when the host page was allocated (raw order: KV block
  major ``[b][64][512]``, indexer ``[13][2048]``).
- Tables: built offline (``python -m sglang.srt.mem_cache.hicache_compress build``) and shipped
  as a ``.npz`` of code lengths and channel groups (``SGLANG_HICACHE_COMPRESS_TABLES``).

This module holds the format constants, the table file, the canonical code construction, the
slot geometry, a numpy reference encoder / decoder (tests, debugging) and the offline builder.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- switches
ENV = "SGLANG_HICACHE_COMPRESS"
TABLES_ENV = "SGLANG_HICACHE_COMPRESS_TABLES"
SLOT_KV_ENV = "SGLANG_HICACHE_COMPRESS_SLOT_KV"
SLOT_IDX_ENV = "SGLANG_HICACHE_COMPRESS_SLOT_IDX"
TAIL_PAGES_ENV = "SGLANG_HICACHE_COMPRESS_TAIL_PAGES"
ENC_CTAS_ENV = "SGLANG_HICACHE_COMPRESS_ENC_CTAS"
VERIFY_ENV = "SGLANG_HICACHE_COMPRESS_VERIFY"
RUNTIME_PAGES_ENV = "SGLANG_HICACHE_COMPRESS_RUNTIME_PAGES"
RUNTIME_TABLES = "runtime"  # SGLANG_HICACHE_COMPRESS_TABLES=runtime: build the tables from the first write-backs


def _pools_from_env() -> frozenset:
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return frozenset()
    pools = frozenset(p.strip() for p in raw.split(",") if p.strip())
    unknown = pools - {"kv", "idx"}
    if unknown or "kv" not in pools:
        raise ValueError(f"{ENV}={raw!r}: expected 'kv' or 'kv,idx'")
    return pools


POOLS = _pools_from_env()
KV_ENABLED = "kv" in POOLS
IDX_ENABLED = "idx" in POOLS
SLOT_KV = float(os.environ.get(SLOT_KV_ENV, "") or 0.795)
SLOT_IDX = float(os.environ.get(SLOT_IDX_ENV, "") or 0.823)
TAIL_PAGES = int(os.environ.get(TAIL_PAGES_ENV, "") or 16384)  # 4096 refused large batched-eviction allocs (C4b ev3)
ENC_CTAS = int(os.environ.get(ENC_CTAS_ENV, "") or 0)  # 0: every SM (the next prefill waits on the write)
VERIFY = int(os.environ.get(VERIFY_ENV, "") or 0)
RUNTIME = os.environ.get(TABLES_ENV, "") == RUNTIME_TABLES
RUNTIME_PAGES = int(os.environ.get(RUNTIME_PAGES_ENV, "") or 2048)  # 512: indexer table 0.9 pt worse (C4b ev4)
for _name, _v in ((SLOT_KV_ENV, SLOT_KV), (SLOT_IDX_ENV, SLOT_IDX)):
    if not 0.1 < _v <= 1.0:
        raise ValueError(f"{_name}={_v}: expected a slot fraction in (0.1, 1]")
if TAIL_PAGES <= 0 or ENC_CTAS < 0:
    raise ValueError(f"{TAIL_PAGES_ENV} must be positive and {ENC_CTAS_ENV} non-negative")


def enc_ctas(device) -> int:
    """Encoder CTA quota: SGLANG_HICACHE_COMPRESS_ENC_CTAS, or every SM of the device (0, the default)."""
    if ENC_CTAS:
        return ENC_CTAS
    import torch

    return torch.cuda.get_device_properties(device).multi_processor_count

# ---------------------------------------------------------------- format (INTERFACE.md v1)
FORMAT_VERSION = 1
MAGIC = 0xC4
LMAX = 11
KSTEP = 2
T_BITS = 2 * LMAX
HDR_BYTES = 64
NUM_OFFSETS = 27  # 26 KV block starts + the end of the last block
ALIGN = 16  # block start / offset unit
SLOT_ALIGN = 128  # slot and tail strides
FLAG_SPILL = 1
NO_TAIL = 0xFFFFFFFF
BUFFER_PAD = 4096  # readable bytes after slots / tails
# Header byte offsets.
HDR_TABLE_TAG = 54
HDR_FLAGS = 56
HDR_TAIL = 60

KV_PAGE = 64
KV_LAYERS = 13
KV_ROW = 512  # bytes per token per layer (2 heads x 256, FP8)
KV_BLOCKS = 2 * KV_LAYERS
KV_BLOCK_BYTES = KV_PAGE * KV_ROW
KV_GROUPS = 16  # per K and per V; V's groups are 16..31 in the joint table
IDX_LAYERS = 13
IDX_ROWS = 16
IDX_D = 128
IDX_ITEM = IDX_ROWS * IDX_D  # 2048 B per layer per page (FP8 indexer)
IDX_GROUPS = 16


def flags_word(spill: bool) -> int:
    return (MAGIC << 24) | (FORMAT_VERSION << 16) | (FLAG_SPILL if spill else 0)


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


@dataclasses.dataclass(frozen=True)
class SlotGeometry:
    """Byte geometry of one pool's slots and tails (INTERFACE.md §2-§5)."""

    raw: int  # raw page bytes
    slot: int  # slot stride
    tail_len: int  # raw bytes a spilled page keeps in its tail
    tail_stride: int

    @property
    def payload(self) -> int:
        return self.slot - HDR_BYTES

    @classmethod
    def for_raw(cls, raw: int, fraction: float) -> "SlotGeometry":
        slot = min(_round_up(int(np.ceil(fraction * raw)), SLOT_ALIGN), _round_up(raw + HDR_BYTES, SLOT_ALIGN))
        payload = slot - HDR_BYTES
        tail_len = max(raw - payload, 0)
        return cls(raw=raw, slot=slot, tail_len=tail_len, tail_stride=_round_up(max(tail_len, ALIGN), SLOT_ALIGN))


def kv_geometry(fraction: float = None) -> SlotGeometry:
    return SlotGeometry.for_raw(KV_BLOCKS * KV_BLOCK_BYTES, SLOT_KV if fraction is None else fraction)


def idx_geometry(item_bytes: int = IDX_ITEM, layers: int = IDX_LAYERS, fraction: float = None) -> SlotGeometry:
    return SlotGeometry.for_raw(layers * item_bytes, SLOT_IDX if fraction is None else fraction)


def pack_header(offsets_16b, *, spill: bool, tail_id: int = NO_TAIL, table_tag: int = 0) -> np.ndarray:
    h = np.zeros(HDR_BYTES, dtype=np.uint8)
    off = np.zeros(NUM_OFFSETS, dtype="<u2")
    off[: len(offsets_16b)] = offsets_16b
    h[0 : 2 * NUM_OFFSETS] = off.view(np.uint8)
    h[HDR_TABLE_TAG : HDR_TABLE_TAG + 2] = np.array([table_tag & 0xFFFF], dtype="<u2").view(np.uint8)
    h[HDR_FLAGS : HDR_FLAGS + 4] = np.array([flags_word(spill)], dtype="<u4").view(np.uint8)
    h[HDR_TAIL : HDR_TAIL + 4] = np.array([tail_id], dtype="<u4").view(np.uint8)
    return h


def unpack_header(h) -> dict:
    h = np.asarray(h, dtype=np.uint8)
    flags = int(h[HDR_FLAGS : HDR_FLAGS + 4].view("<u4")[0])
    return {
        "off": h[0 : 2 * NUM_OFFSETS].view("<u2").astype(np.int64),
        "table_tag": int(h[HDR_TABLE_TAG : HDR_TABLE_TAG + 2].view("<u2")[0]),
        "flags": flags,
        "magic": flags >> 24,
        "version": (flags >> 16) & 0xFF,
        "spill": bool(flags & FLAG_SPILL),
        "tail_id": int(h[HDR_TAIL : HDR_TAIL + 4].view("<u4")[0]),
    }


# ---------------------------------------------------------------- codes
def canonical_codes(lens: np.ndarray) -> np.ndarray:
    """Canonical MSB-first codes for one group's code lengths (ties by symbol)."""
    order = sorted(range(len(lens)), key=lambda s: (int(lens[s]), s))
    codes = np.zeros(len(lens), dtype=np.int64)
    code, prev = 0, int(lens[order[0]])
    for i, s in enumerate(order):
        if i:
            code = (code + 1) << (int(lens[s]) - prev)
        codes[s] = code
        prev = int(lens[s])
    return codes


def build_codes(lens: np.ndarray, lmax: int = LMAX) -> tuple[np.ndarray, np.ndarray]:
    """lens [G][256] -> (enc [G][256] u32 = code | len << 16, lut [G][2^lmax] u16 = sym | len << 8)."""
    lens = np.asarray(lens, dtype=np.int64)
    G = lens.shape[0]
    if lens.shape[1] != 256 or lens.min() < 1 or lens.max() > lmax:
        raise ValueError(f"code lengths must be in [1, {lmax}] for all 256 symbols")
    enc = np.zeros((G, 256), dtype=np.uint32)
    lut = np.zeros((G, 1 << lmax), dtype=np.uint16)
    for g in range(G):
        if abs(np.sum(2.0 ** -lens[g]) - 1.0) > 1e-9:
            raise ValueError(f"group {g}: code lengths are not a complete prefix code")
        codes = canonical_codes(lens[g])
        enc[g] = (codes | (lens[g] << 16)).astype(np.uint32)
        for s in range(256):
            lo = int(codes[s]) << (lmax - int(lens[g, s]))
            lut[g, lo : lo + (1 << (lmax - int(lens[g, s])))] = s | (int(lens[g, s]) << 8)
    return enc, lut


@dataclasses.dataclass
class Tables:
    kv_lens: np.ndarray  # [32][256]
    kv_grp: np.ndarray  # [26][512], by block b = 2 * layer + kv
    idx_lens: np.ndarray  # [16][256]
    idx_grp: np.ndarray  # [13 * 128]
    meta: dict
    table_id: int  # first 8 bytes of the sha256 of the arrays

    @property
    def table_tag(self) -> int:
        return self.table_id & 0xFFFF


def tables_id(kv_lens, kv_grp, idx_lens, idx_grp) -> int:
    h = hashlib.sha256()
    for a in (kv_lens, kv_grp, idx_lens, idx_grp):
        h.update(np.ascontiguousarray(a, dtype=np.uint8).tobytes())
    return int.from_bytes(h.digest()[:8], "little")


def validate_tables(t: Tables) -> None:
    if t.kv_lens.shape != (2 * KV_GROUPS, 256) or t.idx_lens.shape != (IDX_GROUPS, 256):
        raise ValueError("table code lengths have the wrong shape")
    if t.kv_grp.shape != (KV_BLOCKS, KV_ROW) or t.idx_grp.shape != (IDX_LAYERS * IDX_D,):
        raise ValueError("table channel groups have the wrong shape")
    for b in range(KV_BLOCKS):
        lo = 0 if b % 2 == 0 else KV_GROUPS
        if t.kv_grp[b].min() < lo or t.kv_grp[b].max() >= lo + KV_GROUPS:
            raise ValueError(f"KV block {b}: groups outside the {'K' if lo == 0 else 'V'} range")
    if t.idx_grp.max() >= IDX_GROUPS:
        raise ValueError("indexer groups out of range")
    build_codes(t.kv_lens)
    build_codes(t.idx_lens)


def save_tables(path: str, kv_lens, kv_grp, idx_lens, idx_grp, meta: dict) -> Tables:
    arrays = [np.ascontiguousarray(a, dtype=np.uint8) for a in (kv_lens, kv_grp, idx_lens, idx_grp)]
    tid = tables_id(*arrays)
    meta = dict(meta, format_version=FORMAT_VERSION, lmax=LMAX, table_id=f"{tid:016x}")
    np.savez(path, kv_lens=arrays[0], kv_grp=arrays[1], idx_lens=arrays[2], idx_grp=arrays[3],
             meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8))
    t = Tables(*arrays, meta=meta, table_id=tid)
    validate_tables(t)
    return t


def bootstrap_tables() -> Tables:
    """Flat 8-bit codes, the tables of ``SGLANG_HICACHE_COMPRESS_TABLES=runtime`` until the runtime tables are built:
    no block fits in 8 bits per byte plus its stream tail, so every page is stored raw (spill) and nothing written
    meanwhile depends on these tables."""
    kv_lens = np.full((2 * KV_GROUPS, 256), 8, dtype=np.uint8)
    kv_grp = np.zeros((KV_BLOCKS, KV_ROW), dtype=np.uint8)
    kv_grp[1::2] = KV_GROUPS
    idx_lens = np.full((IDX_GROUPS, 256), 8, dtype=np.uint8)
    idx_grp = np.zeros(IDX_LAYERS * IDX_D, dtype=np.uint8)
    t = Tables(kv_lens, kv_grp, idx_lens, idx_grp, meta={"source": "bootstrap"},
               table_id=tables_id(kv_lens, kv_grp, idx_lens, idx_grp))
    validate_tables(t)
    return t


def tables_from_hist(HK: np.ndarray, HV: np.ndarray, HI: Optional[np.ndarray], meta: dict) -> Tables:
    """Tables from channel histograms (as ``build_from_dump``): HK / HV [13 * 512][256] with channel = layer * 512 + d,
    HI [13 * 128][256] with channel = layer * 128 + d (None: the indexer keeps flat codes)."""
    gk, lk = _build_pool(HK, KV_GROUPS, LMAX)
    gv, lv = _build_pool(HV, KV_GROUPS, LMAX)
    kv_grp = np.empty((KV_BLOCKS, KV_ROW), dtype=np.uint8)
    kv_grp[0::2] = gk.reshape(KV_LAYERS, KV_ROW)
    kv_grp[1::2] = gv.reshape(KV_LAYERS, KV_ROW) + KV_GROUPS
    kv_lens = np.concatenate([lk, lv])
    meta = dict(meta, bits_K=round(_bits(HK, gk, lk), 4), bits_V=round(_bits(HV, gv, lv), 4))
    if HI is None:
        boot = bootstrap_tables()
        idx_lens, idx_grp = boot.idx_lens, boot.idx_grp
    else:
        idx_grp, idx_lens = _build_pool(HI, IDX_GROUPS, LMAX)
        meta["bits_IDX"] = round(_bits(HI, idx_grp, idx_lens), 4)
    t = Tables(kv_lens, kv_grp, idx_lens, idx_grp, meta=meta, table_id=tables_id(kv_lens, kv_grp, idx_lens, idx_grp))
    validate_tables(t)
    return t


def load_tables(path: Optional[str] = None) -> Tables:
    path = path or os.environ.get(TABLES_ENV, "")
    if path == RUNTIME_TABLES:
        return bootstrap_tables()
    if not path:
        raise ValueError(f"{ENV} needs {TABLES_ENV}=<tables .npz> (built offline)")
    with np.load(path, allow_pickle=False) as z:
        arrays = [np.array(z[k], dtype=np.uint8) for k in ("kv_lens", "kv_grp", "idx_lens", "idx_grp")]
        meta = json.loads(bytes(z["meta"]).decode())
    if int(meta.get("format_version", -1)) != FORMAT_VERSION or int(meta.get("lmax", -1)) != LMAX:
        raise ValueError(f"{path}: table format {meta.get('format_version')} / lmax {meta.get('lmax')}, "
                         f"expected {FORMAT_VERSION} / {LMAX}")
    t = Tables(*arrays, meta=meta, table_id=tables_id(*arrays))
    validate_tables(t)
    return t


# ---------------------------------------------------------------- numpy reference codec
def _lane_symbols(block: np.ndarray, A: int, R: int, D: int) -> tuple[np.ndarray, np.ndarray]:
    """block bytes [A*R*D] -> (sym [32][steps * KSTEP], chan [32][steps * KSTEP]) in coding order."""
    C = A * D
    Q = C // 128
    lanes = np.arange(32)
    blk = block.reshape(A, R, D)
    syms = np.empty((32, R, Q, 4), dtype=np.int64)
    chans = np.empty((32, Q, 4), dtype=np.int64)
    for j in range(Q):
        c0 = 4 * (lanes + 32 * j)
        for b in range(4):
            c = c0 + b
            a, d = c // D, c % D
            chans[:, j, b] = c
            syms[:, :, j, b] = blk[a, :, d]  # advanced indices around a slice: [32][R]
    chan_seq = np.broadcast_to(chans[:, None], (32, R, Q, 4)).reshape(32, -1)
    return syms.reshape(32, -1), chan_seq


def ref_encode_block(block: np.ndarray, grp: np.ndarray, enc: np.ndarray, A: int, R: int, D: int) -> np.ndarray:
    """Reference for the GPU encoder: block bytes -> interleaved words (uint32), INTERFACE.md §1."""
    if (A * D) % 128:
        raise ValueError("channels per row must be a multiple of 128")
    sym, chan = _lane_symbols(np.asarray(block, dtype=np.uint8).reshape(-1), A, R, D)
    e = enc[grp[chan], sym]  # [32][n]
    lens = (e >> 16).astype(np.int64)
    codes = (e & 0xFFFF).astype(np.int64)
    n = sym.shape[1]
    # Word schedule: the decoder model on code lengths only.
    slots = [[lane] for lane in range(32)]  # lane l's k-th reserved word slot
    buffered = np.full(32, 32, dtype=np.int64)
    wp = 32
    for step in range(n // KSTEP):
        need = buffered < T_BITS
        ranks = np.cumsum(need) - need
        for lane in np.nonzero(need)[0]:
            slots[lane].append(wp + int(ranks[lane]))
        wp += int(need.sum())
        buffered += 32 * need
        buffered -= lens[:, step * KSTEP : (step + 1) * KSTEP].sum(1)
    out = np.zeros(wp, dtype=np.uint32)
    for lane in range(32):
        bits = "".join(format(int(c), f"0{int(l)}b") for c, l in zip(codes[lane], lens[lane]))
        bits += "0" * (-len(bits) % 32)
        words = [int(bits[i : i + 32], 2) for i in range(0, len(bits), 32)]
        if len(words) > len(slots[lane]):
            raise AssertionError("reference schedule reserved fewer words than the stream needs")
        for k, w in enumerate(words):
            out[slots[lane][k]] = w
    return out


def ref_decode_block(words: np.ndarray, grp: np.ndarray, lut: np.ndarray, A: int, R: int, D: int,
                     lmax: int = LMAX) -> np.ndarray:
    """Reference decoder (the GPU decoder's arithmetic, lanes vectorized): words -> block bytes."""
    words = np.asarray(words, dtype=np.uint64)
    C = A * D
    Q = C // 128
    lanes = np.arange(32)
    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    buf = (words[:32] << np.uint64(32)) & mask64
    nb = np.full(32, 32, dtype=np.int64)
    wp = 32
    out = np.zeros((A, R, D), dtype=np.uint8)
    for r in range(R):
        for j in range(Q):
            c0 = 4 * (lanes + 32 * j)
            for h in range(4 // KSTEP):
                need = nb < T_BITS
                ranks = np.cumsum(need) - need
                for lane in np.nonzero(need)[0]:
                    w = words[wp + ranks[lane]] if wp + ranks[lane] < len(words) else np.uint64(0)
                    buf[lane] |= (w << np.uint64(32 - nb[lane])) & mask64
                    nb[lane] += 32
                wp += int(need.sum())
                for t in range(KSTEP):
                    b = h * KSTEP + t
                    c = c0 + b
                    e = lut[grp[c], (buf >> np.uint64(64 - lmax)).astype(np.int64)].astype(np.int64)
                    ln = e >> 8
                    buf = (buf << ln.astype(np.uint64)) & mask64
                    nb -= ln
                    a, d = c // D, c % D
                    out[a, r, d] = (e & 0xFF).astype(np.uint8)
    return out.reshape(-1)


def ref_encode_kv_page(blocks: np.ndarray, tables: Tables, geom: SlotGeometry, tail_id: int = NO_TAIL):
    """blocks [26][64][512] (block-major raw page) -> (slot bytes [geom.slot], tail bytes or None)."""
    enc, _ = build_codes(tables.kv_lens)
    raw = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1)
    pieces, off = [], [HDR_BYTES // ALIGN]
    fits = True
    for b in range(KV_BLOCKS):
        w = ref_encode_block(raw[b * KV_BLOCK_BYTES : (b + 1) * KV_BLOCK_BYTES], tables.kv_grp[b], enc, 1, KV_PAGE, KV_ROW)
        nbytes = _round_up(4 * len(w), ALIGN)
        fits &= 4 * len(w) <= KV_BLOCK_BYTES
        piece = np.zeros(nbytes, dtype=np.uint8)
        piece[: 4 * len(w)] = w.astype("<u4").view(np.uint8)
        pieces.append(piece)
        off.append(off[-1] + nbytes // ALIGN)
    return _assemble(raw, pieces, off, fits, tables, geom, tail_id)


def ref_encode_idx_page(page: np.ndarray, tables: Tables, geom: SlotGeometry, tail_id: int = NO_TAIL):
    """page [13][2048] raw -> (slot bytes, tail bytes or None)."""
    enc, _ = build_codes(tables.idx_lens)
    raw = np.ascontiguousarray(page, dtype=np.uint8).reshape(-1)
    w = ref_encode_block(raw, tables.idx_grp, enc, IDX_LAYERS, IDX_ROWS, IDX_D)
    nbytes = _round_up(4 * len(w), ALIGN)
    piece = np.zeros(nbytes, dtype=np.uint8)
    piece[: 4 * len(w)] = w.astype("<u4").view(np.uint8)
    off = [HDR_BYTES // ALIGN, HDR_BYTES // ALIGN + nbytes // ALIGN]
    return _assemble(raw, [piece], off, 4 * len(w) <= raw.size, tables, geom, tail_id)


def _assemble(raw, pieces, off, fits, tables, geom, tail_id):
    slot = np.zeros(geom.slot, dtype=np.uint8)
    if fits and off[-1] * ALIGN <= geom.slot:
        slot[:HDR_BYTES] = pack_header(off, spill=False, table_tag=tables.table_tag)
        slot[HDR_BYTES : off[-1] * ALIGN] = np.concatenate(pieces)
        return slot, None
    if tail_id == NO_TAIL:
        raise ValueError("page does not fit its slot and has no tail")
    slot[:HDR_BYTES] = pack_header([], spill=True, tail_id=tail_id, table_tag=tables.table_tag)
    slot[HDR_BYTES:] = raw[: geom.payload]
    return slot, raw[geom.payload :].copy()


def ref_decode_kv_page(slot: np.ndarray, tails: Optional[np.ndarray], tables: Tables, geom: SlotGeometry) -> np.ndarray:
    """slot bytes (+ the tail pool) -> raw page [26][64][512]."""
    h = unpack_header(slot[:HDR_BYTES])
    if h["magic"] != MAGIC or h["version"] != FORMAT_VERSION:
        raise ValueError(f"bad slot header {h}")
    if h["spill"]:
        tail = tails[h["tail_id"]][: geom.tail_len]
        return np.concatenate([slot[HDR_BYTES : geom.slot][: geom.payload], tail]).reshape(KV_BLOCKS, KV_PAGE, KV_ROW)
    _, lut = build_codes(tables.kv_lens)
    out = np.empty((KV_BLOCKS, KV_PAGE * KV_ROW), dtype=np.uint8)
    off = h["off"]
    for b in range(KV_BLOCKS):
        words = slot[off[b] * ALIGN : off[b + 1] * ALIGN].view("<u4")
        out[b] = ref_decode_block(words, tables.kv_grp[b], lut, 1, KV_PAGE, KV_ROW)
    return out.reshape(KV_BLOCKS, KV_PAGE, KV_ROW)


def ref_decode_idx_page(slot: np.ndarray, tails: Optional[np.ndarray], tables: Tables, geom: SlotGeometry) -> np.ndarray:
    h = unpack_header(slot[:HDR_BYTES])
    if h["magic"] != MAGIC or h["version"] != FORMAT_VERSION:
        raise ValueError(f"bad slot header {h}")
    if h["spill"]:
        tail = tails[h["tail_id"]][: geom.tail_len]
        return np.concatenate([slot[HDR_BYTES:][: geom.payload], tail]).reshape(IDX_LAYERS, IDX_ITEM)
    _, lut = build_codes(tables.idx_lens)
    off = h["off"]
    words = slot[off[0] * ALIGN : off[1] * ALIGN].view("<u4")
    return ref_decode_block(words, tables.idx_grp, lut, IDX_LAYERS, IDX_ROWS, IDX_D).reshape(IDX_LAYERS, IDX_ITEM)


# ---------------------------------------------------------------- sizing
def size_host_tier(*, kv_share_gb: float, idx_layers: int, idx_item: int, kv_geom: SlotGeometry,
                   idx_geom: Optional[SlotGeometry], page_size: int = KV_PAGE) -> tuple[int, int]:
    """Host pages for a KV + indexer share of ``kv_share_gb`` (1e9 B) at compressed slot bytes.

    The share holds the KV slots, the indexer slots (stock indexer pages when ``idx_geom`` is None),
    both tail pools and the buffer padding. Returns (pages, tail entries)."""
    idx_page = idx_geom.slot if idx_geom is not None else idx_layers * idx_item
    fixed = TAIL_PAGES * (kv_geom.tail_stride + (idx_geom.tail_stride if idx_geom is not None else 0))
    fixed += 4 * BUFFER_PAD
    budget = kv_share_gb * 1e9 - fixed
    if budget <= 0:
        raise ValueError(f"{TAIL_PAGES_ENV}={TAIL_PAGES} tails do not fit a {kv_share_gb:.2f} GB host share")
    pages = int(budget // (kv_geom.slot + idx_page))
    return pages, TAIL_PAGES


# ---------------------------------------------------------------- offline table builder
def _package_merge(freq: np.ndarray, L: int) -> np.ndarray:
    """Optimal code lengths <= L for positive weights (package-merge), as in the C3 prototype."""
    n = len(freq)
    order = np.argsort(freq, kind="stable")
    w0 = freq[order].astype(np.float64)
    eye = np.eye(n, dtype=np.int32)
    w, m = w0.copy(), eye.copy()
    for _ in range(L - 1):
        k = len(w) // 2
        pw = w[0 : 2 * k : 2] + w[1 : 2 * k : 2]
        pm = m[0 : 2 * k : 2] + m[1 : 2 * k : 2]
        ww = np.concatenate([w0, pw])
        mm = np.concatenate([eye, pm])
        o = np.argsort(ww, kind="stable")
        w, m = ww[o], mm[o]
    lens = np.zeros(n, dtype=np.int32)
    lens[order] = m[: 2 * n - 2].sum(0)
    return lens


def _group_channels(H: np.ndarray, G: int, iters: int = 25) -> np.ndarray:
    """k-means of channels (rows of H: symbol counts) into G groups by coding cost (C3 prototype)."""
    C = H.shape[0]
    p = (H + 0.5) / (H + 0.5).sum(1, keepdims=True)
    ent = -(p * np.log2(p)).sum(1)
    assign = np.zeros(C, dtype=np.int64)
    assign[np.argsort(ent, kind="stable")] = np.arange(C) * G // C
    for _ in range(iters):
        Hg = np.stack([H[assign == g].sum(0) if (assign == g).any() else np.ones(256) for g in range(G)]) + 0.5
        lq = np.log2(Hg / Hg.sum(1, keepdims=True))
        new = (-(H @ lq.T)).argmin(1)
        if (new == assign).all():
            break
        assign = new
    return assign


def _build_pool(H: np.ndarray, G: int, L: int) -> tuple[np.ndarray, np.ndarray]:
    grp = _group_channels(H, G)
    lens = np.zeros((G, 256), dtype=np.uint8)
    for g in range(G):
        f = H[grp == g].sum(0).astype(np.float64) + 1.0  # every symbol gets a code
        lens[g] = _package_merge(f, L)
    return grp.astype(np.uint8), lens


def _chan_hist(x: np.ndarray, C: int) -> np.ndarray:
    """x: uint8 [..., C] -> [C][256] symbol counts."""
    flat = x.reshape(-1, C).astype(np.int64) + (np.arange(C, dtype=np.int64) * 256)[None, :]
    return np.bincount(flat.reshape(-1), minlength=C * 256).reshape(C, 256)


def _bits(H: np.ndarray, grp: np.ndarray, lens: np.ndarray) -> float:
    return float((H * lens[grp].astype(np.int64)).sum() / max(H.sum(), 1))


def build_from_dump(dump: str, out: str, *, kv_pages: int = 0, idx_pages: int = 0) -> dict:
    """Tables from a C2-format host-pool dump (kv_k.u8 / kv_v.u8 [page][64][13][512], idx.u8
    [page][13][item]); even pages build, odd pages are held out."""
    meta = json.load(open(os.path.join(dump, "meta.json")))
    row = KV_LAYERS * KV_ROW
    kp = meta["kv"]["dumped_pages"] if kv_pages <= 0 else min(kv_pages, meta["kv"]["dumped_pages"])
    k = np.fromfile(os.path.join(dump, "kv_k.u8"), dtype=np.uint8, count=kp * KV_PAGE * row).reshape(kp, KV_PAGE, row)
    v = np.fromfile(os.path.join(dump, "kv_v.u8"), dtype=np.uint8, count=kp * KV_PAGE * row).reshape(kp, KV_PAGE, row)
    ip = meta["idx"]["dumped_pages"] if idx_pages <= 0 else min(idx_pages, meta["idx"]["dumped_pages"])
    item = meta["idx"]["item_bytes"]
    raw = np.fromfile(os.path.join(dump, "idx.u8"), dtype=np.uint8, count=ip * IDX_LAYERS * item).reshape(ip, IDX_LAYERS, item)
    if item == 2 * IDX_ITEM:  # BF16 rows in the dump: the FP8 indexer stores their unscaled e4m3 cast
        import torch

        ib = torch.from_numpy(raw.copy()).view(torch.bfloat16).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    elif item == IDX_ITEM:
        ib = raw
    else:
        raise ValueError(f"indexer item bytes {item}")
    ib = ib.reshape(ip, IDX_LAYERS * IDX_ROWS * IDX_D)
    # Indexer channel = (layer, d): view [page][13][16][128] as rows of 13 x 128 channels.
    ich = ib.reshape(ip, IDX_LAYERS, IDX_ROWS, IDX_D).transpose(0, 2, 1, 3)
    rep = {"dump": os.path.abspath(dump), "kv_pages": kp, "idx_pages": ip}
    HK, HV = _chan_hist(k[0::2], row), _chan_hist(v[0::2], row)
    HKo, HVo = _chan_hist(k[1::2], row), _chan_hist(v[1::2], row)
    HI, HIo = _chan_hist(ich[0::2], IDX_LAYERS * IDX_D), _chan_hist(ich[1::2], IDX_LAYERS * IDX_D)
    gk, lk = _build_pool(HK, KV_GROUPS, LMAX)
    gv, lv = _build_pool(HV, KV_GROUPS, LMAX)
    gi, li = _build_pool(HI, IDX_GROUPS, LMAX)
    for name, H, Ho, g, l in (("K", HK, HKo, gk, lk), ("V", HV, HVo, gv, lv), ("IDX", HI, HIo, gi, li)):
        rep[name] = {"bits_build": round(_bits(H, g, l), 4), "bits_heldout": round(_bits(Ho, g, l), 4)}
    kv_lens = np.concatenate([lk, lv])
    kv_grp = np.empty((KV_BLOCKS, KV_ROW), dtype=np.uint8)
    for layer in range(KV_LAYERS):
        kv_grp[2 * layer] = gk.reshape(KV_LAYERS, KV_ROW)[layer]
        kv_grp[2 * layer + 1] = gv.reshape(KV_LAYERS, KV_ROW)[layer] + KV_GROUPS
    t = save_tables(out, kv_lens, kv_grp, li, gi, {"source": rep})
    rep["table_id"] = f"{t.table_id:016x}"
    return rep


def _main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m sglang.srt.mem_cache.hicache_compress")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build tables from a C2-format host-pool dump")
    b.add_argument("dump")
    b.add_argument("out")
    b.add_argument("--kv-pages", type=int, default=0)
    b.add_argument("--idx-pages", type=int, default=0)
    s = sub.add_parser("show", help="print a table file's id and meta")
    s.add_argument("tables")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build_from_dump(a.dump, a.out, kv_pages=a.kv_pages, idx_pages=a.idx_pages), indent=1))
    else:
        t = load_tables(a.tables)
        print(json.dumps({"table_id": f"{t.table_id:016x}", "meta": t.meta}, indent=1))


if __name__ == "__main__":
    _main()
