"""Lossless compression of the offloaded Qwen4-Exp PLE table (SGLANG_PLE_COMPRESS, default off).

The pinned PLE table (47.7 GiB of fp8 rows for Qwen3.8-Flash-Next) holds i.i.d.-looking values whose bytes
have ~6.5 bits of entropy, so a static Huffman code over the table's own byte histogram stores it in ~82% of
the bytes. Random access is kept by coding rows in pairs into fixed S-byte slots (the format is described in
``elementwise/qwen4_ple_codec.cuh``); the gather reads the same 160 bytes per row as the uncompressed table and
decodes on the GPU. Pairs whose codes do not fit their slot are stored raw in a small spill pool, so any table
round-trips bit for bit.

The table is compressed once after the weights are loaded (GPU passes over the pinned table: histogram,
fit, encode, then a full-table check that the production gather returns every row bit-identical to the
checkpoint), and the uncompressed table is unregistered and freed before the HiCache host pools are sized.
The code is a deterministic function of the weights; nothing is cached across servers.

With ``--ple-offload-backend shared`` the node shares the *compressed* table (``SharedCodecPlan``):
the creator loads a private table, compresses it into a ``PleSharedTable`` on a huge-page tmpfs and
publishes the code lengths with it; an attacher loads no PLE rows, maps the published table, rebuilds the
decode table from the code lengths and checks a gather digest against the creator's.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


ENABLED = _env_flag("SGLANG_PLE_COMPRESS")
ROW_BYTES = 160
WINDOW_BYTES = ROW_BYTES
SLOT_BYTES = int(os.environ.get("SGLANG_PLE_COMPRESS_SLOT_BYTES", "272"))
MAX_CODE_LEN = int(os.environ.get("SGLANG_PLE_COMPRESS_MAX_CODE_LEN", "12"))
# Gather CTAs (default: the uncompressed gather's SGLANG_PLE_GATHER_PROGRAMS, else 64) and warps per CTA.
CTAS = int(
    os.environ.get("SGLANG_PLE_COMPRESS_CTAS", "0")
    or os.environ.get("SGLANG_PLE_GATHER_PROGRAMS", "0")
    or 0
) or 64
WARPS = int(os.environ.get("SGLANG_PLE_COMPRESS_WARPS", "4"))
# Decode the whole table through the gather after compressing and compare with the source (default on).
VERIFY = _env_flag("SGLANG_PLE_COMPRESS_VERIFY", "1")
CHUNK_ROWS = int(os.environ.get("SGLANG_PLE_COMPRESS_CHUNK_ROWS", str(1 << 22)))

if SLOT_BYTES % 16 or SLOT_BYTES < WINDOW_BYTES:
    raise ValueError(f"SGLANG_PLE_COMPRESS_SLOT_BYTES must be a multiple of 16 >= {WINDOW_BYTES}")
if not 9 <= MAX_CODE_LEN <= 12:
    raise ValueError("SGLANG_PLE_COMPRESS_MAX_CODE_LEN must be in 9..12")
if WARPS not in (2, 4, 8):
    raise ValueError("SGLANG_PLE_COMPRESS_WARPS must be 2, 4 or 8")
if CHUNK_ROWS <= 0 or CHUNK_ROWS % 2:
    raise ValueError("SGLANG_PLE_COMPRESS_CHUNK_ROWS must be a positive even number")


# --------------------------------------------------------------------------------------------------------------
# Code construction (CPU, 256 symbols)


def huffman_code_lengths(counts, max_len: int) -> np.ndarray:
    """Length-limited Huffman code lengths (package-merge) for all 256 byte values.

    Every value gets a code (counts are smoothed by +1), so any table is encodable; ties break by byte value,
    so the lengths are a deterministic function of the counts.
    """
    w = np.asarray(counts, dtype=np.float64).reshape(-1)
    if w.shape[0] != 256:
        raise ValueError("expected 256 counts")
    w = w + 1.0
    n = 256
    if (1 << max_len) < n:
        raise ValueError("max_len too small for 256 symbols")
    order = np.lexsort((np.arange(n), w))
    leaves = [(w[s], np.eye(1, n, s, dtype=np.int32)[0]) for s in order]
    level = list(leaves)
    for _ in range(max_len - 1):
        packages = [
            (level[i][0] + level[i + 1][0], level[i][1] + level[i + 1][1])
            for i in range(0, len(level) - 1, 2)
        ]
        # Stable merge: leaves before packages of equal weight.
        merged, i, j = [], 0, 0
        while i < len(leaves) or j < len(packages):
            if j >= len(packages) or (i < len(leaves) and leaves[i][0] <= packages[j][0]):
                merged.append(leaves[i])
                i += 1
            else:
                merged.append(packages[j])
                j += 1
        level = merged
    lens = np.zeros(n, dtype=np.int64)
    for _, members in level[: 2 * n - 2]:
        lens += members
    if lens.min() < 1 or lens.max() > max_len or np.sum(2.0 ** -lens) != 1.0:
        raise AssertionError("package-merge produced an invalid code")
    return lens.astype(np.uint8)


def canonical_codes(lens) -> np.ndarray:
    """Canonical codes (right-aligned, MSB first) for code lengths ordered by (length, byte value)."""
    lens = np.asarray(lens, dtype=np.int64)
    codes = np.zeros(lens.shape[0], dtype=np.uint32)
    order = np.lexsort((np.arange(lens.shape[0]), lens))
    code = 0
    prev = int(lens[order[0]])
    for k, s in enumerate(order):
        cur = int(lens[s])
        if k:
            code = (code + 1) << (cur - prev)
        codes[s] = code
        prev = cur
    return codes


def decode_lut(lens, codes, max_len: int) -> np.ndarray:
    """Table indexed by the next ``max_len`` stream bits: byte value | code length << 8."""
    lut = np.zeros(1 << max_len, dtype=np.uint16)
    filled = 0
    for s in range(len(lens)):
        ln = int(lens[s])
        lo = int(codes[s]) << (max_len - ln)
        hi = (int(codes[s]) + 1) << (max_len - ln)
        lut[lo:hi] = s | (ln << 8)
        filled += hi - lo
    if filled != (1 << max_len):
        raise AssertionError("code is not complete")
    return lut


def packed_code_len(lens, codes) -> np.ndarray:
    """int32 per byte value: code | length << 24 (the encoder's table)."""
    return (np.asarray(codes, dtype=np.int64) | (np.asarray(lens, dtype=np.int64) << 24)).astype(np.int32)


# --------------------------------------------------------------------------------------------------------------
# Reference codec (numpy, bit level; defines the format, used by tests)


def _row_bits(row, lens, codes):
    bits = []
    for b in row:
        ln = int(lens[b])
        c = int(codes[b])
        bits.extend((c >> (ln - 1 - k)) & 1 for k in range(ln))
    return bits


def reference_encode(rows, lens, codes, slot_bytes: int = SLOT_BYTES):
    """rows uint8 [R, 160] -> (slots uint8 [ceil(R / 2), slot_bytes], spill uint8 [n, 2, 160])."""
    rows = np.asarray(rows, dtype=np.uint8)
    nrows = rows.shape[0]
    npairs = (nrows + 1) // 2
    nbits = 8 * slot_bytes
    window = 8 * WINDOW_BYTES
    slots = np.zeros((npairs, slot_bytes), dtype=np.uint8)
    spill = []
    for p in range(npairs):
        a = _row_bits(rows[2 * p], lens, codes)
        b = _row_bits(rows[2 * p + 1], lens, codes) if 2 * p + 1 < nrows else []
        stream = np.zeros(nbits, dtype=np.uint8)
        if 2 + len(a) + len(b) <= nbits and 1 + len(a) <= window and 1 + len(b) <= window:
            stream[1 : 1 + len(a)] = a
            for j, bit in enumerate(b):
                stream[nbits - 2 - j] = bit
        else:
            idx = len(spill)
            pair = np.zeros((2, ROW_BYTES), dtype=np.uint8)
            pair[0] = rows[2 * p]
            if 2 * p + 1 < nrows:
                pair[1] = rows[2 * p + 1]
            spill.append(pair)
            hdr = [int(x) for x in format(0x80000000 | idx, "032b")]
            stream[:32] = hdr
            for j, bit in enumerate(hdr):
                stream[nbits - 1 - j] = bit
        words = np.packbits(stream.reshape(-1, 32), axis=1, bitorder="big")  # [words, 4] big-endian bytes
        slots[p] = words[:, ::-1].reshape(-1)  # each word little-endian in memory
    spill_arr = np.stack(spill) if spill else np.zeros((0, 2, ROW_BYTES), dtype=np.uint8)
    return slots, spill_arr


def reference_decode(slots, spill, lens, codes, row_ids):
    """Decode local rows ``row_ids`` from reference-format slots (uint8 [P, S])."""
    slots = np.asarray(slots, dtype=np.uint8)
    slot_bytes = slots.shape[1]
    nbits = 8 * slot_bytes
    by_code = {(int(lens[s]), int(codes[s])): s for s in range(256)}
    out = np.zeros((len(row_ids), ROW_BYTES), dtype=np.uint8)
    for i, r in enumerate(row_ids):
        p, half = divmod(int(r), 2)
        words = slots[p].reshape(-1, 4)[:, ::-1]
        stream = np.unpackbits(words.reshape(-1), bitorder="big")
        if half:
            stream = stream[::-1]
        if stream[0]:
            idx = int("".join(str(x) for x in stream[1:32]), 2)
            out[i] = spill[idx, half]
            continue
        pos = 1
        for c in range(ROW_BYTES):
            ln, code = 0, 0
            while (ln, code) not in by_code:
                code = (code << 1) | int(stream[pos])
                pos += 1
                ln += 1
                if ln > 32:
                    raise AssertionError("invalid stream")
            out[i, c] = by_code[(ln, code)]
        if pos > 8 * WINDOW_BYTES:
            raise AssertionError("row read past its window")
    return out


# --------------------------------------------------------------------------------------------------------------
# Compressed table (GPU)


@dataclass
class PleCompressedTable:
    slots: torch.Tensor  # [pairs, slot_words] int32, pinned host
    spill: torch.Tensor  # [max(spilled pairs, 1), 2, 160] uint8, pinned host
    lut: torch.Tensor  # [1 << lmax] int16, device
    lmax: int
    rows: int
    n_spill: int
    stats: dict = field(default_factory=dict)
    code_lens: Optional[list] = None

    @property
    def nbytes(self) -> int:
        return self.slots.numel() * 4 + self.n_spill * 2 * ROW_BYTES

    def gather(
        self,
        flat_ids: torch.Tensor,
        output: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
        pdl: bool = False,
    ) -> None:
        from sglang.kernels.ops.embeddings import qwen4_ple_codec as ops

        ops.gather(
            slots_ptr=self.slots.data_ptr(),
            spill_ptr=self.spill.data_ptr(),
            ids=flat_ids,
            out=output.view(-1, ROW_BYTES),
            lut=self.lut,
            vocab_start=vocab_start,
            vocab_end=vocab_end,
            slot_words=self.slots.shape[1],
            lmax=self.lmax,
            ctas=CTAS,
            warps=WARPS,
            pdl=pdl,
        )


def _alloc_pinned(shape, dtype) -> torch.Tensor:
    from sglang.srt.models import qwen4_exp_ple_table as ple_table

    if ple_table._PINNED_HUGEPAGE:
        t = ple_table._pinned_hugepage_table(shape, dtype)
        if t is not None:
            return t
    return torch.empty(tuple(shape), dtype=dtype, device="cpu", pin_memory=True)


def compress_table(
    table: torch.Tensor,
    device: torch.device,
    *,
    slot_bytes: int = SLOT_BYTES,
    max_len: int = MAX_CODE_LEN,
    verify: bool = VERIFY,
    chunk_rows: int = CHUNK_ROWS,
    alloc=None,
) -> PleCompressedTable:
    """Compress a [rows, 160] one-byte host table (pinned) into a PleCompressedTable; ``table`` is not freed.

    ``alloc(pairs, slot_words, spilled_pairs) -> (slots, spill)`` places the output (zero-filled, page-locked);
    default: private pinned memory."""
    from sglang.kernels.ops.embeddings import qwen4_ple_codec as ops

    if table.dim() != 2 or table.shape[1] != ROW_BYTES or table.element_size() != 1:
        raise ValueError(f"PLE compression needs a [rows, {ROW_BYTES}] one-byte table, got {tuple(table.shape)}")
    raw = table.view(torch.uint8)
    nrows = raw.shape[0]
    npairs = (nrows + 1) // 2
    slot_words = slot_bytes // 4
    times = {}

    def chunks():
        for a in range(0, nrows, chunk_rows):
            b = min(nrows, a + chunk_rows)
            yield a, b, raw[a:b].to(device, non_blocking=True)

    def tick(name, t0):
        torch.cuda.synchronize(device)
        times[name] = round(time.perf_counter() - t0, 3)
        return time.perf_counter()

    ops.prebuild()
    t0 = time.perf_counter()
    counts = torch.zeros(256, dtype=torch.int64, device=device)
    for _, _, dev in chunks():
        ops.hist(dev.view(-1), counts)
    t0 = tick("hist", t0)
    counts_np = counts.cpu().numpy()
    lens = huffman_code_lengths(counts_np, max_len)
    codes = canonical_codes(lens)
    lut = torch.from_numpy(decode_lut(lens, codes, max_len).view(np.int16)).to(device)
    code_len = torch.from_numpy(packed_code_len(lens, codes)).to(device)

    fits = torch.empty(npairs, dtype=torch.uint8, device=device)
    measure_stats = torch.zeros(2, dtype=torch.int64, device=device)
    for a, b, dev in chunks():
        ops.measure(dev, code_len, slot_bytes, fits[a // 2 : (b + 1) // 2], measure_stats)
    spill_pos = torch.nonzero(fits == 0).squeeze(1)
    n_spill = int(spill_pos.numel())
    spill_idx = torch.full((npairs,), -1, dtype=torch.int32, device=device)
    spill_idx[spill_pos] = torch.arange(n_spill, dtype=torch.int32, device=device)
    t0 = tick("measure", t0)

    if alloc is None:
        slots = _alloc_pinned((npairs, slot_words), torch.int32)
        spill = torch.zeros((max(n_spill, 1), 2, ROW_BYTES), dtype=torch.uint8, pin_memory=True)
    else:
        slots, spill = alloc(npairs, slot_words, n_spill)
    t0 = tick("alloc", t0)
    done_spill = 0
    for a, b, dev in chunks():
        pa, pb = a // 2, (b + 1) // 2
        out = torch.empty((pb - pa, slot_words), dtype=torch.int32, device=device)
        ops.encode(dev, code_len, spill_idx[pa:pb], out)
        slots[pa:pb].copy_(out, non_blocking=True)
        loc = spill_pos[(spill_pos >= pa) & (spill_pos < pb)] - pa
        k = int(loc.numel())
        if k:
            pair_rows = torch.zeros((k, 2, ROW_BYTES), dtype=torch.uint8, device=device)
            pair_rows[:, 0] = dev[2 * loc]
            odd = 2 * loc + 1
            has_b = odd < (b - a)
            pair_rows[has_b, 1] = dev[odd[has_b]]
            spill[done_spill : done_spill + k].copy_(pair_rows, non_blocking=True)
            done_spill += k
    t0 = tick("encode", t0)

    stats = {
        "rows": nrows,
        "pairs": npairs,
        "slot_bytes": slot_bytes,
        "max_code_len": max_len,
        "spilled_pairs": n_spill,
        "spill_frac": round(n_spill / max(npairs, 1), 6),
        "code_bits_per_byte": round(int(measure_stats[0]) / max(nrows * ROW_BYTES, 1), 4),
        "max_row_code_bytes": round(int(measure_stats[1]) / 8, 1),
        "entropy_bits_per_byte": round(_entropy_bits(counts_np), 4),
    }
    codec = PleCompressedTable(
        slots=slots, spill=spill, lut=lut, lmax=max_len, rows=nrows, n_spill=n_spill, stats=stats,
        code_lens=[int(x) for x in lens],
    )
    stats["compressed_bytes"] = codec.nbytes
    stats["saved_gib"] = round((nrows * ROW_BYTES - codec.nbytes) / 2**30, 3)

    if verify:
        bad = torch.zeros((), dtype=torch.int64, device=device)
        for a, b, dev in chunks():
            ids = torch.arange(a, b, dtype=torch.int64, device=device)
            got = torch.empty((b - a, ROW_BYTES), dtype=torch.bfloat16, device=device)
            codec.gather(ids, got, 0, nrows)
            want = dev.view(torch.float8_e4m3fn).to(torch.bfloat16)
            bad += (got.view(torch.int16) != want.view(torch.int16)).any(dim=1).sum()
        t0 = tick("verify", t0)
        stats["verify_bad_rows"] = int(bad)
        if int(bad):
            raise RuntimeError(f"SGLANG_PLE_COMPRESS: {int(bad)} rows differ after the round trip ({stats})")
    stats["times_s"] = times
    return codec


def _entropy_bits(counts) -> float:
    c = np.asarray(counts, dtype=np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def _process_memory() -> str:
    try:
        with open("/proc/self/smaps_rollup") as f:
            fields = dict(line.split(":", 1) for line in f if ":" in line)
        return "Rss %s, AnonHugePages %s" % (fields["Rss"].strip(), fields["AnonHugePages"].strip())
    except (OSError, KeyError):
        return "unknown"


def _release_host_table(table: torch.Tensor) -> None:
    """Unpin a table registered with cudaHostRegister (the huge-page backend); the caller drops the last reference."""
    rc = int(torch.cuda.cudart().cudaHostUnregister(table.data_ptr()))
    if rc != 0:  # cudaHostAlloc'd (not registered): freed through the host caching allocator below
        from sglang.srt.models.qwen4_exp_ple_table import _clear_cuda_last_error

        _clear_cuda_last_error()


# --------------------------------------------------------------------------------------------------------------
# Shared compressed table (--ple-offload-backend shared)

# Rows of the gather digest that an attacher must reproduce bit for bit (random, plus both ends of the table).
PROBE_ROWS = 1 << 20


def probe_digest(codec: PleCompressedTable, device: torch.device) -> str:
    """sha256 of the per-row wrapping int64 sums of a fixed sample of decoded rows (bf16)."""
    g = torch.Generator(device="cpu").manual_seed(20261201)
    edge = min(codec.rows, 4096)
    ids = torch.cat(
        [
            torch.randint(0, codec.rows, (PROBE_ROWS,), generator=g),
            torch.arange(edge),
            torch.arange(codec.rows - edge, codec.rows),
        ]
    ).to(device)
    out = torch.empty((ids.numel(), ROW_BYTES), dtype=torch.bfloat16, device=device)
    codec.gather(ids, out, 0, codec.rows)
    sums = out.view(torch.int64).view(ids.numel(), -1).sum(dim=1)
    return hashlib.sha256(sums.cpu().numpy().tobytes()).hexdigest()


@dataclass
class SharedCodecPlan:
    """Where and as what this server shares the node's compressed PLE table."""

    creator: bool
    path: str
    rows: int
    table: Optional[object] = None  # PleSharedTable, once allocated (creator) or attached

    def alloc(self, npairs: int, slot_words: int, n_spill: int):
        """compress_table's allocator: slots and spill pool as views of one shared table."""
        from sglang.srt.models.qwen4_exp_ple_table import PleSharedTable

        slots_bytes = npairs * slot_words * 4
        spill_pairs = max(n_spill, 1)
        nbytes = slots_bytes + spill_pairs * 2 * ROW_BYTES
        self.table = PleSharedTable(self.path, (nbytes,), torch.uint8, role="creator")
        raw = self.table.bytes
        slots = raw[:slots_bytes].view(torch.int32).view(npairs, slot_words)
        spill = raw[slots_bytes:nbytes].view(spill_pairs, 2, ROW_BYTES)
        return slots, spill

    def publish(self, codec: PleCompressedTable, device: torch.device) -> None:
        self.table.extra = dict(
            codec=dict(
                rows=codec.rows,
                pairs=codec.slots.shape[0],
                slot_words=codec.slots.shape[1],
                n_spill=codec.n_spill,
                lmax=codec.lmax,
                code_lens=codec.code_lens,
                stats={k: v for k, v in codec.stats.items() if k != "times_s"},
            ),
            probe=probe_digest(codec, device),
        )
        self.table.finish_load()

    def attach(self, device: torch.device) -> PleCompressedTable:
        from sglang.srt.models.qwen4_exp_ple_table import PleSharedTable

        self.table = PleSharedTable(self.path, None, torch.uint8, role="attacher")
        self.table.finish_load()  # waits for the creator's publication; checks identity and a byte sample
        meta = self.table.meta
        c = meta["codec"]
        if c["rows"] != self.rows or c["slot_words"] * 4 != SLOT_BYTES:
            raise ValueError(
                f"SGLANG_PLE_COMPRESS: shared table {self.path} holds rows {c['rows']} / slot "
                f"{c['slot_words'] * 4} B, this server expects {self.rows} / {SLOT_BYTES} B"
            )
        lens = np.asarray(c["code_lens"], dtype=np.uint8)
        lut = torch.from_numpy(decode_lut(lens, canonical_codes(lens), c["lmax"]).view(np.int16)).to(device)
        raw = self.table.bytes
        slots_bytes = c["pairs"] * c["slot_words"] * 4
        spill_pairs = max(c["n_spill"], 1)
        codec = PleCompressedTable(
            slots=raw[:slots_bytes].view(torch.int32).view(c["pairs"], c["slot_words"]),
            spill=raw[slots_bytes : slots_bytes + spill_pairs * 2 * ROW_BYTES].view(spill_pairs, 2, ROW_BYTES),
            lut=lut,
            lmax=c["lmax"],
            rows=c["rows"],
            n_spill=c["n_spill"],
            stats=dict(c["stats"]),
            code_lens=c["code_lens"],
        )
        probe = probe_digest(codec, device)
        if probe != meta["probe"]:
            raise RuntimeError(
                f"SGLANG_PLE_COMPRESS: shared table {self.path}: gather digest {probe[:16]} != the "
                f"creator's {meta['probe'][:16]}"
            )
        return codec


def shared_plan(backend, shape, dtype, tag, table_dir, shared_name, role="auto") -> Optional[SharedCodecPlan]:
    """The shared compressed table's plan for one offloaded PLE embedding; None unless SGLANG_PLE_COMPRESS=1
    with --ple-offload-backend shared. Needs an explicit --ple-offload-shared-role (creator or attacher):
    the role decides at construction whether the server loads the table at all."""
    if not ENABLED or backend != "shared":
        return None
    from sglang.srt.models import qwen4_exp_ple_table as ple_table

    if role not in ("creator", "attacher"):
        raise ValueError(
            "SGLANG_PLE_COMPRESS with --ple-offload-backend shared needs --ple-offload-shared-role "
            f"creator or attacher, got {role!r}"
        )
    name = ple_table.ple_table_file_name(shape, dtype, tag)
    name = f"{name[: -len('.bin')]}_c6b-s{SLOT_BYTES}-l{MAX_CODE_LEN}.bin"
    if shared_name:
        name = f"{shared_name}-{name}"
    return SharedCodecPlan(
        creator=role == "creator",
        path=os.path.join(table_dir or ple_table.PLE_SHARED_DIR, name),
        rows=int(shape[0]),
    )


def compress_offloaded_tables(model: torch.nn.Module, embedding_cls: type) -> None:
    """Compress every pinned offloaded PLE table of ``model`` (no-op unless SGLANG_PLE_COMPRESS=1)."""
    if not ENABLED:
        return
    for name, module in model.named_modules():
        if not isinstance(module, embedding_cls) or getattr(module, "_ple_codec", None) is not None:
            continue
        share = getattr(module, "_ple_share", None)
        if share is not None and not share.creator:
            device = torch.device("cuda", torch.cuda.current_device())
            t0 = time.perf_counter()
            before = _process_memory()
            module._ple_codec = share.attach(device)
            codec = module._ple_codec
            logger.info(
                "SGLANG_PLE_COMPRESS: %s attached the shared compressed table %s (%.2f GiB, %d rows, "
                "%d spilled pairs; gather digest matches the creator's) in %.1f s; process %s -> %s",
                name, share.path, codec.nbytes / 2**30, codec.rows, codec.n_spill,
                time.perf_counter() - t0, before, _process_memory(),
            )
            continue
        weight = module.weight.data
        if weight.element_size() != 1 or weight.dim() != 2 or weight.shape[1] != ROW_BYTES or not weight.is_pinned():
            logger.warning(
                "SGLANG_PLE_COMPRESS: %s left uncompressed (%s %s, pinned %s)",
                name, weight.dtype, tuple(weight.shape), weight.is_pinned(),
            )
            continue
        device = torch.device("cuda", torch.cuda.current_device())
        t0 = time.perf_counter()
        before = _process_memory()
        codec = compress_table(weight, device, alloc=share.alloc if share is not None else None)
        torch.cuda.synchronize(device)
        if share is not None:  # creator: publish before the private table goes
            share.publish(codec, device)
            logger.info("SGLANG_PLE_COMPRESS: %s published the shared compressed table %s", name, share.path)
        module._ple_codec = codec
        module.weight.data = weight.new_empty((0, weight.shape[1]))
        _release_host_table(weight)
        del weight
        if hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()
        logger.info(
            "SGLANG_PLE_COMPRESS: %s %.2f GiB -> %.2f GiB (saved %.2f GiB) in %.1f s; %s; process %s -> %s",
            name,
            codec.rows * ROW_BYTES / 2**30,
            codec.nbytes / 2**30,
            codec.stats["saved_gib"],
            time.perf_counter() - t0,
            codec.stats,
            before,
            _process_memory(),
        )
