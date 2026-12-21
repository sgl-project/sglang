"""Narrow H28 NVFP4 MLA -> native FP8 PD bridge; existing kernels/transport.

Only target/draft KV rows are converted. DSA indexer state and request metadata
retain the original byte-copy paths. No new quantizer or decode kernel is used.

PROOF-ONLY overlay of 76a11bc7 (P side; D keeps its own nvfp4_pd). With the env
keys unset it behaves as 76a11bc7. The TRT-row path (kv_row_capability, plain page
copy) never constructs NVFP4PDSender, so nothing below runs there.
- SGLANG_NVFP4_PD_BRIDGE_CHECK=N: re-derive the FP8 rows of the first N real sends
  (room >= SGLANG_NVFP4_PD_BRIDGE_CHECK_MIN_ROOM, default 65536, >= 1 page) and
  compare them bitwise with the scratch before the transfer.
- SGLANG_NVFP4_PD_BRIDGE_TIMING=1: time every send (convert on the sender stream
  with CUDA events, transfer on the host).
- SGLANG_NVFP4_AMAX_SAT_COUNT=1: count, per layer, the BF16 values the P pool
  writer receives beyond the row's range (amax 100: nope and RoPE main saturate
  above 100; the RoPE residual extends RoPE to 200).
"""

from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)
# Proof-only transfer check (SGLANG_DSA_D576_XFER_CHECK=N rooms); helpers mirror dsa_trtrow_d.page_hash / record_stats on D.
_XFER_CHECK = [int(os.environ.get("SGLANG_DSA_D576_XFER_CHECK", "0"))]
_XFER_ROOMS: set = set()


def _xfer_page_hash(pages_u8):
    import torch

    w = pages_u8.contiguous().view(torch.int64)
    return (
        (w * torch.arange(1, w.shape[1] + 1, device=w.device, dtype=torch.int64))
        .sum(1)
        .tolist()
    )


def _xfer_record_stats(rec):
    import torch

    t = rec.shape[0]
    lut = torch.tensor(_E2M1, device=rec.device)
    codes = torch.stack([rec[:, :256] & 15, rec[:, :256] >> 4], -1).view(t, 512).long()
    b = torch.arange(32, device=rec.device)
    sc = (
        rec[:, 320 + 8 * (b % 4) + b // 4]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
    )
    nope = (lut[codes].view(t, 32, 16) * sc[..., None]).view(t, 512)
    rope = rec[:, 256:320].contiguous().view(torch.float8_e4m3fn).float()
    nr, rr = nope.pow(2).mean(1).sqrt(), rope.pow(2).mean(1).sqrt()
    n50, n99 = torch.quantile(nr, torch.tensor([0.5, 0.99], device=rec.device)).tolist()
    return (
        f"tokens={t} nope_rms_p50={n50:.4g} nope_rms_p99={n99:.4g} rope_rms_p50={rr.median().item():.4g} "
        f"zero_rows={(rec == 0).all(1).float().mean().item():.4f}"
    )


CAPABILITY = "dsa_nvfp4_to_fp8_unit_v1"
# Both ends store TensorRT-LLM NVFP4 rows at a 368-byte stride: pages move as plain bytes.
TRTROW_CAPABILITY = "dsa_nvfp4_trtrow368_v1"
TRTROW_ROW = 368
# Decode stores 352-byte records (NVFP4 nope + FP8 RoPE); prefill converts its 368-byte rows
# into them at send time (SGLANG_DSA_D576_PSEND). Page = 64 records, compact.
FP8ROPE_CAPABILITY = "dsa_nvfp4_fp8rope352_v1"
FP8ROPE_RECORD = 352
FP8ROPE_PAGE_BYTES = 64 * FP8ROPE_RECORD  # 22,528
# SGLANG_DSA_P_RECORDS: P's pool holds FP8ROPE records itself (kv_row_capability = FP8ROPE_CAPABILITY)
# and marks kv_transfer_converter with this, so D tells it from a row P + converter; pages copy as bytes.
FP8ROPE_ROW = FP8ROPE_RECORD
FP8ROPE_NATIVE_CAPABILITY = "dsa_nvfp4_fp8rope352_native_v1"
# Prefill (kv_row_capability, kv_transfer_converter) pairs an FP8ROPE_CAPABILITY decode accepts.
FP8ROPE_PREFILL_PAIRS = {
    (TRTROW_CAPABILITY, FP8ROPE_CAPABILITY): "psend",
    (FP8ROPE_CAPABILITY, FP8ROPE_NATIVE_CAPABILITY): "native",
}
TRTROW_PAGE_BYTES = 64 * TRTROW_ROW  # 23,552
# Pages per convert launch: a full 16,384-token chunk is one launch and one transfer batch.
FP8ROPE_MAX_PAGES = 256
FP8ROPE_STATS_EVERY = 64
# Poisoned transfer handles can outlive their manager during a role switch.
# Keep allocation/pool ownership until process exit; never recycle these buffers.
_QUARANTINED_SENDERS = []
PAGE_SIZE = 64
PACKED_ROWS = (
    360,
    368,
)  # NVFP4 MLA row strides (nvfp4_mla_row360_layout.SUPPORTED_ROW_STRIDES)
FP8_ROW = 576


def effective_unit_scales(attention_layers):
    """Match DSA's None -> 1 scale rule; verify loaded layers, not config guesses."""
    manifest = []
    for layer in attention_layers:
        scales = tuple(
            1.0 if getattr(layer, name, None) is None else float(getattr(layer, name))
            for name in ("k_scale_float", "v_scale_float")
        )
        if scales != (1.0, 1.0):
            raise ValueError(
                f"H28 mixed PD requires effective unit FP8 scales, "
                f"layer={layer.layer_id}, k/v={scales}"
            )
        manifest.append((int(layer.layer_id), *scales))
    if not manifest:
        raise ValueError("H28 mixed PD could not identify loaded attention layers")
    return manifest


def _pool_entries(target, draft, total_layers, pointers, *, nvfp4, rows=PACKED_ROWS):
    """Bind actual registered pointers to owning pool and local/global layer IDs."""
    entries = {}
    for is_draft, pool in ((False, target), (True, draft)):
        if pool is None:
            continue
        if (
            pool.page_size != PAGE_SIZE
            or pool.kv_lora_rank + pool.qk_rope_head_dim != FP8_ROW
        ):
            raise ValueError("H28 mixed PD supports 64-token, 576-wide MLA only")
        ptrs, lengths, strides = pool.get_contiguous_buf_infos()
        if len(ptrs) != pool.layer_num or len(pool.kv_buffer) != len(ptrs):
            raise ValueError("H28 mixed PD requires one KV buffer per layer")
        for i, (ptr, length, stride, tensor) in enumerate(
            zip(ptrs, lengths, strides, pool.kv_buffer)
        ):
            row = pool.kv_cache_dim if nvfp4 else FP8_ROW
            if nvfp4 and row not in rows:
                raise ValueError(
                    f"NVFP4 MLA PD row stride must be one of {rows}, got {row}"
                )
            expected = PAGE_SIZE * row
            if ptr != tensor.data_ptr() or stride != expected or length % expected:
                raise ValueError("H28 mixed PD KV pointer/stride layout mismatch")
            layer_id = int(pool.start_layer + i)
            wire_id = total_layers + i if is_draft else layer_id
            if ptr in entries:
                raise ValueError("H28 mixed PD encountered aliased KV entries")
            entries[ptr] = (pool, layer_id, wire_id, length // expected)
    if len(entries) != len(pointers) or set(entries) != set(pointers):
        raise ValueError(
            "H28 mixed PD descriptors do not cover registered target/draft KV"
        )
    return [entries[ptr] for ptr in pointers]


def trtrow368_capability(target, draft):
    """TRTROW_CAPABILITY when the target and draft pools hold 368-byte TRT rows."""
    pools = [pool for pool in (target, draft) if pool is not None]
    if all(pool.kv_cache_dim == TRTROW_ROW for pool in pools):
        return TRTROW_CAPABILITY
    return None


def decode_peer_refusal(decode_capability, prefill_capability, prefill_converter):
    """None when a decode with ``decode_capability`` may take this prefill's KV pages, else why not.

    An FP8ROPE_CAPABILITY (SGLANG_DSA_D576_INPLACE) decode takes a TRT-row prefill with the
    FP8ROPE converter (PSEND) or a records prefill (SGLANG_DSA_P_RECORDS); nothing else."""
    if decode_capability == FP8ROPE_CAPABILITY:
        if (prefill_capability, prefill_converter) in FP8ROPE_PREFILL_PAIRS:
            return None
        return (
            f"KV row capability mismatch: decode stores {decode_capability} records and needs "
            f"a prefill with {TRTROW_CAPABILITY} rows + the {FP8ROPE_CAPABILITY} converter "
            f"(P SGLANG_DSA_D576_PSEND=1) or {FP8ROPE_CAPABILITY} records + "
            f"{FP8ROPE_NATIVE_CAPABILITY} (P SGLANG_DSA_P_RECORDS=1), but prefill advertises "
            f"{prefill_capability} / {prefill_converter}."
        )
    if decode_capability is not None and prefill_capability != decode_capability:
        return (
            f"KV row capability mismatch: decode stores {decode_capability} "
            f"rows, but prefill advertises {prefill_capability}."
        )
    return None


def validate_trtrow_peer(source_strides, destination_capability, destination_strides):
    """Plain row copy only between two 368-byte TRT-row pools of 64-token pages."""
    if destination_capability != TRTROW_CAPABILITY:
        raise ValueError("TRT-row PD peer does not advertise " + TRTROW_CAPABILITY)
    stride = TRTROW_ROW * PAGE_SIZE
    if any(s != stride for s in source_strides) or any(
        s != stride for s in destination_strides
    ):
        raise ValueError("TRT-row PD page stride is not 368 x 64 on both ends")


def fp8rope_psend_enabled():
    from sglang.srt.environ import envs

    return envs.SGLANG_DSA_D576_PSEND.get()


def p_records_enabled():
    from sglang.srt.environ import envs

    if not envs.SGLANG_DSA_P_RECORDS.get():
        return False
    if envs.SGLANG_DSA_D576_PSEND.get():
        raise ValueError(
            "SGLANG_DSA_P_RECORDS and SGLANG_DSA_D576_PSEND are exclusive: "
            "a records prefill sends its pages unconverted"
        )
    return True


def record_capability(target, draft):
    """FP8ROPE_CAPABILITY for SGLANG_DSA_P_RECORDS target and draft pools of 352-byte records."""
    pools = [pool for pool in (target, draft) if pool is not None]
    if not pools or any(
        getattr(pool, "kv_cache_dim", None) != FP8ROPE_RECORD for pool in pools
    ):
        raise ValueError(
            "SGLANG_DSA_P_RECORDS requires 352-byte record target and draft MLA pools, got "
            f"{[getattr(pool, 'kv_cache_dim', None) for pool in pools]}"
        )
    return FP8ROPE_CAPABILITY


def _check_entry_pairs(pairs, num_src, num_dst, what):
    dst = [j for _, j in pairs]
    if (
        sorted(i for i, _ in pairs) != list(range(num_src))
        or len(set(dst)) != len(dst)
        or any(j < 0 or j >= num_dst for j in dst)
    ):
        raise ValueError(f"{what} layer pairing does not cover every prefill KV entry")


def validate_fp8rope_native_peer(
    source_strides, destination_capability, destination_strides, pairs=None
):
    """SGLANG_DSA_P_RECORDS: 352-byte records on both ends, 64-token pages copied as bytes."""
    if destination_capability != FP8ROPE_CAPABILITY:
        raise ValueError(
            f"SGLANG_DSA_P_RECORDS prefill holds {FP8ROPE_CAPABILITY} records natively; "
            f"decode advertises {destination_capability} (needs decode "
            "SGLANG_DSA_D_NVFP4_TRTROW=1 + SGLANG_DSA_D576_INPLACE=1)"
        )
    if not source_strides or any(s != FP8ROPE_PAGE_BYTES for s in source_strides):
        raise ValueError("SGLANG_DSA_P_RECORDS prefill page stride is not 352 x 64")
    if not destination_strides or any(
        s != FP8ROPE_PAGE_BYTES for s in destination_strides
    ):
        raise ValueError("SGLANG_DSA_P_RECORDS decode page stride is not 352 x 64")
    if pairs is not None:
        _check_entry_pairs(
            pairs, len(source_strides), len(destination_strides), "SGLANG_DSA_P_RECORDS"
        )
    return pairs


def fp8rope_native_peer_mismatch(manager, info):
    """SGLANG_DSA_P_RECORDS prefill: None when this decode registration takes the records as
    plain pages (entry pairing = the generic MLA path's), else the refusal reason."""
    try:
        if info.requires_dcp_relayout:
            raise ValueError("SGLANG_DSA_P_RECORDS does not support DCP relayout")
        validate_fp8rope_native_peer(
            manager.kv_args.kv_item_lens, info.kv_row_capability, info.dst_kv_item_lens
        )
        pairs = fp8rope_entry_pairs(
            manager, info.dst_kv_layer_ids, len(info.dst_kv_ptrs)
        )
        validate_fp8rope_native_peer(
            manager.kv_args.kv_item_lens,
            info.kv_row_capability,
            info.dst_kv_item_lens,
            pairs,
        )
    except (ValueError, RuntimeError) as error:
        return str(error)
    return None


def validate_fp8rope_peer(
    source_strides, destination_capability, destination_strides, pairs=None
):
    """368-byte TRT rows on prefill -> 352-byte records on decode, 64-token pages.

    ``pairs`` (prefill entry, decode entry) from build_transfer_entry_pairs must
    cover every prefill entry once, each with a distinct decode entry."""
    if destination_capability != FP8ROPE_CAPABILITY:
        raise ValueError("DSA_D576_PSEND peer does not advertise " + FP8ROPE_CAPABILITY)
    if not source_strides or any(s != TRTROW_PAGE_BYTES for s in source_strides):
        raise ValueError("DSA_D576_PSEND prefill page stride is not 368 x 64")
    if not destination_strides or any(
        s != FP8ROPE_PAGE_BYTES for s in destination_strides
    ):
        raise ValueError("DSA_D576_PSEND decode page stride is not 352 x 64")
    if pairs is not None:
        _check_entry_pairs(
            pairs, len(source_strides), len(destination_strides), "DSA_D576_PSEND"
        )
    return pairs


class WireLog:
    """SGLANG_NVFP4_PD_WIRE_LOG=<N> (proof only): the bytes P hands the transfer engine, split by
    source buffer into main MLA KV (pool or bridge scratch) vs. state (index-K, ...) vs. aux,
    logged every N KV sends. Off when unset."""

    MODES = ("main", "state", "aux")

    def __init__(self, kv_args, every):
        import threading

        import numpy as np

        self.np = np
        self.every = every
        self.page_size = kv_args.page_size
        self.layers = len(kv_args.kv_data_ptrs)
        self.row_stride = kv_args.kv_item_lens[0] // kv_args.page_size
        other = (
            [(-1, 0, 0)]
            + [
                (p, n, 1)
                for ptrs, lens in zip(kv_args.state_data_ptrs, kv_args.state_data_lens)
                for p, n in zip(ptrs, lens)
            ]
            + [(p, n, 2) for p, n in zip(kv_args.aux_data_ptrs, kv_args.aux_data_lens)]
        )
        other.sort()
        self.starts = np.array([o[0] for o in other], dtype=np.int64)
        self.ends = np.array([o[0] + o[1] for o in other], dtype=np.int64)
        self.kinds = np.array([o[2] for o in other], dtype=np.int64)
        self.lock = threading.Lock()
        self.bytes = [0, 0, 0]
        self.sends = self.pages = 0
        self.modes = set()

    def add(self, src_addrs, lengths):
        """Account one batch exactly as handed to batch_transfer_sync."""
        np = self.np
        src = np.asarray(src_addrs, dtype=np.int64)
        n = np.asarray(lengths, dtype=np.int64)
        i = np.searchsorted(self.starts, src, side="right") - 1
        kind = np.where(src < self.ends[i], self.kinds[i], 0)
        with self.lock:
            for k in range(3):
                self.bytes[k] += int(n[kind == k].sum())

    @staticmethod
    def mode(kv_args, info):
        if (
            getattr(kv_args, "kv_row_capability", None) == FP8ROPE_CAPABILITY
            and info.kv_row_capability == FP8ROPE_CAPABILITY
        ):
            return "fp8rope352_native_copy"
        if info.kv_row_capability == FP8ROPE_CAPABILITY and fp8rope_psend_enabled():
            return "fp8rope352_convert"
        if (
            getattr(kv_args, "nvfp4_pd_sources", None) is not None
            and info.nvfp4_pd is not None
        ):
            return "fp8_bridge"
        row_capability = getattr(kv_args, "kv_row_capability", None)
        if row_capability is not None and info.kv_row_capability == row_capability:
            return "trtrow368_copy"
        return "plain"

    def negotiated(self, session, kv_args, info, mismatch):
        peer_caps = [
            c
            for c in (info.kv_row_capability, (info.nvfp4_pd or {}).get("capability"))
            if c
        ]
        logger.info(
            "NVFP4_PD_CAPABILITY peer=%s mode=%s peer_caps=%s row_stride_bytes=%d "
            "dst_row_stride_bytes=%s mismatch=%s",
            session,
            self.mode(kv_args, info),
            ",".join(peer_caps) or "none",
            self.row_stride,
            info.dst_kv_item_lens[0] // self.page_size
            if info.dst_kv_item_lens
            else "unknown",
            mismatch,
        )

    def sent(self, pages, kv_args, info):
        """One KV send finished; every N sends log the window. State/aux of a request's last
        chunk go out after its KV, so they can land in the next window."""
        with self.lock:
            self.sends += 1
            self.pages += pages
            self.modes.add(self.mode(kv_args, info))
            if self.sends % self.every:
                return
            (main, state, aux), tokens, modes = (
                self.bytes,
                self.pages * self.page_size,
                self.modes,
            )
            self.bytes, self.pages, self.modes = [0, 0, 0], 0, set()
        logger.info(
            "NVFP4_PD_WIRE sends=%d tokens=%d main_bytes=%d bytes_per_token_layer=%.1f "
            "bytes_per_token=%.1f row_stride=%d mode=%s state_bytes=%d aux_bytes=%d",
            self.sends,
            tokens,
            main,
            main / max(tokens * self.layers, 1),
            main / max(tokens, 1),
            self.row_stride,
            "+".join(sorted(modes)),
            state,
            aux,
        )


def bind_source(args, target, draft, total_layers):
    from sglang.srt.mem_cache.memory_pool import DSANVFP4TokenToKVPool

    if p_records_enabled():
        # Records P: no H28 FP8 bridge and no PSEND; a D576 decode takes the pages as bytes.
        args.kv_row_capability = record_capability(target, draft)
        args.p_record_sources = _pool_entries(
            target,
            draft,
            total_layers,
            args.kv_data_ptrs,
            nvfp4=True,
            rows=(FP8ROPE_RECORD,),
        )
        logger.info(
            "SGLANG_DSA_P_RECORDS prefill source: capability=%s converter=%s entries=%d "
            "item_len=%s; pages copied unconverted",
            args.kv_row_capability,
            FP8ROPE_NATIVE_CAPABILITY,
            len(args.p_record_sources),
            sorted(set(args.kv_item_lens)),
        )
        return
    # Advertised next to the FP8 conversion: each decode peer picks one path.
    args.kv_row_capability = trtrow368_capability(target, draft)
    if not isinstance(target, DSANVFP4TokenToKVPool):
        return
    if draft is not None and not isinstance(draft, DSANVFP4TokenToKVPool):
        raise ValueError("H28 mixed PD requires target/draft NVFP4 KV on prefill")
    args.nvfp4_pd_sources = _pool_entries(
        target, draft, total_layers, args.kv_data_ptrs, nvfp4=True
    )
    logger.info(
        "H28 mixed PD prefill source: target/draft KV entries=%s; packed row=%s; indexer/state unchanged",
        [(entry[2], entry[3]) for entry in args.nvfp4_pd_sources],
        target.kv_cache_dim,
    )


def bind_destination(args, target, draft, total_layers, models):
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    args.kv_row_capability = trtrow368_capability(target, draft)
    if args.kv_row_capability is not None:
        logger.info("TRT-row PD decode destination: %s", args.kv_row_capability)
        return
    if args.kv_cache_dtype_str not in ("fp8_e4m3", "fp8_e4m3fn") or not isinstance(
        target, DSATokenToKVPool
    ):
        return
    if draft is not None and not isinstance(draft, DSATokenToKVPool):
        return
    layers = [
        module
        for model in models
        for module in model.modules()
        if isinstance(module, RadixAttention)
    ]
    try:
        scales = effective_unit_scales(layers)
        entries = _pool_entries(
            target, draft, total_layers, args.kv_data_ptrs, nvfp4=False
        )
    except ValueError as error:
        # Ordinary FP8 peers remain valid; mixed-dtype bootstrap stays rejected.
        args.nvfp4_pd_unsupported = str(error)
        logger.info("H28 mixed PD destination unsupported: %s", error)
        return
    args.nvfp4_pd_destination = {
        "capability": CAPABILITY,
        "dtype": args.kv_cache_dtype_str,
        "ids": [entry[2] for entry in entries],
        "page_capacities": [entry[3] for entry in entries],
        "page_size": PAGE_SIZE,
        "row_bytes": FP8_ROW,
        "effective_unit_scales": True,
    }
    logger.info(
        "H28 mixed PD native FP8 destination loaded scales verified: %s; entries=%s",
        scales,
        args.nvfp4_pd_destination["ids"],
    )


def validate_peer(
    sources, source_strides, destination, destination_ptrs, destination_strides
):
    """No general dtype/layout bypass: allow this exact conversion domain only."""
    if (
        not destination
        or destination.get("capability") != CAPABILITY
        or destination.get("dtype") not in ("fp8_e4m3", "fp8_e4m3fn")
        or destination.get("page_size") != PAGE_SIZE
        or destination.get("row_bytes") != FP8_ROW
        or destination.get("effective_unit_scales") is not True
    ):
        raise ValueError("H28 mixed PD peer lacks native unit-scale FP8 capability")
    ids = destination.get("ids", [])
    capacities = destination.get("page_capacities", [])
    if (
        len(ids) != len(destination_ptrs)
        or len(capacities) != len(ids)
        or len(destination_strides) != len(ids)
        or len(set(ids)) != len(ids)
        or len(sources) != len(source_strides)
        or any(type(n) is not int or n <= 0 for n in capacities)
    ):
        raise ValueError("H28 mixed PD peer entry lists are inconsistent")
    by_id = {layer_id: i for i, layer_id in enumerate(ids)}
    pairs = []
    for i, (pool, _, wire_id, _) in enumerate(sources):
        j = by_id.get(wire_id)
        if (
            j is None
            or pool.kv_cache_dim not in PACKED_ROWS
            or source_strides[i] != pool.kv_cache_dim * PAGE_SIZE
            or destination_strides[j] != FP8_ROW * PAGE_SIZE
        ):
            raise ValueError("H28 mixed PD target/draft layer or page stride mismatch")
        pairs.append((i, j))
    return pairs


def plan_page_blocks(
    source_pages, destination_pages, source_capacity, destination_capacity
):
    """Dense scratch page ordinal -> real destination page; numpy integers allowed."""
    import operator

    try:
        src = [operator.index(p) for p in source_pages]
        dst = [operator.index(p) for p in destination_pages]
    except TypeError as error:
        raise ValueError("H28 mixed PD page IDs must be integers") from error
    if (
        len(src) != len(dst)
        or any(p < 0 or p >= source_capacity for p in src)
        or any(p < 0 or p >= destination_capacity for p in dst)
    ):
        raise ValueError("H28 mixed PD page vector exceeds registered KV buffer")
    blocks = []
    stride = PAGE_SIZE * FP8_ROW
    for ordinal, page in enumerate(dst):
        start = ordinal * stride
        end = page * stride
        if (
            blocks
            and blocks[-1][0] + blocks[-1][2] == start
            and blocks[-1][1] + blocks[-1][2] == end
        ):
            old = blocks[-1]
            blocks[-1] = (old[0], old[1], old[2] + stride)
        else:
            blocks.append((start, end, stride))
    return src, blocks


class NVFP4PDSender:
    """One transfer worker owns this scratch until transport has settled.

    Failed/unsettled sends quarantine this object in its manager until process
    teardown. They cannot reuse/deregister scratch or claim a successful ACK.
    """

    def __init__(self, manager):
        import torch

        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
        from sglang.srt.disaggregation.common.staging_handler import (
            _get_custom_mem_pool,
        )
        from sglang.srt.runtime_context import get_schedule

        self.manager = manager
        self.sources = manager.kv_args.nvfp4_pd_sources
        tokens = get_schedule().chunked_prefill_size
        if tokens is None or tokens <= 0 or tokens % PAGE_SIZE:
            raise ValueError(
                "H28 mixed PD requires positive page-aligned chunked prefill size"
            )
        self.max_pages = tokens // PAGE_SIZE
        self.rows = tokens
        self.bytes_per_layer = tokens * FP8_ROW
        device = f"cuda:{manager.kv_args.gpu_id}"
        pool, pool_type = _get_custom_mem_pool(device)
        if pool is None or pool_type != "NVLINK":
            raise ValueError("H28 mixed PD requires the configured NVLINK custom pool")
        self.buffer = StagingBuffer(
            self.bytes_per_layer * len(self.sources),
            device,
            manager.kv_args.gpu_id,
            custom_mem_pool=pool,
        )
        self.output = self.buffer.buffer.view(torch.float8_e4m3fn).view(
            len(self.sources), tokens, 1, FP8_ROW
        )
        self.indices = torch.empty((1, tokens), dtype=torch.int32, device=device)
        self.offsets = torch.arange(PAGE_SIZE, dtype=torch.int32, device=device)
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.poisoned = False
        self._logged_send = False
        self._check_left = int(os.environ.get("SGLANG_NVFP4_PD_BRIDGE_CHECK", "0"))
        self._check_min_room = int(
            os.environ.get("SGLANG_NVFP4_PD_BRIDGE_CHECK_MIN_ROOM", "65536")
        )
        self._check_totals = [
            0,
            0,
            0,
        ]  # sends, mismatch bytes, reference mismatch bytes
        self._timing = (
            _BridgeTiming()
            if os.environ.get("SGLANG_NVFP4_PD_BRIDGE_TIMING", "0") == "1"
            else None
        )
        self._amax = None
        if os.environ.get("SGLANG_NVFP4_AMAX_SAT_COUNT", "0") == "1":
            self._amax = [
                _AmaxSat.install(pool)
                for pool in {id(s[0]): s[0] for s in self.sources}.values()
            ]
        if self._timing is not None:
            self._timing.amax = self._amax
        if (
            manager.engine.batch_register(
                [self.buffer.get_ptr()], [self.buffer.get_size()]
            )
            != 0
        ):
            raise RuntimeError("H28 mixed PD scratch registration failed")
        logger.info(
            "H28 mixed PD registered worker scratch: GPU=%s bytes=%s entries=%s; MNNVL/NVLINK",
            manager.kv_args.gpu_id,
            self.buffer.get_size(),
            len(self.sources),
        )

    def send(
        self,
        session,
        source_pages,
        destination_ptrs,
        destination_pages,
        destination_strides,
        destination,
        executor,
        bootstrap_room,
    ):
        import torch

        from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360 import gather_dequant

        if self.poisoned:
            raise RuntimeError(
                "H28 mixed PD worker scratch is quarantined after an unsettled send"
            )
        pairs = validate_peer(
            self.sources,
            self.manager.kv_args.kv_item_lens,
            destination,
            destination_ptrs,
            destination_strides,
        )
        if len(source_pages) != len(destination_pages):
            raise ValueError("H28 mixed PD source/destination vector length mismatch")
        real = (
            bootstrap_room is not None
            and int(bootstrap_room) >= self._check_min_room
            and len(source_pages) > 0
        )
        check = self._check_left > 0 and real
        if real and self._amax is not None:
            for stats in self._amax:
                stats.armed = True
        timing = self._timing
        if check:
            check_counts = [
                0,
                0,
                0,
            ]  # mismatch bytes, reference mismatch bytes, host-loaded rows
        if timing is not None:
            convert_ms = transfer_ms = 0.0
            chunks = 0
        try:
            for begin in range(0, len(source_pages), self.max_pages):
                src_pages = source_pages[begin : begin + self.max_pages]
                dst_pages = destination_pages[begin : begin + self.max_pages]
                page_count = len(src_pages)
                plans = []
                for i, j in pairs:
                    _, blocks = plan_page_blocks(
                        src_pages,
                        dst_pages,
                        self.sources[i][3],
                        destination["page_capacities"][j],
                    )
                    plans.append((i, j, blocks))
                rows = page_count * PAGE_SIZE
                if timing is not None:
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record(self.stream)
                with torch.cuda.stream(self.stream):
                    pages = torch.as_tensor(
                        src_pages, dtype=torch.int32, device=self.output.device
                    )
                    slots = (pages[:, None] * PAGE_SIZE + self.offsets).reshape(1, rows)
                    self.indices[:, :rows].copy_(slots)
                    for i, _, _ in plans:
                        pool, layer_id, _, _ = self.sources[i]
                        packed, scale = pool.get_nvfp4_mla_buffers(layer_id)
                        gather_dequant(
                            packed, self.indices[:, :rows], scale, self.output[i, :rows]
                        )
                    if timing is not None:
                        end.record(self.stream)
                self.stream.synchronize()
                if timing is not None:
                    convert_ms += start.elapsed_time(end)
                    chunks += 1
                if check:
                    chunk_host = 0
                    with torch.cuda.stream(self.stream):
                        for i, _, _ in plans:
                            pool, layer_id, _, _ = self.sources[i]
                            counts = _bridge_check_layer(
                                pool.get_nvfp4_mla_buffers(layer_id)[0],
                                src_pages,
                                self.output[i, :rows],
                            )
                            check_counts[0] += counts[0]
                            check_counts[1] += counts[1]
                            # A host-loaded token is host-loaded in every layer: max over layers, sum over chunks.
                            chunk_host = max(chunk_host, counts[2])
                    check_counts[2] += chunk_host
                    self.stream.synchronize()
                layer_blocks = []
                for i, j, blocks in plans:
                    base = self.buffer.get_ptr() + i * self.bytes_per_layer
                    layer_blocks.append(
                        [
                            (base + src, destination_ptrs[j] + dst, size)
                            for src, dst, size in blocks
                        ]
                    )
                # Preserve the existing configured number of NVLINK layer batches.
                count = min(
                    max(1, self.manager.nvlink_layer_batches), len(layer_blocks)
                )
                groups = [[] for _ in range(count)]
                for i, blocks in enumerate(layer_blocks):
                    groups[i * count // len(layer_blocks)].extend(blocks)
                if timing is not None:
                    t0 = time.perf_counter()
                futures = [
                    executor.submit(self.manager._transfer_data, session, group)
                    for group in groups
                ]
                status = self.manager._await_transfer_futures(futures)
                if timing is not None:
                    transfer_ms += (time.perf_counter() - t0) * 1e3
                if status != 0:
                    self._quarantine(bootstrap_room)
                    return status
        except BaseException:
            self._quarantine(bootstrap_room)
            raise
        if not self._logged_send and len(source_pages):
            logger.info(
                "H28 mixed PD sent target/draft KV: pages=%s entries=%s; %s->576; state/aux unchanged",
                len(source_pages),
                len(pairs),
                self.sources[0][0].kv_cache_dim,
            )
            self._logged_send = True
        if check:
            self._check_left -= 1
            totals = self._check_totals
            totals[0] += 1
            totals[1] += check_counts[0]
            totals[2] += check_counts[1]
            logger.info(
                "NVFP4_PD_BRIDGE_CHECK room=%s layers=%d rows=%d stride=%d mismatch_bytes=%d ref_mismatch_bytes=%d host_loaded_rows=%d",
                bootstrap_room,
                len(pairs),
                len(source_pages) * PAGE_SIZE,
                self.sources[0][0].kv_cache_dim,
                *check_counts,
            )
            if self._amax is not None:
                for stats in self._amax:
                    stats.log("check room=%s" % bootstrap_room)
            if self._check_left == 0:
                logger.info(
                    "NVFP4_PD_BRIDGE_CHECK done sends=%d gate=%s mismatch_bytes=%d ref_mismatch_bytes=%d",
                    totals[0],
                    "PASS" if totals[1] == 0 and totals[2] == 0 else "FAIL",
                    totals[1],
                    totals[2],
                )
        if timing is not None:
            timing.add(
                bootstrap_room,
                len(source_pages) * PAGE_SIZE,
                len(pairs),
                chunks,
                convert_ms,
                transfer_ms,
            )
        return 0

    def _quarantine(self, bootstrap_room):
        if not self.poisoned:
            self.poisoned = True
            _QUARANTINED_SENDERS.append(self)
        self.manager._poison_unsettled_send(bootstrap_room)

    def close(self):
        if self.poisoned:
            return
        self.stream.synchronize()
        self.manager.engine.batch_deregister([self.buffer.get_ptr()])
        self.output = None
        self.buffer = None


def fp8rope_entry_pairs(manager, dst_layer_ids, num_dst_entries):
    """(prefill entry, decode entry) pairs exactly as `_send_kvcache_generic` pairs plain MLA entries:
    published layer ids -> build_transfer_entry_pairs; none -> `get_mla_kv_ptrs_with_pp`'s mapping
    (same count: identity; PP prefill -> PP1 decode: this stage's span from the base
    `_mla_kv_entry_span_with_pp`, draft entries -> the decode's last num_draft entries)."""
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    kv_args = manager.kv_args
    src_layer_ids = kv_args.kv_layer_ids or []
    dst_layer_ids = dst_layer_ids or []
    n_src = len(kv_args.kv_data_ptrs)
    if src_layer_ids or dst_layer_ids:
        return build_transfer_entry_pairs(
            src_layer_ids,
            dst_layer_ids,
            n_src,
            num_dst_entries,
            allow_positional_fallback=manager.pp_size == 1,
        )
    if n_src == num_dst_entries:
        return [(i, i) for i in range(n_src)]
    num_draft = getattr(kv_args, "num_draft_entries", 0) or 0
    n_target = n_src - num_draft
    start, end = manager._mla_kv_entry_span_with_pp(n_target)
    if end > num_dst_entries - num_draft or start < 0:
        raise RuntimeError(
            f"DSA_D576_PSEND: prefill stage span [{start}, {end}) + {num_draft} draft does not fit "
            f"{num_dst_entries} decode entries"
        )
    pairs = [(i, start + i) for i in range(n_target)]
    pairs += [(n_target + k, num_dst_entries - num_draft + k) for k in range(num_draft)]
    return pairs


def xfer_check_records(
    manager,
    room,
    source_pages,
    destination_pages,
    destination_layer_ids,
    num_dst_entries,
):
    """Proof-only (SGLANG_DSA_D576_XFER_CHECK=N rooms), SGLANG_DSA_P_RECORDS: hashes of the pool
    record pages a plain page copy sends (no staging), in FP8RopeSender._xfer_check's line format."""
    if _XFER_CHECK[0] <= 0 or not len(source_pages):
        return
    if room not in _XFER_ROOMS:
        if len(_XFER_ROOMS) >= _XFER_CHECK[0]:
            return
        _XFER_ROOMS.add(room)
    import torch

    sources = manager.kv_args.p_record_sources
    pairs = fp8rope_entry_pairs(manager, destination_layer_ids, num_dst_entries)
    dst = [int(p) for p in destination_pages]
    pages = None
    for i, j in sorted(pairs):
        pool, layer_id, _, capacity = sources[i]
        rows = pool.kv_buffer[layer_id - pool.start_layer]
        if pages is None:
            pages = torch.as_tensor(
                [int(p) for p in source_pages], dtype=torch.int64, device=rows.device
            )
        flat = rows.view(torch.uint8).reshape(-1)[: capacity * FP8ROPE_PAGE_BYTES]
        sent = flat.view(capacity, FP8ROPE_PAGE_BYTES)[pages]
        logger.info(
            "DSA_D576_XFER P room=%s entry=%d d_layer=%d chunk_page0=%d %s pages=%s",
            room,
            i,
            j,
            0,
            _xfer_record_stats(sent.view(-1, FP8ROPE_RECORD)),
            ",".join(f"{p}:{h}" for p, h in zip(dst, _xfer_page_hash(sent))),
        )


class FP8RopeSender:
    """SGLANG_DSA_D576_PSEND: convert-at-send of 368 B TRT rows into 352 B decode records.

    One per transfer worker. Each sub-chunk of <= FP8ROPE_MAX_PAGES pages is one
    bulk convert launch over every KV entry of this stage (target + draft) into a
    dense [entries, pages, 22,528 B] staging view, one synchronize, and one set of
    batch transfers. Single-buffered: the synchronize and the transfer wait both
    finish before the staging is rewritten. A failed/unsettled send quarantines the
    sender (same rule as NVFP4PDSender).
    """

    def __init__(self, manager):
        import numpy as np
        import torch

        from sglang.kernels.ops.attention.dsa.nvfp4_fp8rope_pconvert import (
            convert_rows_to_records_bulk,
        )
        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
        from sglang.srt.disaggregation.common.staging_handler import (
            _get_custom_mem_pool,
        )
        from sglang.srt.runtime_context import get_disagg

        if get_disagg().disaggregation_enable_kv_checksum:
            raise NotImplementedError(
                "SGLANG_DSA_D576_PSEND does not support --disaggregation-enable-kv-checksum"
            )
        kv_args = manager.kv_args
        self.np = np
        self.torch = torch
        self.convert = convert_rows_to_records_bulk
        self.manager = manager
        self.entries = len(kv_args.kv_data_ptrs)
        if (
            not self.entries
            or kv_args.page_size != PAGE_SIZE
            or any(s != TRTROW_PAGE_BYTES for s in kv_args.kv_item_lens)
        ):
            raise ValueError("DSA_D576_PSEND requires 64-token pages of 368-byte rows")
        # Smallest registered page capacity bounds every raw-pointer read of the kernel.
        self.src_capacity = min(
            n // TRTROW_PAGE_BYTES for n in kv_args.kv_data_lens[: self.entries]
        )
        self.max_pages = FP8ROPE_MAX_PAGES
        device = f"cuda:{kv_args.gpu_id}"
        pool, pool_type = _get_custom_mem_pool(device)
        if pool is None or pool_type != "NVLINK":
            raise ValueError(
                "DSA_D576_PSEND requires the configured NVLINK custom pool"
            )
        self.buffer = StagingBuffer(
            self.entries * self.max_pages * FP8ROPE_PAGE_BYTES,
            device,
            kv_args.gpu_id,
            custom_mem_pool=pool,
        )
        self.base = self.buffer.get_ptr()
        self.src_ptrs = torch.tensor(
            kv_args.kv_data_ptrs, dtype=torch.int64, device=device
        )
        self.pages_host = torch.empty(
            self.max_pages, dtype=torch.int64, pin_memory=True
        )
        self.pages_host_np = self.pages_host.numpy()
        self.pages_dev = torch.empty(self.max_pages, dtype=torch.int64, device=device)
        self.entry_index = np.arange(self.entries, dtype=np.int64)[:, None]
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.poisoned = False
        self._dst_cache = {}
        self._cpu_us = []
        self._convert_us = []
        self._pages = 0
        self._sends = 0
        self._logged_send = False
        if manager.engine.batch_register([self.base], [self.buffer.get_size()]) != 0:
            raise RuntimeError("DSA_D576_PSEND staging registration failed")
        logger.info(
            "DSA_D576_PSEND capability=%s layers=%d staging_bytes=%d max_pages=%d GPU=%s",
            FP8ROPE_CAPABILITY,
            self.entries,
            self.buffer.get_size(),
            self.max_pages,
            kv_args.gpu_id,
        )

    def _destination_bases(self, session, destination_ptrs, destination_layer_ids):
        """Decode base pointer per prefill entry, cached per registration."""
        cached = self._dst_cache.get(session)
        if (
            cached is not None
            and cached[0] is destination_ptrs
            and cached[1] is destination_layer_ids
        ):
            self._dst_entry = cached[3]
            return cached[2]
        pairs = fp8rope_entry_pairs(
            self.manager, destination_layer_ids, len(destination_ptrs)
        )
        if sorted(i for i, _ in pairs) != list(range(self.entries)):
            raise ValueError("DSA_D576_PSEND layer pairing does not cover every entry")
        bases = self.np.zeros((self.entries, 1), dtype=self.np.int64)
        dst_entry = [0] * self.entries
        for i, j in pairs:
            bases[i, 0] = destination_ptrs[j]
            dst_entry[i] = j
        # Holding the lists keeps their identity valid for the `is` check above.
        self._dst_cache[session] = (
            destination_ptrs,
            destination_layer_ids,
            bases,
            dst_entry,
        )
        self._dst_entry = dst_entry
        return bases

    def send(
        self,
        session,
        source_pages,
        destination_ptrs,
        destination_pages,
        destination_layer_ids,
        executor,
        bootstrap_room,
    ):
        np, torch = self.np, self.torch
        if self.poisoned:
            raise RuntimeError(
                "DSA_D576_PSEND worker staging is quarantined after an unsettled send"
            )
        t_begin = time.perf_counter()
        src_all = np.asarray(source_pages, dtype=np.int64)
        dst_all = np.asarray(destination_pages, dtype=np.int64)
        total = src_all.size
        if total != dst_all.size:
            raise ValueError("DSA_D576_PSEND source/destination page count mismatch")
        if total == 0:
            return 0
        if src_all.min() < 0 or src_all.max() >= self.src_capacity or dst_all.min() < 0:
            raise ValueError(
                "DSA_D576_PSEND page vector exceeds the registered KV buffer"
            )
        dst_bases = self._destination_bases(
            session, destination_ptrs, destination_layer_ids
        )
        manager = self.manager
        cpu_s = 0.0
        convert_ms = 0.0
        try:
            for begin in range(0, total, self.max_pages):
                t0 = time.perf_counter() if begin else t_begin
                src = src_all[begin : begin + self.max_pages]
                dst = dst_all[begin : begin + self.max_pages]
                n = src.size
                layer_bytes = n * FP8ROPE_PAGE_BYTES
                self.pages_host_np[:n] = src
                with torch.cuda.stream(self.stream):
                    self.start.record(self.stream)
                    pages = self.pages_dev[:n]
                    pages.copy_(self.pages_host[:n], non_blocking=True)
                    # Dense [entries, n, 64 * 352] view: contiguous for any n.
                    staging = self.buffer.buffer[: self.entries * layer_bytes].view(
                        self.entries, n, FP8ROPE_PAGE_BYTES
                    )
                    self.convert(
                        self.src_ptrs,
                        staging,
                        pages,
                        page_stride_bytes=TRTROW_PAGE_BYTES,
                        rows_per_page=PAGE_SIZE,
                    )
                    self.end.record(self.stream)
                # Staging ordinals are 0..n-1, so a run is a stretch of consecutive decode pages.
                starts = np.flatnonzero(np.diff(dst) != 1) + 1
                starts = np.concatenate(([0], starts))
                run_pages = np.diff(np.append(starts, n))
                src_addrs = (
                    self.base
                    + self.entry_index * layer_bytes
                    + starts * FP8ROPE_PAGE_BYTES
                ).ravel()
                dst_addrs = (dst_bases + dst[starts] * FP8ROPE_PAGE_BYTES).ravel()
                lengths = np.broadcast_to(
                    run_pages * FP8ROPE_PAGE_BYTES, (self.entries, starts.size)
                ).ravel()
                if manager._nvfp4_wire is not None:
                    manager._nvfp4_wire.add(src_addrs, lengths)
                # Same split as _send_layers_in_batches; built while the convert runs.
                count = min(max(1, manager.nvlink_layer_batches), lengths.size)
                batches = [
                    (s.tolist(), d.tolist(), length.tolist())
                    for s, d, length in zip(
                        np.array_split(src_addrs, count),
                        np.array_split(dst_addrs, count),
                        np.array_split(lengths, count),
                    )
                ]
                cpu_s += time.perf_counter() - t0
                self.stream.synchronize()
                convert_ms += self.start.elapsed_time(self.end)
                if _XFER_CHECK[0] > 0:
                    self._xfer_check(bootstrap_room, staging, dst, begin)
                if count == 1:
                    status = manager.engine.batch_transfer_sync(session, *batches[0])
                else:
                    t1 = time.perf_counter()
                    futures = [
                        executor.submit(manager.engine.batch_transfer_sync, session, *b)
                        for b in batches
                    ]
                    cpu_s += time.perf_counter() - t1
                    status = manager._await_transfer_futures(futures)
                if status != 0:
                    self._quarantine(bootstrap_room)
                    return status
        except BaseException:
            self._quarantine(bootstrap_room)
            raise
        self._record(total, cpu_s * 1e6, convert_ms * 1e3)
        return 0

    def _xfer_check(self, room, staging, dst, begin):
        """Proof-only (SGLANG_DSA_D576_XFER_CHECK=N rooms): hashes of the staged record pages = the bytes RDMA writes,
        keyed by decode entry (= D layer for a PP1 decode) and D page id; matched offline with D's DSA_D576_XFER D lines."""
        if room not in _XFER_ROOMS:
            if len(_XFER_ROOMS) >= _XFER_CHECK[0]:
                return
            _XFER_ROOMS.add(room)
        for i in range(self.entries):
            ph = _xfer_page_hash(staging[i])
            logger.info(
                "DSA_D576_XFER P room=%s entry=%d d_layer=%d chunk_page0=%d %s pages=%s",
                room,
                i,
                self._dst_entry[i],
                begin,
                _xfer_record_stats(
                    staging[i].view(-1, FP8ROPE_PAGE_BYTES // PAGE_SIZE)
                ),
                ",".join(f"{p}:{h}" for p, h in zip(dst.tolist(), ph)),
            )

    def _record(self, pages, cpu_us, convert_us):
        self._sends += 1
        self._pages += pages
        self._cpu_us.append(cpu_us)
        self._convert_us.append(convert_us)
        if not self._logged_send:
            self._logged_send = True
            logger.info(
                "DSA_D576_PSEND first send pages=%d layers=%d sub_chunks=%d cpu_us=%.1f "
                "convert_us=%.1f; 368->352, state/aux unchanged",
                pages,
                self.entries,
                -(-pages // self.max_pages),
                cpu_us,
                convert_us,
            )
        if self._sends % FP8ROPE_STATS_EVERY:
            return
        cpu, conv = sorted(self._cpu_us), sorted(self._convert_us)
        logger.info(
            "DSA_D576_PSEND stats sends=%d pages=%d cpu_us_per_send=%.1f convert_us=%.1f "
            "cpu_us_max=%.1f convert_us_max=%.1f",
            len(cpu),
            self._pages,
            cpu[len(cpu) // 2],
            conv[len(conv) // 2],
            cpu[-1],
            conv[-1],
        )
        self._cpu_us, self._convert_us, self._pages = [], [], 0

    def _quarantine(self, bootstrap_room):
        if not self.poisoned:
            self.poisoned = True
            _QUARANTINED_SENDERS.append(self)
        self.manager._poison_unsettled_send(bootstrap_room)

    def close(self):
        if self.poisoned:
            return
        self.stream.synchronize()
        self.manager.engine.batch_deregister([self.base])
        self.buffer = None


# ---- Proof-only bridge check and timing (env-gated; see the module docstring) ----
_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _bridge_check_layer(packed, source_pages, scratch):
    """(mismatch bytes, reference mismatch bytes, host-loaded rows) for one layer's staged FP8 rows.

    packed: the layer's [slots, 1, stride] pool rows; scratch: [rows, 1, 576] FP8 the bridge wrote.
    Expected rows: the core gather at the pool's row stride and the layout's fixed global scale,
    over slots rebuilt on the host from the page list. Reference: an independent torch decode
    (nope: E2M1 x FP16(E4M3 scale x g) in FP16; RoPE: main + residual in FP32, either FMA contraction
    accepted), so a kernel fault the core gather shares with the bridge still shows.
    """
    import torch

    from sglang.kernels.ops.attention.dsa import nvfp4_mla_row360_layout as row360
    from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360 import gather_dequant

    device = scratch.device
    stride = packed.shape[-1]
    rows = scratch.shape[0]
    slots = torch.tensor(
        [
            p * PAGE_SIZE + o
            for p in (int(p) for p in source_pages)
            for o in range(PAGE_SIZE)
        ],
        dtype=torch.int32,
        device=device,
    )
    g32 = torch.tensor(
        [row360.GLOBAL_DEQUANT_SCALE], dtype=torch.float32, device=device
    )
    expected = torch.empty(
        (rows, row360.HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    gather_dequant(packed, slots, g32, expected)
    got = scratch.reshape(rows, row360.HEAD_DIM).view(torch.uint8)
    mismatch = int((got != expected.view(torch.uint8)).sum())

    src = packed.view(packed.shape[0], stride)[slots.long()]
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=device)
    g = g32.reshape(())

    def codes(cols):
        b = src[:, cols].long()
        return torch.stack((b & 0xF, b >> 4), dim=-1).flatten(-2)

    def scales(cols):
        return src[:, cols].contiguous().view(torch.float8_e4m3fn).float()

    def fp8(x):
        return x.to(torch.float8_e4m3fn).view(torch.uint8)

    main_groups = row360.MAIN_GROUPS
    nope_codes = codes(slice(0, row360.main_data_offset(main_groups)))  # [rows, 512]
    nope_scale = (
        scales(slice(row360.SCALE_OFFSET, row360.SCALE_OFFSET + main_groups)) * g
    ).half()
    nope = fp8(lut[nope_codes].half() * nope_scale.repeat_interleave(16, dim=1))
    ref_bad = int((got[:, : main_groups * 16] != nope).sum())
    groups = range(row360.RESIDUAL_GROUPS)
    m = lut[
        codes(
            [
                o + k
                for r in groups
                for o in (row360.residual_main_data_offset(r),)
                for k in range(8)
            ]
        )
    ]
    r_ = lut[
        codes(
            [
                o + k
                for r in groups
                for o in (row360.residual_res_data_offset(r),)
                for k in range(8)
            ]
        )
    ]
    mc = (
        scales([row360.residual_main_scale_offset(r) for r in groups]) * g
    ).repeat_interleave(16, dim=1)
    rc = (
        scales([row360.residual_res_scale_offset(r) for r in groups]) * g
    ).repeat_interleave(16, dim=1)
    a, b = m * mc, r_ * rc
    rope = got[:, main_groups * 16 :]
    ok = (rope == fp8(a + b)) | (
        rope == fp8((m.double() * mc.double() + b.double()).float())
    )
    ok |= rope == fp8((r_.double() * rc.double() + a.double()).float())
    ref_bad += int((~ok).sum())
    res_scales = src[:, [row360.residual_res_scale_offset(r) for r in groups]]
    main_scales = src[:, [row360.residual_main_scale_offset(r) for r in groups]]
    host_loaded = int(
        ((res_scales == 0).all(dim=1) & (main_scales != 0).any(dim=1)).sum()
    )
    return mismatch, ref_bad, host_loaded


class _BridgeTiming:
    """Every send: one NVFP4_PD_BRIDGE_TIMING line at most once a second (sampled), and a
    NVFP4_PD_BRIDGE_TIMING_AGG line per 60 s window covering all sends."""

    WINDOW_S = 60.0
    LINE_EVERY_S = 1.0

    def __init__(self):
        self.window_start = self.last_line = time.monotonic()
        self.records = []
        self.amax = None

    def add(self, room, tokens, layers, chunks, convert_ms, transfer_ms):
        now = time.monotonic()
        self.records.append((tokens, chunks, convert_ms, transfer_ms))
        if now - self.last_line >= self.LINE_EVERY_S:
            self.last_line = now
            logger.info(
                "NVFP4_PD_BRIDGE_TIMING room=%s tokens=%d layers=%d chunks=%d convert_ms=%.3f transfer_ms=%.3f",
                room,
                tokens,
                layers,
                chunks,
                convert_ms,
                transfer_ms,
            )
        if now - self.window_start >= self.WINDOW_S:
            self.flush(now, layers)

    def flush(self, now, layers):
        recs, self.records = self.records, []
        span, self.window_start = now - self.window_start, now

        def stats(values):
            values = sorted(values)
            pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
            return f"sum={sum(values):.1f} p50={pick(0.5):.3f} p90={pick(0.9):.3f} max={values[-1]:.3f}"

        logger.info(
            "NVFP4_PD_BRIDGE_TIMING_AGG window_s=%.1f sends=%d tokens=%d layers=%d chunks=%d convert_ms[%s] transfer_ms[%s]",
            span,
            len(recs),
            sum(r[0] for r in recs),
            layers,
            sum(r[1] for r in recs),
            stats([r[2] for r in recs]),
            stats([r[3] for r in recs]),
        )
        for amax in self.amax or ():
            amax.log("agg")


class _AmaxSat:
    """Per-layer counts of the BF16 values the DSA NVFP4 pool writer receives beyond the row's range.

    Wraps the pool instance's set_mla_kv_buffer (the attribute KVLayer.store_mla calls); the original
    runs unchanged first. Counting starts at the first real send (armed); device-side in-place adds
    only (no sync, graph-safe); read back only where the sender already syncs (checked sends, timing
    aggregate). Columns: nope |x| > 100, RoPE |x| > 100 (main saturated, residual carries the rest),
    RoPE |x| > 200 (beyond main + residual), nope / RoPE element counts; plus max |x| per layer.
    """

    LIMIT = 100.0  # TensorRT-LLM's fixed amax: E2M1 6 x E4M3 448 x 100 / 2688

    def __init__(self, pool):
        import torch

        self.pool = pool
        self.armed = False
        self.counts = torch.zeros(
            (pool.layer_num, 5), dtype=torch.int64, device=pool.device
        )
        self.amax = torch.zeros(
            (pool.layer_num,), dtype=torch.float32, device=pool.device
        )
        self.original = pool.set_mla_kv_buffer

    @classmethod
    def install(cls, pool):
        stats = getattr(pool, "_nvfp4_amax_sat", None)
        if stats is None:
            stats = pool._nvfp4_amax_sat = cls(pool)
            original = stats.original

            def set_mla_kv_buffer(
                layer, loc_info, cache_k_nope, cache_k_rope, layer_id_override=None
            ):
                original(
                    layer,
                    loc_info,
                    cache_k_nope,
                    cache_k_rope,
                    layer_id_override=layer_id_override,
                )
                if stats.armed:
                    stats.add(
                        layer_id_override
                        if layer_id_override is not None
                        else layer.layer_id,
                        cache_k_nope,
                        cache_k_rope,
                    )

            pool.set_mla_kv_buffer = set_mla_kv_buffer
        return stats

    def add(self, layer_id, k_nope, k_rope):
        import torch

        idx = layer_id - self.pool.start_layer
        n = k_nope.shape[0]
        nope = k_nope.reshape(n, -1)
        if k_rope is None or k_rope.numel() == 0:
            nope, rope = nope[:, : FP8_ROW - 64], nope[:, FP8_ROW - 64 :]
        else:
            rope = k_rope.reshape(n, -1)
        nope_abs, rope_abs = nope.abs().float(), rope.abs().float()
        row = torch.stack(
            (
                (nope_abs > self.LIMIT).sum(),
                (rope_abs > self.LIMIT).sum(),
                (rope_abs > 2 * self.LIMIT).sum(),
                torch.full((), nope.numel(), dtype=torch.int64, device=nope.device),
                torch.full((), rope.numel(), dtype=torch.int64, device=nope.device),
            )
        )
        self.counts[idx].add_(row)
        top = torch.maximum(
            nope_abs.amax() if nope.numel() else nope_abs.new_zeros(()),
            rope_abs.amax() if rope.numel() else rope_abs.new_zeros(()),
        )
        torch.maximum(self.amax[idx], top, out=self.amax[idx])

    def log(self, when):
        counts, amax = self.counts.tolist(), self.amax.tolist()
        for i, (c, a) in enumerate(zip(counts, amax)):
            logger.info(
                "NVFP4_AMAX_SAT at=%s layer=%d nope_sat=%d rope_sat=%d rope_sat200=%d nope_n=%d rope_n=%d amax_max=%.3f",
                when,
                self.pool.start_layer + i,
                *c,
                a,
            )
