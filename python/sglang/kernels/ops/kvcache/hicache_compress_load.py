"""HiCache compressed host pool: load-back entry points (C4 read path, c4/INTERFACE.md section 6).

The decoder reads the compressed host slots in place (pinned, device-addressable) and writes the device KV / indexer
pages, so it replaces the stock per-layer copy kernel at the same call site and keeps the per-layer overlap with the
forward. `SGLANG_HICACHE_COMPRESS_DEC_CTAS` caps its CTAs (one 1024-thread CTA per SM; default 64).
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import numpy as np
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

DEC_CTAS = int(os.environ.get("SGLANG_HICACHE_COMPRESS_DEC_CTAS", "64"))
# Bench only: for the first N loads, sync and check one page per layer against the numpy reference decoder.
VERIFY_LOADS = int(os.environ.get("SGLANG_HICACHE_COMPRESS_VERIFY_LOAD", "0"))
_verify = {"kv_loads": 0, "kv_blocks": 0, "idx_pages": 0, "bad": 0}
KV_ROW_BYTES = 512
IDX_ROW_BYTES = 2048

# Per-pool device pointer tables of the 13 indexer layer buffers (pools live for the server lifetime).
_idx_dst_tabs: dict[int, torch.Tensor] = {}


@cache_once
def _module() -> Module:
    return load_jit(
        "hicache_compress_load",
        cuda_files=["kvcacheio/hicache_compress_load.cuh"],
        cuda_wrappers=[
            ("run_kv", "&HiCacheCompressLoad::run_kv"),
            ("run_idx", "&HiCacheCompressLoad::run_idx"),
        ],
    )


def prebuild() -> None:
    """Compile the decoder at pool construction, not inside the first load-back (a ~5 s stall of that request)."""
    _module()


def _rows(buf: torch.Tensor, row_bytes: int) -> torch.Tensor:
    """A device layer buffer ([rows, ...], each row contiguous) as a [rows, row_bytes] uint8 view."""
    flat = buf.view(torch.uint8)
    assert flat[0].is_contiguous() and flat[0].numel() == row_bytes, (buf.shape, buf.stride())
    return flat.as_strided((flat.shape[0], row_bytes), (flat.stride(0), 1))


def load_kv_layer(pool, host_indices, device_indices, layer_id, *, is_draft: bool) -> None:
    """Decode one layer's K and V pages of a load: same call contract as the stock load_to_device_per_layer."""
    if not is_draft and not 0 <= layer_id < pool.target_layer_num:
        return
    if host_indices.numel() == 0:
        return
    _module().run_kv(
        pool.slots,
        pool.tails,
        host_indices,
        device_indices,
        pool.codec.lut,
        pool.codec.grp,
        _rows(pool.device_k_buffers[layer_id], KV_ROW_BYTES),
        _rows(pool.device_v_buffers[layer_id], KV_ROW_BYTES),
        layer_id,
        pool.page_size,
        DEC_CTAS,
    )
    if VERIFY_LOADS and _verify["kv_loads"] < VERIFY_LOADS:
        _verify_kv(pool, host_indices, device_indices, layer_id)


def _verify_page(host_indices, device_indices, page_size):
    i = host_indices.numel() // page_size // 2
    hp = int(host_indices[i * page_size]) // page_size
    dp = int(device_indices[i * page_size]) // page_size
    return hp, dp


def _verify_kv(pool, host_indices, device_indices, layer_id):
    from sglang.srt.mem_cache import hicache_compress as hc

    torch.cuda.current_stream().synchronize()
    hp, dp = _verify_page(host_indices, device_indices, pool.page_size)
    slot = pool.slots[hp].numpy()
    if hc.unpack_header(slot[: hc.HDR_BYTES])["spill"]:
        want = hc.ref_decode_kv_page(slot, pool.tails.numpy(), pool.tables, pool.geom)[2 * layer_id : 2 * layer_id + 2]
    else:
        _, lut = hc.build_codes(pool.tables.kv_lens)
        off = hc.unpack_header(slot[: hc.HDR_BYTES])["off"]
        want = [
            hc.ref_decode_block(slot[off[b] * hc.ALIGN : off[b + 1] * hc.ALIGN].view("<u4"), pool.tables.kv_grp[b], lut,
                                1, hc.KV_PAGE, hc.KV_ROW)
            for b in (2 * layer_id, 2 * layer_id + 1)
        ]
    rows = slice(dp * pool.page_size, (dp + 1) * pool.page_size)
    for w, buf in zip(want, (pool.device_k_buffers[layer_id], pool.device_v_buffers[layer_id])):
        got = buf[rows].view(torch.uint8).cpu().numpy()
        _verify["bad"] += int(not np.array_equal(got.reshape(-1), np.asarray(w).reshape(-1)))
        _verify["kv_blocks"] += 1
    if layer_id == 0:
        _verify["kv_loads"] += 1
        if _verify["kv_loads"] % 5 == 0 or _verify["kv_loads"] == VERIFY_LOADS:
            logger.info("HICACHE_COMPRESS verify-load: %s", _verify)


def load_idx_layer(pool, host_indices, device_indices, layer_id, *, is_draft: bool) -> None:
    """The indexer block is a whole page (13 layers): decode it on the first target layer, no-op on the others.

    The L2 engine issues the target transfer's local layer 0 before any draft transfer of the same submission and
    before on_layer_done(0), so every indexer layer is on the device by the first layer event.
    """
    if is_draft or layer_id != 0 or host_indices.numel() == 0:
        return
    tab = _idx_dst_tabs.get(id(pool))
    if tab is None:
        tab = torch.tensor(
            [b.data_ptr() for b in pool.device_buffers],
            dtype=torch.uint64,
            device=pool.device_buffers[0].device,
        )
        _idx_dst_tabs[id(pool)] = tab
    _module().run_idx(
        pool.slots,
        pool.tails,
        host_indices,
        device_indices,
        pool.codec.lut,
        pool.codec.grp,
        tab,
        IDX_ROW_BYTES,
        pool.page_size,
        DEC_CTAS,
    )
    if VERIFY_LOADS and _verify["idx_pages"] < VERIFY_LOADS:
        from sglang.srt.mem_cache import hicache_compress as hc

        torch.cuda.current_stream().synchronize()
        hp, dp = _verify_page(host_indices, device_indices, pool.page_size)
        want = hc.ref_decode_idx_page(pool.slots[hp].numpy(), pool.tails.numpy(), pool.tables, pool.geom)
        got = np.stack([b[dp].cpu().numpy() for b in pool.device_buffers])
        _verify["bad"] += int(not np.array_equal(got, want))
        _verify["idx_pages"] += 1
