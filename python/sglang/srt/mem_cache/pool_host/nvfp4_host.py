"""HiCache host pools that keep FP8 DSA KV as NVFP4 (--hicache-host-kv-dtype nvfp4).

The device pool, the attention kernels and PD transfer stay FP8. Write-back
encodes each FP8 row to NVFP4 on the device before the D2H copy; load-back
copies the NVFP4 rows to the device and decodes them to FP8 in place. Host
pages are opaque bytes to every L3 backend.

A device pool that already stores NVFP4 rows (--kv-cache-dtype nvfp4, TensorRT-LLM's
row) keeps them under --hicache-host-kv-dtype auto as 324 B host rows without the RoPE
residual, with the same page-wise L2 route (MLATokenToKVPoolDeviceNVFP4Host). With
SGLANG_NVFP4_HOST_FULL_ROW=1 (lead 11-24) the host and L3 keep the full device row instead
(MLATokenToKVPoolDeviceNVFP4FullRowHost): same route, whole-row copies, no residual drop.
With SGLANG_DSA_P_RECORDS=1 the device pool holds 352 B nvfp4.fp8rope records and the host and L3 keep
them as raw 352 B rows (MLATokenToKVPoolDeviceRecordHost), under their own L3 key tag.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.device_pool_info import IndexKeyBufferInfo, IndexKeyLayout
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.nvfp4_host_codec import (
    NVFP4_HOST_SCRATCH_BYTES,
    IndexKeyPageCodec,
    NVFP4RowCodec,
    backup_all_layers,
    load_one_layer,
    nvfp4_row_bytes,
    scratch_chunk_pages,
)
from sglang.srt.mem_cache.pool_host.pagewise_l2 import (
    chunk_pages,
    copy_page_runs_to_stage,
    copy_stage_to_host_pages,
    layer_runs,
    register_splits,
)
from sglang.srt.utils import is_cuda

if is_cuda():
    from sgl_kernel.kvcacheio import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_per_layer_direct_pf_lf,
    )

logger = logging.getLogger(__name__)

NVFP4_HOST_LAYOUT = "page_first_direct"
# IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES: 128 FP8 bytes per key.
_PAGED_INDEX_KEY_HEAD_DIM = 128


def _copy_pages_to_host(staging, host_buffer, host_page_ids, staging_ids) -> None:
    # One batched copy of whole pages: each staging row is one host page, all layers.
    transfer_kv_all_layer_direct_lf_pf(
        src_ptrs=[staging],
        dst_ptrs=[host_buffer.view(host_buffer.shape[0], 1, 1, -1)],
        src_indices=staging_ids,
        dst_indices=host_page_ids,
        page_size=1,
    )


def _copy_layer_from_host(
    host_buffer, stage, host_units, layer_id, units_per_page, stage_ids
):
    transfer_kv_per_layer_direct_pf_lf(
        src_ptrs=[host_buffer],
        dst_ptrs=[stage],
        src_indices=host_units,
        dst_indices=stage_ids,
        layer_id=layer_id,
        page_size=units_per_page,
    )


def _upload_indices(indices: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Once per L2 submission, from pinned memory: the per-layer loads then index
    # device rows without a pageable host-to-device copy each.
    if indices.device == device:
        return indices
    return indices.pin_memory().to(device, non_blocking=True)


def _require_direct_io(io_backend: str) -> None:
    if io_backend != "direct":
        raise ValueError(
            f"--hicache-host-kv-dtype nvfp4 requires the direct IO backend, got {io_backend!r}"
        )


class MLATokenToKVPoolNVFP4Host(MLATokenToKVPoolHost):
    """Raw FP8 MLA rows (latent + RoPE, e.g. 576 B) kept as NVFP4 rows (324 B)."""

    def __init__(
        self,
        buffer_info,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        *,
        override_kv_cache_dim: int | None = None,
        layer_shard_enabled: bool = False,
        dcp_size: int = 1,
        **kwargs,
    ):
        device_dim = buffer_info.kv_cache_dim
        if (
            not is_cuda()
            or layout != NVFP4_HOST_LAYOUT
            or buffer_info.dtype != torch.uint8
            or buffer_info.scales is not None
            or device_dim != buffer_info.kv_lora_rank + buffer_info.qk_rope_head_dim
            or override_kv_cache_dim not in (None, device_dim)
            or layer_shard_enabled
            or dcp_size != 1
        ):
            raise NotImplementedError(
                "--hicache-host-kv-dtype nvfp4 supports raw FP8 MLA rows on CUDA "
                f"with the {NVFP4_HOST_LAYOUT} layout, without layer sharding or DCP; "
                f"got layout={layout!r}, row={device_dim} x {buffer_info.dtype}"
            )
        self._codec = NVFP4RowCodec(device_dim, buffer_info.device)
        # Read by the DSA indexer builder, so the L3 key tag names both formats.
        self.encode_index_keys = envs.SGLANG_ENABLE_HICACHE_NVFP4_HOST_INDEXER.get()
        self.storage_format_tag = "nvfp4" if self.encode_index_keys else "nvfp4-kv"
        super().__init__(
            buffer_info,
            host_to_device_ratio,
            host_size,
            page_size,
            layout,
            override_kv_cache_dim=nvfp4_row_bytes(device_dim),
            layer_shard_enabled=layer_shard_enabled,
            dcp_size=dcp_size,
            **kwargs,
        )
        if not self._is_dummy:
            register_splits(self.kv_buffer)
        self._backup_chunk_pages = scratch_chunk_pages(
            self.page_size
            * (self.layer_num * self.kv_cache_dim + self._codec.encode_scratch_bytes)
        )
        self._load_chunk_pages = scratch_chunk_pages(
            self.page_size * self._codec.decode_scratch_bytes
        )
        self._arange = torch.arange(
            max(self._load_chunk_pages * self.page_size, self._backup_chunk_pages)
        )
        logger.info(
            "HiCache host KV stored as NVFP4, codec: %s. %d B per token-layer "
            "instead of %d, %d layers, %d tokens, index keys %s; device scratch "
            "<= %d MiB per step (write-back %d pages, load %d pages).",
            self._codec.backend,
            self.kv_cache_dim,
            device_dim,
            self.layer_num,
            self.size,
            "NVFP4" if self.encode_index_keys else "FP8",
            NVFP4_HOST_SCRATCH_BYTES >> 20,
            self._backup_chunk_pages,
            self._load_chunk_pages,
        )

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        return host_indices, _upload_indices(device_indices, self._transfer_device)

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        _require_direct_io(io_backend)
        backup_all_layers(
            self._codec,
            self.device_kv_buffers,
            self.kv_buffer,
            host_indices,
            device_indices,
            units_per_page=self.page_size,
            copy_pages_to_host=_copy_pages_to_host,
            chunk_pages=self._backup_chunk_pages,
            arange=self._arange,
        )

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        if not is_draft and layer_id not in self._target_layer_indices:
            return
        _require_direct_io(io_backend)
        load_one_layer(
            self._codec,
            self.device_kv_buffers[self._buffer_index_by_layer[layer_id]],
            self.kv_buffer,
            self._host_layer_by_controller[layer_id],
            host_indices,
            device_indices,
            units_per_page=self.page_size,
            copy_layer_from_host=_copy_layer_from_host,
            chunk_pages=self._load_chunk_pages,
            arange=self._arange,
        )

    def pagewise_load_ok(self, io_backend) -> bool:
        return io_backend == "direct" and self.layout == NVFP4_HOST_LAYOUT

    def load_to_device_layers_pagewise(
        self, device_pool, host_indices, device_indices, layer_ids, *, is_draft=False
    ):
        """load_to_device_per_layer for several layers: one copy entry per page per
        run of consecutive host layers, then the same per-layer decode."""
        ids = [l for l in layer_ids if is_draft or l in self._target_layer_indices]
        if not ids or host_indices.numel() == 0:
            return
        units = self.page_size
        host_pages = host_indices[::units] // units
        buf = self.kv_buffer
        layer_bytes = buf.stride(1) * buf.element_size()
        row_bytes = layer_bytes // units
        host_layers = [self._host_layer_by_controller[l] for l in ids]
        for first, nseg, positions in layer_runs(host_layers):
            step = chunk_pages((nseg + 1) * layer_bytes)
            for start in range(0, host_pages.numel(), step):
                pages = host_pages[start : start + step]
                n = pages.numel()
                d = device_indices[start * units : (start + n) * units]
                stage = torch.empty(
                    (n, nseg, units, row_bytes), dtype=torch.uint8, device=d.device
                )
                copy_page_runs_to_stage(buf, pages, first, nseg, stage)
                fused = getattr(self._codec, "_fused", None)
                strided = (
                    os.environ.get("SGLANG_HICACHE_PAGEWISE_STRIDED_DECODE", "0") == "1"
                    and fused is not None
                    and hasattr(fused, "decode_paged_rows")
                )
                for k, pos in enumerate(positions):
                    dst = self.device_kv_buffers[self._buffer_index_by_layer[ids[pos]]]
                    if strided:
                        # Decode straight from the page-major stage: no reorder copy.
                        fused.decode_paged_rows(
                            stage[:, k],
                            d,
                            dst,
                            self._codec.global_scale,
                            dim=self._codec.dim,
                            page_size=units,
                        )
                    else:
                        self._codec.decode_rows(
                            stage[:, k].reshape(n * units, row_bytes), d, dst
                        )
                del (
                    stage
                )  # free before the next chunk's stage, so the peak stays one stage


class MLATokenToKVPoolDeviceNVFP4Host(MLATokenToKVPoolHost):
    """Device NVFP4 MLA rows (DSANVFP4TokenToKVPool: TensorRT-LLM's row, 368 or 360 B stride) kept on
    the host as 324 B rows: the same bytes minus the RoPE residual (28,500 B per token, as before).
    Write-back gathers the device rows into the stage in host form (residual and pad dropped);
    load-back writes the staged host rows to the device with the residual zeroed (an E4M3 0 scale
    contributes exactly 0). A byte shuffle in the existing staging step, one kernel per staged chunk
    each way: no dequantization, no re-quantization. The global scale is the device pool's fixed one."""

    _ROW_NOTE = "RoPE residual dropped on write-back, zeroed on load"

    def _supported_row_strides(self) -> tuple:
        from sglang.kernels.ops.attention.dsa import nvfp4_mla_row360_layout as row360

        return row360.SUPPORTED_ROW_STRIDES

    def _host_row_bytes(self, device_stride: int) -> int:
        from sglang.kernels.ops.attention.dsa import nvfp4_mla_row360_layout as row360

        return row360.HOST_ROW_BYTES

    def __init__(
        self,
        buffer_info,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        *,
        override_kv_cache_dim: int | None = None,
        layer_shard_enabled: bool = False,
        dcp_size: int = 1,
        **kwargs,
    ):

        device_stride = buffer_info.kv_cache_dim
        if (
            not is_cuda()
            or layout != NVFP4_HOST_LAYOUT
            or buffer_info.dtype != torch.uint8
            or device_stride not in self._supported_row_strides()
            or override_kv_cache_dim not in (None, device_stride)
            or layer_shard_enabled
            or dcp_size != 1
        ):
            raise NotImplementedError(
                f"The {type(self).__name__} host pool supports device rows of "
                f"{self._supported_row_strides()} B on CUDA "
                f"with the {NVFP4_HOST_LAYOUT} layout, without layer sharding or DCP; "
                f"got layout={layout!r}, row={device_stride} x {buffer_info.dtype}"
            )
        self._device_row_stride = device_stride
        super().__init__(
            buffer_info,
            host_to_device_ratio,
            host_size,
            page_size,
            layout,
            override_kv_cache_dim=self._host_row_bytes(device_stride),
            layer_shard_enabled=layer_shard_enabled,
            dcp_size=dcp_size,
            **kwargs,
        )
        if not self._is_dummy:
            # Host layer h <-> device buffer h (target layers, then drafts): the stage kernels index this table.
            assert all(
                self._buffer_index_by_layer[layer] == host_layer
                for layer, host_layer in self._host_layer_by_controller.items()
            )
            register_splits(self.kv_buffer)
            self._device_layer_ptrs = torch.tensor(
                [buf.data_ptr() for buf in self.device_kv_buffers],
                dtype=torch.int64,
                device=self._transfer_device,
            )
        logger.info(
            "HiCache host KV: device NVFP4 rows (%d B stride) kept as %d B host rows "
            "(%s), %d layers, %d tokens.",
            device_stride,
            self.kv_cache_dim,
            self._ROW_NOTE,
            self.layer_num,
            self.size,
        )

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        return host_indices, _upload_indices(device_indices, self._transfer_device)

    def pagewise_load_ok(self, io_backend) -> bool:
        return (
            io_backend == "direct"
            and self.layout == NVFP4_HOST_LAYOUT
            and not self._is_dummy
            and self.device_rows_packed
            and not self._layer_shard_enabled
            and self.dcp_size == 1
            and len(self.device_kv_buffers) == self.layer_num
        )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        """Gather every layer of each page from the device in host form, copy whole pages."""
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360 import pack_layers

        _require_direct_io(io_backend)
        if host_indices.numel() == 0:
            return
        units = self.page_size
        row = self.kv_cache_dim
        host_pages = host_indices[::units] // units
        step = chunk_pages(self.layer_num * units * row)
        for start in range(0, host_pages.numel(), step):
            pages = host_pages[start : start + step]
            n = pages.numel()
            d = device_indices[start * units : (start + n) * units]
            stage = torch.empty(
                (n, self.layer_num, units, row), dtype=torch.uint8, device=d.device
            )
            pack_layers(self._device_layer_ptrs, d, stage, self._device_row_stride)
            copy_stage_to_host_pages(stage, self.kv_buffer, pages)
            del stage

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        _require_direct_io(io_backend)
        self.load_to_device_layers_pagewise(
            device_pool, host_indices, device_indices, [layer_id], is_draft=is_draft
        )

    def load_to_device_layers_pagewise(
        self, device_pool, host_indices, device_indices, layer_ids, *, is_draft=False
    ):
        """One copy entry per page per run of consecutive host layers into the stage, then one
        kernel writes the run's layers to the device rows."""
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360 import unpack_layers

        ids = [l for l in layer_ids if is_draft or l in self._target_layer_indices]
        if not ids or host_indices.numel() == 0:
            return
        units = self.page_size
        row = self.kv_cache_dim
        host_pages = host_indices[::units] // units
        host_layers = [self._host_layer_by_controller[l] for l in ids]
        for first, nseg, _ in layer_runs(host_layers):
            step = chunk_pages(nseg * units * row)
            for start in range(0, host_pages.numel(), step):
                pages = host_pages[start : start + step]
                n = pages.numel()
                d = device_indices[start * units : (start + n) * units]
                stage = torch.empty(
                    (n, nseg, units, row), dtype=torch.uint8, device=d.device
                )
                copy_page_runs_to_stage(self.kv_buffer, pages, first, nseg, stage)
                unpack_layers(
                    stage, self._device_layer_ptrs, d, first, self._device_row_stride
                )
                del (
                    stage
                )  # free before the next chunk's stage, so the peak stays one stage


_HR_SHADOW = os.environ.get("SGLANG_NVFP4_HOST_ROUNDTRIP_SHADOW", "0") == "1"


def _row_hash(rows: torch.Tensor) -> torch.Tensor:
    """[..., nbytes] uint8 (nbytes % 8 == 0) -> [..., 2] int64: wrapping sum and position-weighted sum of the int64 words."""
    words = rows.contiguous().view(torch.int64)
    weights = torch.arange(
        1, 2 * words.shape[-1], 2, dtype=torch.int64, device=words.device
    )
    return torch.stack((words.sum(-1), (words * weights).sum(-1)), -1)


class MLATokenToKVPoolDeviceNVFP4FullRowHost(MLATokenToKVPoolDeviceNVFP4Host):
    """SGLANG_NVFP4_HOST_FULL_ROW=1 (lead 11-24): the host and L3 keep the FULL device row (360 / 368 B: data, RoPE
    residual, every E4M3 scale, pad), so a token's numerics never depend on eviction. Same page-wise L2 route and stage
    layout as the 324 B class; the device side is one copy kernel per staged chunk each way (nvfp4_mla_fullrow_stage,
    same layer-pointer table), no byte shuffle. Host tokens scale by 324 / stride on the KV part.
    SGLANG_NVFP4_HOST_ROUNDTRIP_SHADOW=1 (micro only): a device hash per (host page, layer) at write-back, compared with
    the device rows just written at load-back; never changes the bytes moved."""

    _ROW_NOTE = "full row, no residual drop"

    def _host_row_bytes(self, device_stride: int) -> int:
        return device_stride

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hr_on = _HR_SHADOW and not self._is_dummy
        self._hr_hash = self._hr_seen = None
        self._hr_stats = {"calls": 0, "bad": 0, "pages": 0, "unseen": 0, "cmp": 0}

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        """Gather whole device rows of every layer of each page into the stage, copy whole pages."""
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_fullrow_stage import (
            copy_layers_to_stage,
        )

        _require_direct_io(io_backend)
        if host_indices.numel() == 0:
            return
        units = self.page_size
        row = self.kv_cache_dim
        host_pages = host_indices[::units] // units
        step = chunk_pages(self.layer_num * units * row)
        for start in range(0, host_pages.numel(), step):
            pages = host_pages[start : start + step]
            n = pages.numel()
            d = device_indices[start * units : (start + n) * units]
            stage = torch.empty(
                (n, self.layer_num, units, row), dtype=torch.uint8, device=d.device
            )
            copy_layers_to_stage(
                self._device_layer_ptrs, d, stage, self._device_row_stride
            )
            if self._hr_on:
                self._hr_record(stage, pages)
            copy_stage_to_host_pages(stage, self.kv_buffer, pages)
            del stage

    def load_to_device_layers_pagewise(
        self, device_pool, host_indices, device_indices, layer_ids, *, is_draft=False
    ):
        """One copy entry per page per run of consecutive host layers into the stage, then one kernel writes the
        run's whole rows to the device."""
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_fullrow_stage import (
            copy_layers_from_stage,
        )

        ids = [l for l in layer_ids if is_draft or l in self._target_layer_indices]
        if not ids or host_indices.numel() == 0:
            return
        units = self.page_size
        row = self.kv_cache_dim
        host_pages = host_indices[::units] // units
        host_layers = [self._host_layer_by_controller[l] for l in ids]
        for first, nseg, _ in layer_runs(host_layers):
            step = chunk_pages(nseg * units * row)
            for start in range(0, host_pages.numel(), step):
                pages = host_pages[start : start + step]
                n = pages.numel()
                d = device_indices[start * units : (start + n) * units]
                stage = torch.empty(
                    (n, nseg, units, row), dtype=torch.uint8, device=d.device
                )
                copy_page_runs_to_stage(self.kv_buffer, pages, first, nseg, stage)
                copy_layers_from_stage(
                    stage, self._device_layer_ptrs, d, first, self._device_row_stride
                )
                if self._hr_on:
                    self._hr_check(pages, d, first, nseg)
                del (
                    stage
                )  # free before the next chunk's stage, so the peak stays one stage

    def free(self, indices: torch.Tensor) -> int:
        if self._hr_on and self._hr_seen is not None and indices.numel():
            try:  # a freed host page may be refilled from L3: its write-back hash no longer applies
                pages = torch.unique(indices.cpu() // self.page_size)
                self._hr_seen[pages.to(self._hr_seen.device)] = False
            except Exception as e:  # shadow only: never take the rank down
                self._hr_fail(e)
        return super().free(indices)

    # ---- SGLANG_NVFP4_HOST_ROUNDTRIP_SHADOW (micro only) ----
    def _hr_fail(self, e) -> None:
        self._hr_on = False
        logger.warning("[nvfp4_host shadow] disabled after an error: %r", e)

    def _hr_tables(self, device):
        if self._hr_hash is None:
            self._hr_hash = torch.zeros(
                (self.page_num, self.layer_num, 2), dtype=torch.int64, device=device
            )
            self._hr_seen = torch.zeros(
                (self.page_num, self.layer_num), dtype=torch.bool, device=device
            )
        return self._hr_hash, self._hr_seen

    def _hr_record(self, stage, pages) -> None:
        try:
            table, seen = self._hr_tables(stage.device)
            n = stage.shape[0]
            p = pages.to(stage.device, non_blocking=True)
            table[p] = _row_hash(stage.view(n, stage.shape[1], -1))
            seen[p] = True
        except Exception as e:
            self._hr_fail(e)

    def _hr_check(self, pages, d, first, nseg) -> None:
        try:
            table, seen = self._hr_tables(d.device)
            from sglang.kernels.ops.attention.dsa.nvfp4_mla_fullrow_stage import (
                copy_layers_to_stage,
            )

            n = pages.numel()
            units, row = self.page_size, self.kv_cache_dim
            back = torch.empty(
                (n, self.layer_num, units, row), dtype=torch.uint8, device=d.device
            )
            copy_layers_to_stage(
                self._device_layer_ptrs, d, back, self._device_row_stride
            )
            got = _row_hash(back[:, first : first + nseg].reshape(n, nseg, -1))
            p = pages.to(d.device, non_blocking=True)
            want, ok_rows = (
                table[p, first : first + nseg],
                seen[p, first : first + nseg],
            )
            bad_pages = int((((got != want).any(-1)) & ok_rows).any(-1).sum())
            unseen = int((~ok_rows).all(-1).sum())
            st = self._hr_stats
            st["calls"] += 1
            st["bad"] += bad_pages
            st["pages"] += n
            st["unseen"] += unseen
            st["cmp"] += n - unseen  # pages with at least one layer compared
            if bad_pages or st["calls"] % 50 == 1:
                d_ = torch.distributed
                rank = (
                    d_.get_rank() if d_.is_available() and d_.is_initialized() else -1
                )
                logger.info(
                    "[nvfp4_host shadow] rank=%d t=%.3f pages=%d calls=%d bad=%d equal=%s unseen=%d cmp=%d layers=%d+%d",
                    rank,
                    __import__("time").time(),
                    n,
                    st["calls"],
                    st["bad"],
                    bad_pages == 0,
                    unseen,
                    st["cmp"],
                    first,
                    nseg,
                )
        except Exception as e:
            self._hr_fail(e)


def record_storage_format_tag(latent_scale: str | None = None) -> str:
    """L3 key tag of P's 352 B record pages: names the record format and the SGLANG_MLA_LATENT_SCALE setting the
    records were written under, so a row-format P (no tag) or a differently scaled P never reads them."""
    mode = (
        os.environ.get("SGLANG_MLA_LATENT_SCALE", "off")
        if latent_scale is None
        else latent_scale
    )
    mode = mode.strip()
    if mode not in ("off", "auto"):
        try:
            mode = repr(float(mode))
        except ValueError:
            pass  # the weight loader rejects it; keep the raw text distinct
    return f"rec-fp8rope352-ls{mode}"


class MLATokenToKVPoolDeviceRecordHost(MLATokenToKVPoolDeviceNVFP4FullRowHost):
    """SGLANG_DSA_P_RECORDS=1: the device pool holds 352 B nvfp4.fp8rope records ([slots, 1, 352] uint8 per layer);
    the host and L3 keep the same 352 B per token-layer, raw. Device <-> stage is the full-row copy kernel at the record
    width (nvfp4_mla_fullrow_stage, record module), stage <-> host the page-wise L2 route: no packing, no dequant.
    L3 keys carry record_storage_format_tag()."""

    _ROW_NOTE = "nvfp4.fp8rope records, raw"

    def _supported_row_strides(self) -> tuple:
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_fullrow_stage import (
            RECORD_ROW_BYTES,
        )

        return (RECORD_ROW_BYTES,)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.storage_format_tag = record_storage_format_tag()
        logger.info(
            "HiCache host KV: P records, L3 key tag %r.", self.storage_format_tag
        )


class DSAIndexerPoolNVFP4Host(DSAIndexerPoolHost):
    """DSA index-key pages ([FP8 keys | FP32 scales], 132 B per token) kept as
    [NVFP4 keys | FP32 scales] (76 B per token)."""

    def __init__(
        self,
        buffer_info: IndexKeyBufferInfo,
        *,
        transfer_page_size: int,
        layer_sharded: bool = False,
        **kwargs,
    ):
        if (
            buffer_info.key_layout is not IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES
            or buffer_info.compress_ratio != 1
            or buffer_info.kernel_page_size not in (None, buffer_info.page_size)
            or transfer_page_size != buffer_info.page_size
            or layer_sharded
        ):
            raise NotImplementedError(
                "--hicache-host-kv-dtype nvfp4 index keys need FP8 keys with scales "
                "on whole KV pages (index_kpool=1), without DCP or layer sharding"
            )
        self._index_device = buffer_info.buffers[0].device
        self._codec = IndexKeyPageCodec(
            page_size=buffer_info.page_size,
            head_dim=_PAGED_INDEX_KEY_HEAD_DIM,
            device=self._index_device,
        )
        if buffer_info.kernel_page_bytes != self._codec.device_page_bytes:
            raise ValueError(
                f"DSA index page of {buffer_info.kernel_page_bytes} B "
                f"is not FP8 keys plus FP32 scales ({self._codec.device_page_bytes} B)"
            )
        super().__init__(
            buffer_info,
            transfer_page_size=transfer_page_size,
            layer_sharded=layer_sharded,
            **kwargs,
        )
        if self._is_dummy:
            return
        self._backup_chunk_pages = scratch_chunk_pages(
            self.layer_num * self._codec.host_page_bytes
            + self._codec.encode_scratch_bytes
        )
        self._load_chunk_pages = scratch_chunk_pages(self._codec.decode_scratch_bytes)
        self._arange = torch.arange(
            max(self._load_chunk_pages, self._backup_chunk_pages)
        )
        logger.info(
            "HiCache host DSA index keys stored as NVFP4, codec: %s. %d B per "
            "page-layer instead of %d; write-back %d pages, load %d pages per step.",
            self._codec.backend,
            self._codec.host_page_bytes,
            self._codec.device_page_bytes,
            self._backup_chunk_pages,
            self._load_chunk_pages,
        )

    def pagewise_load_ok(self, io_backend) -> bool:
        return False  # encoded host pages: the page-wise path copies raw bytes only

    def _initialize_host_buffers(self):
        # Host pages hold the encoded page, not the device page.
        self.indexer_page_stride_size = self._codec.host_page_bytes
        super()._initialize_host_buffers()

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        return host_indices, _upload_indices(device_indices, self._index_device)

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        _require_direct_io(io_backend)
        host_pages, device_pages = self._get_indexer_page_indices(
            host_indices, device_indices
        )
        backup_all_layers(
            self._codec,
            self.packed_device_index_buffers,
            self.index_k_with_scale_buffer,
            host_pages,
            device_pages,
            units_per_page=1,
            copy_pages_to_host=_copy_pages_to_host,
            chunk_pages=self._backup_chunk_pages,
            arange=self._arange,
        )

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        if not is_draft and not self._is_device_layer_owned(device_pool, layer_id):
            return
        _require_direct_io(io_backend)
        host_layer_id = (
            self._draft_host_layer(layer_id)
            if is_draft
            else self._host_layer_index(layer_id)
        )
        host_pages, device_pages = self._get_indexer_page_indices(
            host_indices, device_indices
        )
        load_one_layer(
            self._codec,
            self.packed_device_index_buffers[host_layer_id],
            self.index_k_with_scale_buffer,
            host_layer_id,
            host_pages,
            device_pages,
            units_per_page=1,
            copy_layer_from_host=_copy_layer_from_host,
            chunk_pages=self._load_chunk_pages,
            arange=self._arange,
        )
