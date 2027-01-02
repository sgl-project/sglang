"""Scheduler-side staging of DeepSeek-V4.1 engram rows from the shared host table.

Without ATS the forward's gather of random host rows is slow (_sorted_host_reads).
The scheduler knows an extend batch's tokens before its forward, so it hashes them
on the CPU, gathers each layer's rows into pinned memory, and copies them to the GPU
on a side stream while the previous forward runs; the layer only dequantizes them.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.engram import (
    Engram,
    EngramEmbedding,
    EngramHasher,
)
from sglang.srt.model_executor.encoder_swa_replay import replay_len
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

# Per engram layer: device table rows (fp8, or packed MXFP4), device e8m0 scales,
# and the event of their copy.
StagedRows = list[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]]

_GATHER_THREADS = max(1, int(os.environ.get("SGLANG_ENGRAM_STAGE_THREADS", "16")))
_RING_SLOTS = 3


class _DeferredStagedLayer:
    """Future-like wrapper for async engram staging; resolved right before dequant_staged."""

    __slots__ = ("_fut", "_val")

    def __init__(self, fut):
        self._fut = fut
        self._val = None

    def resolve(self):
        if self._val is None:
            self._val = self._fut.result()
            self._fut = None
        return self._val


class EngramRowStager:
    def __init__(
        self,
        hasher: EngramHasher,
        embeds: list[EngramEmbedding],
        device: torch.device,
    ):
        self.hasher = hasher
        # fp8 and e8m0 have no CPU index_select; the gather moves bytes.
        self.tables = [
            (e.weight.data.view(torch.uint8), e.scale.data.view(torch.uint8))
            for e in embeds
        ]
        self.device = device
        self.pool = ThreadPoolExecutor(_GATHER_THREADS)
        # The schedule stream waits on the running forward (the WAR barrier), so
        # copies there would not overlap it; each layer waits on its copy's event.
        self.copy_stream = torch.cuda.Stream(device)
        self._use_ringbuf = os.environ.get("SGLANG_OPT_ENGRAM_STAGE_RINGBUF") == "1"
        self._use_async_all = os.environ.get("SGLANG_OPT_ENGRAM_STAGE_ASYNC_ALL") == "1"
        self._use_async_l14 = (
            self._use_async_all
            or os.environ.get("SGLANG_OPT_ENGRAM_STAGE_ASYNC_L14") == "1"
        )
        self._slot_idx = 0
        self._ring: dict[
            tuple[int, int, int],
            tuple[Optional[torch.Tensor], Optional[torch.cuda.Event]],
        ] = {}
        self._bg_pool = None
        self._bg_copy_stream = None
        self._bg_pool_l0 = None
        if self._use_async_l14:
            self._bg_copy_stream = torch.cuda.Stream(device)
            dev_idx = (
                device.index
                if isinstance(device, torch.device) and device.index is not None
                else torch.cuda.current_device()
            )
            self._bg_pool = ThreadPoolExecutor(
                max_workers=1,
                initializer=torch.cuda.set_device,
                initargs=(dev_idx,),
            )
            if self._use_async_all:
                self._bg_pool_l0 = ThreadPoolExecutor(
                    max_workers=1,
                    initializer=torch.cuda.set_device,
                    initargs=(dev_idx,),
                )

    def _get_ring_buf(
        self,
        layer: int,
        is_scale: int,
        slot: int,
        nrows: int,
        width: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (layer, is_scale, slot)
        buf, ev = self._ring.get(key, (None, None))
        if ev is not None:
            ev.synchronize()
        if (
            buf is None
            or buf.shape[0] < nrows
            or buf.shape[1] != width
            or buf.dtype != dtype
        ):
            cap = max(nrows, int(buf.shape[0] * 1.25) if buf is not None else nrows)
            buf = torch.empty((cap, width), dtype=dtype, pin_memory=True)
            self._ring[key] = (buf, None)
        return buf[:nrows]

    def _stage_one_layer(
        self,
        layer: int,
        weight: torch.Tensor,
        scale: torch.Tensor,
        layer_ids: torch.Tensor,
        slot: int,
    ):
        if self._use_ringbuf:
            w_out = self._get_ring_buf(
                layer, 0, slot, layer_ids.numel(), weight.shape[1], weight.dtype
            )
            s_out = self._get_ring_buf(
                layer, 1, slot, layer_ids.numel(), scale.shape[1], scale.dtype
            )
            rows_cpu = self._gather_into(weight, layer_ids, w_out)
            scales_cpu = self._gather_into(scale, layer_ids, s_out)
        else:
            rows_cpu = self._gather(weight, layer_ids)
            scales_cpu = self._gather(scale, layer_ids)
        cstream = (
            self._bg_copy_stream
            if (layer > 0 and self._bg_copy_stream is not None)
            else self.copy_stream
        )
        with torch.cuda.stream(cstream):
            rows = rows_cpu.to(self.device, non_blocking=True)
            scales = scales_cpu.to(self.device, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
        if self._use_ringbuf:
            self._ring[(layer, 0, slot)] = (self._ring[(layer, 0, slot)][0], copied)
            self._ring[(layer, 1, slot)] = (self._ring[(layer, 1, slot)][0], copied)
        return (rows, scales, copied)

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, hasher: EngramHasher, device: torch.device
    ) -> Optional[EngramRowStager]:
        """A stager when every engram table is shared_host_table_without_ats."""
        if not envs.SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING.get():
            return None
        engrams = sorted(
            (m for m in model.modules() if isinstance(m, Engram)),
            key=lambda m: m.layer_hash_index,
        )
        embeds = [m.embed for m in engrams]
        if (
            not embeds
            # Prefill CP hashes the whole prompt and keeps this rank's rows.
            or get_parallel().attn_cp_size > 1
            or not all(e.shared_host_table_without_ats for e in embeds)
        ):
            return None
        for e in embeds:
            e.enable_scheduler_staging()
        return cls(hasher, embeds, device)

    def stage(self, batch: ScheduleBatch) -> Optional[StagedRows]:
        """Stage every engram layer's rows for an extend batch, None to leave the
        lookup to the forward."""
        if not batch.forward_mode.is_extend_without_speculative():
            return None
        debug = envs.SGLANG_DEBUG_ENGRAM_STAGING.get()
        t0 = time.perf_counter() if debug else 0.0
        windows = self._windows(batch)
        if windows is None:
            return None
        slot = self._slot_idx
        self._slot_idx = (self._slot_idx + 1) % _RING_SLOTS
        if self._use_async_all and self._bg_pool_l0 is not None:
            def _hash_and_stage_l0(win, s_idx):
                ids_loc, _ = self.hasher.hash_windows(*win)
                l0_res = self._stage_one_layer(
                    0,
                    self.tables[0][0],
                    self.tables[0][1],
                    ids_loc[:, 0].reshape(-1),
                    s_idx,
                )
                return ids_loc, l0_res

            f_l0 = self._bg_pool_l0.submit(_hash_and_stage_l0, windows, slot)

            def _resolve_l0():
                return f_l0.result()[1]

            class _FnDeferred:
                __slots__ = ("_fn", "_val")

                def __init__(self, fn):
                    self._fn = fn
                    self._val = None

                def resolve(self):
                    if self._val is None:
                        self._val = self._fn()
                        self._fn = None
                    return self._val

            staged = [_FnDeferred(_resolve_l0)]
            for layer in range(1, len(self.tables)):
                w_l, s_l = self.tables[layer]

                def _stage_later(lyr=layer, wl=w_l, sl=s_l, s_idx=slot, f0=f_l0):
                    ids_loc = f0.result()[0]
                    return self._stage_one_layer(
                        lyr, wl, sl, ids_loc[:, lyr].reshape(-1), s_idx
                    )

                staged.append(
                    _DeferredStagedLayer(self._bg_pool.submit(_stage_later))
                )
            return staged

        ids, _ = self.hasher.hash_windows(*windows)
        if debug:
            t1 = time.perf_counter()
            staged = self._stage_ids(ids, slot)
            logger.info(
                "engram staging: %d tokens, hash %.1f ms, gather + copy issue %.1f ms",
                ids.shape[0],
                (t1 - t0) * 1e3,
                (time.perf_counter() - t1) * 1e3,
            )
            return staged
        return self._stage_ids(ids, slot)

    def _stage_ids(self, ids: torch.Tensor, slot: int = 0) -> StagedRows:
        staged = []
        for layer, (weight, scale) in enumerate(self.tables):
            layer_ids = ids[:, layer].reshape(-1)
            if self._bg_pool is not None and layer > 0:
                fut = self._bg_pool.submit(
                    self._stage_one_layer, layer, weight, scale, layer_ids, slot
                )
                staged.append(_DeferredStagedLayer(fut))
            else:
                staged.append(
                    self._stage_one_layer(layer, weight, scale, layer_ids, slot)
                )
        return staged

    def _windows(
        self, batch: ScheduleBatch
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The host twin of the windows EngramHasher builds on the device: tokens
        [T, n], column s the s-th predecessor, and blocked [T, n], the look-back
        past the sequence start. None unless every extend token is on the host."""
        max_ngram_size = self.hasher.max_ngram_size
        lookback = max_ngram_size - 1
        tokens, positions = [], []
        # The forward's rows: an encoder SWA replay hit extends from its replay
        # start (fold_encoder_swa_replay).
        resets = batch.encoder_swa_reset or []
        replay = [replay_len(p) if r else 0 for r, p in zip(resets, batch.prefix_lens)]
        replay += [0] * (len(batch.reqs) - len(replay))
        for req, prefix, extend, head in zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens, replay, strict=True
        ):
            start, length = prefix - head, extend + head
            fill_ids = req.full_untruncated_fill_ids
            if start + length > len(fill_ids):
                # A decode row's newest token can still be on the device.
                return None
            if length == 0:
                continue
            lo = max(0, start - lookback)
            seg = np.asarray(fill_ids[lo : start + length], dtype=np.int64)
            seg = np.concatenate([np.zeros(lookback - (start - lo), np.int64), seg])
            tokens.append(
                np.lib.stride_tricks.sliding_window_view(seg, max_ngram_size)[:, ::-1]
            )
            positions.append(np.arange(start, start + length))
        if not tokens:
            return None
        positions = torch.from_numpy(np.concatenate(positions))
        blocked = positions.unsqueeze(-1) < torch.arange(max_ngram_size)
        return torch.from_numpy(np.concatenate(tokens)), blocked

    def _gather_into(
        self, table: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        n = ids.numel()
        if n == 0:
            return out
        step = max(1, -(-n // _GATHER_THREADS))
        if step >= n:
            torch.index_select(table, 0, ids, out=out)
            return out
        chunks = [
            self.pool.submit(
                torch.index_select, table, 0, ids[i : i + step], out=out[i : i + step]
            )
            for i in range(0, n, step)
        ]
        for chunk in chunks:
            chunk.result()
        return out

    def _gather(self, table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            (ids.numel(), table.shape[1]), dtype=table.dtype, pin_memory=True
        )
        return self._gather_into(table, ids, out)
