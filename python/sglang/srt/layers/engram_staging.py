"""Scheduler-side staging of DeepSeek-V4.1 engram rows from the shared host table.

Without ATS the forward's gather of random host rows is slow (_sorted_host_reads).
The scheduler knows an extend batch's tokens before its forward, so it hashes them
on the CPU, gathers each layer's rows into pinned memory, and copies them to the GPU
on a side stream while the previous forward runs; the layer only dequantizes them.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.engram import Engram, EngramHasher
from sglang.srt.model_executor.encoder_swa_replay import replay_len
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

# Per engram layer: device table rows (fp8, or packed MXFP4), device e8m0 scales,
# and the event of their copy.
StagedRows = dict[int, tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]]

_GATHER_THREADS = 16


class EngramRowStager:
    def __init__(
        self,
        hasher: EngramHasher,
        engrams: list[Engram],
        device: torch.device,
    ):
        self.hasher = hasher
        # fp8 and e8m0 have no CPU index_select; the gather moves bytes.
        self.tables = {
            m.layer_hash_index: (
                m.embed.weight.data.view(torch.uint8),
                m.embed.scale.data.view(torch.uint8),
            )
            for m in engrams
        }
        self.device = device
        self.pool = ThreadPoolExecutor(_GATHER_THREADS)
        # The schedule stream waits on the running forward (the WAR barrier), so
        # copies there would not overlap it; each layer waits on its copy's event.
        self.copy_stream = torch.cuda.Stream(device)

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
        return cls(hasher, engrams, device)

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
        ids, _ = self.hasher.hash_windows(*windows)
        if debug:
            t1 = time.perf_counter()
            staged = self._stage_ids(ids)
            logger.info(
                "engram staging: %d tokens, hash %.1f ms, gather + copy issue %.1f ms",
                ids.shape[0],
                (t1 - t0) * 1e3,
                (time.perf_counter() - t1) * 1e3,
            )
            return staged
        return self._stage_ids(ids)

    def _stage_ids(self, ids: torch.Tensor) -> StagedRows:
        staged = {}
        for layer, (weight, scale) in self.tables.items():
            layer_ids = ids[:, layer].reshape(-1)
            rows = self._gather(weight, layer_ids)
            scales = self._gather(scale, layer_ids)
            with torch.cuda.stream(self.copy_stream):
                rows = rows.to(self.device, non_blocking=True)
                scales = scales.to(self.device, non_blocking=True)
                copied = torch.cuda.Event()
                copied.record()
            staged[layer] = (rows, scales, copied)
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

    def _gather(self, table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            (ids.numel(), table.shape[1]), dtype=table.dtype, pin_memory=True
        )
        step = -(-ids.numel() // _GATHER_THREADS)
        chunks = [
            self.pool.submit(
                torch.index_select, table, 0, ids[i : i + step], out=out[i : i + step]
            )
            for i in range(0, ids.numel(), step)
        ]
        for chunk in chunks:
            chunk.result()
        return out
