"""CUDA graphs for the eager tail of a DFLASH decode round.

After the target verify graph, a stock DFLASH round launches its accept (top-p
renormalization, the sampled chain accept and the commit block) and its KDA /
ReplaySSM commit as ~50 eager kernels, with host-heavy Python around them. Here
each phase replays from a CUDA graph captured per batch size over static
max-size inputs:

- the accept graph, keyed by the accept branch the round takes (greedy, sampled,
  selector q), its sampling flags and the accept output slot. It runs
  `DFlashWorkerV2._accept_block_core` unchanged, so its kernels, RNG draws and
  outputs are those of the eager accept;
- the commit graph, keyed by batch size and the state-slot layout. It runs the
  commit-index kernel and `update_mamba_state_after_mtp_verify` on static copies
  of the verify's state slots. The fold is not idempotent, so it is warmed and
  captured on null rows (slot -1, step -1), which every commit kernel skips.

The verify's vocabulary shards are gathered straight into the accept graph's
static logits, so the graph reads them without a copy. Every other per-round
input reaches its static buffer through one batched copy launch.

The aux append (draft KV) has its own graphs in the worker
(`_append_target_hidden_decode`). A round the graphs cannot serve (a batch past
the decode graphs, a planned ragged verify, a TP-broadcast accept, logits a
sampling stage replaced, a failed capture) runs the eager phases, as before.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

logger = logging.getLogger(__name__)


_SAMPLING_NAMES = ("temperatures", "top_ps", "top_ks", "min_ps")


def _sampling_tensors(info) -> Tuple[Optional[torch.Tensor], ...]:
    return (info.temperatures, info.top_ps, info.top_ks, info.min_ps)


def _with_sampling_tensors(info, tensors: Sequence[Optional[torch.Tensor]]):
    """A shallow copy of ``info`` that reads the given sampling tensors."""
    out = copy.copy(info)
    out.temperatures, out.top_ps, out.top_ks, out.min_ps = tensors
    return out


def copy_into_static(dsts: Sequence[torch.Tensor], srcs: Sequence[torch.Tensor]):
    """Copy each source into its static buffer: one launch for the small ones."""
    pairs = [
        (d, s)
        for d, s in zip(dsts, srcs)
        if not (d.data_ptr() == s.data_ptr() and d.stride() == s.stride())
    ]
    if not pairs:
        return
    small = [(d, s) for d, s in pairs if d.numel() <= 8192]
    large = [(d, s) for d, s in pairs if d.numel() > 8192]
    if len(small) >= 2 and try_small_copy([d for d, _ in small], [s for _, s in small]):
        small = []
    for d, s in small + large:
        d.copy_(s)


def _kda_commit_backend(backend):
    """The backend whose verify commit the commit graph replays, else None.

    The KDA ReplaySSM fold only: the null-row capture relies on its kernels
    skipping slot -1, which the other commits' index writes do not."""
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    if (
        isinstance(backend, HybridLinearAttnBackend)
        and backend.linear_attn_backend.state_pool.replayssm_is_kda
    ):
        return backend
    return None


class _Captured:
    __slots__ = ("graph", "inputs", "outputs")

    def __init__(self, graph, inputs, outputs):
        self.graph = graph
        self.inputs = inputs
        self.outputs = outputs


class DFlashRoundGraphs:
    """Per-batch-size accept and commit graphs of a stock DFLASH decode round."""

    def __init__(self, worker: DFlashWorkerV2, *, max_bs: int, strict: bool = False):
        self.worker = worker
        self.max_bs = int(max_bs)
        # Strict (CI): a failed capture raises instead of quietly running eagerly.
        self.strict = strict
        self.block_size = int(worker.block_size)
        self.device = torch.device(worker.device)
        self.enabled = True
        # The target's backend is fixed for the run; other commits stay eager.
        self._commit_backend = _kda_commit_backend(
            worker.target_worker.model_runner.attn_backend
        )
        self._buffers: Dict[tuple, torch.Tensor] = {}
        self._accept: Dict[tuple, _Captured] = {}
        self._commit: Dict[tuple, _Captured] = {}
        # The accept and commit graphs replay one after the other on the main
        # stream; separate pools keep the accept's outputs (read after the
        # commit replay) out of the commit graph's scratch.
        self._accept_pool = torch.cuda.graph_pool_handle()
        self._commit_pool = torch.cuda.graph_pool_handle()
        self._capture_stream = torch.cuda.Stream(device=self.device)
        self.num_captures = 0

    # ------------------------------------------------------------------ utils
    def _buf(self, name: str, shape: Tuple[int, ...], dtype: torch.dtype):
        key = (name, tuple(shape), dtype)
        buf = self._buffers.get(key)
        if buf is None:
            buf = torch.zeros(shape, dtype=dtype, device=self.device)
            self._buffers[key] = buf
        return buf

    def _static_like(self, name: str, t: torch.Tensor, rows_per_req: int = 1):
        """A static view shaped like ``t`` (rows = batch rows) in a max-size buffer."""
        rows = int(t.shape[0])
        buf = self._buf(name, (self.max_bs * rows_per_req, *t.shape[1:]), t.dtype)
        return buf[:rows]

    def disable(self, what: str, err: BaseException) -> None:
        if self.strict:
            raise RuntimeError(f"DFLASH round graph {what} capture failed") from err
        self.enabled = False
        logger.warning(
            "DFLASH round graphs disabled after a failed %s capture; the round "
            "runs its eager accept and commit from now on: %r",
            what,
            err,
        )

    def _capture(
        self, fn: Callable[[], object], pool, *, warmup: bool
    ) -> Tuple[torch.cuda.CUDAGraph, object]:
        current = torch.cuda.current_stream(self.device)
        stream = self._capture_stream
        stream.wait_stream(current)
        # A graph-pool borrow must stay on the stream that created the borrow
        # pool (the forward stream); the sampled accept borrows when enabled.
        with envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False):
            if warmup:
                with torch.cuda.stream(stream):
                    fn()
                current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, pool=pool, stream=stream, capture_error_mode="thread_local"
            ):
                out = fn()
        current.wait_stream(stream)
        self.num_captures += 1
        return graph, out

    # ----------------------------------------------------------- verify logits
    def static_logits(self, rows: int, width: int) -> torch.Tensor:
        return self._buf(
            "logits", (self.max_bs * self.block_size, width), torch.float32
        )[:rows]

    def gather_verify_logits(self, processor, shard: torch.Tensor) -> torch.Tensor:
        """`LogitsProcessor.finish_deferred_gather`, written into static logits."""
        from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
        from sglang.srt.runtime_context import get_parallel

        rows, shard_width = shard.shape
        if processor.final_logit_softcapping:
            group = get_parallel().tp_group
            world = group.world_size
            width = min(processor.vocab_size, world * shard_width)
            flat = self._buf(
                "gathered",
                (world * self.max_bs * self.block_size * shard_width,),
                shard.dtype,
            )
            gathered = flat[: world * rows * shard_width].view(world, rows, shard_width)
            group.all_gather_into_tensor(gathered.view(-1, shard_width), shard)
            return gathered_softcap_logits(
                gathered,
                processor.final_logit_softcapping,
                self.static_logits(rows, width),
            )
        full = processor.finish_deferred_gather(shard)
        out = self.static_logits(rows, int(full.shape[1]))
        out.copy_(full)
        return out

    # ------------------------------------------------------------------ accept
    def _sampling_key(self, sampling_info, draft_input) -> tuple:
        if sampling_info is None:
            return (None,)
        facts = sampling_info.facts
        return (
            facts.all_greedy,
            facts.need_top_k,
            facts.need_top_p,
            facts.need_min_p,
            sampling_info.sampling_seeds is None,
            draft_input.max_top_k,
            draft_input.uniform_top_k_value,
            tuple(
                None if t is None else (t.dtype, tuple(t.shape[1:]))
                for t in _sampling_tensors(sampling_info)
            ),
        )

    def accept(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: Optional[torch.Tensor],
        sampling_info,
        draft_input,
        prefix_lens: torch.Tensor,
        bs: int,
        target_predict: Optional[torch.Tensor],
    ):
        """Replay (capturing on first use) the round's accept; None: run it eagerly.

        Returns `_accept_block_core`'s tuple. The simulated acceptance, which draws
        a host-side length, stays with the caller."""
        w = self.worker
        if not self.enabled or bs > self.max_bs or bs <= 0:
            return None
        selector = w._selector_sample if target_predict is None else None
        if target_predict is None:
            if next_token_logits is None or next_token_logits.dtype != torch.float32:
                return None
            if next_token_logits.shape[0] != bs * self.block_size:
                return None
            # Only the static logits keep their address across rounds; logits a
            # sampling stage returned in a new tensor accept eagerly.
            static = self.static_logits(*next_token_logits.shape)
            if next_token_logits.data_ptr() != static.data_ptr():
                return None
        slot = w._accept_bonus_buffer_slot
        w._ensure_accept_bonus_buffers(self.max_bs)
        out_bufs = (
            w._num_correct_drafts_buf,
            w._accept_lens_bufs[slot],
            w._bonus_tokens_bufs[slot],
            w._accept_tokens_bufs[slot],
            w._new_seq_lens_bufs[slot],
        )
        kind = (
            "predict"
            if target_predict is not None
            else ("selector" if selector is not None else "logits")
        )
        # Every per-round input reaches the graph through a static buffer, so the
        # key holds layouts only: eager selector paths allocate new tensors.
        names = ["prefix_lens"]
        live = [prefix_lens]
        if target_predict is not None:
            names.append("target_predict")
            live.append(target_predict.reshape(bs, self.block_size))
        if selector is not None:
            names += ["selector.candidate_ids", "selector.q_rows"]
            live += list(selector)
        sampling = None
        if sampling_info is not None:
            sampling = _sampling_tensors(sampling_info)
            for name, t in zip(_SAMPLING_NAMES, sampling):
                if t is not None:
                    names.append(f"sampling.{name}")
                    live.append(t)
        if any(t.shape[0] != bs for t in live):
            return None
        key = (
            bs,
            kind,
            slot,
            candidates.data_ptr(),
            tuple(candidates.stride()),
            None
            if next_token_logits is None
            else (next_token_logits.data_ptr(), tuple(next_token_logits.shape)),
            tuple(t.data_ptr() for t in out_bufs),
            tuple(zip(names, ((t.dtype, tuple(t.shape[1:])) for t in live))),
            self._sampling_key(sampling_info, draft_input),
        )
        if kind == "selector":
            # Sized once for the largest batch: a captured scatter keeps its address.
            gamma, vocab = self.block_size - 1, int(next_token_logits.shape[-1])
            probs = w._draft_probs_buf
            if (
                probs is None
                or probs.shape[0] < self.max_bs
                or probs.shape[1:] != (gamma, vocab)
            ):
                w._draft_probs_buf = torch.zeros(
                    (self.max_bs, gamma, vocab), dtype=torch.float32, device=self.device
                )
            key += (w._draft_probs_buf.data_ptr(),)
        entry = self._accept.get(key)
        if entry is None:
            try:
                entry = self._capture_accept(
                    key=key,
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    sampling=sampling,
                    draft_input=draft_input,
                    names=names,
                    live=live,
                    bs=bs,
                    slot=slot,
                    kind=kind,
                )
            except Exception as e:  # pragma: no cover - device specific
                w._accept_bonus_buffer_slot = slot
                self.disable("accept", e)
                return None
        else:
            copy_into_static(entry.inputs, live)
        entry.graph.replay()
        w._accept_bonus_buffer_slot = (slot + 1) % 2
        return entry.outputs

    def _capture_accept(
        self,
        *,
        key,
        candidates,
        next_token_logits,
        sampling_info,
        sampling: Optional[Tuple[Optional[torch.Tensor], ...]],
        draft_input,
        names: List[str],
        live: List[torch.Tensor],
        bs: int,
        slot: int,
        kind: str,
    ) -> _Captured:
        w = self.worker
        static_bufs = [self._static_like(n, t) for n, t in zip(names, live)]
        copy_into_static(static_bufs, live)
        by_name = dict(zip(names, static_bufs))
        info = None
        if sampling_info is not None:
            info = _with_sampling_tensors(
                sampling_info,
                [
                    None if t is None else by_name[f"sampling.{name}"]
                    for name, t in zip(_SAMPLING_NAMES, sampling)
                ],
            )
        selector_static = None
        if kind == "selector":
            selector_static = (
                by_name["selector.candidate_ids"],
                by_name["selector.q_rows"],
            )
        predict_static = by_name.get("target_predict")
        prefix_static = by_name["prefix_lens"]
        bonus_slot = w._bonus_tokens_bufs[slot][:bs]

        def run():
            w._accept_bonus_buffer_slot = slot
            # The accept reads the selector sample off the worker.
            selector_sample, w._selector_sample = w._selector_sample, selector_static
            try:
                out = list(
                    w._accept_block_core(
                        candidates=candidates,
                        next_token_logits=next_token_logits,
                        sampling_info=info,
                        draft_input=draft_input,
                        prefix_lens=prefix_static,
                        bs=bs,
                        target_predict=predict_static,
                    )
                )
            finally:
                w._selector_sample = selector_sample
            if out[2].data_ptr() != bonus_slot.data_ptr():
                # The sampled accept returns a fresh bonus; the round hands the
                # next draft its slot buffer, as the greedy accept does.
                bonus_slot.copy_(out[2])
                out[2] = bonus_slot
            return tuple(out)

        graph, outputs = self._capture(run, self._accept_pool, warmup=True)
        if outputs[3] is None or outputs[4] is None:
            raise RuntimeError("DFLASH accept graph produced no commit outputs")
        entry = _Captured(graph, tuple(static_bufs), outputs)
        self._accept[key] = entry
        if len(self._accept) <= 64:
            logger.info(
                "DFLASH accept CUDA graph captured bs=%d kind=%s slot=%d (%d accept graphs)",
                bs,
                kind,
                slot,
                len(self._accept),
            )
        return entry

    # ------------------------------------------------------------------ commit
    @property
    def serves_kda_commit(self) -> bool:
        return self._commit_backend is not None

    def stash_pre_verify(self, seq_lens: torch.Tensor) -> torch.Tensor:
        """`seq_lens.clone()` into the commit graph's static prefix lengths."""
        out = self._static_like("commit.pre", seq_lens)
        out.copy_(seq_lens)
        return out

    def kda_commit(
        self,
        *,
        batch,
        seq_lens_pre_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> bool:
        """Replay the KDA / Mamba verify commit; False: the caller runs it eagerly."""
        from sglang.srt.runtime_context import mamba_track_grid

        bs = int(commit_lens.numel())
        if not self.enabled or bs > self.max_bs or bs <= 0:
            return False
        backend = self._commit_backend
        if backend is None:
            return False
        has_track = batch.mamba_track_indices is not None
        slots = backend.forward_state_slots(bs, batch.mamba_track_indices)
        req_pool_indices = batch.req_pool_indices[:bs]
        live = [commit_lens, seq_lens_pre_verify, slots.working[:bs], req_pool_indices]
        if has_track:
            live.append(slots.track[:bs])
        if slots.ring is not None:
            live.append(slots.ring[:bs])
        interval = mamba_track_grid(batch.tree_cache.page_size) if has_track else 1
        key = (
            bs,
            has_track,
            slots.ring is not None,
            interval,
            tuple((t.dtype, tuple(t.shape[1:])) for t in live),
        )
        entry = self._commit.get(key)
        if entry is None:
            # The capture runs on null rows in the static buffers, which may hold
            # this round's inputs (stash_pre_verify): keep them aside.
            live = [t.clone() for t in live]
            try:
                entry = self._capture_commit(
                    key, live, bs, has_track, slots.ring is not None, interval
                )
            except Exception as e:  # pragma: no cover - device specific
                self.disable("KDA commit", e)
                return False
        copy_into_static(entry.inputs, live)
        entry.graph.replay()
        return True

    def _capture_commit(self, key, live, bs, has_track, has_ring, interval):
        from sglang.kernels.ops.speculative.dflash import _prepare_dflash_mamba_commit
        from sglang.srt.layers.attention.mamba.mamba2_metadata import (
            ForwardStateSlots,
        )

        backend = self._commit_backend
        model = self.worker.target_worker.model_runner.model
        names = ["commit.lens", "commit.pre", "commit.working", "commit.rpi"]
        if has_track:
            names.append("commit.track")
        if has_ring:
            names.append("commit.ring")
        static_bufs = [self._static_like(n, t) for n, t in zip(names, live)]
        commit_s, pre_s, working_s, rpi_s = static_bufs[:4]
        rest = static_bufs[4:]
        track_s = rest.pop(0) if has_track else None
        ring_s = rest.pop(0) if has_ring else None
        last = self._buf("commit.last", (self.max_bs,), torch.int64)[:bs]
        steps = self._buf("commit.steps", (self.max_bs,), torch.int64)[:bs]
        # Null rows: every commit kernel skips slot -1 and step -1, and a zero
        # commit length folds nothing, so warm-up and capture write no state.
        commit_s.zero_()
        pre_s.zero_()
        working_s.fill_(-1)
        rpi_s.zero_()
        if track_s is not None:
            track_s.fill_(-1)
        if ring_s is not None:
            ring_s.fill_(-1)

        def run():
            _prepare_dflash_mamba_commit(
                pre_s, commit_s, last, steps, interval, has_track
            )
            backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last,
                mamba_track_indices=track_s,
                mamba_steps_to_track=steps if has_track else None,
                model=model,
                req_pool_indices=rpi_s,
                state_slots=ForwardStateSlots(working_s, track_s, ring_s),
            )

        graph, _ = self._capture(run, self._commit_pool, warmup=True)
        entry = _Captured(graph, tuple(static_bufs), None)
        self._commit[key] = entry
        logger.info(
            "DFLASH KDA commit CUDA graph captured bs=%d track=%s ring=%s",
            bs,
            has_track,
            has_ring,
        )
        return entry
