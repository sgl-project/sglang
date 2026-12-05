"""DFlash V2 worker with the ROCm (gfx950) fast paths.

Same algorithm as DFlashWorkerV2; overrides its platform hooks with HIP
kernels (packed draft argmax, fused draft-KV store, verify argmax and the
post-verify bookkeeping kernels) and replays the post-verify draft-KV append
from a captured graph.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.runtime_context import get_parallel, mamba_track_grid
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

logger = logging.getLogger(__name__)


class DFlashWorkerV2ROCm(DFlashWorkerV2):
    _packed_draft_argmax = True
    # Publish the new seq lens (the event the scheduler host-waits on) before
    # the mamba-state commit so the commit overlaps the scheduler's host work.
    _publish_before_mamba_commit = True

    def _init_tail_graph_state(self) -> None:
        self._tail_graph_on = bool(
            self.lilicorr is None and not get_parallel().attn_dp_enabled
        )
        # Drafts without a compact window (e.g. K3.1) capture tail graphs
        # eagerly at startup so no rank ever captures lazily mid-serve.
        self._tail_graph_eager_capture = bool(
            self._tail_graph_on and not self.use_compact_draft_cache
        )
        self._tail_graph_states: dict = {}
        # bs -> signature captured at startup (eager capture only).
        self._tail_graph_captured_bs: dict = {}
        self._tail_graph_replays = 0
        self._tail_graph_pool = None
        self._tail_graph_commit_buf: Optional[torch.Tensor] = None

    @staticmethod
    def _tail_graph_sig(
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple:
        return (
            target_hidden.data_ptr(),
            tuple(target_hidden.shape),
            tuple(target_hidden.stride()),
            target_hidden.dtype,
            cache_loc.data_ptr(),
            cache_loc_2d.data_ptr(),
            tuple(cache_loc_2d.shape),
            positions.data_ptr(),
            positions.dtype,
            cache_loc.dtype,
            cache_loc_2d.dtype,
        )

    def _tail_graph_eager_bucket_sizes(self, capture_bs, max_tokens: int) -> list[int]:
        block_size = int(self.block_size)
        if block_size <= 0 or max_tokens <= 0:
            return []
        return sorted(
            {
                int(b)
                for b in (capture_bs or ())
                if 0 < int(b) <= 64 and int(b) * block_size <= max_tokens
            }
        )

    def _setup_tail_graphs(self, decode_graphs_on: bool) -> None:
        # The final decode-graph decision, including the low-memory fallback.
        self._tail_graph_on = self._tail_graph_on and decode_graphs_on
        self._tail_graph_eager_capture = (
            self._tail_graph_eager_capture and decode_graphs_on
        )
        if self._tail_graph_eager_capture:
            self._capture_tail_graphs()

    def _capture_tail_graphs(self) -> None:
        if not self._tail_graph_eager_capture:
            return
        if getattr(self, "draft_kv_ring", None) is not None:
            return
        draft_runner_ids = getattr(self.draft_model_runner, "runner_ids", None)
        if getattr(draft_runner_ids, "is_translating", False):
            return
        target_runner = getattr(
            self.target_worker.model_runner, "decode_cuda_graph_runner", None
        )
        buffers = getattr(target_runner, "buffers", None)
        aux_buf = getattr(buffers, "aux_hidden_states", None)
        if aux_buf is None or not aux_buf.is_cuda or aux_buf.dim() != 2:
            return
        bss = self._tail_graph_eager_bucket_sizes(
            getattr(target_runner, "capture_bs", None), int(aux_buf.shape[0])
        )
        if not bss:
            return

        from sglang.srt.distributed.parallel_state import graph_capture
        from sglang.srt.model_executor.runner_utils.pool import (
            get_or_create_global_graph_capture_stream,
        )

        # Size the static block buffers up front so serving up to target max_bs
        # does not reallocate them and invalidate the captured addresses.
        buf_cap = max(max(bss), int(getattr(target_runner, "max_bs", 0)))
        self._ensure_draft_block_buffers(buf_cap)
        self._draft_verify_out_cache_loc_buf[:buf_cap].zero_()
        self._draft_block_positions_buf[:buf_cap].zero_()
        if self._tail_graph_commit_buf is None:
            self._tail_graph_commit_buf = torch.zeros(
                (64,), dtype=torch.int32, device=aux_buf.device
            )
        if self._tail_graph_pool is None:
            self._tail_graph_pool = torch.cuda.graph_pool_handle()

        block_size = int(self.block_size)
        tp_group = get_parallel().tp_group
        stream = get_or_create_global_graph_capture_stream()
        captured = []
        with graph_capture(stream=stream) as ctx:
            for bs in reversed(bss):
                target_hidden = aux_buf[: bs * block_size]
                cache_loc_2d = self._draft_verify_out_cache_loc_buf[:bs]
                cache_loc = cache_loc_2d.reshape(-1)
                positions = self._draft_block_positions_buf[:bs].reshape(-1)
                commit_static = self._tail_graph_commit_buf[:bs]
                commit_static.zero_()
                sig = self._tail_graph_sig(
                    target_hidden, cache_loc, cache_loc_2d, positions
                )
                # A capture error propagates (no per-rank fallback) and fails
                # startup on every rank instead of desynchronizing the barriers.
                for _ in range(2):
                    torch.cuda.synchronize()
                    if tp_group is not None:
                        tp_group.barrier()
                    self._append_target_hidden_to_draft_kv_by_loc(
                        target_hidden=target_hidden,
                        cache_loc=cache_loc,
                        cache_loc_2d=cache_loc_2d,
                        positions=positions,
                        commit_lens=commit_static,
                    )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, pool=self._tail_graph_pool, stream=ctx.stream
                ):
                    self._append_target_hidden_to_draft_kv_by_loc(
                        target_hidden=target_hidden,
                        cache_loc=cache_loc,
                        cache_loc_2d=cache_loc_2d,
                        positions=positions,
                        commit_lens=commit_static,
                    )
                self._tail_graph_states[sig] = {"warm": 0, "graph": graph}
                self._tail_graph_captured_bs[bs] = sig
                captured.append(bs)
        torch.cuda.synchronize()
        if captured and getattr(self, "_target_tp_rank", get_parallel().tp_rank) == 0:
            logger.info("Captured draft-KV tail graphs for bs=%s", sorted(captured))

    def _build_prep_graph(self):
        from sglang.srt.hardware_backend.gpu.speculative.dflash_prep_graph import (
            DFlashPrepGraph,
        )

        return DFlashPrepGraph.maybe_build(self)

    def _replay_tail_graph(self, **kwargs) -> bool:
        return self._tail_graph_on and self._tail_graph_run(**kwargs)

    def _tail_graph_run(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
        bs: int,
    ) -> bool:
        """Replay the post-verify draft-KV
        materialization (fc projection + per-layer K-norm/RoPE/KV-proj/
        prefix-valid KV write, ~26 launches) as one CUDA graph per batch size.

        Every input lives at a stable address for a given batch size (the
        shared target aux-hidden output, the static draft-block cache-loc /
        position buffers) except ``commit_lens`` (rotating accept buffers),
        which is staged into a static buffer. Drafts without a compact window
        capture eagerly at startup and never capture lazily mid-serve; drafts
        with a compact window capture lazily after a few eager steps with an
        unchanged input signature. Any uncaptured or changed signature runs
        eager. Returns False when the caller must run the eager path."""
        if (
            commit_lens is None
            or cache_loc_2d is None
            or target_hidden.dim() != 2
            or not target_hidden.is_cuda
            or bs <= 0
            or bs > 64
        ):
            return False
        sig = self._tail_graph_sig(target_hidden, cache_loc, cache_loc_2d, positions)
        eager_only = getattr(self, "_tail_graph_eager_capture", False)
        st = self._tail_graph_states.get(sig)
        if st is None:
            if eager_only:
                if bs in self._tail_graph_captured_bs:
                    raise RuntimeError(
                        f"DFlash tail graph for bs={bs} was captured at startup, "
                        "but this step's inputs moved (a static buffer was "
                        "reallocated); the captured graph would never replay."
                    )
                return False
            # One graph per input signature (normally one per batch size);
            # bounded so a flapping signature cannot recapture forever.
            if len(self._tail_graph_states) >= 64:
                return False
            st = {"warm": 0, "graph": None}
            self._tail_graph_states[sig] = st
        if self._tail_graph_commit_buf is None:
            self._tail_graph_commit_buf = torch.zeros(
                (64,), dtype=torch.int32, device=target_hidden.device
            )
        commit_static = self._tail_graph_commit_buf[:bs]
        if st["graph"] is None:
            if eager_only:
                return False
            st["warm"] += 1
            if st["warm"] <= 3:
                return False
            if self._tail_graph_pool is None:
                self._tail_graph_pool = torch.cuda.graph_pool_handle()
            commit_static.copy_(commit_lens)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(
                graph, pool=self._tail_graph_pool, capture_error_mode="thread_local"
            ):
                self._append_target_hidden_to_draft_kv_by_loc(
                    target_hidden=target_hidden,
                    cache_loc=cache_loc,
                    cache_loc_2d=cache_loc_2d,
                    positions=positions,
                    commit_lens=commit_static,
                )
            st["graph"] = graph
            if get_parallel().tp_rank == 0:
                logger.info("Captured draft-KV tail bs=%d", bs)
            graph.replay()
            self._tail_graph_replays += 1
            return True
        commit_static.copy_(commit_lens)
        st["graph"].replay()
        self._tail_graph_replays += 1
        return True

    def _kv_fuse_store(self, attn, k, v, positions, cache_loc_2d, commit_lens) -> bool:
        """k-norm straight from the strided K
        slice (same AITER kernel, no .contiguous() copy) + one fused bf16-exact
        RoPE / prefix-valid KV write. Returns False (did nothing) if ineligible."""
        from sglang.srt.layers import layernorm as _ln

        rope = getattr(attn, "rotary_emb", None)
        pool = self.draft_model_runner.token_to_kv_pool
        hd = int(attn.head_dim)
        norm = attn.k_norm
        if not (
            getattr(_ln, "_use_aiter", False)
            and getattr(norm, "_forward_method", None) is not None
            and getattr(norm._forward_method, "__func__", None)
            is _ln.RMSNorm.forward_aiter
            and not getattr(norm, "_fused_pad_kernel", None)
            and norm.weight.dtype == torch.bfloat16
            and int(attn.num_kv_heads) == 1
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and k.dim() == 2
            and k.shape[1] == hd
            # the fused kernel's tile is tl.arange(0, hd // 2)
            and hd % 2 == 0
            and (hd // 2) & (hd // 2 - 1) == 0
            and k.stride(1) == 1
            and v.stride(1) == 1
            and rope is not None
            and getattr(rope, "use_fallback_kernel", False)
            and getattr(rope, "is_neox_style", False)
            and int(getattr(rope, "rotary_dim", -1)) == hd
            and int(getattr(rope, "head_size", -1)) == hd
            and hasattr(rope, "cos_sin_cache_as")
            and getattr(pool, "store_dtype", None) == torch.bfloat16
            and getattr(pool, "dtype", None) == torch.bfloat16
            and not getattr(pool, "use_hnd", False)
        ):
            return False
        from sglang.kernels.ops.speculative.k3_dflash_kv_store import (
            rope_store_prefix_valid,
        )

        if getattr(_ln, "is_batch_invariant_mode_enabled", lambda: False)():
            return False
        k_normed = _ln.rms_norm(k, norm.weight.data, norm.variance_epsilon)
        rope.cos_sin_cache = rope.cos_sin_cache.to(k.device)
        cos_sin = rope.cos_sin_cache_as(torch.bfloat16)
        layer_id = attn.attn.layer_id
        rope_store_prefix_valid(
            k_normed.view(-1, 1, hd),
            v.view(-1, 1, hd),
            positions,
            cos_sin,
            cache_loc_2d,
            commit_lens,
            pool.k_buffer[layer_id - pool.start_layer],
            pool.v_buffer[layer_id - pool.start_layer],
        )
        return True

    def _mamba_commit_steps(
        self,
        *,
        batch: ScheduleBatch,
        commit_lens: torch.Tensor,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not commit_lens.is_cuda:
            return super()._mamba_commit_steps(
                batch=batch,
                commit_lens=commit_lens,
                seq_lens_pre_verify=seq_lens_pre_verify,
                seq_lens_post_verify=seq_lens_post_verify,
            )
        from sglang.kernels.ops.speculative.k3_dflash_post import (
            mamba_track_steps,
        )

        has_track = batch.mamba_track_indices is not None
        last_correct_step_indices, mamba_steps_to_track = mamba_track_steps(
            commit_lens,
            seq_lens_pre_verify,
            seq_lens_post_verify,
            (mamba_track_grid(batch.tree_cache.page_size) if has_track else 1),
            has_track,
        )
        return last_correct_step_indices, mamba_steps_to_track

    def _verify_argmax(self, next_token_logits: torch.Tensor) -> torch.Tensor:
        if (
            next_token_logits.is_cuda
            and next_token_logits.dtype == torch.float32
            and next_token_logits.dim() == 2
            and next_token_logits.stride(1) == 1
        ):
            from sglang.kernels.ops.speculative.k3_dflash_post import (
                verify_argmax,
            )

            return verify_argmax(next_token_logits)
        return super()._verify_argmax(next_token_logits)

    def _compact_draft_prefix_lens(
        self, prefix_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if prefix_lens.is_cuda and self._use_triton_compact_rebuild:
            from sglang.kernels.ops.speculative.k3_dflash_post import (
                compact_draft_lens,
            )

            return compact_draft_lens(
                prefix_lens,
                int(self.draft_window_size),
                max(self._draft_compact_page_size, 1),
            )
        return super()._compact_draft_prefix_lens(prefix_lens)
