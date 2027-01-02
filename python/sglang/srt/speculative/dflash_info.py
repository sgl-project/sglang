from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind, WindowRead
from sglang.srt.mem_cache.kv.alloc.iteration_ids import Cols, IterationIds
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.utils import is_npu

if TYPE_CHECKING:
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

_is_npu = is_npu()


@dataclass
class DFlashVerifyInput(SpecInput):
    """Inputs for a target-model verify forward in DFlash.

    The verify forward is run with `ForwardMode.TARGET_VERIFY` so that the target
    model returns logits for all tokens in the block, enabling accept-length
    computation.
    """

    draft_token: torch.Tensor
    positions: torch.Tensor
    draft_token_num: int
    # Kept for compatibility with attention backends that gate tree metadata by `topk > 1`.
    # DFLASH verify is linear (non-tree), so this is always 1.
    topk: int = 1
    # Custom attention "allow mask" for TARGET_VERIFY in backends that require it.
    # Semantics follow SGLang speculative conventions: True means the (q, k) pair is allowed.
    custom_mask: torch.Tensor | None = None
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.FULL

    # Shape info for padding (e.g., DP attention / CUDA graph).
    num_tokens_per_req: int = -1

    # Seed for ForwardBatch.ragged_verify_layout (handed over in
    # prepare_for_verify); set at construction, never reassigned after.
    ragged_verify_layout: Optional[RaggedVerifyLayout] = None
    # [bs], set with a layout padded to a graph tier: the verify tokens each row
    # reads from its request. The rest of the row reads the padding sink.
    ragged_read_lens: Optional[torch.Tensor] = None
    # Committed/live lengths before the verify caller temporarily expands
    # batch.seq_lens_cpu to the target-attention KV lengths.
    live_seq_lens_cpu: Optional[torch.Tensor] = None
    # Conservative request-lifetime bound for candidate graph dispatch.
    candidate_max_seq_len_upper_bound: Optional[int] = None
    # The iteration's plan when the caller planned the verify window, and the
    # part of it this verify writes (`IterationIds.write_ids`).
    iteration_ids: Optional[IterationIds] = None
    iteration_cols: Optional[Cols] = None
    # The caller already rebuilt this verify's mamba track indices
    # (prepare_mamba_track_for_verify) before the draft, to stage them early.
    mamba_track_prepared: bool = False

    # The draft sees up to this many prefix tokens plus the full bidirectional
    # block. Target verification still uses the full prefix.
    draft_context_window_size: Optional[int] = None

    def __post_init__(self):
        window = self.draft_context_window_size
        if window is not None and (type(window) is not int or window <= 0):
            raise ValueError("DSpark swa_window_size must be a positive integer")
        super().__init__(spec_input_type=SpecInputType.DFLASH_VERIFY)
        if self.num_tokens_per_req == -1:
            self.num_tokens_per_req = int(self.draft_token_num)
        self.num_tokens_for_logprob_per_req = int(self.draft_token_num)

    def prepare_for_verify(
        self,
        batch: ScheduleBatch,
        target_worker: TpModelWorker,
        *,
        defer_metadata_init: bool = False,
    ) -> tuple[ForwardBatch, bool]:
        """Prepare a DFLASH verify forward batch for overlap scheduling.

        The caller computes and stores `batch.out_cache_loc` before this
        method is called. Deferred callers leave attention/graph planning to
        ModelRunner, after DP/EP padding has finalized the runtime shapes.
        """
        from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

        batch.input_ids = self.draft_token
        batch.spec_info = self
        if _is_npu and not batch.forward_mode.is_idle():
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                maybe_build_dsv4_verify_bundle,
            )

            batch.out_cache_loc_dsv4 = maybe_build_dsv4_verify_bundle(
                batch,
                self.draft_token_num,
                live_seq_lens_cpu=self.live_seq_lens_cpu,
            )

        batch.forward_mode = (
            ForwardMode.IDLE
            if batch.forward_mode.is_idle()
            else ForwardMode.TARGET_VERIFY
        )
        if not batch.forward_mode.is_idle():
            # Rebuild mamba track indices (lazy: gather the positions planned
            # by plan_verify_tracking) and clear the stale extend-time mask
            # before init_new snapshots them into the verify ForwardBatch.
            # Same hook eagle/ngram/dspark run before TARGET_VERIFY.
            if not self.mamba_track_prepared:
                prepare_mamba_track_for_verify(batch)
            # Host upper bound of this batch's final KV lengths: bounds the
            # backend's replay page-table copies in mirrorless mode without a
            # D2H sync (mirrors eagle_utils.eagle_prepare_for_verify). Test
            # batches may be bare namespaces without reqs; consumers fall back
            # to full-width when the hint is absent.
            reqs = getattr(batch, "reqs", None)
            if reqs:
                batch.max_seq_len_host = (
                    max((req.seqlen for req in reqs), default=0) + self.draft_token_num
                )
        verify_forward_batch = ForwardBatch.init_new(
            batch,
            target_worker.model_runner,
            capture_hidden_mode=self.capture_hidden_mode,
            return_hidden_states_before_norm=False,
            ragged_verify_layout=self.ragged_verify_layout,
            iteration_ids=self.iteration_ids,
            write_cols=self.iteration_cols,
        )

        can_run_cuda_graph = bool(
            target_worker.model_runner.decode_cuda_graph_runner
            and target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(
                verify_forward_batch
            )
        )
        if _is_npu or defer_metadata_init:
            # DP padding can change the live rows and graph eligibility.
            # ModelRunner owns planning after final batch preparation.
            return verify_forward_batch, can_run_cuda_graph
        elif can_run_cuda_graph:
            target_worker.model_runner.decode_cuda_graph_runner.load_batch(
                verify_forward_batch
            )
        elif not batch.forward_mode.is_idle():
            target_worker.model_runner.attn_backend.init_forward_metadata(
                verify_forward_batch
            )

        return verify_forward_batch, can_run_cuda_graph

    def generate_attn_arg_prefill(
        self,
        *,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        runner_ids: RunnerIds,
        plan: IterationIds,
        kv_indices_buf: Optional[torch.Tensor] = None,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        window: Optional[WindowRead] = None,
    ):
        """CSR verify args. ``paged_kernel_lens`` excludes the verify tokens and
        is widened here; the `RunnerIds` packs the read ids straight into
        ``kv_indices``. Under a ``window`` read, a mask carries the window."""
        device = req_pool_indices.device
        bs = req_pool_indices.numel()

        layout = self.ragged_verify_layout
        kv_start_idx = None if window is None else window.start
        context = self.draft_context_window_size
        if context is not None:
            if layout is not None or self.custom_mask is not None or window is not None:
                raise ValueError(
                    "DSpark draft SWA requires a uniform bidirectional block "
                    "without a custom mask or external KV start offsets"
                )
            # Keep absolute positions and the target model's KV slots.
            # Only the read span changes, including in CUDA graph replays.
            kv_start_idx = (paged_kernel_lens - context).clamp_min(0)
            paged_kernel_lens = paged_kernel_lens.clamp(max=context)
            paged_kernel_lens_sum = min(paged_kernel_lens_sum, bs * context)
        if layout is not None and layout.bs != bs:
            # Graph replay pads the batch to the captured slots; match it.
            layout = layout.padded_to_bucket(padded_bs=bs)

        if layout is None:
            qo_indptr = torch.arange(
                0,
                (bs + 1) * self.draft_token_num,
                step=self.draft_token_num,
                dtype=torch.int32,
                device=device,
            )
            verify_lens = self.draft_token_num
            kv_indices_extra = self.draft_token_num * bs
        else:
            qo_indptr = layout.qo_indptr_device
            verify_lens = layout.verify_lens
            kv_indices_extra = layout.total_verify_tokens

        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        prefix_lens = paged_kernel_lens
        paged_kernel_lens = prefix_lens + verify_lens
        read_lens = (
            paged_kernel_lens
            if self.ragged_read_lens is None
            else prefix_lens + self.ragged_read_lens
        )
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        if kv_indices_buf is not None:
            # Sync-free fast-plan path: write straight into the attention
            # backend's cuda-graph kv_indices buffer (the captured kernels read
            # it), skipping both the fresh allocation and the wrapper plan()'s
            # device-to-device refresh copy.
            kv_indices = kv_indices_buf
        else:
            kv_indices = torch.empty(
                paged_kernel_lens_sum + kv_indices_extra,
                dtype=torch.int32,
                device=device,
            )
            if self.ragged_read_lens is not None:
                # The gather leaves the tier's added tokens, which end the last
                # row or fill the padding rows (one cached token each). Point
                # that tail at the padding sink, id 0.
                kv_indices[-(kv_indices_extra + bs) :] = 0
        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=read_lens,
            indptr=cum_kv_seq_len,
            out=kv_indices,
            kv_start_idx=kv_start_idx,
            kind=kind,
        )
        mask = self.custom_mask
        if mask is not None:
            mask_numel = (
                paged_kernel_lens_sum * self.draft_token_num
                + (self.draft_token_num**2) * bs
            )
            if mask.numel() < mask_numel:
                # FIXME(attn): temporary fix for custom mask padding with cuda graph
                mask = torch.cat(
                    [
                        mask,
                        torch.full(
                            (mask_numel - mask.numel(),),
                            True,
                            dtype=torch.bool,
                            device=device,
                        ),
                    ],
                    dim=0,
                )
                self.custom_mask = mask
            if window is not None:
                # The mask's rows are a uniform block per request.
                assert layout is None, "a ragged verify takes no window read"
                mask = window.tree_mask(
                    mask,
                    width=self.draft_token_num,
                    read_lens_sum=paged_kernel_lens_sum,
                )
        return kv_indices, cum_kv_seq_len, qo_indptr, mask
