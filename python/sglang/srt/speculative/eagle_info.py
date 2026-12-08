import logging
from dataclasses import dataclass, field, fields
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Optional, Tuple

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind, WindowRead
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType

logger = logging.getLogger(__name__)


@dataclass
class EagleVerifyInput(SpecInput):
    draft_token: torch.Tensor
    # Keep this dataclass argument required despite SpecInput's None default;
    # otherwise the required positions field would follow a defaulted field.
    custom_mask: torch.Tensor = field()
    positions: torch.Tensor
    retrieve_index: torch.Tensor
    retrieve_next_token: torch.Tensor
    retrieve_next_sibling: torch.Tensor
    retrieve_cum_len: torch.Tensor
    spec_steps: int
    topk: int
    draft_token_num: int
    capture_hidden_mode: CaptureHiddenMode
    seq_lens_sum: int
    seq_lens_cpu: torch.Tensor
    # Stacked per-step draft proposal distribution q, shape (bs, num_steps,
    # vocab); only set under rejection sampling. Consumed by the verify kernel.
    draft_probs: torch.Tensor = None
    prepared_out_cache_loc: Optional[torch.Tensor] = None
    prepared_mrope_positions: Optional[torch.Tensor] = None
    # The iteration's plan when the draft planned the verify window
    # (`prepared_out_cache_loc`); verify and draft extend take it.
    iteration_ids: Optional[IterationIds] = None

    # Shape info for padding
    num_tokens_per_req: int = -1  # -1 auto-fills from draft_token_num.

    def __post_init__(self):
        super().__init__(SpecInputType.EAGLE_VERIFY)
        if self.num_tokens_per_req < 0:
            self.num_tokens_per_req = self.draft_token_num
        self.num_tokens_for_logprob_per_req = self.draft_token_num

    @property
    def max_tree_depth(self) -> int:
        """Longest root-to-leaf chain of the verify tree, incl. the root;
        bounds the accept_index row width. EAGLE trees are depth-bounded by
        the draft loop. Algorithms with other tree shapes override this."""
        return self.spec_steps + 1

    @property
    def tree_topk(self) -> int:
        """Branching factor passed to the tree-verify kernels; -1 means an
        irregular tree (no fixed per-level branching)."""
        return self.topk

    @classmethod
    def create_idle_input(
        cls, topk: int, spec_steps: int, num_verify_tokens: int, device: str
    ):
        return cls(
            draft_token=torch.empty((0,), dtype=torch.long, device=device),
            custom_mask=torch.full((0,), True, dtype=torch.bool, device=device),
            positions=torch.empty((0,), dtype=torch.int64, device=device),
            retrieve_index=torch.full(
                (0, num_verify_tokens), -1, dtype=torch.long, device=device
            ),
            retrieve_next_token=torch.full(
                (0, num_verify_tokens), -1, dtype=torch.long, device=device
            ),
            retrieve_next_sibling=torch.full(
                (0, num_verify_tokens), -1, dtype=torch.long, device=device
            ),
            retrieve_cum_len=None,
            topk=topk,
            draft_token_num=num_verify_tokens,
            spec_steps=spec_steps,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=0,
            seq_lens_cpu=torch.empty((0,), dtype=torch.int64),
        )

    def generate_attn_arg_prefill(
        self,
        *,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        runner_ids: RunnerIds,
        plan: IterationIds,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        window: Optional[WindowRead] = None,
    ):
        """CSR verify args. ``paged_kernel_lens`` excludes the verify tokens and
        is widened here; the `RunnerIds` packs the read ids straight into
        ``kv_indices``. Under a ``window`` read, the mask carries the window."""
        device = req_pool_indices.device
        batch_size = req_pool_indices.numel()
        qo_indptr = torch.arange(
            0,
            (1 + batch_size) * self.draft_token_num,
            step=self.draft_token_num,
            dtype=torch.int32,
            device=device,
        )
        cum_kv_seq_len = torch.zeros(
            (batch_size + 1,), dtype=torch.int32, device=device
        )

        paged_kernel_lens = paged_kernel_lens + self.draft_token_num
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        total_tokens = paged_kernel_lens_sum + self.draft_token_num * batch_size
        kv_indices = torch.empty(total_tokens, dtype=torch.int32, device=device)
        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=paged_kernel_lens,
            indptr=cum_kv_seq_len,
            out=kv_indices,
            kind=kind,
            kv_start_idx=None if window is None else window.start,
            # The runner_ids tiles the gather over token blocks, sized from
            # the length sum (an upper bound on the longest live row) while
            # it is still a host int.
            num_token_blocks=None,
            kv_lens_sum=paged_kernel_lens_sum,
        )
        mask_numel = (
            paged_kernel_lens_sum * self.draft_token_num
            + (self.draft_token_num**2) * batch_size
        )
        if self.custom_mask.numel() < mask_numel:
            # FIXME(attn): temporary fix for custom mask padding with cuda graph
            self.custom_mask = torch.cat(
                [
                    self.custom_mask,
                    torch.full(
                        (mask_numel - self.custom_mask.numel(),),
                        True,
                        dtype=torch.bool,
                        device=device,
                    ),
                ],
                dim=0,
            )

        if window is not None:
            return (
                kv_indices,
                cum_kv_seq_len,
                qo_indptr,
                window.tree_mask(
                    self.custom_mask,
                    width=self.draft_token_num,
                    read_lens_sum=paged_kernel_lens_sum,
                ),
            )
        return kv_indices, cum_kv_seq_len, qo_indptr, self.custom_mask


@dataclass
class EagleDraftInput(SpecInput):
    # For idle stubs use `create_idle_input`, not the bare ctor: `filter_batch`
    # / `merge_batch` slice / cat `topk_p` / `topk_index` / `hidden_states` /
    # `bonus_tokens` unconditionally.

    PP_RELAY_PREFIX: ClassVar[str] = "draft_"
    _PP_NON_RELAY_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            # Rebound from next_token_ids on every stage.
            "bonus_tokens",
            # Only consumed by last-stage rejection-sampling verify; relaying
            # (bs, vocab_size) FP32 has no non-last PP consumer and triggers
            # post-KV-profiling lazy allocation of FutureMap.draft_probs_buf.
            "draft_probs",
            # Stage-local KV and overlap slot tensors.
            "kv_indptr",
            "kv_indices",
            "window_kv_indptr",
            "window_kv_indices",
            "future_indices",
            # Non-tensor metadata (reconstructed explicitly or defaulted).
            "capture_hidden_mode",
            "num_tokens_per_req",
            "num_tokens_for_logprob_per_req",
            "future_dsa_topk_indices_available",
            "cuda_graph_compatible",
        }
    )

    # shape: (b, topk)
    topk_p: torch.Tensor = None
    topk_index: torch.Tensor = None
    # Draft proposal q from draft-extend, only set under rejection sampling:
    # (b, vocab) single-layer; (b, num_steps, vocab) multi-layer chain.
    draft_probs: torch.Tensor = None
    # shape: (b, hidden_size) - one hidden per req, consumed by `draft` forward.
    # None when the spec algorithm's draft doesn't read hidden_states
    # (e.g., STANDALONE — vanilla LLM draft).
    hidden_states: Optional[torch.Tensor] = None
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.FULL

    # Survives across draft steps: spec_info is shared by reference across the
    # per-step forwards (each runs on a copied ForwardBatch, dropping writebacks).
    dsa_topk_indices: Optional[torch.Tensor] = None

    # Per-req bonus token (the "+1" target prediction at end of each accept
    # chain); the worker copies it here post-extend for next iter's draft.
    bonus_tokens: torch.Tensor = None

    # shape: (b + 1,)
    kv_indptr: torch.Tensor = None
    kv_indices: torch.Tensor = None
    # The window-clipped counterpart of the pair above, for the draft's
    # sliding-window layers; None on a pool with no window side.
    window_kv_indptr: torch.Tensor = None
    window_kv_indices: torch.Tensor = None

    num_tokens_per_req: int = -1
    num_tokens_for_logprob_per_req: int = -1

    # V2 overlap worker only: req_pool_indices used as buf slot keys.
    future_indices: Optional[torch.Tensor] = None
    future_dsa_topk_indices_available: bool = False

    # False when this input is missing model-required state for graph replay.
    # DP attention synchronizes the bit across ranks before the worker runs.
    cuda_graph_compatible: bool = True

    def __post_init__(self):
        super().__init__(SpecInputType.EAGLE_DRAFT)

    @classmethod
    def pp_relay_field_names(cls) -> Tuple[str, ...]:
        """Dataclass field names eligible for PP ring tensor relay."""
        return tuple(
            f.name
            for f in fields(cls)
            if f.init and f.name not in cls._PP_NON_RELAY_FIELDS
        )

    def to_pp_tensor_dict(self) -> Dict[str, torch.Tensor]:
        """Serialize populated relayable tensor fields for PP ring transfer."""
        prefix = self.PP_RELAY_PREFIX
        tensors: Dict[str, torch.Tensor] = {}
        for name in self.pp_relay_field_names():
            val = getattr(self, name)
            if isinstance(val, torch.Tensor):
                tensors[f"{prefix}{name}"] = val.contiguous()
        return tensors

    @classmethod
    def from_pp_tensor_dict(
        cls,
        tensors: Mapping[str, Any],
        *,
        bonus_tokens: torch.Tensor,
    ) -> Optional["EagleDraftInput"]:
        """Reconstruct a draft input from PP ring tensors without mutating ``tensors``."""
        prefix = cls.PP_RELAY_PREFIX
        relayed: Dict[str, torch.Tensor] = {}
        for name in cls.pp_relay_field_names():
            key = f"{prefix}{name}"
            if key in tensors and isinstance(tensors[key], torch.Tensor):
                relayed[name] = tensors[key]
        if not relayed:
            return None
        return cls(
            **relayed,
            bonus_tokens=bonus_tokens,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )

    def pad_batch(
        self,
        pad_tensor_to_size: Callable[..., torch.Tensor],
        batch_size: int,
    ) -> None:
        if self.draft_probs is not None:
            self.draft_probs = pad_tensor_to_size(self.draft_probs, batch_size)

    @classmethod
    def create_idle_input(
        cls,
        device: torch.device,
        hidden_size: Optional[int],
        dtype: Optional[torch.dtype],
        topk: int,
        capture_hidden_mode: CaptureHiddenMode,
        vocab_size: int = 0,
    ):
        return cls(
            bonus_tokens=torch.empty((0,), device=device, dtype=torch.int32),
            hidden_states=(
                torch.empty((0, hidden_size), device=device, dtype=dtype)
                if hidden_size is not None
                else None
            ),
            topk_p=torch.empty((0, topk), device=device, dtype=torch.float32),
            topk_index=torch.empty((0, topk), device=device, dtype=torch.int64),
            draft_probs=(
                torch.empty((0, vocab_size), device=device, dtype=torch.float32)
                if get_spec().speculative_use_rejection_sampling
                else None
            ),
            capture_hidden_mode=capture_hidden_mode,
        )

    def filter_batch(
        self,
        new_indices: torch.Tensor,
        new_indices_cpu: Optional[List[int]] = None,
    ):
        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]
            return

        self.topk_p = self.topk_p[new_indices]
        self.topk_index = self.topk_index[new_indices]
        if self.draft_probs is not None:
            self.draft_probs = self.draft_probs[new_indices]
        if self.hidden_states is not None:
            self.hidden_states = self.hidden_states[new_indices]
        self.bonus_tokens = self.bonus_tokens[new_indices]
        if self.dsa_topk_indices is not None:
            self.dsa_topk_indices = self.dsa_topk_indices[new_indices]

    def merge_batch(self, spec_info: "EagleDraftInput"):
        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self_was_empty = len(self.future_indices) == 0
            spec_info_is_empty = len(spec_info.future_indices) == 0
            if self_was_empty:
                self.cuda_graph_compatible = spec_info.cuda_graph_compatible
                self.future_dsa_topk_indices_available = (
                    spec_info.future_dsa_topk_indices_available
                )
            elif not spec_info_is_empty:
                self.cuda_graph_compatible = (
                    self.cuda_graph_compatible and spec_info.cuda_graph_compatible
                )
                self.future_dsa_topk_indices_available = (
                    self.future_dsa_topk_indices_available
                    and spec_info.future_dsa_topk_indices_available
                )
            self.future_indices = torch.cat(
                [self.future_indices, spec_info.future_indices]
            )
            return

        # Detect idle stub by `topk_index` length (idle inputs have
        # shape[0] == 0 across all fields). Don't use `hidden_states is None`:
        # for STANDALONE all non-idle inputs also have None hidden_states.
        if len(self.topk_index) == 0:
            self.cuda_graph_compatible = spec_info.cuda_graph_compatible
            self.hidden_states = spec_info.hidden_states
            self.bonus_tokens = spec_info.bonus_tokens
            self.topk_p = spec_info.topk_p
            self.topk_index = spec_info.topk_index
            self.draft_probs = spec_info.draft_probs
            self.dsa_topk_indices = spec_info.dsa_topk_indices
            return
        if len(spec_info.topk_index) == 0:
            return
        self.cuda_graph_compatible = (
            self.cuda_graph_compatible and spec_info.cuda_graph_compatible
        )
        if self.hidden_states is not None and spec_info.hidden_states is not None:
            self.hidden_states = torch.cat(
                [self.hidden_states, spec_info.hidden_states], axis=0
            )
        self.bonus_tokens = torch.cat(
            [self.bonus_tokens, spec_info.bonus_tokens], axis=0
        )
        self.topk_p = torch.cat([self.topk_p, spec_info.topk_p])
        self.topk_index = torch.cat([self.topk_index, spec_info.topk_index])
        if self.dsa_topk_indices is not None and spec_info.dsa_topk_indices is not None:
            self.dsa_topk_indices = torch.cat(
                [self.dsa_topk_indices, spec_info.dsa_topk_indices]
            )
        else:
            self.dsa_topk_indices = None
        if self.draft_probs is not None and spec_info.draft_probs is not None:
            self.draft_probs = torch.cat([self.draft_probs, spec_info.draft_probs])


@dataclass
class EagleDraftExtendInput(SpecInput):
    """Inputs to the draft-extend forward (the fill-draft-kvcache pass after
    target prefill / verify).

    Installed on `batch.spec_info` by the worker's `_draft_extend_for_*`
    (and synthetically by draft-extend cuda-graph capture), then replaced
    with a fresh `EagleDraftInput` for the next iter's draft.
    """

    # Target-model hidden states for the draft-extend forward; None when the
    # draft doesn't read hidden_states (e.g., STANDALONE). Shape: decode
    # (bs * num_draft_tokens, hidden), prefill (extend_num_tokens, hidden).
    hidden_states: Optional[torch.Tensor] = None

    # Per-req accept counts. `num_accept_tokens = num_correct_drafts + 1`.
    # Both kept for cuda-graph buffer indexing.
    num_correct_drafts: torch.Tensor = None
    num_accept_tokens: torch.Tensor = None
    num_front_tokens: int = 0
    # CPU view, read by attention backends during the extend forward.
    num_accept_tokens_cpu: List[int] = None

    # Per-req batch-state slices for the draft-extend forward:
    #   - input_ids:        accept tokens flat over surviving reqs
    #   - seq_lens / _cpu:  per-req sequence length (post-accept)
    #   - req_pool_indices: per-req kv-pool slot
    input_ids: torch.Tensor = None
    seq_lens: torch.Tensor = None
    seq_lens_cpu: torch.Tensor = None
    req_pool_indices: torch.Tensor = None

    #   - positions: shape `[total_accepted]`.
    #   - bonus_tokens: shape `[bs]`; read post-extend to populate next iter's
    #     `EagleDraftInput.bonus_tokens`.
    positions: Optional[torch.Tensor] = None
    bonus_tokens: Optional[torch.Tensor] = None

    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.LAST
    num_tokens_per_req: int = -1
    num_tokens_for_logprob_per_req: int = 1

    dsa_seed_topk_capture: Optional[torch.Tensor] = None
    dsa_seed_topk_select: Optional[torch.Tensor] = None

    # Only write the draft KV cache; the forward returns no logits or hidden states.
    kv_only: bool = False

    # Flat per-req index of each request's last accepted window row
    # (i * window + front + num_correct_drafts[i]). When set, the logits
    # processor runs lm_head and LAST hidden capture only on these rows; FULL
    # hidden capture remains unpruned.
    select_index: Optional[torch.Tensor] = None

    # None for draft-extend's idle batch; attention backends fall back to
    # rebuilding plain metadata from seq_lens when this is None.
    kv_indptr: torch.Tensor = None

    def __post_init__(self):
        super().__init__(SpecInputType.EAGLE_DRAFT_EXTEND)

    def pad_batch(
        self,
        pad_tensor_to_size: Callable[..., torch.Tensor],
        batch_size: int,
    ) -> None:
        if self.num_correct_drafts is not None:
            self.num_correct_drafts = pad_tensor_to_size(
                self.num_correct_drafts, batch_size
            )
            self.num_accept_tokens = pad_tensor_to_size(
                self.num_accept_tokens, batch_size
            )

    @classmethod
    def create_idle_input(
        cls,
        device: torch.device,
        hidden_size: Optional[int],
        dtype: Optional[torch.dtype],
        capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.LAST,
    ) -> "EagleDraftExtendInput":
        return cls(
            hidden_states=(
                torch.empty((0, hidden_size), device=device, dtype=dtype)
                if hidden_size is not None
                else None
            ),
            num_correct_drafts=torch.empty((0,), device=device, dtype=torch.int32),
            num_accept_tokens=torch.empty((0,), device=device, dtype=torch.int32),
            num_accept_tokens_cpu=[],
            input_ids=torch.empty((0,), device=device, dtype=torch.long),
            seq_lens=torch.empty((0,), device=device, dtype=torch.int64),
            seq_lens_cpu=torch.empty((0,), dtype=torch.int64),
            req_pool_indices=torch.empty((0,), device=device, dtype=torch.int64),
            capture_hidden_mode=capture_hidden_mode,
        )

    def generate_attn_arg_prefill(
        self,
        *,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: Optional[int],
        runner_ids: RunnerIds,
        plan: IterationIds,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        window: Optional[WindowRead] = None,
    ):
        """Draft-extend CSR args. ``paged_kernel_lens`` already includes the
        draft-extend window; a ``window`` read starts each row at its window's
        first token, else at column 0. The queries are consecutive positions,
        so the kernel's causal window masks them exactly."""
        device = req_pool_indices.device
        bs = self.num_correct_drafts.numel()
        # Constant num_tokens_per_req qo layout (required for cuda-graph capture).
        qo_indptr = torch.arange(
            0,
            (bs + 1) * self.num_tokens_per_req,
            step=self.num_tokens_per_req,
            dtype=torch.int32,
            device=device,
        )
        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        # Captured while the length sum is still a host int (None -> the
        # `RunnerIds` sizes from its table width).
        host_kv_lens_sum = paged_kernel_lens_sum

        if paged_kernel_lens_sum is None:
            paged_kernel_lens_sum = cum_kv_seq_len[-1]

        kv_indices = torch.empty(
            paged_kernel_lens_sum, dtype=torch.int32, device=device
        )

        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=paged_kernel_lens,
            indptr=cum_kv_seq_len,
            out=kv_indices,
            kv_start_idx=None if window is None else window.start,
            kind=kind,
            num_token_blocks=None,
            kv_lens_sum=host_kv_lens_sum,
        )
        return kv_indices, cum_kv_seq_len, qo_indptr, None
