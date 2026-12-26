"""
LPLBSolver — Linear-Programming Load Balancer for Expert Parallelism.

Encapsulates LP matrix construction (offline, at init/rebalance) and
per-batch solving (online, per MoE layer forward pass).

Design for DP-attention:
    Each EP rank counts its local tokens, then all ranks participate in an
    all-reduce to obtain identical global counts.  Every rank then solves
    the same LP independently, producing the same log2phy_prob — no
    broadcast is needed.  Empty-token ranks contribute zeros in the
    all-reduce so the collective never deadlocks.

    On Ascend NPU, DeepEP exclusively owns the moe_ep group's HCCL
    communication domain.  Running the count all-reduce on that group
    contends with DeepEP and can hang, so callers pass ``allreduce_group``
    (a dedicated process group spanning the same EP ranks) instead.

Usage:
    solver = LPLBSolver(phy2log, log2phy, num_gpus, ep_group)
    log2phy_prob = solver.solve(topk_ids)  # per batch
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.runtime_context import get_resources

logger = logging.getLogger(__name__)

# Global per-layer LPLB solvers


# LP dispatch requires every EP rank to call solver.solve() on every forward
# pass (including empty-topk ranks under DP-attention) — the all-reduce inside
# would otherwise hang. Only the DeepSeek-v2 family and its subclasses route
# empty-rank paths through solver.solve(); other MoE families would deadlock.
_LPLB_SUPPORTED_MODEL_ARCHS: frozenset[str] = frozenset(
    {
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "DeepseekV4ForCausalLM",
        "MistralLarge3ForCausalLM",
        "MistralLarge3ForCausalLMEagle",
        "Glm4MoeLiteForCausalLM",
        "GlmMoeDsaForCausalLM",
    }
)


def assert_lplb_supported_model(architecture: str) -> None:
    if architecture not in _LPLB_SUPPORTED_MODEL_ARCHS:
        supported = ", ".join(sorted(_LPLB_SUPPORTED_MODEL_ARCHS))
        raise NotImplementedError(
            f"{architecture} does not support --ep-dispatch-algorithm lp. "
            f"Validated targets: {supported}. Other MoE families have "
            "empty-token early returns that don't participate in the EP "
            "all-reduce inside LPLBSolver.solve(), which would deadlock "
            "under DP-attention."
        )


def get_global_lplb_solver(layer_id: int) -> Optional[LPLBSolver]:

    return get_resources().lplb_solvers.get(layer_id)


def set_global_lplb_solver(layer_id: int, solver: LPLBSolver):

    get_resources().lplb_solvers[layer_id] = solver


def clear_global_lplb_solvers():

    get_resources().lplb_solvers.clear()


def _count_local_logical_experts(
    topk_ids: torch.Tensor,
    num_logical: int,
    num_token_non_padded: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Backwards-compat alias of the shared torch oracle in
    ``sglang.test.kernels.lplb`` (kept for the registered CPU tests)."""
    from sglang.test.kernels.lplb import count_local_logical_experts_reference

    return count_local_logical_experts_reference(
        topk_ids, num_logical, num_token_non_padded
    )


class LPLBSolver:
    """
    Per-layer LPLB solver.

    At init: pre-computes LP constraint matrices from expert-to-GPU mapping.
    At solve: takes topk_ids, counts tokens, all-reduces, runs LP,
              returns log2phy_prob for probability-based token dispatch.
    """

    def __init__(
        self,
        phy2log: torch.Tensor,
        log2phy: torch.Tensor,
        num_gpus: int,
        ep_group=None,
        logical_to_all_physical_map_num_valid=None,
        allreduce_group=None,
    ):
        """
        Args:
            phy2log: (num_physical_experts,) physical-to-logical expert mapping.
            log2phy: (num_logical_experts, max_copies) logical-to-physical mapping (-1 padded).
            num_gpus: Number of GPUs in the EP group.
            ep_group: GroupCoordinator for EP communication (all-reduce).
            logical_to_all_physical_map_num_valid: (num_logical_experts,) number of valid physical copies.
            allreduce_group: Optional raw ``torch.distributed.ProcessGroup``
                spanning the EP ranks. When set, the per-batch count
                all-reduce uses this group instead of ``ep_group``. Ascend NPU
                passes a dedicated group here because DeepEP owns the moe_ep
                group's HCCL communication domain.
        """
        device = phy2log.device
        self.num_gpus = num_gpus
        self.ep_group = ep_group
        self.allreduce_group = allreduce_group
        self._has_redundancy = False
        if logical_to_all_physical_map_num_valid is not None:
            self._has_redundancy = bool(
                (logical_to_all_physical_map_num_valid > 1).any()
            )

        self.num_logical = log2phy.shape[0]
        self.max_copies = log2phy.shape[1]
        self.num_phy = phy2log.shape[0]
        # B1/B2 GPU-assignment matrices below assume each rank owns a
        # contiguous block of num_phy // num_gpus physical experts.
        if self.num_phy % num_gpus != 0:
            raise ValueError(
                f"LPLBSolver requires num_phy ({self.num_phy}) to be divisible "
                f"by num_gpus ({num_gpus}); per-rank-contiguous ownership is "
                "currently the only supported allocation."
            )
        num_phy_per_gpu = self.num_phy // num_gpus

        # Count copies per logical expert
        logcnt = torch.bincount(phy2log, minlength=self.num_logical)

        # Separate single-copy vs replicated experts.
        # Stored as int64 so they can be used directly as index tensors in
        # _solve without per-call .long() casts (Tier 1 optimization).
        self.log_single = torch.nonzero(logcnt == 1).flatten().to(torch.int64)
        self.phy_single = log2phy[self.log_single, 0].to(torch.int64)
        self.log_replicated = torch.nonzero(logcnt > 1).flatten().to(torch.int64)
        self.phy_replicated = (
            torch.nonzero(logcnt[phy2log] > 1).flatten().to(torch.int64)
        )

        self.num_single = len(self.log_single)
        self.num_red_log = len(self.log_replicated)
        self.num_red_phy = len(self.phy_replicated)

        # Build GPU assignment matrices
        B_full = torch.zeros(
            (num_gpus, self.num_phy), dtype=torch.float32, device=device
        )
        for i in range(num_gpus):
            B_full[i, i * num_phy_per_gpu : (i + 1) * num_phy_per_gpu] = 1
        self.B1 = B_full[:, self.phy_single].contiguous()
        B2 = B_full[:, self.phy_replicated]

        # Build C matrix (copy-to-logical mapping)
        C = torch.zeros(
            (self.num_red_log, self.num_red_phy), dtype=torch.float32, device=device
        )
        phy2log_rep = phy2log[self.phy_replicated]
        for i in range(self.num_red_log):
            C[i, phy2log_rep == self.log_replicated[i]] = 1.0

        # Build A_base = [[C, 0, 0], [B2, I, -1]]  (without Big-M column)
        zeros_top_g = torch.zeros(
            (self.num_red_log, num_gpus), dtype=torch.float32, device=device
        )
        zeros_top_1 = torch.zeros(
            (self.num_red_log, 1), dtype=torch.float32, device=device
        )
        I_g = torch.eye(num_gpus, dtype=torch.float32, device=device)
        neg_ones = torch.full((num_gpus, 1), -1.0, dtype=torch.float32, device=device)

        A_top = torch.hstack([C, zeros_top_g, zeros_top_1])
        A_bottom = torch.hstack([B2, I_g, neg_ones])
        self.A_base = torch.vstack([A_top, A_bottom]).contiguous()

        # Objective: minimize M (second-to-last var), penalize Big-M auxiliary
        nv = self.A_base.shape[1] + 1  # +1 for Big-M column
        self.c_vec = torch.zeros(nv, dtype=torch.float32, device=device)
        self.c_vec[-2] = 1.0
        self.c_vec[-1] = 1000.0

        # Store log2phy as int64 so it can be used directly as index tensor
        # without per-call .long() casts (Tier 1 optimization).
        self.log2phy = log2phy.to(torch.int64).contiguous()

        # Pre-JIT-compile the IPM kernel for this (NC, NV) shape so the
        # 20-40s compile cost happens once at startup rather than on the first
        # real request. No-op when the fused backend is unavailable.
        nc = self.A_base.shape[0]
        nv = self.A_base.shape[1] + 1  # +1 for Big-M column added in solve()
        from sglang.srt.eplb.lplb_backend import get_lplb_warmup

        _ipm_warmup = get_lplb_warmup()
        _ipm_warmup(nc, nv, num_iters=5, device=device)

        # Pre-compute A_base row sum (used in every prep call).
        self._A_base_row_sum = self.A_base.sum(dim=1).contiguous()  # (NC,)

        # Pre-allocate the buffers the fused prep / IPM / post kernels write
        # into. All writes are contiguous full-tensor stores (no strided
        # ``out=`` semantics), so the reuse is safe under high concurrency.
        # Both backends write ``_x`` through the ``result`` argument.
        self._A_full = torch.empty(nc, nv, dtype=torch.float32, device=device)
        self._A_full[:, : nv - 1].copy_(self.A_base)
        self._b = torch.empty(nc, dtype=torch.float32, device=device)
        self._t1 = torch.empty(self.num_single, dtype=torch.float32, device=device)
        self._x = torch.empty(nv, dtype=torch.float32, device=device)
        self._log2phy_prob = torch.empty(
            log2phy.shape, dtype=torch.float32, device=device
        )
        # Persistent count buffer: [:num_logical] holds the per-logical counts
        # for the EP all-reduce, the tail slot absorbs dropped ids on the
        # device. Zeroed at the top of every solve().
        self._counts = torch.zeros(
            self.num_logical + 1, dtype=torch.int32, device=device
        )
        # Resolved once (the backend depends on the runtime device, so the
        # import stays lazy); solve() reads this instead of re-importing
        # every MoE-layer forward.
        self._kernel_backend = None

    def solve(
        self,
        topk_ids: torch.Tensor,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Full LPLB pipeline: count -> all-reduce -> LP solve -> return log2phy_prob.

        All EP ranks must call this method every MoE layer forward pass,
        including empty-token ranks (which pass an empty topk_ids tensor).
        This ensures the all-reduce collective does not deadlock under
        DP-attention where different ranks may have different token counts.
        The count all-reduce runs on ``allreduce_group`` when one was supplied,
        otherwise on ``ep_group``.

        Args:
            topk_ids: (num_tokens, topk) int32 tensor of logical expert IDs.
                      Can be empty (shape (0, topk)) for idle ranks.
                      Padded rows may hold -1 (the router's padding sentinel)
                      or stale ids; both are dropped from the counts.
            num_token_non_padded: optional int32 scalar tensor (0-dim or
                      single-element) bounding the real rows; rows past it
                      are dropped even when they hold stale in-range ids.

        Returns:
            log2phy_prob: (num_logical, max_copies) float32 probability tensor.
        """
        # Step 1: Count local tokens per logical expert in one fused launch
        # (padded rows and -1 sentinels dropped on the device; see
        # cuda_solver.count_local_logical_experts). The kernel is a no-op on
        # the empty topk_ids of a DP-attention idle rank, which still reaches
        # the all-reduce with zeroed counts.
        if self._kernel_backend is None:
            from sglang.srt.eplb.lplb_backend import get_lplb_backend

            self._kernel_backend = get_lplb_backend()
        backend = self._kernel_backend
        self._counts.zero_()
        backend.count_local_logical_experts(
            self._counts, topk_ids, num_token_non_padded
        )
        local_counts = self._counts[: self.num_logical]

        # Step 2: All-reduce to get global counts across all EP ranks.
        # All EP ranks must participate — empty-token ranks contribute zeros.
        # After all-reduce, every rank has identical global_counts and solves
        # the same LP independently, so no broadcast is needed.
        # On Ascend NPU the dedicated ``allreduce_group`` is preferred: DeepEP
        # owns the moe_ep group's HCCL communication domain and an all-reduce
        # there would contend with it (and hang the DeepEP path).
        # int32 counts bypass the float-only custom communicators (ca_comm,
        # pymscclpp, torch symm-mem), landing on pynccl or torch.distributed
        # -- both in-place and NCCL-native for int32. Capture the return
        # value regardless: GroupCoordinator.all_reduce may run out-of-place.
        global_counts = local_counts
        if self.allreduce_group is not None:
            # Dedicated raw process group; the collective is in-place.
            torch.distributed.all_reduce(global_counts, group=self.allreduce_group)
        elif self.ep_group is not None:
            global_counts = self.ep_group.all_reduce(global_counts)

        # Step 3: Run LP solver
        return self._solve(global_counts)

    def _solve(self, global_counts: torch.Tensor) -> torch.Tensor:
        """Three fused kernel launches replace ~14 torch ops.

        Pipeline: prep_lp_inputs → solve_ipm → extract_log2phy_prob.
        The kernels are selected per platform (CUDA JIT or Ascend NPU Triton).
        The prep/post kernels write into pre-allocated buffers; the IPM kernel
        writes the pre-allocated ``_x`` and returns it.
        Raises if no backend is available.
        """
        from sglang.srt.eplb.lplb_backend import get_lplb_backend

        backend = get_lplb_backend()
        backend.prep_lp_inputs(
            self._A_full,
            self._b,
            self._t1,
            global_counts,
            self.log_single,
            self.log_replicated,
            self.B1,
            self._A_base_row_sum,
        )
        # Both backends write into the pre-allocated ``self._x``; use the
        # returned tensor so the call site stays backend-agnostic.
        x = backend.solve_ipm(self._A_full, self._b, self.c_vec, result=self._x)
        backend.extract_log2phy_prob(
            self._log2phy_prob,
            x,
            self._t1,
            self.phy_single,
            self.phy_replicated,
            self.log2phy,
        )
        return self._log2phy_prob
