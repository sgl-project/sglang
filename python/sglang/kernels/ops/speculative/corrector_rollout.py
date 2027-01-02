"""The Domino transformer corrector's rollout over a candidate pool, one launch.

``TransformerCorrector.propose`` advances a draft block slot by slot, and each
slot is a few dozen small products, norms and attentions per corrector block:
launched one by one, a block is hundreds of launches whose cost is the launch
and dependency gaps, not the arithmetic. This op runs the whole rollout in one
kernel, one thread-block cluster per request (see
``csrc/speculative/corrector_rollout.cuh``).

Coverage: CUDA with thread-block clusters (SM90 and newer); BF16 weights and
activations, FP32 head; a head dimension that is a positive multiple of 16 and
divides the width; any batch. Layout limits, asked with ``corrector_rollout_fits`` (the dispatch
serves the reference rollout when it says no): rows read as 16-byte vectors (width,
emb_dim and the state rows' stride hidden_size + width multiples of 8), a cluster with
a CTA per head, and a per-CTA layout (its window chunk of keys and values for every
layer, the weight slices, the candidates) within one CTA's shared memory. At the served
drafter (width 256, 4 heads, 2 layers, pool 2048, 16-CTA clusters) a CTA holds a
quarter of the window at about 195 bytes per window row: on GB300 (232,448 B opt-in
shared memory per block) windows of 360 rows fit and 384 do not; the exact answer is
``corrector_rollout_fits``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    import torch
    from tvm_ffi.module import Module


@cache_once
def _jit_module(head_dim: int) -> Module:
    if not current_arch().is_sm_at_least(9):
        raise RuntimeError(
            "corrector_rollout requires CUDA SM90+ (thread-block clusters)"
        )
    args = make_cpp_args(head_dim)
    return load_jit(
        "corrector_rollout",
        *args,
        cuda_files=["speculative/corrector_rollout.cuh"],
        cuda_wrappers=[
            ("run", f"CorrectorRolloutKernel<{args}>::run"),
            ("fits", f"CorrectorRolloutKernel<{args}>::fits"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def corrector_rollout(
    *,
    anchors: torch.Tensor,
    hidden_query: torch.Tensor,
    hidden_part: torch.Tensor,
    context_kv: torch.Tensor,
    context_valid: torch.Tensor,
    unary_picks: torch.Tensor,
    unary_scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    noise: torch.Tensor,
    temperatures: torch.Tensor,
    greedy: torch.Tensor,
    token_table: torch.Tensor,
    qkv: torch.Tensor,
    self_out: torch.Tensor,
    cross_q: torch.Tensor,
    cross_out: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    norms: torch.Tensor,
    output_norm: torch.Tensor,
    state_proj: torch.Tensor,
    candidate_table: torch.Tensor,
    context_cos: torch.Tensor,
    context_sin: torch.Tensor,
    tokens: torch.Tensor,
    q: torch.Tensor,
    eps: float,
    overlap_previous: bool = False,
) -> None:
    """Run a block's rollout; writes ``tokens`` [batch, slots] and ``q``
    [batch, corrected slots, K].

    Shapes (B batch, S slots, Su unary slots, W width, E emb_dim, L layers,
    N window, K pool, V vocabulary); weights are output-major:

    - ``anchors`` [B] int64; ``hidden_query`` [B, S, W] BF16 (``input_hidden``
      of the draft hidden); ``hidden_part`` [B, S, E] FP32 (``embed_proj[0]``'s
      draft-hidden part); ``context_kv`` [B, N, L, 2W] BF16 and
      ``context_valid`` [B, N] uint8; ``unary_picks`` [B, Su] int64;
      ``unary_scores`` [B, S - Su, K] FP32; ``noise`` [B, S - Su, K] FP32 Exp(1)
      draws, any strides;
      ``candidate_ids`` [B, K] int64; ``temperatures`` [B] FP32 positive;
      ``greedy`` [B] uint8.
    - ``token_table`` [V, W]; ``qkv`` [L, S, 3W, W] and ``cross_q`` [L, S, W, W]
      (slot-rotated, the query scaled); ``self_out``, ``cross_out`` [L, W, W];
      ``gate_up`` [L, 8W, W]; ``down`` [L, W, 4W]; ``norms`` [L, 3, W] (self,
      cross, MLP); ``output_norm`` [W]; ``state_proj`` [E, W] (row stride free);
      ``candidate_table`` [V, E]; all BF16. ``context_cos`` / ``context_sin``
      [N, head_dim / 2] FP32.

    A sampled row draws argmax(q / noise) over the pool, a greedy row takes
    argmax(scores) and q is its point mass; the first index wins a tie.

    ``overlap_previous``: the previous kernel in the stream writes only
    ``candidate_ids``, ``unary_picks``, ``unary_scores`` or ``noise`` (the pool head):
    the rollout then launches while it runs (programmatic dependent launch) and waits
    for it before reading those.
    """
    head_dim = 2 * context_cos.shape[1]
    _jit_module(head_dim).run(
        anchors,
        hidden_query,
        hidden_part,
        context_kv,
        context_valid,
        unary_picks,
        unary_scores,
        candidate_ids,
        noise,
        temperatures,
        greedy,
        token_table,
        qkv,
        self_out,
        cross_q,
        cross_out,
        gate_up,
        down,
        norms,
        output_norm,
        state_proj,
        candidate_table,
        context_cos,
        context_sin,
        tokens,
        q,
        eps,
        overlap_previous,
    )


def corrector_rollout_fits(
    *,
    head_dim: int,
    hidden_size: int,
    width: int,
    slots: int,
    unary_slots: int,
    layers: int,
    window: int,
    pool: int,
    emb_dim: int,
) -> bool:
    """Whether ``corrector_rollout`` serves this corrector on the current device: SM90+
    CUDA, head_dim a positive multiple of 16, rows of 16-byte vectors (width, emb_dim
    and hidden_size + width multiples of 8), and a cluster with at least one CTA per
    head whose per-CTA layout fits shared memory."""
    if not current_arch().is_sm_at_least(9) or head_dim <= 0 or head_dim % 16 != 0:
        return False
    return _jit_module(head_dim).fits(
        hidden_size, width, slots, unary_slots, layers, window, pool, emb_dim
    )
