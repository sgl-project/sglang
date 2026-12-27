"""TP all-reduce + residual add + RMSNorm on the TP symmetric workspace push plane.

One kernel per boundary, with the MoE finalize and the shared-expert add folded
in when the runner hands back a MoeDeferredFinalize: at the FFN input (the
attention output's sum), at the next attention input (the FFN output's sum or
finalize handoff), and through install_terminal_finalize at the final norm. The plane
is the one ``register_fused_all_reduce_comm`` registered before graph capture.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import Optional

import torch

from sglang.kernels.ops.gemm.fp8_block_gemv import (
    can_use_fp8_block_gemv,
    fp8_block_gemv_push,
)
from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_push_sm100 import (
    is_supported_arch as is_mxfp8_small_m_supported_arch,
)
from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_push_sm100 import (
    mxfp8_small_m_gemm_push_sm100,
    select_mxfp8_small_m_push_config,
)
from sglang.srt.layers.communication import ar_fusion
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import (
    FfnInputFusion,
    SumGroup,
    TokenAxis,
    UnreducedOutput,
    get_attn_tp_context,
    is_dense_ffn_fully_dp,
)
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.layers.layer_boundary.fusions.norm import fused_norm_gamma
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.quantization.fp8 import uses_small_m_block_fp8_gemv
from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
    can_fuse_all_reduce,
    is_fused_all_reduce_multinode,
)
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    accepts_mxfp8_swizzled_input,
    attach_mxfp8_input,
    batch_invariant_or_deterministic,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_exec, get_parallel, get_platform
from sglang.srt.utils import is_cuda

_ATTN_INPUT_FP8_ATTR = "_sglang_attn_input_fp8"


def take_attn_input_fp8(hidden_states: torch.Tensor):
    """The (fp8, scales) quant the fused kernel wrote alongside exactly this
    normed ``hidden_states``, or None."""
    quant = getattr(hidden_states, _ATTN_INPUT_FP8_ATTR, None)
    if quant is not None:
        delattr(hidden_states, _ATTN_INPUT_FP8_ATTR)
    return quant


def _uses_small_m_mxfp8_oproj_push(o_proj: RowParallelLinear, m: int) -> bool:
    if not (
        accepts_mxfp8_swizzled_input(o_proj)
        and getattr(o_proj, "bias", None) is None
        and not batch_invariant_or_deterministic()
        and is_mxfp8_small_m_supported_arch()
    ):
        return False
    w = getattr(o_proj, "weight", None)
    w_sf = getattr(o_proj, "weight_scale_inv_swizzled", None)
    if (
        w is None
        or w_sf is None
        or not w.is_cuda
        or not w_sf.is_cuda
        or w.device != w_sf.device
        or w.dtype != torch.float8_e4m3fn
        or w_sf.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or not w.is_contiguous()
        or not w_sf.is_contiguous()
        or w.data_ptr() % 16 != 0
        or w_sf.data_ptr() % 16 != 0
    ):
        return False
    return select_mxfp8_small_m_push_config(m, w.shape[0], w.shape[1]) is not None


def _oproj_push_with_keepalive(
    o_proj: RowParallelLinear, x: torch.Tensor | Mxfp8SwizzledInput
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run ``o_proj(x)`` through a push-fused GEMV/GEMM and return ``(out, keep_alive)``.

    Under PDL overlap with a ``PREFETCH_METADATA`` pre-pushed consumer, the consumer can
    start writing its newly allocated outputs while lagging producer CTAs are still
    reading inputs. Callers must keep ``keep_alive`` referenced until after the paired
    consumer has allocated its outputs and been enqueued on the stream.
    """
    tp = get_parallel().tp_size
    comm = ar_fusion.get_registered_comm(tp)
    if uses_small_m_block_fp8_gemv(o_proj):
        x2 = x.reshape(-1, x.shape[-1])
        out = fp8_block_gemv_push(
            x2,
            o_proj.weight,
            o_proj.weight_scale_inv,
            comm,
            tp,
        )
        return out, (x, x2)
    if isinstance(x, Mxfp8SwizzledInput):
        q_x, sf_x = x.data, x.scales
        keep_src: tuple[torch.Tensor, ...] = (q_x, sf_x)
    else:
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        x2 = x.reshape(-1, x.shape[-1])
        q_x, sf_x = flashinfer_mxfp8_quantize(
            x2, is_sf_swizzled_layout=True, alignment=32
        )
        keep_src = (x, x2, q_x, sf_x)
    sf_x_u8 = sf_x.view(torch.uint8).reshape(-1)
    m = q_x.shape[0]
    tok, stages, split_k, min_blocks = select_mxfp8_small_m_push_config(
        m, o_proj.weight.shape[0], o_proj.weight.shape[1]
    )
    out = mxfp8_small_m_gemm_push_sm100(
        q_x,
        sf_x_u8,
        o_proj.weight,
        o_proj.weight_scale_inv_swizzled,
        comm,
        tp,
        tok=tok,
        stages=stages,
        split_k=split_k,
        min_blocks=min_blocks,
        two_shot=ar_fusion.uses_two_shot(tp, m),
    )
    return out, (*keep_src, sf_x_u8)


def oproj_push(
    o_proj: RowParallelLinear, x: torch.Tensor | Mxfp8SwizzledInput
) -> torch.Tensor:
    """``o_proj(x)`` through a push-fused GEMV/GEMM so the output lands directly in
    the push plane for the FFN-input boundary."""
    out, _ = _oproj_push_with_keepalive(o_proj, x)
    return out


def _publish_mxfp8(result):
    if len(result) == 4:
        normed, residual_out, quantized, scales = result
        attach_mxfp8_input(normed, Mxfp8SwizzledInput(quantized, scales))
        return normed, residual_out
    return result


def _publish(result):
    if len(result) == 4:
        normed, residual_out, quantized, scales = result
        setattr(normed, _ATTN_INPUT_FP8_ATTR, (quantized, scales))
        return normed, residual_out
    return result


def push_plane_fusion_supported() -> bool:
    """The parallel layout lets each TP boundary be one push-plane kernel
    (cluster launch: SM90+)."""
    parallel = get_parallel()
    return bool(
        is_cuda()
        and get_platform().device_sm >= 90
        and parallel.attn_tp_size == parallel.tp_size
        and parallel.attn_cp_size == 1
        and parallel.pp_size == 1
        and not is_dp_attention_enabled()
        and not is_dense_ffn_fully_dp()
        and get_moe_a2a_backend().is_none()
    )


def _bf16_norm_gamma(norm: torch.nn.Module) -> Optional[torch.Tensor]:
    gamma = fused_norm_gamma(norm)
    return gamma if gamma is not None and gamma.dtype == torch.bfloat16 else None


class CustomAllReduceFusion:
    """One layer's CustomAllReduceV2 fusion kernels, given to both of its stages. The model
    gates the static configuration by constructing it; per batch it takes
    decode and target-verify rows that fit the registered plane.
    ``defers_finalize``: the layer's MoE can hand off its finalize.
    ``final_norm_eps``: set by install_terminal_finalize when the model's final
    norm takes a handoff, so the last layer may defer too."""

    def __init__(
        self,
        *,
        hidden_size: int,
        defers_finalize: bool,
        max_rows: Optional[int] = None,
        multinode_max_rows: Optional[int] = None,
        max_finalize_rows: Optional[int] = None,
        attn_input_fp8_min_rows: Optional[int] = None,
    ) -> None:
        """``max_rows`` / ``max_finalize_rows``: row caps for the plain and the
        finalize kernels, past which the default fusion takes the boundary.
        ``multinode_max_rows``: overrides ``max_rows`` when the TP push plane
        spans multiple nodes. ``attn_input_fp8_min_rows``: above this many rows
        the attention-input kernels also write the 1x128 FP8 quant (see
        take_attn_input_fp8)."""
        self.hidden_size = int(hidden_size)
        self.defers_finalize = defers_finalize
        self.max_rows = max_rows
        self.multinode_max_rows = multinode_max_rows
        self.max_finalize_rows = max_finalize_rows
        self.attn_input_fp8_min_rows = attn_input_fp8_min_rows
        self.attn_input_mxfp8: bool = False
        self.ffn_input_mxfp8: bool = False
        self.final_norm_eps: Optional[float] = None
        # (data_ptr, shape, keep_alive) of an o_proj partial already pushed into the
        # plane; the paired FFN-input boundary must reduce it with the pre-pushed kernel
        # while holding keep_alive so allocator reuse cannot overwrite live producer inputs.
        self._oproj_pushed: Optional[
            tuple[int, tuple[int, ...], tuple[torch.Tensor, ...]]
        ] = None

    def _take_oproj_pushed(
        self, hidden_states: torch.Tensor
    ) -> tuple[bool, tuple[torch.Tensor, ...]]:
        entry, self._oproj_pushed = self._oproj_pushed, None
        if entry is None:
            return False, ()
        ptr, shape, keep_alive = entry
        if (ptr, shape) != (hidden_states.data_ptr(), tuple(hidden_states.shape)):
            raise RuntimeError(
                "o_proj pushed a partial the FFN-input boundary did not receive"
            )
        return True, keep_alive

    @contextmanager
    def oproj_push_scope(self, attn: torch.nn.Module, o_proj: RowParallelLinear):
        """Arm ``attn.o_proj_push`` from attention through this layer's FFN-input
        boundary. Exit disarms it and drops a pending push even when the forward
        raised, so no later forward inherits either; a push no boundary took
        raises."""

        def _push(x: torch.Tensor | Mxfp8SwizzledInput) -> torch.Tensor:
            actual_m = (
                int(x.data.shape[0])
                if isinstance(x, Mxfp8SwizzledInput)
                else int(x.reshape(-1, x.shape[-1]).shape[0])
            )
            tp = get_parallel().tp_size
            # Re-validate against the actual flattened row count before touching the
            # push plane so a caller row-count mismatch never pairs a 1-shot producer
            # with a 2-shot consumer (or an out-of-range push config).
            if uses_small_m_block_fp8_gemv(o_proj):
                can_run = can_use_fp8_block_gemv(
                    actual_m, *o_proj.weight.shape
                ) and ar_fusion.prepushed_one_shot(tp, actual_m)
            else:
                can_run = (
                    select_mxfp8_small_m_push_config(
                        actual_m, o_proj.weight.shape[0], o_proj.weight.shape[1]
                    )
                    is not None
                )
            if not can_run:
                return o_proj(x)[0]
            out, keep_alive = _oproj_push_with_keepalive(o_proj, x)
            assert self._oproj_pushed is None
            self._oproj_pushed = (out.data_ptr(), tuple(out.shape), keep_alive)
            return out

        attn.o_proj_push = _push
        try:
            yield
        finally:
            attn.o_proj_push = None
            pending, self._oproj_pushed = self._oproj_pushed, None
        if pending is not None:
            raise RuntimeError("o_proj pushed a partial no FFN-input boundary took")

    def _plain_max_rows(self) -> Optional[int]:
        if self.multinode_max_rows is not None and is_fused_all_reduce_multinode():
            return self.multinode_max_rows
        return self.max_rows

    def _attn_fp8(self, m: int) -> bool:
        return (
            self.attn_input_fp8_min_rows is not None
            and m > self.attn_input_fp8_min_rows
        )

    def attn_input_fusions(self, plan) -> tuple:
        return (
            partial(self._finalize_add_norm, plan),
            partial(self._all_reduce_add_norm, plan),
        )

    def ffn_input_fusions(self, plan) -> tuple:
        parallel = get_parallel()
        if (
            TokenAxis.ATTN_TP in plan.incoming_residual_rows.sharded
            # The plane sums over TP, the attention-TP group only without attention DP.
            or parallel.attn_tp_size != parallel.tp_size
            or _bf16_norm_gamma(plan.norm) is None
        ):
            return ()
        return (
            FfnInputFusion(
                completes=SumGroup.ATTN_TP,
                run=partial(self._ffn_input_add_norm, plan),
            ),
        )

    def can_defer_all_reduce(self, plan, forward_batch: ForwardBatch) -> bool:
        return False

    def can_defer_finalize(self, plan, forward_batch: ForwardBatch) -> bool:
        m = forward_batch.input_ids.shape[0]
        return (
            self.defers_finalize
            and (not plan.terminal or self.final_norm_eps is not None)
            and self._eligible(plan, forward_batch, m, self.max_finalize_rows)
        )

    def finalize(
        self, handoff: MoeDeferredFinalize, residual: torch.Tensor, gamma: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The final norm's finalize + all-reduce + residual add + norm."""
        return self._run_finalize(handoff, residual, gamma, self.final_norm_eps)

    def _finalize_add_norm(
        self, plan, owed, residual, forward_batch, post_residual_addition
    ):
        if not isinstance(owed, MoeDeferredFinalize):
            return None
        gamma = _bf16_norm_gamma(plan.norm)
        if (
            gamma is None
            or residual is None
            or any(
                tensor is not None and tensor.dtype != torch.bfloat16
                for tensor in (
                    owed.routed_output,
                    owed.gated_shared_output,
                    residual,
                )
            )
            or not self._eligible(plan, forward_batch, owed.m)
        ):
            return None
        if post_residual_addition is not None:
            residual = residual + post_residual_addition
        if self.attn_input_mxfp8 and owed.m > 0:
            return _publish_mxfp8(
                self._run_finalize(
                    owed,
                    residual,
                    gamma,
                    plan.norm.variance_epsilon,
                    mxfp8_quant=True,
                )
            )
        return _publish(
            self._run_finalize(
                owed,
                residual,
                gamma,
                plan.norm.variance_epsilon,
                fp8_quant=self._attn_fp8(owed.m),
            )
        )

    def _all_reduce_add_norm(
        self, plan, owed, residual, forward_batch, post_residual_addition
    ):
        if not isinstance(owed, UnreducedOutput) or owed.group is None:
            return None
        m = int(owed.partial.shape[0])
        gamma = _bf16_norm_gamma(plan.norm)
        if (
            gamma is None
            or residual is None
            or residual.dtype != torch.bfloat16
            or owed.partial.dtype != torch.bfloat16
            or owed.group.ranks != get_parallel().tp_group.ranks
            or not self._eligible(plan, forward_batch, m, self._plain_max_rows())
        ):
            return None
        if post_residual_addition is not None:
            residual = residual + post_residual_addition
        if self.attn_input_mxfp8 and m > 0:
            return _publish_mxfp8(
                ar_fusion.all_reduce_residual_norm_mxfp8(
                    world_size=get_parallel().tp_size,
                    partial=owed.partial,
                    residual=residual,
                    norm_weight=gamma,
                    eps=plan.norm.variance_epsilon,
                )
            )
        op = (
            ar_fusion.all_reduce_residual_norm_fp8
            if self._attn_fp8(m)
            else ar_fusion.all_reduce_residual_norm
        )
        return _publish(
            op(
                world_size=get_parallel().tp_size,
                partial=owed.partial,
                residual=residual,
                norm_weight=gamma,
                eps=plan.norm.variance_epsilon,
            )
        )

    def ffn_input_takes_push(self, plan, forward_batch, o_proj) -> bool:
        """Whether this layer's FFN-input boundary will take the attention output
        through the push plane at this batch and o_proj(x) can push it."""
        parallel = get_parallel()
        m = int(forward_batch.input_ids.shape[0])
        can_push_oproj = isinstance(o_proj, RowParallelLinear) and (
            (
                uses_small_m_block_fp8_gemv(o_proj)
                and can_use_fp8_block_gemv(m, *o_proj.weight.shape)
                and ar_fusion.prepushed_one_shot(parallel.tp_size, m)
            )
            or _uses_small_m_mxfp8_oproj_push(o_proj, m)
        )
        return bool(
            can_push_oproj
            and o_proj.weight.shape[0] == self.hidden_size
            and parallel.attn_tp_size == parallel.tp_size
            and TokenAxis.ATTN_TP not in plan.incoming_residual_rows.sharded
            and _bf16_norm_gamma(plan.norm) is not None
            and self._eligible(plan, forward_batch, m, self._plain_max_rows())
            and ar_fusion.get_registered_comm(parallel.tp_size) is not None
        )

    def _ffn_input_add_norm(self, plan, hidden_states, residual, forward_batch):
        pushed, keep_alive = self._take_oproj_pushed(hidden_states)
        gamma = _bf16_norm_gamma(plan.norm)
        if (
            gamma is None
            or residual is None
            or residual.dtype != torch.bfloat16
            or hidden_states.dtype != torch.bfloat16
            or not self._eligible(
                plan, forward_batch, int(hidden_states.shape[0]), self._plain_max_rows()
            )
        ):
            if pushed:
                raise RuntimeError(
                    "o_proj pushed its partial; the boundary must take it"
                )
            return None
        if pushed:
            # Keep producer inputs referenced until after the pre-pushed consumer has
            # allocated all outputs and been enqueued on the stream (PDL overlap safety).
            if self.ffn_input_mxfp8 and hidden_states.shape[0] > 0:
                res = _publish_mxfp8(
                    ar_fusion.all_reduce_residual_norm_prepushed_mxfp8(
                        world_size=get_parallel().tp_size,
                        pushed=hidden_states,
                        residual=residual,
                        norm_weight=gamma,
                        eps=plan.norm.variance_epsilon,
                    )
                )
            else:
                res = ar_fusion.all_reduce_residual_norm_prepushed(
                    world_size=get_parallel().tp_size,
                    pushed=hidden_states,
                    residual=residual,
                    norm_weight=gamma,
                    eps=plan.norm.variance_epsilon,
                )
            del keep_alive
            return res
        if self.ffn_input_mxfp8 and hidden_states.shape[0] > 0:
            return _publish_mxfp8(
                ar_fusion.all_reduce_residual_norm_mxfp8(
                    world_size=get_parallel().tp_size,
                    partial=hidden_states,
                    residual=residual,
                    norm_weight=gamma,
                    eps=plan.norm.variance_epsilon,
                )
            )
        return ar_fusion.all_reduce_residual_norm(
            world_size=get_parallel().tp_size,
            partial=hidden_states,
            residual=residual,
            norm_weight=gamma,
            eps=plan.norm.variance_epsilon,
        )

    def _run_finalize(
        self, handoff, residual, gamma, eps, fp8_quant=False, mxfp8_quant=False
    ):
        if mxfp8_quant:
            op = ar_fusion.moe_finalize_all_reduce_residual_norm_mxfp8
        elif fp8_quant:
            op = ar_fusion.moe_finalize_all_reduce_residual_norm_fp8
        else:
            op = ar_fusion.moe_finalize_all_reduce_residual_norm
        return op(
            world_size=get_parallel().tp_size,
            gemm2_out=handoff.routed_output,
            expanded_idx_to_permuted_idx=handoff.permuted_indices.reshape(-1),
            expert_weights=handoff.expert_weights,
            shared_output=handoff.gated_shared_output,
            residual=residual,
            norm_weight=gamma,
            eps=eps,
            prefetch_metadata=handoff.prefetch_metadata,
        )

    def _eligible(
        self, plan, forward_batch: ForwardBatch, m: int, cap: Optional[int] = None
    ) -> bool:
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        mode = forward_batch.forward_mode
        return bool(
            (cap is None or m <= cap)
            and (
                mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
            )
            # Gate the producer too: an unsupported norm must not request a
            # deferred finalize that the terminal consumer cannot fuse.
            and _bf16_norm_gamma(plan.norm) is not None
            and not forward_batch.can_run_tbo
            and not is_in_breakable_cuda_graph()
            # The norm's reduction order changes with the launch geometry.
            and not is_batch_invariant_mode_enabled()
            and not get_attn_tp_context().input_scattered
            and not get_exec().comm.enable_quant_communications
            and TokenAxis.ATTN_TP not in plan.fused_input_rows(forward_batch).sharded
            and can_fuse_all_reduce(m, self.hidden_size)
        )


def install_terminal_finalize(
    layers, final_norm: torch.nn.Module
) -> Optional[CustomAllReduceFusion]:
    """Let the last of ``layers`` hand its finalize to ``final_norm``; returns
    the adapter to pass as ``final_norm(finalize_norm=...)``, or None."""
    fusion = getattr(layers[-1].__dict__.get("ffn_boundary"), "fusions", None)
    if not isinstance(fusion, CustomAllReduceFusion):
        return None
    if _bf16_norm_gamma(final_norm) is None:
        return None
    fusion.final_norm_eps = final_norm.variance_epsilon
    return fusion
