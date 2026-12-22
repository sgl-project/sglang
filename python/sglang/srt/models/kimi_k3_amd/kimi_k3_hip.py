"""gfx950 glue of kimi_k3: the branches the model takes under ``_is_gfx95``. Its dense BF16
GEMMs that bypass UnquantizedLinearMethod go through AITER's tuned table (or hipBLASLt
where it is faster) and AITER's tuned FlyDSL kernel into caller storage; the gfx950 MoE
layer lives in ``moe``."""

from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.layers.attn_residual import AttnResidual, aggregate_stream
from sglang.srt.layers.layer_boundary.residual.attn_bank import _bank_rows
from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import gather_row_shards
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.unquant_hip import (
    a16w16_into,
    a16w16_tgemm,
    a16w16_tuned,
    prefer_hipblaslt,
)
from sglang.srt.utils.aiter import use_aiter

_use_aiter = use_aiter()


@lru_cache(maxsize=4096)
def _a16w16_tuned_libtype(
    m: int, n: int, k: int, out_dtype_str: str
) -> Optional[str]:
    from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

    cfg = get_GEMM_A16W16_tuned_config(
        m, n, k, False, str(torch.bfloat16), out_dtype_str
    )
    if cfg is None:
        return None
    lib = str(cfg["libtype"])
    if lib == "hipblaslt":
        # Reject legacy AITER rows whose kernelName is NaN/empty (e.g. stale ROCm
        # solidx=443xxx for (6016,7168) fp32 that abort hipblaslt_ext::getAlgosFromIndex
        # with HIPBLAS_STATUS_INVALID_VALUE on current ROCm).
        kn = cfg.get("kernelName")
        if not isinstance(kn, str) or not kn.strip() or kn.strip().lower() == "nan":
            return None
    return lib


def k3_bf16_gemm_hip(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """_k3_bf16_gemm's ROCm routing: the shapes AITER's bf16 table tunes (and
    hipBLASLt does not run faster) through AITER, and an out= GEMM through AITER's
    tuned table (or FlyDSL for untuned out_dtype/strided decode shapes); None leaves
    the GEMM to torch (hipBLASLt)."""
    if out is None:
        return a16w16_tgemm(x, weight)
    if (
        _use_aiter
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and out.dtype in (torch.bfloat16, torch.float32)
        and out.is_contiguous()
        and out.shape == (x.shape[0], weight.shape[0])
        and x.shape[1] == weight.shape[1]
        and x.shape[0] > 0
        and not prefer_hipblaslt(x.shape[0], weight.shape[0], weight.shape[1])
    ):
        lib = _a16w16_tuned_libtype(
            x.shape[0], weight.shape[0], weight.shape[1], str(out.dtype)
        )
        if lib == "torch":
            if out.dtype == torch.float32 or x.shape[0] > 512:
                return None
        elif lib in ("hipblaslt", "opus", "asm", "triton"):
            if x.is_contiguous() and weight.is_contiguous():
                from aiter.tuned_gemm import tgemm

                return tgemm.mm(x, weight, otype=out.dtype, out=out)
    return out if a16w16_into(x, weight, out) else None


def kda_f_b_gemm_hip(f_a: torch.Tensor, f_b_weight: torch.Tensor) -> torch.Tensor:
    """KDA's f_b GEMM on f_a, a row slice of the fused in-proj output: AITER's tuned
    kernel reads it in place, fastest at M=8..128 on MI350X."""
    forget_gate = a16w16_tuned(f_a, f_b_weight)
    if forget_gate is None:
        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

        forget_gate = kimi_k3_tiny_gemm(f_a, f_b_weight)
    return forget_gate


def _kda_f_b_prefill_linear_hip(
    f_a: torch.Tensor, f_b_weight: torch.Tensor
) -> torch.Tensor:
    """Zero-copy prefill GEMM for KDA's ``f_b`` on strided ``bfa[..., :128]``
    (``stride=(144, 1)``).

    ``a16w16_linear`` routes ``flydsl`` CSV rows through ``tgemm.mm ->
    flydsl_hgemm``, which calls ``a.contiguous()`` on non-contiguous inputs,
    whereas ``a16w16_tuned`` invokes ``gemm_a16w16_gfx950`` directly with
    16-byte DMA-aligned strides (``144 * 2 = 288 B``). Meanwhile ``hipblaslt``
    CSV rows (``hipb_mm``) and ``torch.mm`` accept ``ldb=144`` natively with
    zero copy.
    """
    if f_a.shape[0] <= 512:
        return kda_f_b_gemm_hip(f_a, f_b_weight)
    if (
        not f_a.is_contiguous()
        and _use_aiter
        and f_a.dim() == 2
        and f_a.stride(-1) == 1
        and f_a.dtype == f_b_weight.dtype == torch.bfloat16
        and f_b_weight.is_contiguous()
    ):
        lib = _a16w16_tuned_libtype(
            f_a.shape[0], f_b_weight.shape[0], f_b_weight.shape[1], str(f_a.dtype)
        )
        if lib == "flydsl":
            out = a16w16_tuned(f_a, f_b_weight)
            if out is not None:
                return out
        elif lib in ("hipblaslt", "opus", "triton"):
            out = a16w16_tgemm(f_a, f_b_weight)
            if out is not None:
                return out
        elif lib in ("torch", None):
            return torch.mm(f_a, f_b_weight.t())
        else:
            # e.g. asm kernel that may assume contiguous A: avoid copying by
            # trying zero-copy FlyDSL, else native hipBLASLt torch.mm.
            out = a16w16_tuned(f_a, f_b_weight)
            return torch.mm(f_a, f_b_weight.t()) if out is None else out
    from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

    return a16w16_linear(f_a, f_b_weight)


def mono_output_gate_hip(pre: dict, alt: Optional[torch.cuda.Stream]) -> torch.Tensor:
    """g_proj(x) from a monokernel plugin's projection front (``_mono_pre``),
    once the gate stream the layer left pending has finished."""
    if alt is not None:
        torch.cuda.current_stream().wait_stream(alt)
    return pre["gate"]


def aggregate_stream_hip(
    bank: AttnResidual,
    hidden_states: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    aux_keep_indices: Optional[torch.Tensor] = None,
    aux_keep_cpu: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """aggregate_stream of ``bank``'s stream on every row. Off a stream the row-sharded
    MoE tail left on this rank's rows, it aggregates those bank rows and gathers the
    mixture, keeping the bank sharded. When ``aux_keep_indices``/``aux_keep_cpu`` are
    provided (DFlash ring-window trim), aggregates and communicates only those rows."""
    rows = _bank_rows(bank, hidden_states)
    if (
        rows is not None
        and aux_keep_cpu is not None
        and 0 < aux_keep_cpu.numel() < bank.block_residual.shape[0]
    ):
        from sglang.srt.runtime_context import get_parallel

        start, stop = rows.start, rows.stop
        sel_pos = torch.nonzero(
            (aux_keep_cpu >= start) & (aux_keep_cpu < stop), as_tuple=False
        ).squeeze(-1)
        out = hidden_states.new_zeros(
            (int(aux_keep_cpu.numel()), hidden_states.shape[1])
        )
        if sel_pos.numel() > 0:
            local_idx = (aux_keep_cpu[sel_pos] - start).to(
                device=hidden_states.device, non_blocking=True
            )
            dst_idx = sel_pos.to(device=hidden_states.device, non_blocking=True)
            mixed_sub = aggregate_stream(
                hidden_states.index_select(0, local_idx),
                bank.block_residual[rows].index_select(0, local_idx),
                nvb,
                score_proj,
                score_norm,
            )
            out.index_copy_(0, dst_idx, mixed_sub)
        return get_parallel().attn_tp_group.all_reduce(out)
    if (
        rows is None
        and aux_keep_indices is not None
        and 0 < aux_keep_indices.numel() < hidden_states.shape[0]
    ):
        return aggregate_stream(
            hidden_states.index_select(0, aux_keep_indices),
            bank.block_residual.index_select(0, aux_keep_indices),
            nvb,
            score_proj,
            score_norm,
        )
    mixed = aggregate_stream(
        hidden_states,
        bank.block_residual if rows is None else bank.block_residual[rows],
        nvb,
        score_proj,
        score_norm,
    )
    if rows is None:
        return mixed
    # the draft reads every row
    return gather_row_shards(mixed, bank.block_residual.shape[0])


def _can_defer_kda_gather(attn, forward_batch) -> bool:
    return (
        attn.use_full_rank_gate
        and not attn._qkvg_gate_float_shard
        and not getattr(attn, "_kda_dwdp", False)
        and attn._bfa_w is not None
        and attn._bfa_f_b_w is not None
        and (attn.do_fuse_qkvbfg or attn.use_full_rank_gate)
    )


def _can_defer_mla_gather(attn, forward_batch) -> bool:
    from sglang.srt.environ import envs

    return (
        attn.q_lora_rank is not None
        and attn.use_output_gate
        and attn.use_dsa
        and attn.indexer is not None
        and getattr(attn, "_merged_stage1_w", None) is not None
        and getattr(attn, "_merged_stage1_dims", None) is not None
        and envs.SGLANG_ROCM_K3_MERGED_MLA_FRONT.get()
        and attn.__dict__.get("_mono_pre") is None
        and attn.__dict__.get("_precomputed_stage1") is None
        and not getattr(attn.indexer, "weights_proj_lora", None)
        and not attn.indexer.use_dsa_indexer_fusion
        and not attn.indexer._aiter_fused_fp8_active(forward_batch)
    )


def _wrap_kda_pipelined_inproj(layer, attn_bank) -> None:
    from sglang.srt.layers.cp.interleave import is_interleave_extend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import (
        _overlap_gather_inproj_enabled,
        gather_row_shards_pipelined,
    )
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream
    from sglang.srt.runtime_context import get_forward

    attn = layer.self_attn
    orig_prepare = layer.attn_boundary.prepare
    orig_run_self_attn = layer._run_self_attn
    orig_qkvbfg_fused = attn.forward_qkvbfg_fused

    def _prepare_with_defer(
        hidden_states, forward_batch, *, capture_gathered=None, **kwargs
    ):
        if (
            capture_gathered is None
            and not forward_batch.forward_mode.is_idle()
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not get_forward().sp_active
            and not is_cp_active(forward_batch)
            and not is_interleave_extend(forward_batch)
            and _overlap_gather_inproj_enabled()
            and _can_defer_kda_gather(attn, forward_batch)
            and _eager_side_stream() is not None
        ):
            bank = attn_bank.current
            slot = []
            if bank is not None:
                bank.__dict__["_defer_gather_slot"] = slot
            try:
                out = orig_prepare(
                    hidden_states,
                    forward_batch,
                    capture_gathered=capture_gathered,
                    **kwargs,
                )
            finally:
                if bank is not None:
                    bank.__dict__.pop("_defer_gather_slot", None)
            if slot:
                deferred = slot[0]
                if out is deferred.dummy:
                    attn.__dict__["_deferred_row_shard"] = deferred
                else:
                    out = gather_row_shards(deferred.rows, deferred.num_tokens)
            return out
        return orig_prepare(
            hidden_states,
            forward_batch,
            capture_gathered=capture_gathered,
            **kwargs,
        )

    def _run_self_attn_with_defer(
        hidden_states, positions, forward_batch, zero_allocator, **kwargs
    ):
        deferred = attn.__dict__.get("_deferred_row_shard")
        if deferred is not None:
            can_consume = (
                hidden_states is deferred.dummy
                and not get_forward().sp_active
                and not forward_batch.forward_mode.is_idle()
                and not is_interleave_extend(forward_batch)
                and not (
                    attn._qkvgbfa_sizes is not None
                    and 0 < deferred.num_tokens <= attn._qkvgbfa_bs_limit
                )
            )
            if not can_consume:
                attn.__dict__.pop("_deferred_row_shard", None)
                if hidden_states is deferred.dummy:
                    hidden_states = gather_row_shards(
                        deferred.rows, deferred.num_tokens
                    )
        try:
            return orig_run_self_attn(
                hidden_states, positions, forward_batch, zero_allocator, **kwargs
            )
        finally:
            attn.__dict__.pop("_deferred_row_shard", None)

    def _forward_qkvbfg_fused_pipelined(
        hidden_states: torch.Tensor, defer_f_b: bool = False
    ):
        deferred = attn.__dict__.pop("_deferred_row_shard", None)
        if deferred is None or hidden_states is not deferred.dummy:
            return orig_qkvbfg_fused(hidden_states, defer_f_b=defer_f_b)

        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm as gemm
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

        w = attn._bfa_w
        n_fa, n_b = attn._bfa_fa_size, attn._bfa_b_size
        f_b_w = attn._bfa_f_b_w

        def _kda_chunk(x_c: torch.Tensor):
            fused_c, _ = attn.fused_qkvg_proj(x_c)
            fn = a16w16_linear if x_c.shape[0] > 512 else gemm
            bfa_c = fn(x_c, w)
            fg_c = (
                bfa_c[..., :n_fa]
                if defer_f_b
                else _kda_f_b_prefill_linear_hip(bfa_c[..., :n_fa], f_b_w)
            )
            beta_c = bfa_c[..., n_fa : n_fa + n_b]
            return fused_c, fg_c, beta_c

        qkvg_proj = attn.fused_qkvg_proj
        qkvg_w = getattr(qkvg_proj, "weight", None)
        can_bmm = (
            isinstance(qkvg_proj.quant_method, UnquantizedLinearMethod)
            and getattr(qkvg_proj, "bias", None) is None
            and qkvg_w is not None
            and type(qkvg_w.data) is torch.Tensor
            and not getattr(qkvg_w, "is_shuffled", False)
            and qkvg_w.dim() == 2
            and qkvg_w.dtype == deferred.rows.dtype == torch.bfloat16
            and qkvg_w.is_contiguous()
            and f_b_w.dim() == 2
            and f_b_w.dtype == deferred.rows.dtype
            and f_b_w.is_contiguous()
        )
        out_specs = None
        project_chunk_into = None
        if can_bmm:
            dt = deferred.rows.dtype
            qkvg_wt = qkvg_w.t().unsqueeze(0)
            fb_wt = f_b_w.t().unsqueeze(0)
            out_specs = (
                (qkvg_w.shape[0], dt),
                (n_fa if defer_f_b else f_b_w.shape[0], dt),
                (n_b, dt),
            )

            def _kda_chunk_into(
                x_c: torch.Tensor,
                world: int,
                dsts: tuple[torch.Tensor, ...],
            ) -> None:
                fused_dst, fg_dst, beta_dst = dsts
                m = x_c.shape[0] // world
                torch.bmm(
                    x_c.view(world, m, -1),
                    qkvg_wt.expand(world, -1, -1),
                    out=fused_dst,
                )
                fn = a16w16_linear if x_c.shape[0] > 512 else gemm
                bfa_c = fn(x_c, w)
                fa_3d = bfa_c[..., :n_fa].view(world, m, n_fa)
                if defer_f_b:
                    fg_dst.copy_(fa_3d)
                else:
                    torch.bmm(
                        fa_3d,
                        fb_wt.expand(world, -1, -1),
                        out=fg_dst,
                    )
                beta_dst.copy_(bfa_c[..., n_fa : n_fa + n_b].view(world, m, n_b))

            project_chunk_into = _kda_chunk_into

        # KDA in_proj (~862 us) > AG (~516 us) -> front-loaded 20%/30%/50%
        # split minimizes chunk-0 AG exposure (~97 us) with zero bubbles.
        fused_flat, forget_gate, beta = gather_row_shards_pipelined(
            deferred.rows,
            deferred.num_tokens,
            _kda_chunk,
            ratios=(0.20, 0.50),
            out_specs=out_specs,
            project_chunk_into=project_chunk_into,
        )
        qkv, g_proj_states = torch.split(fused_flat, attn.split_sizes, dim=-1)
        return qkv, beta, forget_gate, g_proj_states

    layer.attn_boundary.prepare = _prepare_with_defer
    layer._run_self_attn = _run_self_attn_with_defer
    attn.forward_qkvbfg_fused = _forward_qkvbfg_fused_pipelined


def _wrap_mla_pipelined_inproj(layer, attn_bank) -> None:
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import (
        _overlap_gather_inproj_enabled,
        gather_row_shards_pipelined,
    )
    from sglang.srt.layers.quantization.unquant_hip import a16w16_linear
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
        AttnForwardMethod,
    )
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream
    from sglang.srt.runtime_context import get_forward

    attn = layer.self_attn
    orig_prepare = layer.attn_boundary.prepare
    orig_run_self_attn = layer._run_self_attn
    orig_prepare_qkv_latent = attn.prepare_qkv_latent

    def _prepare_with_defer(
        hidden_states, forward_batch, *, capture_gathered=None, **kwargs
    ):
        if (
            capture_gathered is None
            and not forward_batch.forward_mode.is_idle()
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not get_forward().sp_active
            and not is_cp_active(forward_batch)
            and _overlap_gather_inproj_enabled()
            and _can_defer_mla_gather(attn, forward_batch)
            and _eager_side_stream() is not None
        ):
            bank = attn_bank.current
            slot = []
            if bank is not None:
                bank.__dict__["_defer_gather_slot"] = slot
            try:
                out = orig_prepare(
                    hidden_states,
                    forward_batch,
                    capture_gathered=capture_gathered,
                    **kwargs,
                )
            finally:
                if bank is not None:
                    bank.__dict__.pop("_defer_gather_slot", None)
            if slot:
                deferred = slot[0]
                if out is deferred.dummy:
                    attn.__dict__["_deferred_row_shard"] = deferred
                else:
                    out = gather_row_shards(deferred.rows, deferred.num_tokens)
            return out
        return orig_prepare(
            hidden_states,
            forward_batch,
            capture_gathered=capture_gathered,
            **kwargs,
        )

    def _run_self_attn_with_defer(
        hidden_states, positions, forward_batch, zero_allocator, **kwargs
    ):
        deferred = attn.__dict__.get("_deferred_row_shard")
        if deferred is not None:
            prologue = attn.indexer.rocm_nope_prologue
            can_consume = (
                hidden_states is deferred.dummy
                and not get_forward().sp_active
                and not forward_batch.forward_mode.is_idle()
                and not is_in_tc_piecewise_cuda_graph()
                and not is_in_breakable_cuda_graph()
                and attn.dispatch_attn_forward_method(forward_batch)
                == AttnForwardMethod.MLA_ROCM
                and not (
                    prologue is not None
                    and prologue.applies(deferred.dummy, forward_batch, False, None)
                )
            )
            if not can_consume:
                attn.__dict__.pop("_deferred_row_shard", None)
                if hidden_states is deferred.dummy:
                    hidden_states = gather_row_shards(
                        deferred.rows, deferred.num_tokens
                    )
        try:
            return orig_run_self_attn(
                hidden_states, positions, forward_batch, zero_allocator, **kwargs
            )
        finally:
            attn.__dict__.pop("_deferred_row_shard", None)

    def _prepare_qkv_latent_pipelined(hidden_states: torch.Tensor, forward_batch):
        deferred = attn.__dict__.pop("_deferred_row_shard", None)
        if deferred is None or hidden_states is not deferred.dummy:
            return orig_prepare_qkv_latent(hidden_states, forward_batch)
        merged = attn._merged_stage1_w
        n_qkv, n_g, n_k, _ = attn._merged_stage1_dims
        o1 = n_qkv
        o2 = o1 + n_g
        o3 = o2 + n_k
        can_bmm = (
            type(merged.data) is torch.Tensor
            and not getattr(merged, "is_shuffled", False)
            and merged.dim() == 2
            and merged.dtype == deferred.rows.dtype == torch.bfloat16
            and merged.is_contiguous()
        )
        out_specs = None
        project_chunk_into = None
        if can_bmm:
            merged_wt = merged.t().unsqueeze(0)
            out_specs = ((merged.shape[0], deferred.rows.dtype),)

            def _mla_chunk_into(
                x_c: torch.Tensor,
                world: int,
                dsts: tuple[torch.Tensor, ...],
            ) -> None:
                m = x_c.shape[0] // world
                torch.bmm(
                    x_c.view(world, m, -1),
                    merged_wt.expand(world, -1, -1),
                    out=dsts[0],
                )

            project_chunk_into = _mla_chunk_into

        # DSA stage1 GEMM (~558 us) ~= AG (~516 us) -> 30%/35%/35% split keeps
        # AG(ch1) and AG(ch2) completely hidden under stage1 chunks 0 and 1.
        (out,) = gather_row_shards_pipelined(
            deferred.rows,
            deferred.num_tokens,
            lambda x_c: (a16w16_linear(x_c, merged),),
            ratios=(0.30, 0.65),
            out_specs=out_specs,
            project_chunk_into=project_chunk_into,
        )
        attn._merged_stage1_gate = out[..., o1:o2]
        attn.indexer.__dict__["_merged_stage1_kw"] = (
            out[..., o2:o3],
            out[..., o3:],
        )
        return out[..., :o1]

    layer.attn_boundary.prepare = _prepare_with_defer
    layer._run_self_attn = _run_self_attn_with_defer
    attn.prepare_qkv_latent = _prepare_qkv_latent_pipelined


def link_pipelined_gather_inproj_hip(model) -> None:
    """For every KDA / MLA layer preceded by a row-sharded MoE stream on
    gfx950, pipeline ``gather_row_shards`` (3 chunks on the high-priority side
    stream) with the attention's row-independent ``in_proj`` on eager prefill."""
    from sglang.srt.environ import envs
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MLAAttention
    from sglang.srt.models.kimi_k3_amd.moe import _moe_hip
    from sglang.srt.runtime_context import get_parallel

    if model.attn_bank is None:
        return
    if not envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.get():
        return
    parallel = get_parallel()
    if parallel.pp_size > 1 or parallel.attn_tp_size <= 1:
        return
    for i in range(model.start_layer + 1, model.end_layer):
        prev_moe = _moe_hip(model.layers[i - 1])
        if prev_moe is None or not prev_moe.row_stream:
            continue
        layer = model.layers[i]
        if getattr(layer, "_hip_gather_inproj_linked", False):
            continue
        if isinstance(layer.self_attn, KimiK3DeltaAttention):
            _wrap_kda_pipelined_inproj(layer, model.attn_bank)
            layer._hip_gather_inproj_linked = True
        elif isinstance(layer.self_attn, KimiK3MLAAttention):
            _wrap_mla_pipelined_inproj(layer, model.attn_bank)
            layer._hip_gather_inproj_linked = True
