"""Local LongCat Block FP8 verification and BF16 vocabulary projection."""

import torch

from sglang.srt.runtime_context import get_parallel, get_stream


def grouped_lm_head(x, weight):
    """Partition vocabulary rows without storing another copy of the head."""
    rows, hidden = x.shape
    grouped = weight.view(rows, -1, hidden).transpose(1, 2)
    logits = torch.bmm(x.unsqueeze(0).expand(rows, -1, -1), grouped)
    return logits.transpose(0, 1).contiguous().view(rows, -1)


def _record(stream, *tensors):
    for t in tensors:
        if isinstance(t, torch.Tensor):
            t.record_stream(stream)


def _block_mm(x, scale, weight, weight_scale):
    from sgl_kernel_npu.operators.matmul import quant_matmul

    return quant_matmul(
        x,
        weight.transpose(-1, -2),
        scale=weight_scale.transpose(-1, -2),
        pertoken_scale=scale,
        group_sizes=[1, 128, 128],
        output_dtype=torch.bfloat16,
    )


def supports_all_experts(moe):
    # W13 can be flattened only when every token uses every compute expert.
    # Neither the order nor the values of the router outputs are fixed.
    if (moe.num_experts, moe.zero_expert_num, moe.top_k, moe.zero_expert_type) != (
        10,
        2,
        12,
        "identity",
    ):
        return False
    for name, shape, dtype in (
        ("w13_weight", (10, 4096, 8192), torch.float8_e4m3fn),
        ("w13_weight_scale_inv", (10, 32, 64), torch.float32),
        ("w2_weight", (10, 8192, 2048), torch.float8_e4m3fn),
        ("w2_weight_scale_inv", (10, 64, 16), torch.float32),
    ):
        t = getattr(moe.experts, name, None)
        if t is None or t.shape != shape or t.dtype != dtype or not t.is_contiguous():
            return False
    return True


def all_experts(experts, shared, weights, ids):
    from sgl_kernel_npu.operators.moe import longcat_inverse, longcat_swiglu_quant

    from sglang.srt.hardware_backend.npu.moe.routing import npu_moe_finalize_routing

    x, scale, ready, padding = shared
    # Match the stock Ascend runner before inverse mapping and weighted reduction.
    ids = ids.int().contiguous()
    weights = weights.bfloat16()
    inverse = longcat_inverse(ids)
    torch.npu.current_stream().wait_event(ready)
    gate_up = _block_mm(
        x,
        scale,
        experts.w13_weight.view(40960, 8192),
        experts.w13_weight_scale_inv.view(320, 64),
    )
    q, s = longcat_swiglu_quant(gate_up)
    y = _block_mm(
        q.view(10, 16, 2048),
        s.view(10, 16, 16),
        experts.w2_weight,
        experts.w2_weight_scale_inv,
    )
    # Preserve the finalize operator's T*topk shape. The identity contributions
    # have already been separated by zero_experts_compute_triton.
    expanded = torch.cat((y.view(160, 8192), padding), dim=0)
    return npu_moe_finalize_routing(
        expanded, inverse, topk_weights=weights, topk_ids=ids
    )


def has_28_cores(stream):
    if not hasattr(torch.npu, "get_stream_limit") or not hasattr(
        torch.npu, "set_stream_limit"
    ):
        return False
    limits = torch.npu.get_stream_limit(stream)
    return (limits["cube_core_num"], limits["vector_core_num"]) == (28, 56)


def prepare_shortcut(layer):
    """Create the streams at load time. Never retune the caller's stream."""
    from sglang.srt.hardware_backend.npu.modules.longcat_mla import (
        _supports_joined_projection,
    )

    p = get_parallel()
    if not (
        p.attn_tp_size == p.attn_cp_size == p.moe_tp_size == p.moe_ep_size == 1
        and p.moe_dense_tp_size == 1
        and not p.dcp_enabled
        and layer.mlp.moe_a2a_backend.is_none()
        and layer.alt_stream is not None
        and has_28_cores(torch.npu.current_stream())
        and _supports_joined_projection(layer.mlps[0].gate_up_proj, 24576)
    ):
        return None
    return LongcatShortcut(layer)


class LongcatShortcut:
    def __init__(self, layer):
        self.expert = get_stream("longcat_experts")
        self.dense = get_stream("longcat_dense")
        self.gate = get_stream("longcat_gate")
        if has_28_cores(self.expert):
            torch.npu.set_stream_limit(self.expert, 10, 20)
            torch.npu.set_stream_limit(self.dense, 18, 36)
        self.padding = None
        if supports_all_experts(layer.mlp):
            self.padding = layer.mlps[0].gate_up_proj.weight.new_zeros(
                (32, 8192), dtype=torch.bfloat16
            )

    def run(self, layer, x, positions, batch, allocator, previous):
        from sgl_kernel_npu.operators.quant import dynamic_block_quant

        from sglang.srt.layers.layer_boundary.residual import batch as residual

        main = torch.npu.current_stream()
        dense = self.dense
        expert = self.expert
        gate = self.gate
        # Preserve the MoE source while the dense residual stream advances.
        moe_input = x.clone()
        dense.wait_stream(main)
        with torch.npu.stream(dense):
            _record(dense, x, positions, previous, residual.stream_of(batch).residual)
            q, scale = dynamic_block_quant(
                x, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
            )
            ready = dense.record_event()
        gate.wait_event(ready)
        with torch.npu.stream(gate):
            _record(gate, q, scale)
            proj = layer.mlps[0].gate_up_proj
            up = _block_mm(q, scale, proj.weight, proj.weight_scale_inv)
            _record(dense, up)

        # Keep the FP32 router on the unrestricted stream while gate/up runs.
        logits = layer.mlp.router(moe_input)
        expert.wait_stream(main)
        dense.wait_stream(main)
        dense.wait_stream(gate)
        with torch.npu.stream(dense):
            hidden, indices = layer.forward_mlp(
                x, positions, batch, allocator, previous, gate_up=up
            )
            _record(main, hidden, indices, residual.stream_of(batch).residual)
        with torch.npu.stream(expert):
            _record(expert, moe_input, logits)
            shared = None
            if self.padding is not None:
                _record(expert, q, scale)
                shared = (q, scale, ready, self.padding)
            output = layer.mlp(
                moe_input,
                router_logits=logits,
                shared=shared,
            )
            _record(main, *output)
        main.wait_stream(expert)
        main.wait_stream(dense)
        return output, hidden, indices


def prepare_retrieval():
    try:
        from sgl_kernel_npu.operators.indexer import load_longcat_lsa
    except ImportError as exc:
        raise ImportError(
            "SGLANG_NPU_LONGCAT_DECODE needs the LongCat kernels from sgl-kernel-npu"
        ) from exc

    return has_28_cores(torch.npu.current_stream()) and load_longcat_lsa()


def retrieve(indexer, query, key, weights, lengths, pages, width, cache):
    """Use a single device-side tiling plan across layers of a uniform batch."""
    from sgl_kernel_npu.operators.indexer import longcat_lsa, prepare_longcat_lsa

    if not (
        cache.get("exact")
        and (indexer.num_init_tokens, indexer.num_local_tokens, indexer.index_topk)
        == (16, 1024, 2048)
        and 1 <= lengths.numel() <= 4
        and lengths.ndim == 1
        and query.shape == (lengths.numel() * width, 32, 128)
        and weights.numel() == query.size(0) * 32
        and key.ndim == 4
        and key.shape[1:] == (128, 1, 128)
        and query.dtype == key.dtype == torch.bfloat16
        and query.is_contiguous()
        and key.is_contiguous()
        and pages.ndim == 2
        and pages.size(0) == lengths.numel()
        and 0 < pages.size(1) <= 8192
        and pages.device == query.device
    ):
        return None
    identity = ("lsa", lengths, pages, width)
    if identity not in cache:
        lens = lengths.to(device=query.device, dtype=torch.int32)
        cache[identity] = (
            lens,
            pages.int().contiguous(),
            prepare_longcat_lsa(lens, width),
        )
    lens, table, plan = cache[identity]
    return longcat_lsa(
        query,
        key,
        weights.float().reshape(-1, 32).contiguous(),
        table,
        lens,
        width,
        metadata=plan,
    )
