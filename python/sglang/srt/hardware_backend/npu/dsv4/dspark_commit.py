"""Ascend 950 DSpark commit for the V4 FP8 draft ring."""

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported


def _supports_commit(attn, first):
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
        npu_w8a8_mxfp8_linear,
    )

    w = attn.wkv
    method = w.quant_method
    scale = getattr(w, "weight_scale_inv", None)
    width = first.hidden_size
    return (
        attn.freqs_cis is first.freqs_cis
        and attn.eps == first.eps
        and w.bias is None
        and w.weight.dtype == torch.float8_e4m3fn
        and w.weight.shape == (width, 512)
        and scale is not None
        and scale.shape == (width // 64, 512, 2)
        and scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
        and attn.kv_norm.weight.dtype == torch.bfloat16
        and (
            isinstance(method, NPUMXFP8LinearMethod)
            or isinstance(
                getattr(getattr(w, "scheme", None), "kernel", None),
                NPUMXFP8LinearMethod,
            )
            or (
                getattr(method, "block_quant", False)
                and getattr(method, "w8a8_block_fp8_linear", None)
                is npu_w8a8_mxfp8_linear
            )
        )
    )


def create(stages):
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import uses_draft_swa_ring

    if len(stages) != 3 or not uses_draft_swa_ring():
        return None
    try:
        from sgl_kernel_npu.operators.speculative import dspark_commit_kv
    except ImportError:
        return None

    attns = [stage.self_attn for stage in stages]
    first = attns[0]
    if (
        not is_npu_op_supported(dspark_commit_kv)
        or first.hidden_size % 128
        or first.rope_head_dim != 64
        or not all(_supports_commit(a, first) for a in attns)
    ):
        return None
    return DSparkKVCommit(attns, dspark_commit_kv)


class DSparkKVCommit:
    def __init__(self, attns, op):
        self.attns = attns
        self.op = op
        self.linears = [a.wkv for a in attns]
        self.rope = Dsv4NpuRoPE.for_freqs(attns[0].freqs_cis)
        self.rope.ensure_tables(torch.bfloat16)
        self.weights = self.scales = self.gamma = None
        self.refresh_weights()

    @torch.inference_mode()
    def refresh_weights(self):
        # Keep the packed storage captured by the graph across online updates.
        self.weights = torch.cat(
            [w.weight.t().view(torch.uint8) for w in self.linears], out=self.weights
        )
        self.scales = torch.cat(
            [
                w.weight_scale_inv.transpose(0, 1).view(torch.uint8)
                for w in self.linears
            ],
            out=self.scales,
        )
        self.gamma = torch.stack([a.kv_norm.weight for a in self.attns], out=self.gamma)

    def __call__(self, draft, main_hidden, swa_loc, positions, pool):
        ring = pool.swa_kv_pool
        if (
            pool.swa_req_ring_size is None
            or pool.request_window is not None
            or getattr(pool, "layer_shard_enabled", False)
            or ring is None
            or ring.layout is not NPUDSV4KVLayout.V4_FP8
            or ring.kv_cache_total_dim != 608
            or main_hidden.dtype != torch.bfloat16
        ):
            return False
        if not main_hidden.shape[0]:
            return True

        # Include only the first padding row, the draft ring's sink for masked slots.
        caches = [
            pool.get_swa_raw_buffer(a.layer_id)
            .view(torch.uint8)
            .view(-1, ring.kv_cache_total_dim)[: ring.size + 1]
            for a in self.attns
        ]
        projected = draft._project_main_hidden(main_hidden, use_low_latency=False)
        x = draft._commit_kv_input(projected, self.linears, use_low_latency=False)
        cos, sin = self.rope.get_cos_sin(positions, torch.bfloat16, allow_build=False)
        self.op(
            x.contiguous(),
            self.weights.view(torch.float8_e4m3fn),
            self.scales,
            self.gamma,
            cos,
            sin,
            swa_loc.contiguous(),
            caches=caches,
            eps=self.attns[0].eps,
        )
        return True
