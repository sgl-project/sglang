"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as mhc
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as rope
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35, is_npu_op_supported

__all__ = [
    "make_dspark_kv_commit",
    "mhc",
    "rope",
    "uses_stage_local_draft_weights",
    "stage_local_draft_weight_mapper",
    "needs_fp8_byte_gather",
    "engram_signed_root",
    "supports_engram_host_uva",
    "make_engram_offload_backend",
]


def uses_stage_local_draft_weights() -> bool:
    # The 910 export carries MTP-local QuaRot embedding/head weights;
    # the native 950 draft shares the target vocabulary.
    return not is_npu_arch35()


def stage_local_draft_weight_mapper():
    from sglang.srt.layers.quantization.modelslim.modelslim import (
        remap_dspark_weight_name_npu,
    )

    return remap_dspark_weight_name_npu


def needs_fp8_byte_gather() -> bool:
    # Ascend 950 implements neither FP8 indexing nor the E8M0 cast.
    return is_npu_arch35()


def supports_engram_host_uva() -> bool:
    # The per-rank host mapping is A2-only; A3 uses the shared mapped pool.
    return 220 <= torch.npu.get_soc_version() < 230


def make_engram_offload_backend(layout, dim: int, layer_id: int, weight_dtype):
    from sglang.srt.hardware_backend.npu.modules.engram_offload import (
        NpuEngramOffloadBackend,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    if weight_dtype == torch.uint8:
        raise ValueError("NPU Engram offload supports INT8/FP8 tables, not MXFP4")
    if weight_dtype == torch.int8 and not is_npu_arch22():
        # Only the arch22 mapped lookup accepts offloaded INT8 codes.
        raise ValueError("INT8 Engram requires device-local table shards")
    assert layout is not None, "NPU Engram offload requires the layer's EngramLayout"
    return NpuEngramOffloadBackend(layout, dim, layer_id, weight_dtype)


def engram_signed_root(magnitude: torch.Tensor, dot: torch.Tensor) -> torch.Tensor:
    if dot.device.type != "npu":
        return torch.copysign(magnitude, dot)
    # Preserve 950's numeric comparison; 910 graph capture reads the FP32
    # sign bit, including negative zero, without executing copysign.
    negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
    return torch.where(negative, -magnitude, magnitude)


_DSPARK_ROW_BYTES = 608


def _supports_dspark_commit(attn, first):
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
        npu_w8a8_mxfp8_linear,
    )

    w = attn.wkv
    method = w.quant_method
    scheme = getattr(w, "scheme", None)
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
        and scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and attn.kv_norm.weight.dtype == torch.bfloat16
        and (
            isinstance(method, NPUMXFP8LinearMethod)
            or isinstance(getattr(scheme, "kernel", None), NPUMXFP8LinearMethod)
            or (
                getattr(method, "block_quant", False)
                and getattr(method, "w8a8_block_fp8_linear", None)
                is npu_w8a8_mxfp8_linear
            )
        )
    )


def make_dspark_kv_commit(stages):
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
        not getattr(dspark_commit_kv, "supports_shared_rope", False)
        or not is_npu_op_supported(dspark_commit_kv)
        or not hasattr(torch, "float8_e8m0fnu")
        or first.hidden_size % 128
        or first.rope_head_dim != 64
        or NPUDSV4KVLayout.V4_FP8.kv_info(448, 64)[0] != _DSPARK_ROW_BYTES
        or not all(_supports_dspark_commit(a, first) for a in attns)
    ):
        return None
    return _DSparkKVCommit(attns, dspark_commit_kv)


class _DSparkKVCommit:
    def __init__(self, attns, op):
        self.attns = attns
        self.op = op
        self.linears = [a.wkv for a in attns]
        self.rope = rope.Dsv4NpuRoPE.for_freqs(attns[0].freqs_cis)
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
            or ring.kv_cache_total_dim != _DSPARK_ROW_BYTES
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
