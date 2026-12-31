"""Opt-in A5 projection paths for DeepSeek V4.1 Flash."""

import torch
from sgl_kernel_npu.operators import matmul as npu_matmul_ops
from sgl_kernel_npu.operators import quant as npu_quant_ops

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel


def _pack_scales(scales, rows, k):
    # Two adjacent group-32 exponents form a word. DeepGEMM checks both
    # strides even for a single row, where contiguous() can be a no-op.
    words = scales.contiguous().view(torch.int16).reshape(rows, k // 64)
    if rows == 1 or k == 64:
        return words.as_strided(words.shape, (1, rows))
    return words.T.contiguous().T


def prepare_fp8_projection(layer):
    """Reuse MXFP8 bytes after CANN weight processing, without requantizing."""
    weight = layer.weight
    if (
        weight.dtype != torch.float8_e4m3fn
        or layer.bias is not None
        or getattr(layer, "gather_output", False)
    ):
        return None
    scale = getattr(layer, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(layer, "weight_scale", None)
    if scale is None:
        return None
    k = layer.input_size
    n = getattr(layer, "output_size_per_partition", layer.output_size)
    if k % 64:
        return None
    # Online and offline Ascend linear methods expose transposed views.
    if weight.shape == (k, n) and scale.shape == (k // 64, n, 2):
        weight, scale = weight.T, scale.transpose(0, 1)
    if weight.shape != (n, k):
        return None
    if scale.shape not in ((n, k // 32), (n, k // 64, 2)):
        # A block-FP8 checkpoint can share one UE8M0 scale across many rows.
        quant_config = getattr(layer.quant_method, "quant_config", None)
        block = getattr(quant_config, "weight_block_size", None)
        if block is None or block[1] % 32 or k % block[1]:
            return None
        bn, bk = block
        if scale.shape != ((n + bn - 1) // bn, k // bk):
            return None
        scale = scale.repeat_interleave(bn, 0)[:n].repeat_interleave(bk // 32, 1)
    if scale.dtype == torch.float32:
        bits = scale.contiguous().view(torch.int32)
        if (bits & 0x807FFFFF).any().item():
            return None
        scale = (bits >> 23).to(torch.uint8)
    elif scale.dtype != torch.uint8 and scale.dtype != torch.float8_e8m0fnu:
        return None
    return weight.detach().contiguous(), _pack_scales(scale.detach(), n, k)


def _quantize(x):
    q, scale = npu_quant_ops.dynamic_mx_quant(
        x.contiguous(), dst_type=torch.float8_e4m3fn
    )
    return q, _pack_scales(scale, *q.shape)


def quantize_shared_q(attn, x):
    """Prepare once on the producer stream before signalling query readiness."""
    if (
        attn.indexer is not None
        and getattr(attn.wq_b, "_npu_deepgemm_weight", None) is not None
        and getattr(attn.indexer.wq_b, "_npu_deepgemm_weight", None) is not None
        and x.numel()
        and x.dtype == torch.bfloat16
    ):
        return _quantize(x)
    return None


def project_wq_b(linear, x, quant=None):
    # For a standalone Flash WQ-B only M=1 avoids a scale transpose.
    if quant is None and x.shape[0] > 1:
        return linear(x)[0]
    return project_index_q(linear, x, quant)


def project_index_q(linear, x, quant=None):
    weight = getattr(linear, "_npu_deepgemm_weight", None)
    if weight is None or not x.numel() or x.dtype != torch.bfloat16:
        return linear(x)[0]
    if quant is None:
        quant = _quantize(x)
    elif quant[0].shape[0] != x.shape[0]:
        # TP padding is excluded from the indexer. Restore exact MN strides.
        rows = x.shape[0]
        data, scale = quant
        packed = torch.empty_strided(
            (rows, scale.size(1)), (1, rows), dtype=scale.dtype, device=scale.device
        )
        packed.copy_(scale[:rows])
        quant = data[:rows], packed
    return npu_matmul_ops.fp8_gemm_nt(quant, weight)


def project_wkv(linear, x):
    if x.shape[0] > 128 or x.dtype != torch.bfloat16 or not x.numel():
        return linear(x)[0]
    return npu_matmul_ops.fp8_gemm_nt(_quantize(x), linear._npu_deepgemm_weight)


def project_head(x, weight, dtype, out=None):
    if out is not None and (out.dtype != dtype or not out.is_contiguous()):
        out = None
    return npu_matmul_ops.bf16_gemm_nt(x.contiguous(), weight, out_dtype=dtype, out=out)


def _prepare(linear, shapes):
    weight = prepare_fp8_projection(linear)
    if weight is None:
        return False
    linear._npu_deepgemm_weight = weight
    linear._derived_weight_cache_error = (
        "DeepGEMM caches packed MXFP8 scales. Reload the model to update these weights."
    )
    shapes.add(tuple(weight[0].shape))
    return True


def setup_projections(model):
    """Called after quantization by both the target and DSpark loaders."""
    config = model.config
    if (
        config.model_type != "deepseek_v41"
        or config.hidden_size != 5120
        or not is_npu_arch35()
    ):
        return
    head = envs.SGLANG_NPU_DSV41_BF16_LM_HEAD.get()
    wq_b = envs.SGLANG_NPU_DSV41_FP8_WQ_B.get()
    wkv = envs.SGLANG_NPU_DSV41_FP8_ENGRAM.get()
    if (
        not (head or wq_b or wkv)
        or get_lora().enable_lora
        or batch_invariant_or_deterministic()
    ):
        return

    from sglang.srt.layers.engram import Engram
    from sglang.srt.models.deepseek_v4 import MqaAttentionBase

    fp8_shapes = set()
    if wq_b or wkv:
        for module in model.modules():
            if wq_b and isinstance(module, MqaAttentionBase):
                _prepare(module.wq_b, fp8_shapes)
                indexer = getattr(module, "indexer", None)
                if indexer is not None:
                    _prepare(indexer.wq_b, fp8_shapes)
            elif (
                wkv and isinstance(module, Engram) and _prepare(module.wkv, fp8_shapes)
            ):
                module.npu_wkv = project_wkv

    bf16_shapes = []
    if head:
        processor = getattr(model, "logits_processor", None)
        weight = getattr(model.lm_head, "weight", None)
        if processor is None:
            # A shared DSpark vocabulary can be attached after this hook.
            if not model._use_fp32_lm_head:
                model.npu_lm_head = project_head
                if weight is not None and weight.dtype == torch.bfloat16:
                    bf16_shapes.append((*weight.shape, torch.bfloat16))
        elif (
            weight is not None
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.shape[0] % 16 == 0
            and not processor.use_fp32_lm_head
            and processor.rl_on_policy_target is None
        ):
            processor.npu_lm_head = project_head
            if not processor.do_tensor_parallel_all_gather:
                processor.use_fp32_lm_head_output = True
            bf16_shapes.append((*weight.shape, processor._logits_dtype(weight.dtype)))

    if envs.SGLANG_NPU_DSV41_DEEPGEMM_PRECOMPILE.get() and (bf16_shapes or fp8_shapes):
        _precompile(bf16_shapes, fp8_shapes)


def _precompile(bf16_shapes, fp8_shapes):
    from sgl_kernel_npu.operators.matmul.gemm_nt import precompile_gemm_nt

    graphs = get_exec().graph.cuda_graph_config
    sizes = set(graphs.decode.bs or ()) | set(graphs.prefill.bs or ())
    group = get_parallel().tp_group
    local = min(group.world_size, torch.npu.device_count())
    shard = slice(group.rank_in_group % local, None, local)
    bf16 = [
        (m, *shape)
        for shape in bf16_shapes
        for m in sorted(sizes | {1, 16, 32, 64, 128, 256, 512})
    ]
    fp8 = [
        (m, *shape)
        for shape in sorted(fp8_shapes)
        for m in sorted(sizes | {1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096})
    ]
    precompile_gemm_nt(bf16[shard], fp8[shard])
    if group.world_size > 1:
        group.barrier()
