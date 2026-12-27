from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops._cuda_arch_guard import (
    SM100_SM103_CAPABILITIES,
    is_cuda_sm_in,
)


@cache_once
def _local_rows_module():
    import flashinfer
    from filelock import FileLock
    from flashinfer.fused_moe.core import _build_trtllm_moe_namespace
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec
    from flashinfer.jit.fused_moe import trtllm_gen_fused_moe_build_inputs
    from flashinfer.jit.utils import write_if_different

    if flashinfer.__version__ != "0.7.3":
        raise RuntimeError("TRTLLM local-row MoE requires FlashInfer 0.7.3")
    if not is_cuda_sm_in(SM100_SM103_CAPABILITIES):
        raise RuntimeError("TRTLLM local-row MoE requires SM100 or SM103")

    source_path = (
        jit_env.FLASHINFER_CSRC_DIR
        / "fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu"
    )
    source = source_path.read_text()
    kernel = (
        Path(__file__).resolve().parents[2] / "jit/csrc/moe/trtllm_local_rows.cuh"
    ).read_text()
    launch = """    const dim3 grid(gridSizeX, gridSizeY, data.topK);

    LAUNCH_ACTIVATION(data, activationDeepSeekKernel, numTokensPerCta, grid,
                      DEEP_SEEK_ACTIVATION_NUM_THREADS_PER_CTA, 0, stream);"""
    replacement = """    int const localGridY =
        std::min(8192, (data.numTokens * data.topK + numTokensPerCta - 1) / numTokensPerCta);
    const dim3 grid(gridSizeX, localGridY, 1);
    LAUNCH_ACTIVATION(data, ::sglang::activationDeepSeekLocalRowsKernel, numTokensPerCta,
                      grid, DEEP_SEEK_ACTIVATION_NUM_THREADS_PER_CTA, 0, stream);"""
    entry = "void run(Data const& data, void* stream) {"
    if source.count(launch) != 1 or source.count(entry) != 4:
        raise RuntimeError("Unsupported FlashInfer TRTLLM activation source layout")
    source = source.replace(launch, replacement, 1).replace(
        entry,
        "}\n}\n" + kernel + "\nnamespace moe::dev {\nnamespace activation {\n" + entry,
        1,
    )
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    name = f"sglang_trtllm_moe_local_rows_{digest}"
    sources, cflags, include_paths = trtllm_gen_fused_moe_build_inputs(name)
    generated = jit_env.FLASHINFER_GEN_SRC_DIR / name
    generated.mkdir(parents=True, exist_ok=True)
    adapted = generated / source_path.name
    with FileLock(str(generated / "source.lock")):
        write_if_different(adapted, source)
    sources = [adapted if path == source_path else path for path in sources]
    spec = gen_jit_spec(
        name,
        sources,
        extra_cuda_cflags=cflags,
        extra_include_paths=include_paths,
    )
    return _build_trtllm_moe_namespace(spec)


def trtllm_fp8_block_scale_local_rows(
    *,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: float | None,
    routing_logits: torch.Tensor | None = None,
    topk_ids: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    routing_bias: torch.Tensor | None = None,
    n_group: int | None = None,
    topk_group: int | None = None,
    gemm1_alpha: torch.Tensor | None = None,
    gemm1_beta: torch.Tensor | None = None,
    gemm1_clamp_limit: torch.Tensor | None = None,
    routing_method_type: int = 0,
    use_shuffled_weight: bool = False,
    weight_layout: int = 0,
    enable_pdl: bool | None = None,
    tune_max_num_tokens: int = 8192,
    fp8_quantization_type=None,
    activation_type: int | None = None,
) -> None:
    """Finalized block-FP8 MoE with activation work over local permuted rows.

    Uses FlashInfer 0.7.3's routing, GEMMs, scales and finalize unchanged. The
    output is BF16; inputs and routing follow its block-scale MoE contract.
    """
    from flashinfer.fused_moe.core import (
        ActivationType,
        Fp8QuantizationType,
        RoutingInputMode,
        _validate_fp8_block_scale_gemm1_activation_params,
    )

    if fp8_quantization_type is None:
        fp8_quantization_type = Fp8QuantizationType.DeepSeekFp8
    if activation_type is None:
        activation_type = ActivationType.Swiglu
    if (
        fp8_quantization_type != Fp8QuantizationType.DeepSeekFp8
        or activation_type != ActivationType.Swiglu
        or use_shuffled_weight
    ):
        raise ValueError("Local-row MoE requires unshuffled block-FP8 SwiGLU weights")
    _validate_fp8_block_scale_gemm1_activation_params(
        fp8_quantization_type,
        activation_type,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
    )
    weights = None
    if routing_logits is not None:
        routing_mode = RoutingInputMode.FromLogits
    elif isinstance(topk_ids, tuple):
        topk_ids, weights = topk_ids
        routing_mode = RoutingInputMode.UnpackedPrecomputed
    else:
        routing_mode = RoutingInputMode.PackedPrecomputed
    _local_rows_module().trtllm_fp8_block_scale_moe(
        routing_input_mode=routing_mode,
        routing_logits=routing_logits,
        topk_ids=topk_ids,
        expert_weights=weights,
        routing_bias=routing_bias,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        gemm1_weights=gemm1_weights,
        gemm1_weights_scale=gemm1_weights_scale,
        gemm1_lora_delta=None,
        gemm1_bias=None,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        gemm2_weights=gemm2_weights,
        gemm2_weights_scale=gemm2_weights_scale,
        gemm2_bias=None,
        output=output,
        num_experts=num_experts,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=routed_scaling_factor,
        routing_method_type=routing_method_type,
        use_shuffled_weight=False,
        weight_layout=weight_layout,
        enable_pdl=enable_pdl,
        tune_max_num_tokens=tune_max_num_tokens,
        fp8_quantization_type=fp8_quantization_type,
        activation_type=activation_type,
    )
