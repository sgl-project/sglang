"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

import functools
import logging
from typing import cast

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.utils import copy_or_rebind_param


def _align_fp4_moe_weights_for_flashinfer_trtllm(layer) -> None:
    """Align Muse's ``[w1, w3]`` checkpoint layout in-place.

    The kernel permutation interleaves gated rows but does not exchange the
    checkpoint's logical gate/up halves. Muse therefore performs the explicit
    ``[w1, w3] -> [w3, w1]`` reorder before the standard shuffle. The aligned
    tensors replace the canonical parameters so the model keeps only one copy.
    """
    from sglang.srt.layers.quantization.utils import (
        prepare_static_weights_for_trtllm_fp4_moe,
        reorder_w1w3_to_w3w1,
    )
    from sglang.srt.layers.utils import copy_or_rebind_param

    w13_weight = cast(torch.Tensor, layer.gate_up_proj)
    w2_weight = cast(torch.Tensor, layer.down_proj)
    w13_weight_scale = cast(torch.Tensor, layer.gate_up_proj_weight_scale)
    w2_weight_scale = cast(torch.Tensor, layer.down_proj_weight_scale)

    if layer.moe_runner_config.is_gated:
        w13_weight, w13_weight_scale = reorder_w1w3_to_w3w1(
            w13_weight, w13_weight_scale
        )

    (
        gemm1_weights_fp4_shuffled,
        gemm1_scales_fp4_shuffled,
        gemm2_weights_fp4_shuffled,
        gemm2_scales_fp4_shuffled,
    ) = prepare_static_weights_for_trtllm_fp4_moe(
        w13_weight,
        w2_weight,
        w13_weight_scale,
        w2_weight_scale,
        w2_weight.size(-2),
        w13_weight.size(-2) // 2,
        w13_weight.size(0),
        is_gated=layer.moe_runner_config.is_gated,
    )

    copy_or_rebind_param(layer, "gate_up_proj", gemm1_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(layer, "down_proj", gemm2_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(
        layer, "gate_up_proj_weight_scale", gemm1_scales_fp4_shuffled.contiguous()
    )
    copy_or_rebind_param(
        layer, "down_proj_weight_scale", gemm2_scales_fp4_shuffled.contiguous()
    )

    # The up-projection (w3), not the gate (w1), supplies TRT-LLM's extra
    # GEMM1-output dequantization factor before GEMM2 requantization.
    w2_input_scale_quant = cast(torch.Tensor, layer.w2_input_scale_quant)
    w13_weight_scale_2 = cast(torch.Tensor, layer.gate_up_proj_weight_scale_2)
    if (
        layer.moe_runner_config.is_gated
        and w13_weight_scale_2.dim() == 2
        and w13_weight_scale_2.shape[1] >= 2
    ):
        w13_input_scale = (1.0 / layer.w13_input_scale_quant).to(torch.float32)
        g1_scale_c = (
            w13_input_scale * w13_weight_scale_2[:, 1] * w2_input_scale_quant
        ).to(torch.float32)
    else:
        g1_alphas = cast(torch.Tensor, layer.g1_alphas)
        g1_scale_c = (w2_input_scale_quant * g1_alphas).to(torch.float32)
    copy_or_rebind_param(layer, "g1_scale_c", g1_scale_c.contiguous())


logger = logging.getLogger(__name__)
_LOGGED_EXPERT_PATHS = set()
# Devices with a repacked fused W4A16 layer whose kernels' shared workspace is not
# allocated yet: init_fused_w4a16_runtime() allocates it once loading has ended.
_PENDING_RUNTIME_DEVICES = set()


def init_fused_w4a16_runtime() -> None:
    """Allocate the fused W4A16 kernels' shared workspace (~1 GiB) once per device
    that repacked a layer, sized for the largest SP chunk. The model calls it after
    loading, when every post-load staging context has released its layer's native
    expert weights, so it never adds to a layer's two copies, for any number of
    fused layers."""
    if not _PENDING_RUNTIME_DEVICES:
        return
    from sglang.kernels.ops.moe.muse_spark_nvfp4_w4a16_moe import (
        init_runtime,
    )
    from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
    from sglang.srt.layers.muse_spark.muse_spark_sp_experts import max_tokens
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

    saver = TorchMemorySaverAdapter.create(
        enable=get_exec().features.enable_memory_saver
    )
    for device in _PENDING_RUNTIME_DEVICES:
        init_runtime(
            device, max_tokens(), scratch_region=saver.region(GPU_MEMORY_TYPE_WEIGHTS)
        )
    _PENDING_RUNTIME_DEVICES.clear()


def _log_expert_path(layer) -> None:
    """Once per path on TP rank 0: which kernels the Muse Spark routed experts run
    (every MoE layer shares the shape, so one line covers the model)."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.runtime_context import get_parallel

    if not isinstance(layer, MuseSpark1xFp4Experts) or get_parallel().tp_rank != 0:
        return
    path = (
        "fused W4A16"
        if layer.use_fused_w4a16
        else f"Marlin W4A16, not the fused W4A16 kernels: {layer.fused_w4a16_blocker}"
    )
    if path not in _LOGGED_EXPERT_PATHS:
        _LOGGED_EXPERT_PATHS.add(path)
        logger.info("Muse Spark routed experts: %s", path)


@functools.cache
def _localized_moe_streams(device_index: int):
    """One green-context stream per locality domain and its SM count, or None.

    Only SM107 with two locality domains.
    """
    from flashinfer.green_ctx import (
        get_locality_domain_count,
        split_device_green_ctx_by_locality_domain,
    )

    device = torch.device("cuda", device_index)
    if torch.cuda.get_device_capability(device) != (10, 7):
        return None
    if get_locality_domain_count(device) != 2:
        return None
    streams, resources = split_device_green_ctx_by_locality_domain(device)
    return streams, min(int(r.sm.smCount) for r in resources)


# TODO: map the block scales like the weights (no copy).
def _copy_scale_halves(scale, parts) -> None:
    halves = scale.data.view(torch.uint8).view(scale.shape[0], 2, -1)
    for d in range(2):
        parts[d].view(torch.uint8).view(scale.shape[0], -1).copy_(halves[:, d])


def _localize_weight_params(w13, w2):
    """Double-map ``(w13, w2)`` across two locality domains along dim 1, or None.

    Each parameter keeps one physical copy mapped both as its full tensor and as
    per-domain N-row shards. Returns ``(w13_parts, w2_parts)`` or ``None`` if a
    row half is not a whole number of mapping units.
    """
    from flashinfer.green_ctx import empty_split_by_locality_domain

    device = w13.device
    try:
        (w13_parts, w13_full), (w2_parts, w2_full) = (
            empty_split_by_locality_domain(w.shape, dim=1, dtype=w.dtype, dev=device)
            for w in (w13, w2)
        )
    except ValueError:  # A row half is not a whole number of mapping units.
        return None
    for param, full in ((w13, w13_full), (w2, w2_full)):
        full.copy_(param.data)
        param.data = full
    return w13_parts, w2_parts


def _localize_fp4_moe_weights(layer) -> None:
    """Give each locality domain half the N rows of every expert, in its own memory.

    Row half ``d`` of a shuffled expert is FlashInfer's localized shard ``d``. The
    weights get one copy that FlashInfer maps twice: as per-domain shards and as the
    full tensor every other path (prefill, MegaMoE) reads. Block scales are copied:
    their halves are below the mapping granularity.

    A weight reload keeps every address, so captured CUDA graphs stay valid: the
    weights are rewritten in place in the mapped memory, and only the scale copies
    are refreshed here.
    """
    from flashinfer.green_ctx import empty_per_locality_domain

    scales = (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale)
    shards = getattr(layer, "localized_moe_weights", None)
    if shards is not None:  # Reload.
        for scale, key in zip(scales, ("gemm1_weights_scale", "gemm2_weights_scale")):
            _copy_scale_halves(scale, [shard[key] for shard in shards])
        return

    parts = _localize_weight_params(layer.gate_up_proj, layer.down_proj)
    if parts is None:
        return
    w13_parts, w2_parts = parts
    device = layer.gate_up_proj.device
    sf13_parts, sf2_parts = (
        empty_per_locality_domain(
            (s.shape[0], s.shape[1] // 2, s.shape[2]), s.dtype, device
        )
        for s in scales
    )
    for scale, scale_parts in zip(scales, (sf13_parts, sf2_parts)):
        _copy_scale_halves(scale, scale_parts)
    layer.localized_moe_weights = [
        dict(
            gemm1_weights=w13_parts[d],
            gemm1_weights_scale=sf13_parts[d],
            gemm2_weights=w2_parts[d],
            gemm2_weights_scale=sf2_parts[d],
        )
        for d in range(2)
    ]
    layer.localized_moe_streams, layer.localized_moe_sm_count = _localized_moe_streams(
        device.index
    )
    if layer.use_prims_ts:
        from flashinfer.prims_ts.moe import MoePartitionResources

        layer.prims_ts_shards = (
            list(w13_parts),
            [s.reshape(-1) for s in sf13_parts],
            list(w2_parts),
            [s.reshape(-1) for s in sf2_parts],
        )
        # prims_ts' fork/join events; built before graph capture.
        layer.prims_ts_resources = MoePartitionResources(
            streams=list(layer.localized_moe_streams)
        )
    torch.cuda.empty_cache()


class MuseSparkNvFp4FusedMoEMethod(ModelOptNvFp4FusedMoEMethod):
    """Prepare Muse FP4 experts without process-global mutation or duplication."""

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        """Allocate the serialized HF expert tensors without renaming them."""
        n, h, i = num_experts, hidden_size, intermediate_size_per_partition
        group = self.quant_config.group_size
        for name, shape, dtype in (
            ("gate_up_proj", (n, 2 * i, h // 2), torch.uint8),
            ("down_proj", (n, h, i // 2), torch.uint8),
            ("gate_up_proj_weight_scale", (n, 2 * i, h // group), torch.float8_e4m3fn),
            ("down_proj_weight_scale", (n, h, i // group), torch.float8_e4m3fn),
            ("gate_up_proj_weight_scale_2", (n, 2), torch.float32),
            ("down_proj_weight_scale_2", (n,), torch.float32),
            ("gate_up_proj_input_scale", (n, 2), torch.float32),
            ("down_proj_input_scale", (n,), torch.float32),
        ):
            layer.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty(shape, dtype=dtype), requires_grad=False
                ),
            )

    # The base method's Marlin branch, and prepare_moe_nvfp4_layer_for_marlin
    # underneath it, address the experts by their pre-rename names.
    _MARLIN_PARAM_ALIASES = (
        ("w13_weight", "gate_up_proj"),
        ("w2_weight", "down_proj"),
        ("w13_weight_scale", "gate_up_proj_weight_scale"),
        ("w2_weight_scale", "down_proj_weight_scale"),
        ("w13_weight_scale_2", "gate_up_proj_weight_scale_2"),
        ("w2_weight_scale_2", "down_proj_weight_scale_2"),
    )

    def _process_weights_for_marlin(self, layer):
        for alias, native in self._MARLIN_PARAM_ALIASES:
            setattr(layer, alias, getattr(layer, native))
        result = super().process_weights_after_loading(layer)
        # Marlin repacks into freshly allocated parameters. Drop the native
        # names so the unpacked originals are freed instead of being kept
        # alive at full size alongside the repacked copies.
        for _, native in self._MARLIN_PARAM_ALIASES:
            if native in layer._parameters:
                del layer._parameters[native]
            elif hasattr(layer, native):
                delattr(layer, native)
        return result

    def _process_weights_for_fused_w4a16(self, layer) -> bool:
        """False: unsupported. Gate/up use the gate's BF16-rounded global scale, as Marlin."""
        from sglang.kernels.ops.moe.muse_spark_nvfp4_w4a16_moe import (
            repack_nvfp4_experts,
            scales_supported,
        )
        from sglang.srt.runtime_context import get_parallel

        w13_scale, w2_scale = (
            layer.gate_up_proj_weight_scale,
            layer.down_proj_weight_scale,
        )
        device = w13_scale.device
        # Return the previous fused layer's native experts (freed when its staging
        # context exited) to the driver before this repack allocates; reused for the
        # repacked copies instead, their segments fragment (~13 GB less free memory).
        torch.cuda.empty_cache()
        # one path on all ranks
        ok = torch.tensor(
            [int(scales_supported(w13_scale, w2_scale))], device=w13_scale.device
        )
        torch.distributed.all_reduce(
            ok,
            op=torch.distributed.ReduceOp.MIN,
            group=get_parallel().tp_group.device_group,
        )
        if not ok.item():
            return False
        w13 = repack_nvfp4_experts(layer.gate_up_proj, w13_scale, gate_up=True)
        w2 = repack_nvfp4_experts(layer.down_proj, w2_scale, gate_up=False)
        gs13 = layer.gate_up_proj_weight_scale_2
        gs13 = (
            (gs13[:, 0] if gs13.dim() == 2 else gs13)
            .to(torch.bfloat16)
            .float()
            .contiguous()
        )
        gs2 = layer.down_proj_weight_scale_2.to(torch.bfloat16).float().contiguous()
        for _, native in self._MARLIN_PARAM_ALIASES:
            # The post-load staging context still references the native weight; it
            # is freed when that context exits, right after this hook. The repack
            # above already held both copies, so freeing it here lowers no peak.
            layer._parameters.pop(native)
        for name, value in (
            ("w13_weight", w13),
            ("w2_weight", w2),
            ("w13_weight_scale_2", gs13),
            ("w2_weight_scale_2", gs2),
        ):
            layer.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )
        setup = layer.dynamic_guest_setup
        torch.cuda.empty_cache()
        _PENDING_RUNTIME_DEVICES.add(device)
        if setup is not None:
            setup.on_repacked()
        return True

    def process_weights_after_loading(self, layer):
        """Prepare the TRT-LLM layout from native HF parameters in place."""
        backend = getattr(self, "_moe_runner_backend", None)
        if getattr(layer, "use_fused_w4a16", False):
            layer.set_post_expert_norm(layer.post_expert_norm)
            if not layer._fused_w4a16_ready():
                layer.fused_w4a16_blocker = "the post-expert norm is not the fused form"
            elif not self._process_weights_for_fused_w4a16(layer):
                layer.fused_w4a16_blocker = (
                    "the expert weight scales are outside the fused kernel's range"
                )
            layer.use_fused_w4a16 = layer.fused_w4a16_blocker is None
            if layer.use_fused_w4a16:
                _log_expert_path(layer)
                return None
        if backend is not None and backend.is_marlin():
            _log_expert_path(layer)
            return self._process_weights_for_marlin(layer)
        input_scale = layer.gate_up_proj_input_scale.max().float()
        output_scale = layer.down_proj_input_scale.max().float()
        if self.quant_config.use_per_token_activation:
            input_scale = torch.ones_like(input_scale)
            output_scale = torch.ones_like(output_scale)
        gate_alpha, up_alpha = _compute_gemm1_alphas(
            layer.gate_up_proj_weight_scale_2, input_scale, True
        )
        copy_or_rebind_param(layer, "g1_alphas", gate_alpha)
        copy_or_rebind_param(layer, "g1_alphas_up", up_alpha)
        copy_or_rebind_param(
            layer, "g2_alphas", output_scale * layer.down_proj_weight_scale_2
        )
        copy_or_rebind_param(layer, "w13_input_scale_quant", input_scale.reciprocal())
        copy_or_rebind_param(layer, "w2_input_scale_quant", output_scale.reciprocal())
        for weight, scale in (
            (layer.gate_up_proj, layer.gate_up_proj_weight_scale),
            (layer.down_proj, layer.down_proj_weight_scale),
        ):
            if (
                scale.dtype != torch.float8_e4m3fn
                or scale.shape[-1] != weight.shape[-1] * 2 // 16
            ):
                raise ValueError(
                    "Muse NVFP4 requires one FP8 scale per 16 weight elements"
                )
        self._align_fp4_moe_weights_for_flashinfer_trtllm(layer)

    def _align_fp4_moe_weights_for_flashinfer_trtllm(self, layer) -> None:
        if getattr(layer, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                build_nvfp4_megamoe_weights,
            )

            # Capture scale metadata while gate/up order is still canonical.
            build_nvfp4_megamoe_weights(layer)
        _align_fp4_moe_weights_for_flashinfer_trtllm(layer)
        if (
            envs.SGLANG_OPT_MUSE_SPARK_LOCALIZED_MOE.get()
            and not self.quant_config.use_per_token_activation
            and _localized_moe_streams(layer.gate_up_proj.device.index) is not None
        ):
            _localize_fp4_moe_weights(layer)
        if getattr(layer, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                bind_megamoe_shared_weights,
            )

            bind_megamoe_shared_weights(layer, "nvfp4xnvfp4")


__all__ = [
    "MuseSparkNvFp4FusedMoEMethod",
    "_align_fp4_moe_weights_for_flashinfer_trtllm",
]
