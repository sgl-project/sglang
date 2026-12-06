"""Optional SM120 W4A4 fast path for ModelOpt's FlashInfer CUTLASS layout."""

from __future__ import annotations

import logging
from weakref import WeakValueDictionary

import torch

logger = logging.getLogger(__name__)

_MAX_TOKENS = 8192
# A wrapper caches weight views per layer. Only its scratch buffers can be
# shared, and only across sequential calls on the same device and stream.
_workspace_owners = WeakValueDictionary()


def _mma_scale(scale: torch.Tensor) -> torch.Tensor:
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    experts, rows, blocks = scale.shape
    return convert_sf_to_mma_layout(
        scale.contiguous().view(torch.uint8).flatten(),
        m=rows,
        k=blocks * 16,
        num_groups=experts,
        sf_vec_size=16,
    )


def _supported(layer) -> bool:
    """Restrict the opt-in to validated gated TP1/TP2 shapes and scale sharing."""
    cfg = layer.moe_runner_config
    w1, w2 = layer.w13_weight, layer.w2_weight
    return (
        not layer.is_draft
        and layer.moe_ep_size == 1
        and (layer.moe_tp_size, cfg.intermediate_size_per_partition)
        in ((1, 512), (2, 256))
        and cfg.top_k == 8
        and cfg.activation == "silu"
        and cfg.is_gated
        and not cfg.no_combine
        and not cfg.apply_router_weight_on_input
        and cfg.gemm1_clamp_limit is None
        and cfg.swiglu_limit is None
        and w1.dtype == w2.dtype == torch.uint8
        and w1.shape == (256, 2 * cfg.intermediate_size_per_partition, 1024)
        and w2.shape == (256, 2048, cfg.intermediate_size_per_partition // 2)
        and w1.is_cuda
        and torch.cuda.get_device_capability(w1.device) == (12, 0)
        and torch.equal(layer.g1_alphas, layer.g1_alphas_up)
    )


class B12xMoE:
    """Keep CUTLASS's contiguous [up, gate] weights available for fallback."""

    @classmethod
    def maybe_create(cls, layer, min_tokens: int):
        if not 1 <= min_tokens <= _MAX_TOKENS or not _supported(layer):
            return None
        return cls(layer, min_tokens)

    def __init__(self, layer, min_tokens: int):
        self.min_tokens = min_tokens
        self.intermediate_size = layer.moe_runner_config.intermediate_size_per_partition
        self.wrappers = {}
        # CUTLASS takes reciprocal input scales. B12x folds the original FC1
        # scale into the weight alpha itself, but expects FC2 already folded.
        # Preserve CUTLASS's max across experts for both activation scales.
        with torch.inference_mode(False):
            self.a1 = layer.w13_input_scale.float().max().repeat(256)
            self.a2 = layer.w2_input_scale.float().max().repeat(256)
            self.g1 = layer.w13_weight_scale_2.reshape(256, -1)[:, 0].float().clone()
            self.g2 = layer.g2_alphas.float().clone()
            self.sf1 = _mma_scale(layer.w13_blockscale_swizzled)
            self.sf2 = _mma_scale(layer.w2_blockscale_swizzled)

    def _make_wrapper(self, device, stream):
        from flashinfer.fused_moe import B12xMoEWrapper

        key = (device, stream, self.intermediate_size)
        owner = _workspace_owners.get(key)
        shared = {}
        if owner is not None:
            shared = dict(
                shared_static_workspace=owner._static_workspace,
                shared_dynamic_workspace=owner._dynamic_workspace,
                shared_output=owner._moe_output,
            )
        with torch.inference_mode(False):
            wrapper = B12xMoEWrapper(
                256,
                8,
                2048,
                self.intermediate_size,
                activation="silu",
                quant_mode="nvfp4",
                use_cuda_graph=True,
                max_num_tokens=_MAX_TOKENS,
                device=str(device),
                **shared,
            )
        if owner is None:
            _workspace_owners[key] = wrapper
            logger.info(
                "Using FlashInfer B12x NVFP4 MoE on %s for %d to %d tokens",
                device,
                self.min_tokens,
                _MAX_TOKENS,
            )
        return wrapper

    def try_run(self, layer, dispatch):
        x = dispatch.hidden_states
        if (
            not self.min_tokens <= x.shape[0] <= _MAX_TOKENS
            or x.dtype != torch.bfloat16
            or dispatch.hidden_states_scale is not None
        ):
            return None

        stream = torch.cuda.current_stream(x.device)
        wrapper = self.wrappers.get(stream)
        if wrapper is None:
            # FlashInfer prepares weight views and folds scales on first use.
            # A stream without an eager warmup must capture the CUTLASS path.
            if torch.cuda.is_current_stream_capturing():
                return None
            wrapper = self._make_wrapper(x.device, stream)
            self.wrappers[stream] = wrapper

        topk = dispatch.topk_output
        output = wrapper.run(
            x,
            layer.w13_weight,
            self.sf1,
            layer.w2_weight,
            self.sf2,
            topk.topk_ids.int().contiguous(),
            topk.topk_weights.float().contiguous(),
            w1_alpha=self.g1,
            w2_alpha=self.g2,
            input_global_scale=self.a1,
            fc2_input_scale=self.a2,
        )
        # The next layer may overwrite the wrapper's shared output before a
        # residual branch or a TP collective has finished using this result.
        return output.clone()
