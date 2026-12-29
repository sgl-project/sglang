"""NexN3 on the DeepSeek-V4 runtime.

NexN3 runs the DeepSeek-V4 model with two differences, each an override of a
DeepSeek-V4 build hook:

* the first ``config.n_dense_layers`` decoder layers run a dense FFN. With
  ``--moe-dense-tp-size 1`` every rank holds the whole FFN and computes only its
  own rows, which attention DP and the MoE all-to-all backends need; otherwise
  the FFN is sharded over the TP group and the layer's stage boundary sums it;
* ``hc_residual_mode="identity"`` hyper-connections keep the Sinkhorn variant's
  pre/post gates but never mix the streams, so ``hc_*_fn`` holds only the
  ``[pre; post]`` rows and two scales.

With ``hc_residual_mode="sinkhorn"`` and ``n_dense_layers=0``, every override
falls through to the stock DeepSeek-V4 behavior.
"""

import dataclasses
from typing import List, Optional, Tuple

import torch
from torch import nn

from sglang.kernels.ops.layernorm.hy4_ihc import (
    fused_hy4_ihc_post,
    fused_hy4_ihc_pre,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.layer_boundary.factories import declare_ffn
from sglang.srt.layers.layer_boundary.facts import UpdateFacts
from sglang.srt.layers.layer_boundary.layout import (
    input_scattered_configured,
    is_dense_ffn_fully_dp,
)
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
)
from sglang.srt.runtime_context import get_parallel

# The identity post gate is 2 * sigmoid(.), with no eps added.
_IDENTITY_POST_MAGNITUDE = 2.0
_IDENTITY_POST_EPS = 0.0


class NexN3DecoderLayer(DeepseekV4DecoderLayer):
    def __init__(
        self,
        config,
        layer_id: int,
        *args,
        boundary_mhc_fusions: bool = True,
        **kwargs,
    ):
        hc_identity = _is_identity_residual(config)
        super().__init__(
            config,
            layer_id,
            *args,
            # The fused post+pre kernels implement the Sinkhorn comb only.
            boundary_mhc_fusions=boundary_mhc_fusions and not hc_identity,
            **kwargs,
        )
        self.is_dense_ffn = _is_dense_ffn_layer(config=config, layer_id=layer_id)
        self.hc_identity = hc_identity
        self.batch_invariant = is_batch_invariant_mode_enabled()

    @staticmethod
    def stage_builder(config, layer_id, *, layer=None):
        attn, ffn = hc_boundary.stages(config=config, layer_id=layer_id, layer=layer)
        if layer is None and _is_identity_residual(config):
            # The config-only form reads the Sinkhorn fusion switches; a live identity
            # layer turns fusion off, so its FFN update is always applied at the exit.
            ffn = dataclasses.replace(
                ffn,
                update=UpdateFacts.of(
                    hc_boundary.HcUpdate(
                        layer=None,
                        attention=False,
                        applied_at_exit=not config.hc_pre_from_prev_sublayer,
                    )
                ),
            )
        if _is_dense_ffn_layer(config=config, layer_id=layer_id):
            # No operand transport: the boundary itself moves and sums dense rows.
            ffn = declare_ffn(
                sparse=False,
                read=ffn.read,
                update=ffn.update,
                next_layer_sparse=(
                    layer_id + 1 >= config.n_dense_layers
                    and layer_id + 1 < config.num_hidden_layers
                ),
            )
        return attn, ffn

    def _build_mlp(
        self,
        *,
        config,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        **moe_kwargs,
    ) -> nn.Module:
        if not _is_dense_ffn_layer(config=config, layer_id=self.layer_id):
            return super()._build_mlp(
                config=config, quant_config=quant_config, prefix=prefix, **moe_kwargs
            )
        replicated = is_dense_ffn_fully_dp()
        return DeepseekV2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            reduce_results=False,
            prefix=prefix,
            swiglu_limit=config.swiglu_limit,
            # A TP shard leaves its sum to the boundary, so it keeps the unfused down.
            allow_fused_down=replicated,
            parallel_group="replicated" if replicated else "tp",
        )

    def _make_hc_mixing_params(
        self, *, hc_mult: int, hidden_size: int
    ) -> Tuple[nn.Parameter, ...]:
        if not _is_identity_residual(self.config):
            return super()._make_hc_mixing_params(
                hc_mult=hc_mult, hidden_size=hidden_size
            )
        # Same order as make_hc_mixing_params: fn, fn, base, base, scale, scale;
        # identity checkpoints carry only the [pre; post] rows and no comb scale.
        rows, hc_dim = 2 * hc_mult, hc_mult * hidden_size
        return (
            nn.Parameter(torch.empty(rows, hc_dim, dtype=torch.float32)),
            nn.Parameter(torch.empty(rows, hc_dim, dtype=torch.float32)),
            nn.Parameter(torch.empty(rows, dtype=torch.float32)),
            nn.Parameter(torch.empty(rows, dtype=torch.float32)),
            nn.Parameter(torch.empty(2, dtype=torch.float32)),
            nn.Parameter(torch.empty(2, dtype=torch.float32)),
        )

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm: Optional[nn.Module] = None,
        forward_batch=None,
    ):
        if not self.hc_identity:
            return super().hc_pre(
                x=x,
                hc_fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                norm=norm,
                forward_batch=forward_batch,
            )
        y, post = fused_hy4_ihc_pre(
            x=x,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            magnitude=_IDENTITY_POST_MAGNITUDE,
            norm_eps=self.rms_norm_eps,
            hc_eps=self.hc_eps,
            post_eps=_IDENTITY_POST_EPS,
            batch_invariant=self.batch_invariant,
        )
        # No comb, so hc_post keeps the streams unmixed; the caller applies the norm.
        return y, post, None, False

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.hc_identity:
            return super().hc_post(x=x, residual=residual, post=post, comb=comb)
        return fused_hy4_ihc_post(
            output=x,
            residual=residual,
            post=post,
            batch_invariant=self.batch_invariant,
            # The released NexN3 iHC rounds the gate and gate * output to BF16.
            round_gated_output=True,
        )

    def _run_boundary_ffn(self, hidden_states, forward_batch):
        if not self.is_dense_ffn:
            return super()._run_boundary_ffn(hidden_states, forward_batch)
        return self.mlp(hidden_states, forward_batch)


class NexN3Model(DeepseekV4Model):
    decoder_layer_cls = NexN3DecoderLayer

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        # Per model, before any layer is built, so a pipeline rank that owns no
        # dense layer refuses an unsupported layout too.
        _check_dense_ffn_layout(config)
        _check_identity_residual_supported(config)
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)


class NexN3ForCausalLM(DeepseekV4ForCausalLM):
    model_cls = NexN3Model

    def _prewarm_mhc_kernels(self) -> None:
        # Identity hyper-connections never run the Sinkhorn TileLang kernels.
        if _is_identity_residual(self.config):
            self._mhc_prewarmed_at_load = True
            return
        super()._prewarm_mhc_kernels()


EntryClass = [NexN3ForCausalLM]


# ===== Dense FFN layout =====


def _is_dense_ffn_layer(*, config, layer_id: int) -> bool:
    # Not first_k_dense_replace: the V3 config this schema extends defaults it to 3.
    return layer_id < config.n_dense_layers


def _unsupported_dense_ffn_reasons(config) -> List[str]:
    # The resolved layout only; the NexN3 model overrides refuse the server flags
    # (platform, batch overlap, context parallelism) before the model is built.
    parallel = get_parallel()
    fully_dp = is_dense_ffn_fully_dp()
    return [
        reason
        for bad, reason in (
            (
                config.hc_pre_from_prev_sublayer,
                "hyper-connections that pre-mix from the previous sublayer",
            ),
            # Where stages bind input-scattered attention, not where the flag is set.
            (
                input_scattered_configured(),
                "input-scattered attention TP",
            ),
            # mHC streams stay on the attention's rows; a local FFN would
            # compute on this rank's attention-TP slice of them.
            (
                fully_dp and parallel.attn_tp_size > 1,
                "--moe-dense-tp-size 1 with an attention TP size above 1",
            ),
            (
                not fully_dp
                and (parallel.attn_dp_size > 1 or not get_moe_a2a_backend().is_none()),
                "DP attention or a MoE all-to-all backend without "
                "--moe-dense-tp-size 1",
            ),
        )
        if bad
    ]


def _check_dense_ffn_layout(config) -> None:
    if config.n_dense_layers <= 0:
        return
    unsupported = _unsupported_dense_ffn_reasons(config)
    if unsupported:
        raise NotImplementedError(
            "NexN3 dense FFN layers (n_dense_layers > 0) do not support "
            + ", ".join(unsupported)
        )


# ===== Identity hyper-connections =====


def _is_identity_residual(config) -> bool:
    # NexN3Config admits "sinkhorn" and "identity" only.
    return config.hc_residual_mode == "identity"


def _check_identity_residual_supported(config) -> None:
    if _is_identity_residual(config) and config.hc_pre_from_prev_sublayer:
        raise NotImplementedError(
            "NexN3 identity hyper-connections (hc_residual_mode=identity) do not "
            "support hyper-connections that pre-mix from the previous sublayer"
        )
