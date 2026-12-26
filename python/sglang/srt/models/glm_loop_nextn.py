# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The GLM LoopLM MTP/NextN draft head."""

from __future__ import annotations

import logging
from typing import Iterable, Optional, Tuple

import torch

from sglang.srt.configs.glm_loop import resolve_glm_loop_layout
from sglang.srt.layers.attention.dsa.dsa_loop import PaddedQueryBuffer
from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion import (
    CustomAllReduceFusion,
    install_terminal_finalize,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_nextn import DeepseekModelNextN
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.glm5_next import (
    _PUSH_AR_MAX_FINALIZE_ROWS,
    _PUSH_AR_MAX_ROWS,
    _PUSH_AR_MULTINODE_MAX_ROWS,
    Glm5NextForConditionalGeneration,
    _uses_push_ar_fusion,
)
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
from sglang.srt.models.glm_loop import (
    attach_padded_query_buffer,
    iter_glm_loop_nextn_weights,
)

logger = logging.getLogger(__name__)


class _GlmLoopModelNextN(DeepseekModelNextN):
    def __init__(
        self,
        config,
        quant_config=None,
        prefix: str = "",
        *,
        fuse_eh_norm: bool = True,
        query_buffer: PaddedQueryBuffer,
    ) -> None:
        super().__init__(
            config,
            quant_config=quant_config,
            prefix=prefix,
            fuse_eh_norm=fuse_eh_norm,
        )
        self._query_buffer = query_buffer

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # PrefillCudaGraphRunner and EagerRunner._execute_extend_cp invoke
        # model.model.forward directly, so query_buffer cleanup lives here.
        try:
            return super().forward(
                input_ids, positions, forward_batch, input_embeds=input_embeds
            )
        finally:
            self._query_buffer.reset()

    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        try:
            super().forward_kv_only(
                input_ids, positions=positions, forward_batch=forward_batch
            )
        finally:
            self._query_buffer.reset()


class GlmLoopForConditionalGenerationNextN(Glm5NextForConditionalGenerationNextN):
    supports_pd_decode_metadata_only_mm_inputs = True
    # enorm/hnorm run on RMSNorm like every target norm, so the draft keeps the
    # reference's eh_proj input bit for bit.
    fuse_eh_norm = False
    # A per-layer quantization map names the checkpoint shards of the fused
    # projections; the loader resolves the draft's through the target's mapping.
    packed_modules_mapping = Glm5NextForConditionalGeneration.packed_modules_mapping

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        self.query_buffer = PaddedQueryBuffer()
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        attn = self.model.decoder.self_attn
        attn.loop_force_mla = True
        attn.attn_mqa.loop_force_mla = True
        attach_padded_query_buffer(attn, self.query_buffer)
        if _uses_push_ar_fusion() and not getattr(self.config, "mhc", False):
            decoder = self.model.decoder
            defers_finalize = (
                isinstance(decoder.mlp, DeepseekV2MoE)
                and (
                    decoder.mlp.experts.supports_deferred_finalize
                    or decoder.mlp.experts.supports_routed_deferred_finalize
                )
                and decoder.mlp.num_fused_shared_experts == 0
                and not decoder.mlp._shared_expert_tp1
            )
            fusion = CustomAllReduceFusion(
                hidden_size=self.config.hidden_size,
                max_rows=_PUSH_AR_MAX_ROWS,
                multinode_max_rows=_PUSH_AR_MULTINODE_MAX_ROWS,
                max_finalize_rows=_PUSH_AR_MAX_FINALIZE_ROWS,
                defers_finalize=defers_finalize,
            )
            with layer_stack():
                decoder.attn_boundary, decoder.ffn_boundary = decoder._build_stages(
                    input_layernorm=decoder.input_layernorm,
                    post_attention_layernorm=decoder.post_attention_layernorm,
                    qkv_latent_func=decoder.self_attn.prepare_qkv_latent,
                    fusions=fusion,
                )
            self.model.finalize_norm = install_terminal_finalize(
                [decoder], self.model.shared_head.norm
            )

    def _build_model(self, config, quant_config, prefix: str) -> _GlmLoopModelNextN:
        return _GlmLoopModelNextN(
            config,
            quant_config=quant_config,
            prefix=prefix,
            fuse_eh_norm=self.fuse_eh_norm,
            query_buffer=self.query_buffer,
        )

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        """Module-name rules for the draft, keyed on physical and expanded MTP ids."""
        layout = _require_layout(config)
        physical = layout.physical_layers
        draft_rules: dict[str, str] = {}
        for ckpt_prefix in (
            f"model.language_model.layers.{physical}",
            f"model.layers.{physical}",
            f"model.layers.{layout.effective_layers}",
        ):
            # eh_proj/enorm/hnorm sit beside the block under `model`.
            draft_rules[f"{ckpt_prefix}.eh_proj"] = "model.eh_proj"
            draft_rules[f"{ckpt_prefix}.enorm"] = "model.enorm"
            draft_rules[f"{ckpt_prefix}.hnorm"] = "model.hnorm"
            draft_rules[ckpt_prefix] = "model.decoder"
        return Glm5NextForConditionalGeneration.hf_to_sglang_mapper | WeightsMapper(
            orig_to_new_substr=draft_rules,
        )

    def precompile_kernels_after_loading(self) -> None:
        from sglang.kernels.ops.layernorm.norm import (
            RMSNormMode,
            can_use_dual_rmsnorm_mxfp8_g32,
            can_use_rmsnorm_mxfp8_g32,
            precompile_dual_rmsnorm_mxfp8_g32,
            precompile_rmsnorm,
        )
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.layers.moe.mega_moe import (
            should_auto_fuse_mega_moe_shared_experts,
        )
        from sglang.srt.layers.quantization.mxfp8_input import (
            accepts_mxfp8_swizzled_input,
        )
        from sglang.srt.runtime_context import get_parallel, get_platform
        from sglang.srt.utils.log_utils import log_info_on_rank0

        if not get_platform().is_sm100 or getattr(self.config, "mhc", False):
            return
        decoder = self.model.decoder
        q_a_enabled = False
        enable_mx = getattr(decoder.self_attn, "enable_q_a_norm_mxfp8", None)
        if enable_mx is not None and enable_mx():
            q_a_enabled = True

        qkv_proj = getattr(decoder.self_attn, "fused_qkv_a_proj_with_mqa", None)
        qkv_takes_mxfp8 = accepts_mxfp8_swizzled_input(qkv_proj)
        ffn_proj = getattr(
            getattr(decoder.mlp, "shared_experts", None), "gate_up_proj", None
        ) or getattr(decoder.mlp, "gate_up_proj", None)
        ffn_takes_mxfp8 = accepts_mxfp8_swizzled_input(ffn_proj)
        fused_shared_decode = getattr(
            decoder.mlp, "_supports_fused_shared_mxfp8_decode", False
        )
        if fused_shared_decode:
            decoder.mlp._get_fused_shared_mxfp8_weights()

        fusion = getattr(decoder.__dict__.get("attn_boundary"), "fusions", None)
        if isinstance(fusion, CustomAllReduceFusion):
            if qkv_takes_mxfp8:
                fusion.attn_input_mxfp8 = True
            if ffn_takes_mxfp8 and not fused_shared_decode:
                fusion.ffn_input_mxfp8 = True

        can_mxfp8_norm = can_use_rmsnorm_mxfp8_g32(
            self.config.hidden_size, torch.bfloat16
        )
        input_norm_enabled = False
        if (
            can_mxfp8_norm
            and type(decoder.input_layernorm) is RMSNorm
            and qkv_takes_mxfp8
        ):
            decoder.input_layernorm._attach_mxfp8_g32 = True
            input_norm_enabled = True

        skip_post_norm_mxfp8 = isinstance(decoder.mlp, DeepseekV2MoE) and (
            should_auto_fuse_mega_moe_shared_experts(decoder.mlp)
            or get_parallel().attn_cp_size > 1
        )
        post_norm_enabled = False
        if (
            can_mxfp8_norm
            and type(decoder.post_attention_layernorm) is RMSNorm
            and ffn_takes_mxfp8
            and not skip_post_norm_mxfp8
        ):
            decoder.post_attention_layernorm._attach_mxfp8_g32 = True
            post_norm_enabled = True

        if q_a_enabled or input_norm_enabled or post_norm_enabled:
            log_info_on_rank0(
                logger,
                "GLM LoopLM NextN MXFP8 inputs: "
                f"q_a_norm={int(q_a_enabled)}, "
                f"input_norm={int(input_norm_enabled)}, "
                f"post_norm={int(post_norm_enabled)}",
            )
        if q_a_enabled:
            precompile_rmsnorm(
                self.config.q_lora_rank,
                torch.bfloat16,
                RMSNormMode.PLAIN,
                False,
                mxfp8_g32=True,
            )
            if can_use_dual_rmsnorm_mxfp8_g32(
                self.config.q_lora_rank, self.config.kv_lora_rank, torch.bfloat16
            ):
                precompile_dual_rmsnorm_mxfp8_g32(
                    self.config.q_lora_rank,
                    self.config.kv_lora_rank,
                    torch.bfloat16,
                )
        if input_norm_enabled or post_norm_enabled:
            precompile_rmsnorm(
                self.config.hidden_size,
                torch.bfloat16,
                RMSNormMode.PLAIN,
                False,
                mxfp8_g32=True,
            )
            precompile_rmsnorm(
                self.config.hidden_size,
                torch.bfloat16,
                RMSNormMode.FUSED_ADD,
                False,
                mxfp8_g32=True,
            )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        layout = _require_layout(self.config)
        return super().load_weights(iter_glm_loop_nextn_weights(weights, layout))


def _require_layout(config):
    layout = resolve_glm_loop_layout(getattr(config, "text_config", config))
    if layout is None:
        raise ValueError(
            "GlmLoopForConditionalGenerationNextN requires the loop_* layout "
            "fields in the checkpoint config"
        )
    return layout


EntryClass = [GlmLoopForConditionalGenerationNextN]
