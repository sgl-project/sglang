import logging
from contextlib import nullcontext
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.deepseek_v4 import COMPRESS_RATIO_NEXTN_LAYER
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import prime_rope_cos_sin
from sglang.srt.hardware_backend.npu.utils import (
    use_npu_arch35_mxfp8_wo_a,
)
from sglang.srt.layers.attention.dsa.utils import (
    dsa_use_prefill_cp,
)
from sglang.srt.layers.cp.utils import (
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    get_global_dp_buffer_len,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_num_fused_shared_experts,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    lm_head_vp_group,
)
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models.deepseek_common.utils import _is_cuda, _is_npu
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    wo_a_fp8_gemm_enabled,
)
from sglang.srt.runtime_context import get_context, get_parallel

logger = logging.getLogger(__name__)


class DeepseekV4ModelNextN(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.config = config
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            enable_tp=not is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rms_norm_eps = config.rms_norm_eps

        self.hc_eps = config.hc_eps
        self.hc_mult = hc_mult = config.hc_mult
        hc_dim = hc_mult * config.hidden_size
        self.hc_head_fn = nn.Parameter(
            torch.empty(hc_mult, hc_dim, dtype=torch.float32)
        )
        self.hc_head_base = nn.Parameter(torch.empty(hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))

        self.e_proj = ReplicatedLinear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("e_proj", prefix),
        )
        self.h_proj = ReplicatedLinear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("h_proj", prefix),
        )
        if isinstance(quant_config, ModelSlimConfig):
            prefix = "mtp.0"
        else:
            prefix = add_prefix("decoder", prefix)

        with (
            layer_stack(final_read=hc_boundary.FinalRead())
            if _is_cuda
            else nullcontext()
        ):
            self.decoder = DeepseekV4DecoderLayer(
                config,
                layer_id=0,
                quant_config=quant_config,
                is_nextn=True,
                prefix=prefix,
                alt_streams=None,
                compress_ratio_override=COMPRESS_RATIO_NEXTN_LAYER,
            )

        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def hc_head(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        shape, dtype = x.size(), x.dtype
        x = x.flatten(1).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.rms_norm_eps)
        mixes = F.linear(x, hc_fn) * rsqrt
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)
        return y.to(dtype)

    def _remap_mm_sentinels(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """Remap MM_PAD_SHIFT_VALUE+hash sentinels to the image token id.

        Scheduler-produced multimodal positions hold hash sentinels far above
        vocab_size. They must never reach embed_tokens or the decoder's
        ID-keyed buffers. Pure-text and decode/verify forwards return the
        tensor untouched.
        """
        forward_mode = getattr(forward_batch, "forward_mode", None)
        if forward_mode is not None and (
            forward_mode.is_decode_or_idle() or forward_mode.is_target_verify()
        ):
            return input_ids
        mm_inputs = getattr(forward_batch, "mm_inputs", None)
        if getattr(forward_batch, "mm_input_embeds", None) is None and (
            mm_inputs is None or not any(x is not None for x in mm_inputs)
        ):
            return input_ids
        image_token_id = getattr(self.config, "image_token_id", None)
        if image_token_id is None or image_token_id < 0:
            image_token_id = 0
        return input_ids.masked_fill(input_ids >= MM_PAD_SHIFT_VALUE, image_token_id)

    def embed_input_ids(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        # MM positions in input_ids hold MM_PAD_SHIFT_VALUE+hash sentinels (far
        # above vocab_size). Use target-produced mm_input_embeds for these
        # positions and only call embed_tokens on the appended next-token to
        # avoid embed OOB. Mirrors DeepseekV3ModelNextN.embed_input_ids.
        input_embeds = forward_batch.mm_input_embeds
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            assert input_embeds is not None
            last_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeds[last_indices] = self.embed_tokens(input_ids[last_indices])
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        return input_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        input_ids = self._remap_mm_sentinels(input_ids, forward_batch)
        if input_embeds is None:
            hidden_states = self.embed_input_ids(input_ids, forward_batch)
        else:
            hidden_states = input_embeds

        if hidden_states.shape[0] > 0:
            n_tokens = hidden_states.shape[0]
            d = self.config.hidden_size
            hc_flat = forward_batch.spec_info.hidden_states.view(
                n_tokens * self.hc_mult, d
            )
            h_proj_out, _ = self.h_proj(self.hnorm(hc_flat))
            h_proj_hidden_states = h_proj_out.view(n_tokens, self.hc_mult, d)

            e_proj_hidden_states, _ = self.e_proj(self.enorm(hidden_states))
            hidden_states = e_proj_hidden_states[:, None, :] + h_proj_hidden_states
        else:
            hidden_states = hidden_states.unsqueeze(1).repeat(1, self.hc_mult, 1)

        if get_parallel().attn_dp_size > 1 and self.moe_a2a_backend.is_none():
            input_ids_global = torch.empty(
                (get_global_dp_buffer_len(), 1),
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            # Token IDs are replicated within an attention-TP group. Use replicate
            # gather to avoid summing duplicated IDs when attention_tp_size > 1.
            # Clone because the MAX_LEN gather may zero its local input in place.
            dp_gather_replicate(
                input_ids_global, input_ids[:, None].clone(), forward_batch
            )
            input_ids_global = input_ids_global.squeeze(-1)
        else:
            input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)
            if input_ids_global is not input_ids:
                input_ids_global = self._remap_mm_sentinels(
                    input_ids_global, forward_batch
                )

        use_prefill_cp = dsa_use_prefill_cp(forward_batch)
        if use_prefill_cp and is_cp_active(forward_batch):
            attn_backend = get_attn_backend()
            if hasattr(attn_backend, "prepare_dsv4_cp_metadata"):
                attn_backend.prepare_dsv4_cp_metadata(forward_batch)
                local_positions = getattr(
                    forward_batch, "dsv4_cp_local_positions", None
                )
                if (
                    local_positions is not None
                    and positions.shape[0] == local_positions.shape[0]
                ):
                    forward_batch.positions = positions

        if _is_npu:
            # Same per-forward rope prime as DeepseekV4Model.forward: the
            # decoder layer reads the memoized gather instead of re-gathering.
            prime_rope_cos_sin([self.decoder.self_attn], forward_batch, positions)

        if _is_cuda:
            residual_batch.start(forward_batch)
            try:
                hidden_states = self.decoder(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    input_ids=input_ids,
                    input_ids_global=input_ids_global,
                )
                hidden_states = residual_batch.read_output(
                    hidden_states, forward_batch, hc_boundary.FinalRead(), None
                )
            finally:
                residual_batch.clear(forward_batch)
        else:
            hidden_states, residual, post, comb = self.decoder(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
            )
            if residual is not None:
                # NextN has a single decoder layer, so no later layer can consume a
                # deferred fused hc_post state.
                hidden_states = self.decoder.hc_post(
                    hidden_states, residual, post, comb
                )

        pre_hc_head = hidden_states.flatten(1)

        hidden_states = self.hc_head(
            hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base
        )
        hidden_states = self.shared_head.norm(hidden_states)

        return hidden_states, pre_hc_head


class DeepseekV4ForCausalLMNextN(DeepseekV4ForCausalLM):
    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> Optional[WeightsMapper]:
        mapper = super().get_hf_to_sglang_mapper(config)
        if mapper is None:
            return None
        # The draft builds mtp.0 as model.decoder, with e_proj/h_proj beside it.
        return mapper | WeightsMapper(
            orig_to_new_prefix={
                "mtp.0.e_proj": "model.e_proj",
                "mtp.0.h_proj": "model.h_proj",
                "mtp.0.": "model.decoder.",
            }
        )

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.tp_size = get_parallel().tp_size
        self.pp_group = get_parallel().pp_group
        self.quant_config = quant_config
        self.wo_a_fp8 = wo_a_fp8_gemm_enabled(quant_config)
        self.use_npu_arch35_mxfp8_wo_a = use_npu_arch35_mxfp8_wo_a(quant_config)
        self.num_fused_shared_experts = get_num_fused_shared_experts()

        self.model = DeepseekV4ModelNextN(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        vp_group = lm_head_vp_group()
        if (
            vp_group is not None
            and config.tie_word_embeddings
            # Match the target head even inside the singleton draft PP scope.
            and get_context().config_bag("parallel").pp_size == 1
        ):
            vp_group = None
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
            use_attn_tp_group=(
                get_parallel().enable_dp_lm_head if vp_group is None else False
            ),
            tp_group=vp_group,
        )
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:
        if lm_head_vp_group() is not None:
            self.lm_head = target_lm_head

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        hidden_states, pre_hc_head = self.model(input_ids, positions, forward_batch)
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            hidden_states_before_norm=pre_hc_head,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        super().load_weights(weights, is_nextn=True)

    def post_load_weights(self, is_nextn=False, weight_names=None):
        super().post_load_weights(is_nextn=True, weight_names=weight_names)


EntryClass = [DeepseekV4ForCausalLMNextN]
