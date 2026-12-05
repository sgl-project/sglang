import math
from array import array
from collections.abc import Collection, Iterable

import torch
from torch import nn

from sglang.kernels.ops.activation.softcap import (
    softcap_inplace_logits as fused_softcap,
)
from sglang.kernels.ops.layernorm import inkling2_norm_ctrl_sm90 as norm_ctrl_sm90
from sglang.kernels.ops.layernorm import inkling2_norm_ctrl_sm120 as norm_ctrl_sm120
from sglang.kernels.ops.mamba.inkling2_sconv import (
    PREFILL_MIN_ROWS as SCONV_PREFILL_MIN_ROWS,
)
from sglang.srt.configs.inkling2 import Inkling2MMConfig, Inkling2ModelConfig
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models import inkling2_hip
from sglang.srt.models.inkling_common.inkling2_attn import (
    QKVR_PROJECTION_NAMES,
    QKVR_SHARD_GATE,
    QKVR_SHARD_K,
    QKVR_SHARD_PAD,
    QKVR_SHARD_Q,
    QKVR_SHARD_R,
    QKVR_SHARD_SINK,
    QKVR_SHARD_V,
    AttentionSources,
    Inkling2Attention,
)
from sglang.srt.models.inkling_common.inkling2_attn_res import (
    Inkling2AttnRes,
    Inkling2AttnResState,
)
from sglang.srt.models.inkling_common.inkling2_loop import (
    Inkling2MessageController,
    LoopMessageBank,
    scaled_loop_queries,
    stack_controller_weights,
)
from sglang.srt.models.inkling_common.inkling2_moe import (
    Inkling2Experts,
    Inkling2MoE,
    RoutedOutput,
)
from sglang.srt.models.inkling_common.inkling2_norm import RMSNorm
from sglang.srt.models.inkling_common.inkling2_sconv import ShortConvolution
from sglang.srt.models.inkling_common.sconv import SconvType
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_mm,
    get_parallel,
    get_platform,
    get_spec,
)

VERIFY_ROUTED_EPILOGUE_MAX_TOKENS = 32


class Inkling2DecoderLayer(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.is_local = layer_id in config.local_layer_ids
        self.fused_norms = get_platform().is_hip
        # ROCm: the routed decode epilogue sums in another order than prefill
        self.routed_epilogue = not (
            self.fused_norms and get_exec().deterministic.enable_deterministic_inference
        )
        self.attn = Inkling2Attention(
            config, layer_id, self.is_local, prefix=add_prefix("attn", prefix)
        )
        self.mlp = Inkling2MoE(
            config, layer_id, add_prefix("mlp", prefix), quant_config
        )
        norm_names = (
            ("attn_norm",)
            if self.is_local
            else ("q_input_norm", "k_input_norm", "v_input_norm")
        )
        for name in (*norm_names, "mlp_norm"):
            setattr(
                self,
                name,
                RMSNorm(
                    config.hidden_size,
                    config.rms_norm_eps,
                    pre_affine=config.pre_norm_pre_affine,
                    output_dtype=torch.bfloat16,
                ),
            )
        self.attn_sconv = ShortConvolution(
            config.hidden_size,
            config.sconv_kernel_size,
            SconvType.ATTN,
            layer_id=layer_id,
            tp_rank=0,
            tp_size=1,
        )
        self.mlp_sconv = ShortConvolution(
            config.hidden_size,
            config.sconv_kernel_size,
            SconvType.MLP,
            layer_id=layer_id,
            tp_rank=0,
            tp_size=1,
        )
        self.controllers = (
            nn.ModuleDict(
                {
                    module: Inkling2MessageController(
                        config.hidden_size, config.loop_config["gate_rank"]
                    )
                    for module in ("attn", "mlp", "k", "v")
                }
            )
            if layer_id in config.loop_core_layers
            else None
        )
        self.controller_weights = None
        self._qkv_norm_weight = None

    def _scaled_attn_res_query(self, state, kind):
        q = state.attn_res.scaled_query(kind, self.layer_id)
        if q is not None:
            return q
        raw = (
            state.attn_res.attn_query(self.layer_id)
            if kind == "attn"
            else state.attn_res.mlp_queries[self.layer_id]
        )
        return raw.float() * (raw.shape[-1] ** -0.5)

    def _attention_input(self, streams, messages):
        if messages is not None:
            # Later passes mix a separate message into each of the Q, K and V inputs,
            # so a local layer's single input stream splits into three.
            mixed = messages.mix(
                self.layer_id - self.config.loop_core_layers.start,
                streams * 3 if self.is_local else streams,
                self.controller_weights,
                "attn",
            )
            if self.is_local:
                return AttentionSources(*self.attn_norm(mixed).unbind(0))
            streams = mixed.unbind(0)
        elif self.is_local:
            return self.attn_norm(streams[0])
        norms = (
            (self.attn_norm,) * 3
            if self.is_local
            else (self.q_input_norm, self.k_input_norm, self.v_input_norm)
        )
        stacked = streams[0].new_empty(
            (3, *streams[0].shape),
            dtype=norms[0].output_dtype or streams[0].dtype,
        )
        return AttentionSources(
            *(
                norm(stream, out=out)
                for norm, stream, out in zip(norms, streams, stacked, strict=True)
            )
        )

    def _attention_input_sm90(self, state, messages):
        if not get_platform().is_sm90 or not state.blocks:
            return None, None
        pre_w = (
            self.attn_norm.pre_weight if self.is_local else self.q_input_norm.pre_weight
        )
        norm_w = self.attn_norm.weight if self.is_local else self._qkv_norm_weight
        if pre_w is not None or norm_w is None:
            return None, None
        norm_eps = self.attn_norm.eps if self.is_local else self.q_input_norm.eps
        attn_q = self._scaled_attn_res_query(state, "attn")
        if messages is not None:
            if not norm_ctrl_sm90.can_use_loop_ctrl_sm90(
                state.blocks,
                state.partial,
                messages.blocks,
                self.controller_weights,
                norm_w,
                self.config.loop_config["gate_rank"],
                normalize_values=state.attn_res.normalize_values,
            ):
                return None, None
            out, mlp_msg_w = norm_ctrl_sm90.loop_pre_attn_rmsnorm(
                state.blocks,
                state.partial,
                attn_q,
                messages.blocks,
                messages.scaled_queries[
                    self.layer_id - self.config.loop_core_layers.start
                ],
                self.controller_weights,
                norm_w,
                is_local=self.is_local,
                norm_eps=norm_eps,
            )
            return AttentionSources(*out.unbind(0)), mlp_msg_w
        if not norm_ctrl_sm90.can_use_attn_res_norm_sm90(
            state.blocks,
            state.partial,
            attn_q,
            norm_w,
            normalize_values=state.attn_res.normalize_values,
            pre_weight=pre_w,
        ):
            return None, None
        out = norm_ctrl_sm90.attn_res_norm_bf16(
            state.blocks,
            state.partial,
            None,
            attn_q,
            norm_w,
            norm_eps=norm_eps,
        )
        if self.is_local:
            return out[0], None
        return AttentionSources(*out.unbind(0)), None

    def _mlp_input_sm90(self, state, attention, messages, mlp_msg_w):
        if not get_platform().is_sm90 or self.mlp_norm.pre_weight is not None:
            return None
        is_boundary = state.attn_res.is_block_boundary(self.layer_id)
        mlp_blocks = [*state.blocks, state.partial] if is_boundary else state.blocks
        mlp_partial = attention if is_boundary else state.partial
        mlp_addend = None if is_boundary else attention
        mlp_q = self._scaled_attn_res_query(state, "mlp")
        if messages is not None:
            if (
                mlp_msg_w is None
                or not mlp_msg_w.is_cuda
                or mlp_msg_w.dtype != torch.float32
                or mlp_msg_w.shape != (mlp_partial.shape[0], 2)
                or not norm_ctrl_sm90.can_use_loop_ctrl_sm90(
                    mlp_blocks,
                    mlp_partial,
                    messages.blocks,
                    self.controller_weights,
                    self.mlp_norm.weight,
                    self.config.loop_config["gate_rank"],
                    normalize_values=state.attn_res.normalize_values,
                    addend=mlp_addend,
                )
            ):
                return None
            return norm_ctrl_sm90.loop_pre_mlp_rmsnorm(
                mlp_blocks,
                mlp_partial,
                mlp_addend,
                mlp_q,
                messages.blocks,
                mlp_msg_w,
                self.controller_weights,
                self.mlp_norm.weight,
                norm_eps=self.mlp_norm.eps,
            )
        if not norm_ctrl_sm90.can_use_attn_res_norm_sm90(
            mlp_blocks,
            mlp_partial,
            mlp_q,
            self.mlp_norm.weight,
            normalize_values=state.attn_res.normalize_values,
            pre_weight=self.mlp_norm.pre_weight,
            addend=mlp_addend,
        ):
            return None
        return norm_ctrl_sm90.attn_res_norm_bf16(
            mlp_blocks,
            mlp_partial,
            mlp_addend,
            mlp_q,
            self.mlp_norm.weight,
            norm_eps=self.mlp_norm.eps,
        )[0]

    def _attention_input_sm120(self, state, messages):
        if not get_platform().is_sm120 or not state.blocks:
            return None, None
        pre_w = (
            self.attn_norm.pre_weight if self.is_local else self.q_input_norm.pre_weight
        )
        norm_w = self.attn_norm.weight if self.is_local else self._qkv_norm_weight
        if pre_w is not None or norm_w is None:
            return None, None
        norm_eps = self.attn_norm.eps if self.is_local else self.q_input_norm.eps
        attn_q = self._scaled_attn_res_query(state, "attn")
        if messages is not None:
            if not norm_ctrl_sm120.can_use_loop_ctrl_sm120(
                state.blocks,
                state.partial,
                messages.blocks,
                self.controller_weights,
                norm_w,
                self.config.loop_config["gate_rank"],
                normalize_values=state.attn_res.normalize_values,
            ):
                return None, None
            out, mlp_msg = norm_ctrl_sm120.loop_pre_attn_rmsnorm(
                state.blocks,
                state.partial,
                attn_q,
                messages.blocks,
                messages.scaled_queries[
                    self.layer_id - self.config.loop_core_layers.start
                ],
                self.controller_weights,
                norm_w,
                is_local=self.is_local,
                norm_eps=norm_eps,
            )
            return AttentionSources(*out.unbind(0)), mlp_msg
        if not norm_ctrl_sm120.can_use_attn_res_norm_sm120(
            state.blocks,
            state.partial,
            attn_q,
            norm_w,
            normalize_values=state.attn_res.normalize_values,
            pre_weight=pre_w,
        ):
            return None, None
        out = norm_ctrl_sm120.attn_res_norm_bf16(
            state.blocks,
            state.partial,
            None,
            attn_q,
            norm_w,
            norm_eps=norm_eps,
        )
        if self.is_local:
            return out[0], None
        return AttentionSources(*out.unbind(0)), None

    def _mlp_input_sm120(self, state, attention, messages, mlp_msg):
        if not get_platform().is_sm120 or self.mlp_norm.pre_weight is not None:
            return None
        is_boundary = state.attn_res.is_block_boundary(self.layer_id)
        mlp_blocks = [*state.blocks, state.partial] if is_boundary else state.blocks
        mlp_partial = attention if is_boundary else state.partial
        mlp_addend = None if is_boundary else attention
        mlp_q = self._scaled_attn_res_query(state, "mlp")
        if messages is not None:
            if mlp_msg is None or not norm_ctrl_sm120.can_use_loop_ctrl_sm120(
                mlp_blocks,
                mlp_partial,
                messages.blocks,
                self.controller_weights,
                self.mlp_norm.weight,
                self.config.loop_config["gate_rank"],
                normalize_values=state.attn_res.normalize_values,
                addend=mlp_addend,
            ):
                return None
            return norm_ctrl_sm120.loop_pre_mlp_rmsnorm(
                mlp_blocks,
                mlp_partial,
                mlp_addend,
                mlp_q,
                mlp_msg,
                self.controller_weights,
                self.mlp_norm.weight,
                norm_eps=self.mlp_norm.eps,
            )
        if not norm_ctrl_sm120.can_use_attn_res_norm_sm120(
            mlp_blocks,
            mlp_partial,
            mlp_q,
            self.mlp_norm.weight,
            normalize_values=state.attn_res.normalize_values,
            pre_weight=self.mlp_norm.pre_weight,
            addend=mlp_addend,
        ):
            return None
        return norm_ctrl_sm120.attn_res_norm_bf16(
            mlp_blocks,
            mlp_partial,
            mlp_addend,
            mlp_q,
            self.mlp_norm.weight,
            norm_eps=self.mlp_norm.eps,
        )[0]

    def forward(self, state, positions, forward_batch, *, pass_idx=0, messages=None):
        conv_layer_id = self.config.conv_layer_id(self.layer_id, pass_idx)
        with (
            self.attn_sconv.state_layer_override(conv_layer_id),
            self.mlp_sconv.state_layer_override(conv_layer_id),
        ):
            self._forward(state, positions, forward_batch, pass_idx, messages)

    def _forward(self, state, positions, forward_batch, pass_idx, messages):
        fused_norms = self.fused_norms and messages is None
        if fused_norms:
            attn_input, mlp_msg = inkling2_hip.attention_input(self, state), None
        elif get_platform().is_sm90:
            attn_input, mlp_msg = self._attention_input_sm90(state, messages)
        else:
            attn_input, mlp_msg = self._attention_input_sm120(state, messages)
        if attn_input is None:
            attn_input = self._attention_input(
                state.attention_input(self.layer_id), messages
            )
        attention = self.attn(attn_input, positions, forward_batch, pass_idx=pass_idx)
        attention = self.attn_sconv(attention, positions, forward_batch)
        routed = self.routed_epilogue and (
            forward_batch.forward_mode.is_decode()
            or (
                forward_batch.forward_mode.is_target_verify()
                and attention.shape[0] <= VERIFY_ROUTED_EPILOGUE_MAX_TOKENS
            )
        )
        tokens = attention.shape[0]
        # MTP verify and loop message mixing keep every row.
        rows = (
            None
            if forward_batch.forward_mode.is_target_verify() or messages is not None
            else self.mlp.local_input_rows(tokens, combine=not routed)
        )
        if fused_norms:
            mlp_input = inkling2_hip.mlp_input(self, state, attention)
        elif rows is None:
            if get_platform().is_sm90:
                mlp_input = self._mlp_input_sm90(state, attention, messages, mlp_msg)
            else:
                mlp_input = self._mlp_input_sm120(state, attention, messages, mlp_msg)
        else:
            mlp_input = None
        mlp_msg = None
        if mlp_input is None:
            mlp_input = state.mlp_input(self.layer_id, attention, rows)
            if messages is not None:
                mlp_input = messages.mix(
                    self.layer_id - self.config.loop_core_layers.start,
                    (mlp_input,),
                    self.controller_weights,
                    "mlp",
                )[0]
            mlp_input = self.mlp_norm(mlp_input)
        mlp = self.mlp(
            mlp_input,
            forward_batch,
            combine=not routed,
            total_tokens=tokens if rows is not None else None,
        )
        if (
            isinstance(mlp, torch.Tensor)
            and self.routed_epilogue
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
        ):
            mlp = RoutedOutput(mlp, None, 0)
        if isinstance(mlp, RoutedOutput):
            state.finalize_layer_with(
                self.layer_id,
                lambda partial: self.mlp_sconv.routed_decode_epilogue(
                    mlp, attention, partial, forward_batch
                ),
            )
            return
        mode = forward_batch.forward_mode
        if (
            get_platform().is_sm90
            and mode.is_extend()
            and not mode.is_decode()
            and not mode.is_target_verify()
            and not self.mlp_sconv.is_dynamic
            and mlp.shape[0] >= SCONV_PREFILL_MIN_ROWS
        ):
            state.finalize_layer_with(
                self.layer_id,
                lambda partial: self.mlp_sconv.prefill_epilogue(
                    mlp, attention, partial, forward_batch
                ),
            )
            return
        mlp = self.mlp_sconv(mlp, positions, forward_batch)
        state.finalize_layer(self.layer_id, attention, mlp)


class _Fp32AsBf16Gather:
    """Last-dim all-gather of FP32 rows as bfloat16 pairs (pure data movement)."""

    def __init__(self, gatherer):
        self.gatherer = gatherer

    def __call__(self, x):
        if x.dtype != torch.float32 or x.dim() != 2:
            return self.gatherer(x)
        return self.gatherer(x.view(torch.bfloat16)).view(torch.float32)


class Inkling2LogitsProcessor(LogitsProcessor):
    def __init__(self, config, output_dtype=torch.bfloat16):
        super().__init__(config)
        self.vocab_size = config.padded_vocab_size
        self.input_logprob_processor.vocab_size = self.vocab_size
        # SM120 has no NVLink multicast: gather over NCCL, never rendezvous symm mem.
        if get_platform().is_sm120:
            self._logits_gatherer = MultimemAllGatherer(max_tokens=0, enabled=False)
        self.use_fp32_lm_head = output_dtype == torch.float32
        # FP32 logits: softcap each rank's vocab shard before the gather, and
        # gather them as bfloat16 pairs (multimem, or NCCL when it is disabled).
        self.shard_softcap = None
        if self.use_fp32_lm_head:
            self.shard_softcap = self.final_logit_softcapping
            self.final_logit_softcapping = None
            self._logits_gatherer = _Fp32AsBf16Gather(self._logits_gatherer)

    def warm_logits_gather(self, shard_width, device):
        """Prime the logits all-gather (collective) before CUDA graph capture."""
        if self.use_fp32_lm_head and self.do_tensor_parallel_all_gather:
            self._logits_gatherer(
                torch.zeros((1, shard_width), dtype=torch.float32, device=device)
            )

    def _compute_lm_head(
        self, hidden_states, lm_head, embedding_bias=None, *, out=None
    ):
        logits = super()._compute_lm_head(
            hidden_states, lm_head, embedding_bias, out=out
        )
        if self.shard_softcap:
            if logits.is_cuda:
                fused_softcap(logits, self.shard_softcap)
            else:
                logits = self.shard_softcap * torch.tanh(logits / self.shard_softcap)
        return logits

    def _get_logits(
        self,
        hidden_states,
        lm_head,
        logits_metadata,
        embedding_bias=None,
        use_logits_buffer=True,
    ):
        logits = super()._get_logits(
            hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer
        )
        logits[..., self.config.vocab_size :] = float("-inf")
        return logits


class Inkling2CausalLLM(nn.Module):
    def __init__(self, config: Inkling2ModelConfig, quant_config, prefix):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.start_layer, self.end_layer = 0, config.num_attention_layers
        self.layers_to_capture: list[int] = []
        self.embed_tokens = VocabParallelEmbedding(
            config.padded_vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.embed_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                Inkling2DecoderLayer(
                    config, i, quant_config, add_prefix(f"layers.{i}", prefix)
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.attn_res = Inkling2AttnRes(
            config.num_hidden_layers,
            config.hidden_size,
            config.n_layers_per_attn_res_block,
            config.local_layer_ids,
            config.attn_res_normalize_values,
        )
        if config.loop_config is not None:
            shape = (2 * len(config.loop_core_layers), config.hidden_size)
            self.middle_cycle_cross_pass_queries = nn.Parameter(
                torch.zeros(shape, dtype=torch.float32)
            )
            self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
                torch.zeros(shape, dtype=torch.float32)
            )
        self.loop_scaled_queries = None
        self.norm = RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            pre_affine=config.final_norm_pre_affine,
            output_dtype=torch.bfloat16,
        )
        self.lm_head = ParallelLMHead(
            config.padded_vocab_size,
            config.hidden_size,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = Inkling2LogitsProcessor(
            config,
            quant_config.unembed_output_dtype
            if quant_config is not None
            else torch.bfloat16,
        )

    def get_input_embeddings(self):
        def embed(input_ids):
            return self.embed_norm(self.embed_tokens(input_ids))

        embed.weight = self.embed_tokens.weight
        embed.num_embeddings = self.embed_tokens.num_embeddings
        return embed

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        hidden = (
            self.get_input_embeddings()(input_ids)
            if input_embeds is None
            else input_embeds
        )
        captures = (
            AuxHiddenStatePacker.for_batch(forward_batch, len(self.layers_to_capture))
            if self.layers_to_capture
            else None
        )
        if hidden.shape[0] == 0:
            if captures is not None:
                for _ in self.layers_to_capture:
                    captures.append(hidden.to(self.lm_head.weight.dtype))
                return hidden, captures.finalize()
            return hidden
        state = Inkling2AttnResState(self.attn_res, hidden)
        if self.config.loop_config is None:
            for i, layer in enumerate(self.layers):
                self._capture(captures, i, state)
                layer(state, positions, forward_batch)
        else:
            state = self._run_loop(state, positions, forward_batch, captures)
        hidden = None
        if get_platform().is_sm90 or get_platform().is_sm120:
            out_q = self.attn_res.scaled_query("output", 0)
            if out_q is None:
                raw_q = self.attn_res.output_query
                out_q = raw_q.float() * (raw_q.shape[-1] ** -0.5)
            if get_platform().is_sm90 and norm_ctrl_sm90.can_use_attn_res_norm_sm90(
                state.blocks,
                state.partial,
                out_q,
                self.norm.weight,
                normalize_values=state.attn_res.normalize_values,
                pre_weight=self.norm.pre_weight,
            ):
                hidden = norm_ctrl_sm90.attn_res_norm_bf16(
                    state.blocks,
                    state.partial,
                    None,
                    out_q,
                    self.norm.weight,
                    norm_eps=self.norm.eps,
                )[0]
            elif (
                get_platform().is_sm120
                and norm_ctrl_sm120.can_use_attn_res_norm_sm120(
                    state.blocks,
                    state.partial,
                    out_q,
                    self.norm.weight,
                    normalize_values=state.attn_res.normalize_values,
                    pre_weight=self.norm.pre_weight,
                )
            ):
                hidden = norm_ctrl_sm120.attn_res_norm_bf16(
                    state.blocks,
                    state.partial,
                    None,
                    out_q,
                    self.norm.weight,
                    norm_eps=self.norm.eps,
                )[0]
        if hidden is None:
            hidden = self.norm(state.compute_output())
        if captures is not None:
            captures.append(hidden.to(self.lm_head.weight.dtype))
            return hidden, captures.finalize()
        return hidden

    def prepare_loop(self) -> None:
        """Stack the message controllers and scale their queries after loading,
        updating in place on reload so captured graphs keep their pointers."""
        if get_platform().is_sm90 or get_platform().is_sm120:
            for layer in self.layers:
                if not layer.is_local and layer._qkv_norm_weight is None:
                    params = (
                        layer.q_input_norm.weight,
                        layer.k_input_norm.weight,
                        layer.v_input_norm.weight,
                    )
                    stacked_w = torch.stack([p.data for p in params])
                    for param, row in zip(params, stacked_w):
                        param.data = row
                    layer._qkv_norm_weight = stacked_w
        if self.config.loop_config is None:
            return
        scaled = scaled_loop_queries(
            self.middle_cycle_cross_pass_queries.data,
            self.middle_cycle_cross_pass_kv_queries.data,
        )
        if self.loop_scaled_queries is None:
            self.loop_scaled_queries = scaled
        else:
            self.loop_scaled_queries.copy_(scaled)
        for layer in self.layers:
            if layer.controllers is not None and layer.controller_weights is None:
                layer.controller_weights = stack_controller_weights(layer.controllers)

    def _capture(self, captures, visit, state):
        if captures is not None and visit in self.layers_to_capture:
            captures.append(state.partial.to(self.lm_head.weight.dtype))

    def _run_loop(self, state, positions, forward_batch, captures):
        """Prelude once, the core num_passes times, then the coda once.

        Every pass starts from the prelude's residual stream; later passes see the
        previous pass only through messages read from the blocks it wrote.
        """
        core = self.config.loop_core_layers
        num_passes = self.config.loop_config["num_passes"]
        for i, layer in enumerate(self.layers[: core.start]):
            self._capture(captures, i, state)
            layer(state, positions, forward_batch)
        prelude_partial, prelude_blocks = state.partial, list(state.blocks)
        messages = None
        for pass_idx in range(num_passes):
            if pass_idx:
                bank = (*state.blocks[len(prelude_blocks) + 1 :], state.partial)
                messages = LoopMessageBank(bank, self.loop_scaled_queries)
                state = Inkling2AttnResState(
                    self.attn_res, prelude_partial, list(prelude_blocks)
                )
            first_visit = core.start + pass_idx * len(core)
            for offset, layer in enumerate(self.layers[core.start : core.stop]):
                self._capture(captures, first_visit + offset, state)
                layer(
                    state,
                    positions,
                    forward_batch,
                    pass_idx=pass_idx,
                    messages=messages,
                )
        coda_first_visit = core.start + num_passes * len(core)
        for offset, layer in enumerate(self.layers[core.stop :]):
            self._capture(captures, coda_first_visit + offset, state)
            layer(state, positions, forward_batch)
        return state


class Inkling2ForConditionalGeneration(nn.Module):
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["model*.safetensors"]

    def __init__(self, config: Inkling2MMConfig, quant_config=None, prefix: str = ""):
        super().__init__()
        if quant_config is not None and not isinstance(
            quant_config, Inkling2QuantConfig
        ):
            raise ValueError("Inkling2 requires its checkpoint precision metadata")
        if get_parallel().pp_group.world_size != 1:
            raise ValueError(
                "Inkling2 attention residuals do not support pipeline parallelism"
            )
        # EPD: encoders build only the vision tower, language servers only the LLM.
        self.encoder_only = get_disagg().encoder_only
        self.language_only = get_disagg().language_only
        # Encoder data parallelism replicates the vision tower; the LLM rejects DP.
        if get_parallel().dp_size != 1 and not self.encoder_only:
            raise ValueError("Inkling2 does not support data parallel inference")
        if get_exec().comm.enable_scattered_sconv:
            raise ValueError("Inkling2 requires full-width convolution states")
        self.config, self.text_config, self.quant_config = (
            config,
            config.text_config,
            quant_config,
        )
        # Conv states are kept per layer visit, so the runner's layer range spans
        # every visit even when looped passes share their KV cache layers.
        self.start_layer, self.end_layer = 0, config.text_config.num_layer_visits
        self.llm = (
            None
            if self.encoder_only
            else Inkling2CausalLLM(
                config.text_config, quant_config, add_prefix("llm", prefix)
            )
        )
        self.visual = None
        if self.encoder_only or (get_mm().enable_multimodal and not self.language_only):
            if config.vision_config is None:
                raise ValueError("Inkling2 image inputs require vision_config")
            from sglang.srt.models.inkling2_vision import Inkling2VisionEncoder

            self.visual = Inkling2VisionEncoder(
                config.vision_config, config.text_config.hidden_size
            )
        self.mm_pattern = MultiModalityDataPaddingPatternMultimodalTokens()

    @property
    def model(self):
        return self.llm

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        if any(item.modality != Modality.IMAGE for item in mm_inputs.mm_items):
            raise ValueError("Inkling2 only supports image multimodal inputs")
        return self.mm_pattern.pad_input_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        if self.visual is None and self.language_only:
            # The receiver falls back to local encoding when no encoder is reachable.
            raise ValueError(
                "Inkling2 language-only servers have no vision tower; "
                "image inputs need a reachable --encoder-urls encoder"
            )
        if self.visual is None:
            raise ValueError("Inkling2 image inputs require --enable-multimodal")
        grids = torch.cat(
            [item.model_specific_data["vision_grid_thw"] for item in items]
        )
        num_patches = int(grids.prod(dim=1).sum())
        group = get_parallel().attn_tp_group
        param = next(self.visual.parameters())
        if group.rank_in_group == 0:
            patches = torch.cat([item.feature for item in items]).to(
                device=param.device, dtype=torch.bfloat16
            )
            output = self.visual(patches, grids)
            if output.shape != (num_patches, self.text_config.hidden_size):
                raise ValueError(
                    "Vision encoder output does not match image token count"
                )
        else:
            output = torch.empty(
                (num_patches, self.text_config.hidden_size),
                device=param.device,
                dtype=torch.bfloat16,
            )
        group.broadcast(output, src=0)
        return output

    @property
    def lm_head(self):
        return self.llm.lm_head

    @property
    def capture_aux_hidden_states(self) -> bool:
        return self.llm is not None and bool(self.llm.layers_to_capture)

    def set_dspark_layers_to_capture(self, layer_ids: list[int]) -> None:
        num_visits = self.llm.config.num_layer_visits
        if (
            not layer_ids
            or layer_ids != sorted(set(layer_ids))
            or layer_ids[0] < 0
            or layer_ids[-1] != num_visits
        ):
            raise ValueError(
                "Inkling2 draft feature layer visits must be sorted, unique, and end "
                f"with {num_visits}, the post-final-norm hidden state, got {layer_ids}"
            )
        self.llm.layers_to_capture = list(layer_ids)

    def get_attention_sliding_window_size(self):
        window = self.text_config.sliding_window_size
        return window if get_spec().speculative_algorithm == "DSPARK" else window - 1

    def get_draft_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def preprocess_mm_for_encoder(self, mm_data, modality, config):
        from sglang.srt.multimodal.inkling2.processor import build_encoder_inputs

        return build_encoder_inputs(mm_data, modality)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds=None,
        **kwargs,
    ):
        if forward_batch.contains_mm_inputs():
            # Language-only servers receive precomputed embeddings from encoders.
            if self.visual is None and not self.language_only:
                raise ValueError("Inkling2 image inputs require --enable-multimodal")
            if input_embeds is not None:
                raise ValueError("Image inputs cannot be combined with input_embeds")
            hidden = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.llm,
                data_embedding_funcs={Modality.IMAGE: self.get_image_feature},
                positions=positions,
            )
        else:
            if input_embeds is not None:
                input_embeds = self.llm.embed_norm(input_embeds)
            hidden = self.llm(input_ids, positions, forward_batch, input_embeds)
        auxiliary = None
        if self.capture_aux_hidden_states:
            hidden, auxiliary = hidden
        return self.llm.logits_processor(
            input_ids,
            hidden,
            self.llm.lm_head,
            forward_batch,
            aux_hidden_states=auxiliary,
        )

    def _load_legacy_packed_qkvr(
        self,
        *,
        name: str,
        checkpoint_name: str,
        param: torch.nn.Parameter,
        weight: torch.Tensor,
        loader,
    ) -> None:
        qkvr = self.get_submodule(name.rsplit(".", 1)[0])
        if weight.ndim != param.ndim or weight.shape[1:] != param.shape[1:]:
            raise ValueError(
                f"{checkpoint_name}: expected ndim={param.ndim} with trailing shape "
                f"{tuple(param.shape[1:])}, got {tuple(weight.shape)}"
            )
        sizes = qkvr.output_sizes
        k_full = sizes[QKVR_SHARD_K]
        v_full = sizes[QKVR_SHARD_V]
        q_full = sizes[QKVR_SHARD_Q]
        r_full = sizes[QKVR_SHARD_R]
        gate_full = sizes[QKVR_SHARD_GATE]
        sink_full = sizes[QKVR_SHARD_SINK]
        pad_full = sizes[QKVR_SHARD_PAD] if len(sizes) > QKVR_SHARD_PAD else 0
        sum_6 = k_full + v_full + q_full + r_full + gate_full + sink_full
        if name.endswith(".bias") and weight.shape[0] == q_full:
            param.data.zero_()
            loader(param, weight, QKVR_SHARD_Q)
            return
        head_dim = q_full // sink_full
        head_gcd = math.gcd(sink_full, k_full // head_dim)
        valid_rows = {sum_6, sum_6 + pad_full} | {
            sum_6 + tp * (-(sum_6 // tp) % 8)
            for tp in range(1, head_gcd + 1)
            if head_gcd % tp == 0
        }
        if weight.shape[0] not in valid_rows:
            raise ValueError(
                f"{checkpoint_name}: unexpected packed qkvr rows {weight.shape[0]}"
            )
        offset = 0
        for shard_id, size in (
            (QKVR_SHARD_Q, q_full),
            (QKVR_SHARD_K, k_full),
            (QKVR_SHARD_V, v_full),
            (QKVR_SHARD_R, r_full),
            (QKVR_SHARD_GATE, gate_full),
            (QKVR_SHARD_SINK, sink_full),
        ):
            loader(param, weight.narrow(0, offset, size), shard_id)
            offset += size
        if pad_full:
            loader(
                param,
                weight.new_zeros((pad_full, *weight.shape[1:])),
                QKVR_SHARD_PAD,
            )

    def _should_skip_weight(self, name: str) -> bool:
        return (
            name.startswith(("audio.", "mtp."))
            or (self.visual is None and name.startswith(("visual.", "vision.")))
            or (self.llm is None and not name.startswith("visual."))
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        if isinstance(weights, Collection):
            for checkpoint_name, _ in weights:
                name = checkpoint_name.removeprefix("model.")
                if self._should_skip_weight(name):
                    continue
                if ".attn.kvqr." in name and name.endswith((".weight", ".bias")):
                    raise ValueError(
                        f"Unsupported packed runtime tensor in load_weights: "
                        f"{checkpoint_name}. Use named attention projections, "
                        "canonical packed qkvr checkpoints, or a sharded/remote loader."
                    )
        loaded = set()
        packed_shards: dict[str, set[int]] = {}
        for checkpoint_name, weight in weights:
            name = checkpoint_name.removeprefix("model.")
            if self._should_skip_weight(name):
                continue
            if self.quant_config is not None:
                expected_dtype = self.quant_config.tensor_dtypes[checkpoint_name]
                if weight.dtype != expected_dtype:
                    raise ValueError(
                        f"{checkpoint_name}: expected {expected_dtype}, got {weight.dtype}"
                    )
            name = name.replace(".embed.weight", ".embed_tokens.weight")
            name = name.replace(".unembed.weight", ".lm_head.weight")
            name = name.replace(".embed_tokens.embed_norm.", ".embed_norm.")
            name = name.replace(".embed.embed_norm.", ".embed_norm.")
            shard = None
            legacy_packed_qkvr = False
            for i, projection in enumerate(QKVR_PROJECTION_NAMES):
                if f".attn.{projection}." in name:
                    name = name.replace(f".{projection}.", ".kvqr.")
                    shard = i
                    break
            if (
                shard is None
                and ".attn.qkvr." in name
                and name.endswith((".weight", ".bias"))
            ):
                name = name.replace(".attn.qkvr.", ".attn.kvqr.")
                legacy_packed_qkvr = True
            for leaf in ("w13_weight", "w2_weight"):
                name = name.replace(f".mlp.{leaf}", f".mlp.experts.{leaf}")
            for suffix in ("scale", "amax", "outer_scale_denominator"):
                name = name.replace(f"_weight_{suffix}", f"_{suffix}")
            if name not in params:
                raise ValueError(f"Unrecognized checkpoint tensor: {checkpoint_name}")
            param = params[name]
            if param.dtype != weight.dtype:
                raise ValueError(
                    f"{checkpoint_name}: parameter dtype {param.dtype} would change checkpoint precision {weight.dtype}"
                )
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is not None:
                if name in loaded and name not in packed_shards:
                    raise ValueError(
                        f"Checkpoint mixes packed and unpacked tensors: {checkpoint_name}"
                    )
                if shard in packed_shards.get(name, set()):
                    raise ValueError(f"Repeated checkpoint tensor: {checkpoint_name}")
                qkvr = self.get_submodule(name.rsplit(".", 1)[0])
                expected_shape = (
                    (qkvr.output_sizes[shard], qkvr.input_size)
                    if name.endswith(".weight")
                    else (qkvr.output_sizes[shard],)
                )
                if tuple(weight.shape) != expected_shape:
                    raise ValueError(
                        f"{checkpoint_name}: expected shape {expected_shape}, "
                        f"got {tuple(weight.shape)}"
                    )
                if name.endswith(".bias") and name not in packed_shards:
                    param.data.zero_()
                loader(param, weight, shard)
                packed_shards.setdefault(name, set()).add(shard)
            else:
                if name in packed_shards:
                    raise ValueError(
                        f"Checkpoint mixes packed and unpacked tensors: {checkpoint_name}"
                    )
                if name in loaded:
                    raise ValueError(f"Repeated checkpoint tensor: {checkpoint_name}")
                if legacy_packed_qkvr:
                    self._load_legacy_packed_qkvr(
                        name=name,
                        checkpoint_name=checkpoint_name,
                        param=param,
                        weight=weight,
                        loader=loader,
                    )
                elif ".attn.kvqr." in name and name.endswith((".weight", ".bias")):
                    raise ValueError(
                        f"Unsupported packed runtime tensor in load_weights: "
                        f"{checkpoint_name}. Use named attention projections, "
                        "canonical packed qkvr checkpoints, or a sharded/remote loader."
                    )
                else:
                    loader(param, weight)
            loaded.add(name)
        missing = set(params) - loaded
        for name, shards in packed_shards.items():
            expected = (
                set(range(len(QKVR_PROJECTION_NAMES)))
                if name.endswith(".weight")
                else {QKVR_SHARD_Q}
            )
            if not expected.issubset(shards):
                missing.add(f"{name} shards {sorted(expected - shards)}")
        if missing:
            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
        self.post_load_weights()
        return loaded

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, Inkling2Experts):
                module.swizzle_nvfp4_scales()
                module.prepare_mxfp8_cutlass_scales()
                module.prepare_mega_moe()
                module.prepare_routed_exchange()
            elif isinstance(module, Inkling2LogitsProcessor):
                module.warm_logits_gather(
                    self.llm.lm_head.weight.shape[0], self.llm.lm_head.weight.device
                )
            elif isinstance(module, Inkling2AttnRes):
                module.scale_queries()
            elif isinstance(module, Inkling2CausalLLM):
                module.prepare_loop()

    def _kvqr_attention_module(self, param_name: str) -> Inkling2Attention | None:
        if ".attn.kvqr." not in param_name or not param_name.endswith(
            (".weight", ".bias")
        ):
            return None
        attn = self.get_submodule(param_name.rsplit(".", 2)[0])
        return attn if isinstance(attn, Inkling2Attention) else None

    def prepare_remote_instance_nccl_send_tensor(
        self, name: str, tensor: torch.Tensor
    ) -> torch.Tensor:
        attn = self._kvqr_attention_module(name)
        return attn.kvqr_to_canonical(tensor) if attn is not None else tensor

    def post_remote_instance_nccl_recv_tensor(
        self, name: str, tensor_data: torch.Tensor
    ) -> None:
        attn = self._kvqr_attention_module(name)
        if attn is not None:
            tensor_data.copy_(attn.canonical_to_kvqr(tensor_data))


class Inkling2LoopForConditionalGeneration(Inkling2ForConditionalGeneration):
    """Name that looped checkpoints declare in config.json architectures."""


EntryClass = [Inkling2ForConditionalGeneration, Inkling2LoopForConditionalGeneration]
