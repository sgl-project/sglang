# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Nemotron Decision: a bidirectional Ministral3 with a vocabulary readout."""

import torch

from sglang.srt.configs.nemotron_decision import nemotron_decision_state_end_token_id
from sglang.srt.environ import envs
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear_bmm_flashinfer
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp8LinearMethod,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.ministral3 import Ministral3ForCausalLM, Ministral3Model
from sglang.srt.runtime_context import get_buffer, get_exec
from sglang.srt.utils.device import get_device_sm


def _expand_ranges(ranges, size, *, dtype, device):
    offsets, lengths = [], []
    output_start = 0
    for start, end in ranges:
        offsets.append(start - output_start)
        lengths.append(end - start)
        output_start += end - start
    offsets, lengths = torch.tensor(
        [offsets, lengths], dtype=dtype, device=device
    ).unbind()
    # Supplying the size avoids reading the repeat count back from the GPU.
    indices = torch.repeat_interleave(offsets, lengths, output_size=size)
    return indices.add_(torch.arange(size, dtype=dtype, device=device))


class PackedDecisionAttention:
    def __init__(self, deterministic=False, disable_split_kv=False):
        self.active = False
        self.wrapper = None
        self.needs_plan = False
        self.deterministic = deterministic
        self.disable_split_kv = deterministic or disable_split_kv

    def prepare(self, forward_batch, positions):
        layouts = forward_batch.decision_layouts
        self.active = layouts is not None and any(
            layout is not None for layout in layouts
        )
        if not self.active:
            return
        query_ptr, key_ptr, gather_ranges, position_ranges = [0], [0], [], []
        offset = 0
        for length, layout in zip(forward_batch.extend_seq_lens_cpu, layouts):
            if layout is None:
                segments = [(length, [(offset, offset + length)])]
                position_ranges.append((0, length))
            else:
                if sum(layout) != length:
                    raise RuntimeError("packed Decision requires a complete prefill")
                shared, *questions = layout
                segments = [(shared, [(offset, offset + shared)])]
                position_ranges.append((0, shared))
                at = offset + shared
                for question_length in questions:
                    segments.append(
                        (
                            question_length,
                            [(offset, offset + shared), (at, at + question_length)],
                        )
                    )
                    position_ranges.append((shared, shared + question_length))
                    at += question_length
            for query_length, ranges in segments:
                query_ptr.append(query_ptr[-1] + query_length)
                gather_ranges.extend(ranges)
                key_ptr.append(key_ptr[-1] + sum(end - start for start, end in ranges))
            offset += length
        self.num_tokens = offset
        self.query_ptr_cpu = torch.tensor(query_ptr, dtype=torch.int32)
        self.key_ptr_cpu = torch.tensor(key_ptr, dtype=torch.int32)
        self.kv_indices = _expand_ranges(
            gather_ranges, key_ptr[-1], dtype=torch.int32, device=positions.device
        )
        self.last_page_len = torch.ones(len(query_ptr) - 1, dtype=torch.int32)
        positions[:offset].copy_(
            _expand_ranges(
                position_ranges, offset, dtype=positions.dtype, device=positions.device
            )
        )
        self.needs_plan = True

    def run(self, q, k, v, layer):
        if self.wrapper is None:
            from flashinfer import BatchPrefillWithPagedKVCacheWrapper

            self.workspace = get_buffer(
                "flashinfer_workspace",
                lambda: torch.empty(
                    envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                    dtype=torch.uint8,
                    device=q.device,
                ),
            )
            self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, "NHD", backend="fa2" if self.deterministic else "auto"
            )
        if self.needs_plan:
            self.wrapper.plan(
                self.query_ptr_cpu,
                self.key_ptr_cpu,
                self.kv_indices,
                self.last_page_len,
                layer.tp_q_head_num,
                layer.tp_k_head_num,
                layer.head_dim,
                page_size=1,
                causal=False,
                sm_scale=layer.scaling,
                q_data_type=q.dtype,
                kv_data_type=k.dtype,
                # KV splits can exhaust the workspace for long shared states.
                disable_split_kv=self.disable_split_kv,
            )
            self.needs_plan = False
        total_tokens = q.shape[0]
        q_valid = q[: self.num_tokens].view(-1, layer.tp_q_head_num, layer.head_dim)
        # A one-token page view lets questions share state K/V without copying it.
        cache = (
            k.view(-1, 1, layer.tp_k_head_num, layer.head_dim),
            v.view(-1, 1, layer.tp_v_head_num, layer.v_head_dim),
        )
        out = self.wrapper.run(q_valid, cache).reshape(self.num_tokens, -1)
        if total_tokens > self.num_tokens:
            padded = torch.zeros(
                total_tokens, out.shape[1], dtype=out.dtype, device=out.device
            )
            padded[: self.num_tokens].copy_(out)
            return padded
        return out


class NemotronDecisionRadixAttention(RadixAttention):
    def __init__(self, *, packed, **kwargs):
        super().__init__(**kwargs)
        self.packed = packed

    def forward(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
        if self.packed.active:
            return self.packed.run(q, k, v, self)
        return super().forward(q, k, v, forward_batch, save_kv_cache, **kwargs)


class NemotronForDecision(Ministral3ForCausalLM):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_prefix={"encoder.": "model.", "diffusion_head.": "lm_head."}
    )

    def _init_model(self, config, quant_config=None, prefix=""):
        if config.is_causal or config.sliding_window is not None:
            raise ValueError("Nemotron Decision requires full bidirectional attention")
        model_class = Ministral3Model
        # Prepare packing independently of the default requested layout.
        if nemotron_decision_state_end_token_id(config) is not None:
            model_class = NemotronDecisionModel
        model = model_class(config=config, quant_config=quant_config, prefix=prefix)
        for layer in model.layers[model.start_layer : model.end_layer]:
            layer.self_attn.attn.attn_type = AttentionType.ENCODER_ONLY
            # Query scaling uses the training window, not the extended context limit.
            layer.self_attn.max_position_embeddings = config.rope_parameters.get(
                "original_max_position_embeddings", config.max_position_embeddings
            )
        return model

    def load_weights(self, weights):
        return super().load_weights(self.hf_to_sglang_mapper.apply(weights))


class NemotronDecisionModel(Ministral3Model):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        use_sm120_packed_fp8 = (
            isinstance(quant_config, ModelOptMixedPrecisionConfig)
            and get_device_sm() == 120
            and {"NVFP4", "FP8"}.issubset(
                layer_config.get("quant_algo", "").upper()
                for layer_config in quant_config.quantized_layers.values()
            )
        )
        self.packed_attention = PackedDecisionAttention(
            deterministic=get_exec().deterministic.enable_deterministic_inference,
            # Changing the number of questions can change FlashInfer's KV splits.
            disable_split_kv=use_sm120_packed_fp8,
        )
        for layer in self.layers[self.start_layer : self.end_layer]:
            attention = layer.self_attn
            old = attention.attn
            attention.attn = NemotronDecisionRadixAttention(
                packed=self.packed_attention,
                num_heads=old.tp_q_head_num,
                num_kv_heads=old.tp_k_head_num,
                head_dim=old.head_dim,
                scaling=old.scaling,
                layer_id=old.layer_id,
                attn_type=AttentionType.ENCODER_ONLY,
                quant_config=quant_config,
                prefix=add_prefix(f"layers.{old.layer_id}.self_attn.attn", prefix),
            )
            if use_sm120_packed_fp8:
                for module in layer.modules():
                    if isinstance(module, LinearBase) and isinstance(
                        module.quant_method, ModelOptFp8LinearMethod
                    ):
                        module.quant_method.apply_static_fp8_bmm = (
                            self._apply_packed_fp8_bmm
                        )

    def _apply_packed_fp8_bmm(self, **kwargs):
        # FlashInfer can choose a different FP8 reduction as packed rows grow.
        return apply_fp8_linear_bmm_flashinfer(
            **kwargs, use_torch_scaled_mm=self.packed_attention.active
        )

    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        self.packed_attention.active = False
        if forward_batch.decision_layouts is not None:
            positions = positions.clone()
            self.packed_attention.prepare(forward_batch, positions)
        return super().forward(
            input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
        )


EntryClass = NemotronForDecision
