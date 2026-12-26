# Copyright 2026 SGLang Team
# Copyright contributors to the vLLM project
# Licensed under the Apache License, Version 2.0.
# Bounded sequence grouping adapted from:
# https://github.com/vllm-project/vllm/blob/bffb4bb3495e8c9e967cc78cc8f6a1990d5ea50f/vllm/model_executor/models/nemotron_packed_layout.py#L174
"""Nemotron Decision: a bidirectional Ministral3 with a vocabulary readout."""

import msgspec
import torch

from sglang.srt.configs.nemotron_decision import nemotron_decision_state_end_token_id
from sglang.srt.environ import envs
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4LinearMethod,
    ModelOptFp8LinearMethod,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.ministral3 import Ministral3ForCausalLM, Ministral3Model
from sglang.srt.runtime_context import get_buffer, get_exec
from sglang.srt.utils.device import get_device_sm, is_sm100_supported


class _PackedFA4Call(msgspec.Struct):
    query_start: int
    query_end: int
    query_ptr: torch.Tensor
    key_ptr: torch.Tensor | None
    key_rows: torch.Tensor
    max_query_length: int
    max_key_length: int
    page_table: torch.Tensor | None = None
    seqused_k: torch.Tensor | None = None


# Match the FA4 KV tile so paged reads can use TMA.
_FA4_PAGE_SIZE = 128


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
    def __init__(self, *, use_fa4=False, deterministic=False):
        self.active = False
        self.wrapper = None
        self.needs_plan = False
        self.use_fa4 = use_fa4
        self.deterministic = deterministic
        self.fa4_num_splits = 1 if deterministic else 0
        if use_fa4 and deterministic:
            from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
                set_batch_invariant,
            )

            # Set this before FA4 compiles the packed attention kernel.
            set_batch_invariant(True)
        self.fa4_kernel = None
        self.fa4_keys = None
        self.fa4_values = None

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
        if self.use_fa4:
            return self._run_fa4(q, k, v, layer)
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
                # Adding a question must not change how earlier questions are reduced.
                disable_split_kv=True,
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

    def _shared_fa4_call(self, query_ptr, key_ptr, max_rows, layer):
        # Each state is followed by its questions. Only complete state pages
        # can be shared: a partial page must end with that question's own KV.
        page = _FA4_PAGE_SIZE
        # Keep the dense kernel for deterministic reads and other head sizes
        # (in particular, SM100 HD256 does not support seqused_k).
        if self.deterministic or layer.head_dim != 128 or layer.v_head_dim != 128:
            return None
        # Only switch when staging, including padding, is at least halved.
        row_limit = min(max_rows, key_ptr[-1] // 2)
        if query_ptr[-1] > row_limit:
            return None
        q_lens = [b - a for a, b in zip(query_ptr, query_ptr[1:])]
        k_lens = [b - a for a, b in zip(key_ptr, key_ptr[1:])]
        width = (max(k_lens) + page - 1) // page
        # Avoid a large rectangular table for very skewed batches.
        if width * len(k_lens) > key_ptr[-1]:
            return None

        rows = []
        table = []
        state_page = next_page = 0
        for start, q_len, k_len in zip(key_ptr, q_lens, k_lens):
            shared = k_len - q_len
            if shared == 0:
                state_page = next_page
            reuse = shared // page
            count = (k_len + page - 1) // page
            end_page = next_page + count - reuse
            if end_page * page > row_limit:
                return None
            pages = list(range(state_page, state_page + reuse))
            pages.extend(range(next_page, end_page))
            table.append(pages + [0] * (width - count))
            next_page = end_page
            rows.append(self.kv_indices[start + reuse * page : start + k_len])
            if padding := -k_len % page:
                # seqused_k masks padding. Keep every gather index in bounds.
                rows.append(self.kv_indices[:1].expand(padding))

        device = self.kv_indices.device
        return _PackedFA4Call(
            query_start=0,
            query_end=query_ptr[-1],
            query_ptr=self.query_ptr_cpu.to(device),
            key_ptr=None,
            key_rows=torch.cat(rows),
            max_query_length=max(q_lens),
            max_key_length=max(k_lens),
            page_table=torch.tensor(table, dtype=torch.int32, device=device),
            seqused_k=torch.tensor(k_lens, dtype=torch.int32, device=device),
        )

    def _plan_fa4(self, k, v, layer):
        query_ptr = self.query_ptr_cpu.tolist()
        key_ptr = self.key_ptr_cpu.tolist()
        row_bytes = k.element_size() * (
            layer.tp_k_head_num * layer.head_dim
            + layer.tp_v_head_num * layer.v_head_dim
        )
        # Limit state duplication when a request has many questions.
        # One sequence must keep all its keys together.
        max_rows = max(1, envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get() // row_bytes)
        shared = self._shared_fa4_call(query_ptr, key_ptr, max_rows, layer)
        if shared is not None:
            self.fa4_calls = [shared]
        else:
            self.fa4_calls = self._group_fa4_calls(query_ptr, key_ptr, max_rows)
        rows = max(call.key_rows.numel() for call in self.fa4_calls)
        if self.fa4_keys is None or self.fa4_keys.shape[0] < rows:
            self.fa4_keys = torch.empty(
                rows,
                layer.tp_k_head_num,
                layer.head_dim,
                dtype=k.dtype,
                device=k.device,
            )
            self.fa4_values = torch.empty(
                rows,
                layer.tp_v_head_num,
                layer.v_head_dim,
                dtype=v.dtype,
                device=v.device,
            )
        self.needs_plan = False

    def _group_fa4_calls(self, query_ptr, key_ptr, max_rows):
        device = self.kv_indices.device
        groups = []
        first = 0
        for end in range(1, len(key_ptr)):
            if end > first + 1 and key_ptr[end] - key_ptr[first] > max_rows:
                groups.append((first, end - 1))
                first = end - 1
        groups.append((first, len(key_ptr) - 1))
        calls = []
        for first, end in groups:
            calls.append(
                _PackedFA4Call(
                    query_start=query_ptr[first],
                    query_end=query_ptr[end],
                    query_ptr=(
                        self.query_ptr_cpu[first : end + 1] - query_ptr[first]
                    ).to(device),
                    key_ptr=(self.key_ptr_cpu[first : end + 1] - key_ptr[first]).to(
                        device
                    ),
                    key_rows=self.kv_indices[key_ptr[first] : key_ptr[end]],
                    max_query_length=max(
                        query_ptr[i + 1] - query_ptr[i] for i in range(first, end)
                    ),
                    max_key_length=max(
                        key_ptr[i + 1] - key_ptr[i] for i in range(first, end)
                    ),
                )
            )
        return calls

    def _run_fa4(self, q, k, v, layer):
        if self.fa4_kernel is None:
            from sglang.kernels.ops.attention.flash_attention_v4 import (
                flash_attn_varlen_func,
            )

            self.fa4_kernel = flash_attn_varlen_func
        if self.needs_plan:
            self._plan_fa4(k, v, layer)
        query = q[: self.num_tokens].view(-1, layer.tp_q_head_num, layer.head_dim)
        keys = k.view(-1, layer.tp_k_head_num, layer.head_dim)
        values = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        total_tokens = q.shape[0]
        output = torch.empty(
            total_tokens,
            layer.tp_q_head_num,
            layer.v_head_dim,
            dtype=q.dtype,
            device=q.device,
        )
        for call in self.fa4_calls:
            rows = call.key_rows.numel()
            kk, vv = self.fa4_keys[:rows], self.fa4_values[:rows]
            torch.index_select(keys, 0, call.key_rows, out=kk)
            torch.index_select(values, 0, call.key_rows, out=vv)
            if call.page_table is not None:
                kk = kk.unflatten(0, (-1, _FA4_PAGE_SIZE))
                vv = vv.unflatten(0, (-1, _FA4_PAGE_SIZE))
            self.fa4_kernel(
                q=query[call.query_start : call.query_end],
                k=kk,
                v=vv,
                out=output[call.query_start : call.query_end],
                cu_seqlens_q=call.query_ptr,
                cu_seqlens_k=call.key_ptr,
                page_table=call.page_table,
                seqused_k=call.seqused_k,
                max_seqlen_q=call.max_query_length,
                max_seqlen_k=call.max_key_length,
                softmax_scale=layer.scaling,
                causal=False,
                num_splits=self.fa4_num_splits,
            )
        if total_tokens > self.num_tokens:
            output[self.num_tokens :].zero_()
        return output.reshape(total_tokens, -1)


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
        device_sm = get_device_sm()
        has_mixed_nvfp4_fp8 = isinstance(
            quant_config, ModelOptMixedPrecisionConfig
        ) and {"NVFP4", "FP8"}.issubset(
            layer_config.get("quant_algo", "").upper()
            for layer_config in quant_config.quantized_layers.values()
        )
        use_sm120_packed_fp8 = has_mixed_nvfp4_fp8 and device_sm == 120
        deterministic = get_exec().deterministic.enable_deterministic_inference
        use_batch_invariant_marlin = deterministic and device_sm == 90
        use_batch_invariant_fp8 = use_batch_invariant_marlin and has_mixed_nvfp4_fp8
        # The loader sets the model dtype during construction.
        self.packed_attention = packed_attention = PackedDecisionAttention(
            deterministic=deterministic,
            use_fa4=(
                (
                    quant_config is None
                    or quant_config.get_name()
                    in ("fp8", "modelopt_fp4", "modelopt_mixed")
                )
                and torch.get_default_dtype() == torch.bfloat16
                and is_sm100_supported()
            ),
        )

        def packed_read_active() -> bool:
            return packed_attention.active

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
            if use_sm120_packed_fp8 or use_batch_invariant_marlin:
                for module in layer.modules():
                    if not isinstance(module, LinearBase):
                        continue
                    method = module.quant_method
                    if use_sm120_packed_fp8 and isinstance(
                        method, ModelOptFp8LinearMethod
                    ):
                        # FlashInfer can change the FP8 reduction as packed rows grow.
                        method.should_use_torch_scaled_mm = packed_read_active
                    if use_batch_invariant_marlin and isinstance(
                        method, ModelOptFp4LinearMethod
                    ):
                        method.batch_invariant_marlin = True
                    if use_batch_invariant_fp8 and isinstance(
                        method, ModelOptFp8LinearMethod
                    ):
                        method.batch_invariant_fp8 = True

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
