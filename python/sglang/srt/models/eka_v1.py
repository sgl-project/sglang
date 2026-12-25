"""Single-GPU BF16 inference for EKA-1."""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.kernels.ops.mamba.eka_scan import eka_scan
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    track_mamba_states_if_needed,
)
from sglang.srt.configs.eka_v1 import EkaV1Config
from sglang.srt.configs.nemotron_h import ATTENTION, MAMBA, MOE
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.runtime_context import get_exec
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils.common import BumpAllocator


def _norm(size: int, eps: float) -> RMSNorm:
    # EKA scales in FP32 before rounding the normalized row to BF16.
    return RMSNorm(size, eps=eps, force_native=True)


def _use_graph_operators() -> bool:
    # Eager fallback must preserve the graph's BF16 rounding in deterministic mode.
    return (
        get_is_capture_mode() or get_exec().deterministic.enable_deterministic_inference
    )


class EkaV1Mamba2(MambaMixer2):
    """Keep the checkpoint's BF16 rounding at the convolution, scan and gate."""

    def forward(self, x, forward_batch, layer_id):
        backend = get_attn_backend().linear_attn_backend
        metadata = backend.forward_metadata
        layer_cache = backend.state_layer_cache(layer_id)
        conv, state = layer_cache.conv[0], layer_cache.temporal
        num_prefills = metadata.num_prefills
        num_prefill_tokens = metadata.num_prefill_tokens
        num_decodes = metadata.num_decodes
        slots = metadata.mamba_cache_indices[: num_prefills + num_decodes]
        projection, _ = self.in_proj(x)
        gate, raw, dt = projection[: num_prefill_tokens + num_decodes].split(
            [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
        )
        weights = self.conv1d.weight[:, 0]
        starts = initial = track_slots = track_lengths = None
        parts = []
        if num_prefills:
            starts = metadata.query_start_loc[: num_prefills + 1]
            initial = metadata.mixed_metadata.has_initial_states
            track_slots = backend.extend_track_slots(forward_batch)
            if track_slots is not None:
                track_lengths = forward_batch.mamba_track_aligned_lens()
                backend.track_conv_states_extend(
                    forward_batch, raw, conv.transpose(1, 2)
                )
            values = causal_conv1d_fn(
                raw[:num_prefill_tokens].T,
                weights.float(),
                self.conv1d.bias,
                activation=None,
                conv_states=conv,
                has_initial_state=initial,
                cache_indices=slots[:num_prefills],
                query_start_loc=starts,
                seq_lens_cpu=metadata.mixed_metadata.extend_seq_lens_cpu,
            )
            parts.append(values.T[:num_prefill_tokens])
        if num_decodes:
            # A retracted request replays generated tokens through prefill.
            deterministic = get_exec().deterministic.enable_deterministic_inference
            values = causal_conv1d_update(
                raw[num_prefill_tokens:],
                conv,
                weights.float() if deterministic else weights,
                self.conv1d.bias if deterministic else None,
                activation=None,
                conv_state_indices=slots[num_prefills:],
            )
            # The checkpoint rounds each product and the sum before adding bias.
            if not deterministic and self.conv1d.bias is not None:
                values = values + self.conv1d.bias
            parts.append(values)
        xbc = F.silu(parts[0] if len(parts) == 1 else torch.cat(parts))
        delta = F.softplus(dt + self.dt_bias)
        y = eka_scan(
            xbc,
            delta,
            torch.exp(delta * self.A),
            self.D,
            state,
            slots,
            num_prefill_tokens=num_prefill_tokens,
            starts=starts,
            has_prefix=initial,
            track_slots=track_slots,
            track_lengths=track_lengths,
        )
        if num_decodes and forward_batch.mamba_track_mask is not None:
            track_mamba_states_if_needed(
                conv,
                state,
                slots[num_prefills:],
                forward_batch.mamba_track_mask[num_prefills:],
                metadata.mamba_track_indices[num_prefills:],
                num_decodes,
                check_freed_slots=backend.enable_unified_memory,
            )
        grouped = (
            (y * F.silu(gate)).float().view(-1, self.n_groups, self.norm.group_size)
        )
        grouped = grouped * torch.rsqrt(
            grouped.square().mean(-1, keepdim=True) + self.norm.variance_epsilon
        )
        normalized = (grouped.flatten(1) * self.norm.weight).to(x.dtype).contiguous()
        output, _ = self.out_proj(normalized)
        if len(output) < len(x):
            output = F.pad(output, (0, 0, 0, len(x) - len(output)))
        return output


class EkaV1Router(nn.Module):
    def __init__(self, config: EkaV1Config):
        super().__init__()
        if config.n_group != 1 or config.topk_group != 1 or not config.norm_topk_prob:
            raise ValueError("EKA-1 requires normalized, ungrouped sigmoid routing")
        self.weight = nn.Parameter(
            torch.empty(
                config.n_routed_experts, config.hidden_size, dtype=torch.float32
            )
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        self.top_k = config.num_experts_per_tok
        self.scale = config.routed_scaling_factor

    def forward(self, x: torch.Tensor) -> StandardTopKOutput:
        logits = F.linear(x.float(), self.weight)
        scores = logits.sigmoid()
        # Bias changes the selection only. The unmodified scores weight the experts.
        ids = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1).indices
        selected = scores.gather(1, ids)
        if self.top_k > 1:
            selected = selected / (selected.sum(-1, keepdim=True) + 1e-20)
        return StandardTopKOutput(selected * self.scale, ids.int(), logits)


class EkaV1MoE(nn.Module):
    """Routed experts work in the latent space and shared experts at full width."""

    def __init__(self, config: EkaV1Config, layer_id: int, prefix: str):
        super().__init__()
        hidden = config.hidden_size
        latent = config.moe_latent_size
        shared = config.moe_intermediate_size * config.n_shared_experts
        self.layer_id = layer_id
        self.router = EkaV1Router(config)
        self.fc1_latent_proj = nn.Linear(hidden, latent, bias=False)
        self.fc1_latent_norm = _norm(latent, config.rms_norm_eps)
        self.experts = get_moe_impl_class(None)(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=None,
            prefix=f"{prefix}.experts",
            activation="silu_rounded_weighted",
        )
        self.fc2_latent_norm = _norm(latent, config.rms_norm_eps)
        self.fc2_latent_proj = nn.Linear(latent, hidden, bias=False)
        self.shared_gate_up = nn.Linear(hidden, 2 * shared, bias=False)
        self.shared_down = nn.Linear(shared, hidden, bias=False)

    def _grouped_experts(self, x, routes):
        # Group rows as in the checkpoint, retaining the BF16 GEMM boundaries.
        ids = routes.topk_ids.flatten()
        order = ids.argsort()
        top_k = routes.topk_ids.shape[1]
        counts = ids.new_zeros(self.router.weight.shape[0])
        counts.scatter_add_(0, ids.long(), torch.ones_like(ids))
        offsets = counts.cumsum(0, dtype=torch.int32)
        gate, up = torch._grouped_mm(
            x[order // top_k], self.experts.w13_weight.transpose(1, 2), offs=offsets
        ).chunk(2, -1)
        weighted = (F.silu(gate) * up) * routes.topk_weights.flatten()[order, None]
        projected = torch._grouped_mm(
            weighted.to(x.dtype), self.experts.w2_weight.transpose(1, 2), offs=offsets
        )
        combined = torch.empty_like(projected)
        combined[order] = projected
        return combined.view(len(x), top_k, -1).sum(1, dtype=torch.float32).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        routes = self.router(x)
        if (capturer := get_global_experts_capturer()) is not None:
            capturer.capture(self.layer_id, routes.topk_ids)
        latent = self.fc1_latent_norm(self.fc1_latent_proj(x))
        if _use_graph_operators():
            combined = self.experts(hidden_states=latent, topk_output=routes)
        else:
            combined = self._grouped_experts(latent, routes)
        routed = self.fc2_latent_proj(self.fc2_latent_norm(combined))
        gate, up = self.shared_gate_up(x).chunk(2, -1)
        shared = self.shared_down(F.silu(gate) * up)
        return routed + shared


class EkaV1RotaryEmbedding(nn.Module):
    """Round both the YaRN coefficients and each product to BF16."""

    def __init__(self, cache):
        super().__init__()
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    def forward(self, positions, query, key):
        cos, sin = (
            self.cos_sin_cache[positions].to(query.dtype).unsqueeze(1).chunk(2, -1)
        )

        def rotate(x):
            even, odd = x[..., ::2], x[..., 1::2]
            return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)

        return rotate(query), rotate(key)


class EkaV1Attention(DeepseekV2AttentionMLA):
    def __init__(self, config: EkaV1Config, layer_id: int, prefix: str):
        theta, scaling = get_rope_config(config)
        if not scaling or scaling.get("rope_type", scaling.get("type")) != "yarn":
            raise ValueError("EKA-1 requires YaRN rotary embeddings")
        super().__init__(
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            rope_theta=theta,
            rope_scaling=scaling.copy(),
            max_position_embeddings=config.max_position_embeddings,
            layer_id=layer_id,
            prefix=prefix,
        )
        self.q_a_layernorm = _norm(self.q_lora_rank, 1e-6)
        self.kv_a_layernorm = _norm(self.kv_lora_rank, 1e-6)

        self.rotary_emb = EkaV1RotaryEmbedding(self.rotary_emb.cos_sin_cache)

    def prepare_qkv_latent(self, hidden_states, forward_batch):
        # Fusing these GEMMs changes BF16 reduction order on small batches.
        weight = self.fused_qkv_a_proj_with_mqa.weight
        q = F.linear(hidden_states, weight[: self.q_lora_rank])
        kv = F.linear(hidden_states, weight[self.q_lora_rank :])
        return torch.cat((q, kv), dim=-1)

    def forward(self, positions, hidden_states, forward_batch, zero_allocator):
        # Short eager decodes expand cached K/V to match the checkpoint's rounding.
        if (
            forward_batch.forward_mode.is_decode()
            and not _use_graph_operators()
            and forward_batch.seq_lens_cpu is not None
            and forward_batch.seq_lens_sum <= self.chunked_prefix_cache_threshold
        ):
            q, k, v, _ = self.forward_normal_prepare(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                read_cached_kv=True,
            )
            lengths = forward_batch.seq_lens_cpu.tolist()
            return self._attend(q, k, v, [1] * len(lengths), lengths)
        return super().forward(positions, hidden_states, forward_batch, zero_allocator)

    def forward_normal_core(
        self, q, k, v, forward_batch, gate=None, key_value_num_tokens=None
    ):
        if gate is not None or key_value_num_tokens is not None:
            raise ValueError("EKA-1 does not support gated or one-shot MHA")
        lengths = forward_batch.extend_seq_lens_cpu
        return self._attend(q, k, v, lengths, lengths)

    def _attend(self, q, k, v, query_lengths, kv_lengths):
        # EKA rounds the normalized attention probabilities before multiplying V.
        # Restrict the FP32 score workspace to one tile of one request.
        outputs = []
        for query, key, value in zip(
            q.split(query_lengths),
            k.split(kv_lengths),
            v.split(kv_lengths),
            strict=True,
        ):
            past = len(key) - len(query)
            key = key.permute(1, 2, 0).float()
            value = value.transpose(0, 1)
            for start in range(0, len(query), 128):
                block = query[start : start + 128].transpose(0, 1)
                end = past + start + block.size(1)
                scores = (block.float() @ key[:, :, :end]) * self.scaling
                mask = torch.ones(
                    (block.size(1), end), dtype=torch.bool, device=q.device
                )
                scores.masked_fill_(mask.triu_(past + start + 1), -torch.inf)
                probs = scores.softmax(-1).to(value.dtype)
                outputs.append((probs @ value[:, :end]).transpose(0, 1))
        return self.o_proj(torch.cat(outputs).flatten(1))[0]

    def absorb_weights(self):
        key, value = self.kv_b_proj.weight.unflatten(
            0, (-1, self.qk_nope_head_dim + self.v_head_dim)
        ).split((self.qk_nope_head_dim, self.v_head_dim), dim=1)
        self.w_kc = key.transpose(1, 2).contiguous().transpose(1, 2)
        self.w_vc = value.contiguous().transpose(1, 2)


class EkaV1DecoderLayer(nn.Module):
    """Each pattern entry is one pre-norm residual block."""

    def __init__(self, config: EkaV1Config, idx: int, prefix: str):
        super().__init__()
        self.layer_id = idx
        self.kind = config.hybrid_override_pattern[idx]
        self.norm = _norm(config.hidden_size, config.rms_norm_eps)
        if self.kind == MAMBA:
            self.mixer = EkaV1Mamba2(
                cache_params=config.mamba2_cache_params,
                hidden_size=config.hidden_size,
                use_conv_bias=config.use_conv_bias,
                use_bias=config.use_bias,
                n_groups=config.mamba_n_groups,
                # The gated group norm has a separate epsilon in the checkpoint.
                rms_norm_eps=1e-5,
                activation=config.mamba_hidden_act,
                prefix=f"{prefix}.mixer",
            )
        elif self.kind == MOE:
            self.mlp = EkaV1MoE(config, layer_id=idx, prefix=f"{prefix}.mlp")
        else:
            self.self_attn = EkaV1Attention(
                config, layer_id=idx, prefix=f"{prefix}.self_attn"
            )

    def forward(self, hidden_states, positions, forward_batch, zero_allocator):
        x = self.norm(hidden_states)
        if self.kind == MAMBA:
            y = self.mixer(x, forward_batch, self.layer_id)
        elif self.kind == MOE:
            y = self.mlp(x)
        else:
            context = get_attn_tp_context()
            context.set_attn_inputs(
                AttentionInputs(
                    hidden_states=x,
                    forward_batch=forward_batch,
                    qkv_latent_func=self.self_attn.prepare_qkv_latent,
                )
            )
            try:
                y = self.self_attn(
                    positions=positions,
                    hidden_states=x,
                    forward_batch=forward_batch,
                    zero_allocator=zero_allocator,
                )
            finally:
                context.clear_attn_inputs()
        return hidden_states + y


class EkaV1Model(nn.Module):
    def __init__(self, config: EkaV1Config, prefix: str):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = make_layers(
            config.num_hidden_layers,
            layer_fn=lambda idx, prefix: EkaV1DecoderLayer(config, idx, prefix),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = _norm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        if not forward_batch.forward_mode.is_idle():
            zero_allocator = BumpAllocator(
                buffer_size=len(self.layers) * 2,
                dtype=torch.float32,
                device=hidden.device,
            )
            for layer in self.layers:
                hidden = layer(hidden, positions, forward_batch, zero_allocator)
        return self.norm(hidden)


def _expert_views(prefix, gate_up, down):
    gate, up = gate_up.chunk(2, dim=0)
    yield f"{prefix}.linear_fc1.gate_proj.weight", gate
    yield f"{prefix}.linear_fc1.up_proj.weight", up
    yield f"{prefix}.linear_fc2.weight", down


def _layer_views(layer: EkaV1DecoderLayer):
    """Expose disjoint TP1 views so split weights can arrive in any order."""
    if layer.kind == MAMBA:
        mixer = layer.mixer
        yield "mixer.in_proj.layer_norm_weight", layer.norm.weight
        grouped = mixer.groups_ssm_state_size
        channels = [mixer.intermediate_size, grouped, grouped]
        sizes = [mixer.intermediate_size, *channels, mixer.num_heads]
        for suffix, view in zip(
            ("z", "x", "B", "C", "dt"), mixer.in_proj.weight.split(sizes), strict=True
        ):
            yield f"mixer.in_proj.weight.{suffix}", view
        for name, param in mixer.conv1d.named_parameters():
            for suffix, view in zip("xBC", param.split(channels), strict=True):
                yield f"mixer.conv1d.{name}.{suffix}", view
        yield "mixer.A_log", mixer.A
        yield "mixer.D", mixer.D
        yield "mixer.dt_bias", mixer.dt_bias
        yield "mixer.norm.weight", mixer.norm.weight
        yield "mixer.out_proj.weight", mixer.out_proj.weight
    elif layer.kind == MOE:
        mlp = layer.mlp
        yield "pre_mlp_layernorm.weight", layer.norm.weight
        for name, param in mlp.named_parameters():
            if name.startswith(("router.", "fc1_latent_", "fc2_latent_")):
                yield f"mlp.{name}", param
        yield from _expert_views(
            "mlp.shared_experts", mlp.shared_gate_up.weight, mlp.shared_down.weight
        )
        for i, (gate_up, down) in enumerate(
            zip(mlp.experts.w13_weight, mlp.experts.w2_weight, strict=True)
        ):
            yield from _expert_views(f"mlp.experts.{i}", gate_up, down)
    else:
        attn = layer.self_attn
        fused = attn.fused_qkv_a_proj_with_mqa.weight
        yield "input_layernorm.weight", layer.norm.weight
        yield "self_attention.linear_q_down_proj.weight", fused[: attn.q_lora_rank]
        yield "self_attention.linear_kv_down_proj.weight", fused[attn.q_lora_rank :]
        yield "self_attention.q_layernorm.weight", attn.q_a_layernorm.weight
        yield "self_attention.kv_layernorm.weight", attn.kv_a_layernorm.weight
        yield "self_attention.linear_q_up_proj.weight", attn.q_b_proj.weight
        yield "self_attention.linear_kv_up_proj.weight", attn.kv_b_proj.weight
        yield "self_attention.linear_proj.weight", attn.o_proj.weight


class EkaV1ForCausalLM(nn.Module):
    _derived_weight_cache_error = (
        "EKA-1 does not support online weight updates. Restart the server to "
        "rebuild the absorbed MLA projections."
    )

    def __init__(
        self,
        config: EkaV1Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        if quant_config is not None:
            raise ValueError("EKA-1 supports unquantized BF16 inference only")
        self.config = config
        self.model = EkaV1Model(config, prefix=add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=add_prefix("lm_head", prefix)
        )
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ):
        hidden = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def _checkpoint_views(self):
        views = {
            "model.embedding.word_embeddings.weight": self.model.embed_tokens.weight,
            "model.decoder.final_norm.weight": self.model.norm.weight,
            "output_layer.weight": self.lm_head.weight,
        }
        for i, layer in enumerate(self.model.layers):
            for suffix, view in _layer_views(layer):
                views[f"model.decoder.layers.{i}.{suffix}"] = view
        return views

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        views = self._checkpoint_views()
        for name, weight in weights:
            if name.startswith("mtp.layers."):
                continue
            target = views.pop(name, None)
            if target is None:
                raise ValueError(f"Unexpected or duplicate EKA-1 tensor: {name}")
            dtype = (
                torch.float32
                if name.endswith(".e_score_correction_bias")
                else torch.bfloat16
            )
            if weight.shape != target.shape or weight.dtype != dtype:
                raise ValueError(
                    f"{name} expected {target.shape} {dtype}, got {weight.shape} {weight.dtype}"
                )
            if name.endswith(".mixer.A_log"):
                # Transform on the compute device even when this layer is offloaded.
                weight = -weight.to(self.lm_head.weight.device, torch.float32).exp()
            default_weight_loader(target, weight)
        if views:
            raise ValueError(
                f"Missing {len(views)} EKA-1 tensors, including {next(iter(views))}"
            )
        self.post_load_weights()

    def post_load_weights(self):
        for layer in self.model.layers:
            if layer.kind == ATTENTION:
                layer.self_attn.absorb_weights()


EntryClass = EkaV1ForCausalLM
