import math
from collections.abc import Iterable, Iterator
from typing import Optional

import regex as re
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.attention.ssmax import ssmax_scale_q
from sglang.srt.configs.model_config import dsa_kv_source_layers
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.linear import ColumnParallelLinear, ReplicatedLinear
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.modelopt_quant import (
    _BLOCK_FP8_ALGOS,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    MlaQLatent,
)
from sglang.srt.models.deepseek_v2 import (
    DeepseekV2AttentionMLA,
    DeepseekV2DecoderLayer,
    DeepseekV2Model,
    DeepseekV2MoE,
    DeepseekV3ForCausalLM,
)
from sglang.srt.models.mistral_large_3 import MistralLarge3ForCausalLM
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk

_LEROPE_ALPHA = "model.lerope_alpha"


def kv_source_layer_ids(config: PretrainedConfig) -> list[int]:
    return dsa_kv_source_layers(config) or list(range(config.num_hidden_layers))


def layer_flag(config: PretrainedConfig, name: str, layer_id: int) -> bool:
    flags = getattr(config, name, None)
    return flags is not None and bool(flags[layer_id])


class IdentityRotaryEmbedding(nn.Module):
    """A cos=1, sin=0 table: the fused indexer kernels then leave the rope slice as is."""

    def __init__(self, like: DeepseekScalingRotaryEmbedding):
        super().__init__()
        rows, width = like.cos_sin_cache.shape
        cache = torch.cat(
            [
                torch.ones(rows, width // 2, dtype=torch.float32),
                torch.zeros(rows, width // 2, dtype=torch.float32),
            ],
            dim=-1,
        ).to(like.cos_sin_cache.device)
        self.register_buffer("cos_sin_cache", cache, persistent=False)
        self.head_size = like.head_size
        self.rotary_dim = like.rotary_dim
        self.is_neox_style = like.is_neox_style

    def forward(self, positions, query, key, *args, **kwargs):
        return query, key


class MistralLarge4AttentionMLA(DeepseekV2AttentionMLA):
    use_rocm_q_latent_hook = True

    def __init__(
        self,
        config: PretrainedConfig,
        *,
        layer_id: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        skip_rope: bool = False,
        **kwargs,
    ) -> None:
        has_rope = not layer_flag(config, "nope_layer_flags", layer_id)
        # NoPE layers fold the rope width into the content head and keep a
        # zero rope slice so the latent cache layout stays uniform.
        super().__init__(
            config=config,
            layer_id=layer_id,
            qk_nope_head_dim=(
                qk_nope_head_dim if has_rope else qk_nope_head_dim + qk_rope_head_dim
            ),
            qk_rope_head_dim=qk_rope_head_dim,
            quant_config=quant_config,
            prefix=prefix,
            skip_rope=skip_rope or not has_rope,
            **kwargs,
        )
        self.has_rope = has_rope
        # Validated on SM100 only: alt-stream Q/latent, DCP V pre-proj, BMM fusion.
        self._sm100_fast_paths = get_platform().is_sm100
        self.dcp_v_preproject = self.fuse_bmm_without_q_lora = self._sm100_fast_paths
        self.kv_source_layer_id = kv_source_layer_ids(config)[layer_id]
        if not has_rope:
            self._build_nope_projections(quant_config=quant_config, prefix=prefix)
        if self.kv_source_layer_id != layer_id:
            self.kv_a_proj_with_mqa = None
            self.kv_a_layernorm = None
            self.save_kv_cache = False

        self.ssmax_scaling_s: Optional[nn.Parameter] = None
        self.ssmax_scaling_b: Optional[nn.Parameter] = None
        if config.ssmax_scaling:
            self.ssmax_scaling_s = self._sharded_head_param()
            self.ssmax_scaling_b = self._sharded_head_param()
        if self.indexer is not None:
            self.indexer.q_input_norm = LayerNorm(
                self.hidden_size, eps=config.indexer_norm_eps
            )

    def _build_nope_projections(
        self, *, quant_config: Optional[QuantizationConfig], prefix: str
    ) -> None:
        self.qk_head_dim = self.qk_nope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.attn_mqa.scaling = self.scaling
        self.attn_mha.scaling = self.scaling
        if hasattr(self, "attn_mqa_for_dcp_decode"):
            self.attn_mqa_for_dcp_decode.scaling = self.scaling
        self.q_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
            parallel_group="attn_tp",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            self.hidden_size,
            self.kv_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("kv_a_proj_with_mqa", prefix),
        )

    def is_dcp_q_replicate_phase(self, forward_batch: ForwardBatch) -> bool:
        # prepare_q_latent_without_q_lora projects (and SSMax-scales) local
        # heads only, so DCP must all-gather Q rather than replicate it.
        return False

    def _sharded_head_param(self) -> nn.Parameter:
        param = nn.Parameter(
            torch.empty(self.num_local_heads, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(
            param, {"weight_loader": sharded_weight_loader(0, parallel_group="attn_tp")}
        )
        return param

    def _project_q(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        q = self.q_proj(hidden_states)[0].view(
            -1, self.num_local_heads, self.qk_head_dim
        )
        if self.ssmax_scaling_s is None:
            return q
        # SSMax is a per-token, per-head scalar, so it commutes with RoPE.
        log1p_pos = forward_batch.get_ssmax_log1p_positions(positions)
        if q.is_cuda and q.stride(-1) == 1 and not torch.compiler.is_compiling():
            return ssmax_scale_q(
                q, log1p_pos, self.ssmax_scaling_s, self.ssmax_scaling_b, inplace=True
            )
        factor = log1p_pos.unsqueeze(-1) * self.ssmax_scaling_s + self.ssmax_scaling_b
        return q * factor.unsqueeze(-1).to(q.dtype)

    def _project_kv_latent(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.save_kv_cache:
            latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
            k_nope = self.kv_a_layernorm(latent_cache[..., : self.kv_lora_rank])
        else:
            # Attention reads the provider's cache; this placeholder is never stored.
            latent_dim = self.kv_lora_rank + (
                self.qk_rope_head_dim if self.has_rope else 0
            )
            latent_cache = hidden_states.new_zeros(hidden_states.shape[0], latent_dim)
            k_nope = latent_cache[..., : self.kv_lora_rank]
        return latent_cache, k_nope

    def prepare_q_latent_without_q_lora(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        q_replicate_active: bool,
        prev_topk_indices: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        run_indexer = self.use_dsa and self.should_run_indexer(prev_topk_indices)
        if (
            self._sm100_fast_paths
            and not run_indexer
            and self.save_kv_cache
            and self.alt_stream is not None
            and get_is_capture_mode()
        ):
            current_stream = torch.cuda.current_stream()
            capturing = torch.cuda.is_current_stream_capturing()
            self.alt_stream.wait_stream(current_stream)
            if not capturing:
                hidden_states.record_stream(self.alt_stream)
            q = self._project_q(positions, hidden_states, forward_batch)
            with torch.cuda.stream(self.alt_stream):
                latent_cache, k_nope = self._project_kv_latent(hidden_states)
            if not capturing:
                latent_cache.record_stream(current_stream)
                k_nope.record_stream(current_stream)
            current_stream.wait_stream(self.alt_stream)
        else:
            q = self._project_q(positions, hidden_states, forward_batch)
            latent_cache, k_nope = self._project_kv_latent(hidden_states)
        topk_indices = self._select_topk(
            positions, hidden_states, forward_batch, prev_topk_indices
        )
        return q, latent_cache, k_nope.unsqueeze(1), topk_indices

    def prepare_q_latent_and_absorb_without_q_lora(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        q_replicate_active: bool,
        prev_topk_indices: Optional[torch.Tensor],
        fuse_bmm_attention: bool = False,
    ) -> MlaQLatent:
        if fuse_bmm_attention:
            q = self._project_q(positions, hidden_states, forward_batch)
            latent_cache, k_nope = self._project_kv_latent(hidden_states)
            q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
            # Allocated before the indexer, so the indexer and the bmm+attention
            # split op stay adjacent in FX.
            fusion_plan = self._make_mla_bmm_fusion_plan(q, q_nope)
            return MlaQLatent(
                q,
                latent_cache,
                k_nope.unsqueeze(1),
                self._select_topk(
                    positions, hidden_states, forward_batch, prev_topk_indices
                ),
                q_nope=q_nope,
                q_pe=q_pe,
                k_pe=k_pe,
                fusion_plan=fusion_plan,
            )
        if (
            self._sm100_fast_paths
            and self.alt_stream is not None
            and get_is_capture_mode()
            and self.use_dsa
            and self.should_run_indexer(prev_topk_indices)
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
            and not q_replicate_active
        ):
            return self._prepare_q_latent_under_indexer(
                positions, hidden_states, forward_batch, prev_topk_indices
            )
        return super().prepare_q_latent_and_absorb_without_q_lora(
            positions,
            hidden_states,
            forward_batch,
            q_replicate_active=q_replicate_active,
            prev_topk_indices=prev_topk_indices,
            fuse_bmm_attention=fuse_bmm_attention,
        )

    def _prepare_q_latent_under_indexer(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        prev_topk_indices: Optional[torch.Tensor],
    ) -> MlaQLatent:
        # The indexer stays on the main stream; Q, KV-a and the absorb run under it.
        current_stream = torch.cuda.current_stream()
        capturing = torch.cuda.is_current_stream_capturing()
        self.alt_stream.wait_stream(current_stream)
        if not capturing:
            hidden_states.record_stream(self.alt_stream)
            positions.record_stream(self.alt_stream)
        topk_indices = self._select_topk(
            positions, hidden_states, forward_batch, prev_topk_indices
        )
        q_nope = q_pe = k_pe = q_nope_out = None
        with torch.cuda.stream(self.alt_stream):
            q = self._project_q(positions, hidden_states, forward_batch)
            latent_cache, k_nope = self._project_kv_latent(hidden_states)
            k_nope = k_nope.unsqueeze(1)
            if self._decode_absorb_on_alt_stream():
                save_kv_early = (
                    self.rotary_emb is None
                    and self.save_kv_cache
                    and self.dcp_size == 1
                    and not forward_batch.forward_mode.is_idle()
                )
                if (
                    save_kv_early
                    and not capturing
                    and forward_batch.out_cache_loc is not None
                ):
                    forward_batch.out_cache_loc.record_stream(self.alt_stream)
                q_nope, q_pe, k_pe, q_nope_out = self._absorb_q(
                    q,
                    latent_cache,
                    k_nope,
                    forward_batch,
                    w_kc=self.w_kc,
                    save_kv_early=save_kv_early,
                )
        if not capturing:
            for t in (q, latent_cache, k_nope, q_nope, q_pe, k_pe, q_nope_out):
                if t is not None:
                    t.record_stream(current_stream)
        current_stream.wait_stream(self.alt_stream)
        return MlaQLatent(
            q, latent_cache, k_nope, topk_indices, q_nope, q_pe, k_pe, q_nope_out
        )

    def _select_topk(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        prev_topk_indices: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if not self.use_dsa:
            return None
        if not self.should_run_indexer(prev_topk_indices):
            return maybe_capture_indexer_topk(self.layer_id, prev_topk_indices)
        return self.run_mla_indexer(
            hidden_states,
            self.indexer.q_input_norm(hidden_states),
            positions,
            forward_batch,
        )

    def _split_q_nope_pe(
        self, q: torch.Tensor, latent_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.has_rope:
            return super()._split_q_nope_pe(q, latent_cache)
        q_pe = q.new_zeros(*q.shape[:-1], self.qk_rope_head_dim)
        k_pe = latent_cache.new_zeros(latent_cache.shape[0], 1, self.qk_rope_head_dim)
        return q, q_pe, k_pe


class MistralLarge4DecoderLayer(DeepseekV2DecoderLayer):
    attention_cls = MistralLarge4AttentionMLA

    @property
    def enable_silu_fp8_down_fusion(self) -> bool:
        return get_platform().is_sm100


class MistralLarge4Model(DeepseekV2Model):
    decoder_layer_cls = MistralLarge4DecoderLayer

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config, prefix=prefix)
        self.lerope_alpha: Optional[nn.Parameter] = None
        if config.lerope:
            self.lerope_alpha = nn.Parameter(
                torch.empty(config.qk_rope_head_dim // 2, dtype=torch.float32),
                requires_grad=False,
            )
        self._share_provider_attention()
        self._skip_rope_on_nope_indexers()
        self._configure_moe_layers()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        prev_ssmax_cache = forward_batch.ssmax_log1p_positions
        if self.config.ssmax_scaling or self.config.indexer_ssmax_scaling:
            forward_batch.ssmax_log1p_positions = (
                positions,
                torch.log1p(positions.to(torch.float32)),
            )
        try:
            return super().forward(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        finally:
            forward_batch.ssmax_log1p_positions = prev_ssmax_cache

    def _configure_moe_layers(self) -> None:
        is_sm100 = get_platform().is_sm100
        routed_quant_stream = (
            torch.cuda.Stream()
            if is_sm100 and get_moe_runner_backend().is_flashinfer_trtllm()
            else None
        )
        for layer in self.layers[self.start_layer : self.end_layer]:
            mlp = layer.mlp
            if not isinstance(mlp, DeepseekV2MoE):
                continue
            mlp.routed_quant_stream = routed_quant_stream
            # On B300, tiny_gemm beats linear_bf16_fp32 through 64 rows for this 128x6144 router.
            if is_sm100 and mlp.gate.tiny_router_gemm_max_tokens > 0:
                mlp.gate.tiny_router_gemm_max_tokens = 64

    def local_attention_layers(self) -> list[MistralLarge4AttentionMLA]:
        return [
            self.layers[layer_id].self_attn
            for layer_id in range(self.start_layer, self.end_layer)
        ]

    def _share_provider_attention(self) -> None:
        for attn in self.local_attention_layers():
            source = attn.kv_source_layer_id
            if source == attn.layer_id:
                continue
            if source < self.start_layer:
                raise NotImplementedError(
                    f"Layer {attn.layer_id} reads the KV cache of layer {source}, "
                    "which belongs to another pipeline stage."
                )
            provider = self.layers[source].self_attn
            # Graph capture indexes attention modules by layer_id, so a consumer
            # must hold the provider's modules rather than equal copies.
            attn.attn_mqa = provider.attn_mqa
            attn.attn_mha = provider.attn_mha
            # Under DCP every DSA attention call goes through this module.
            if hasattr(provider, "attn_mqa_for_dcp_decode"):
                attn.attn_mqa_for_dcp_decode = provider.attn_mqa_for_dcp_decode

    def _skip_rope_on_nope_indexers(self) -> None:
        identity = None
        for attn in self.local_attention_layers():
            if attn.indexer is None or not layer_flag(
                self.config, "indexer_nope_layer_flags", attn.layer_id
            ):
                continue
            if identity is None:
                identity = IdentityRotaryEmbedding(attn.indexer.rotary_emb)
            attn.indexer.rotary_emb = identity


_ML3_REMAPPING = {
    pattern: target
    for pattern, target in MistralLarge3ForCausalLM.remapping.items()
    if "fake_quantizer" not in pattern
}

# fmt: off
MISTRAL_LARGE_4_REMAPPING = {
    **_ML3_REMAPPING,
    r"layers\.(\d+)\.attention\.ssmax_scaling\.([sb])": r"model.layers.\1.self_attn.ssmax_scaling_\2",  # noqa: E501
    r"layers\.(\d+)\.attention\.indexer\.(wq_b|wk|weights_proj|k_norm|q_input_norm)\.(\w+)": r"model.layers.\1.self_attn.indexer.\2.\3",  # noqa: E501
    r"layers\.(\d+)\.attention\.indexer\.ssmax_scaling\.([sb])": r"model.layers.\1.self_attn.indexer.ssmax_scaling_\2",  # noqa: E501
    r"lerope\.alpha": _LEROPE_ALPHA,
}
# fmt: on

_COMPILED_ML4_REMAPPING = tuple(
    (re.compile(pattern), target)
    for pattern, target in MISTRAL_LARGE_4_REMAPPING.items()
)
_EXPERT_WEIGHT_RE = re.compile(r"layers\.(\d+)\.experts\.(\d+)\.(w[123])\.(\w+)")
_EXPERT_PROJ_MAP = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}

# A Quark export names modules by checkpoint tensor (``layers.1.attention.wq``) in
# ``exclude`` and ``layer_quant_config``; QuarkConfig matches module prefixes, so
# both are renamed to this model's modules. Names a rule leaves alone (MTP draft and
# vision modules) are dropped: the draft ships BF16 and the vision tower is built
# without a quant config.
MISTRAL_LARGE_4_QUARK_MAPPER = WeightsMapper(
    orig_to_new_substr={".attention.indexer.": ".self_attn.indexer."},
    orig_to_new_prefix={
        "layers.": "model.layers.",
        "output": "lm_head",
        "mtp_dspark.": None,
        "vision_encoder.": None,
        "patch_merger.": None,
        "vision_language_adapter.": None,
    },
    orig_to_new_suffix={
        ".attention.wq": ".self_attn.q_proj",
        ".attention.wo": ".self_attn.o_proj",
        ".attention.wkv_a_with_mqa": ".self_attn.kv_a_proj_with_mqa",
        ".attention.wkv_b": ".self_attn.kv_b_proj",
        ".feed_forward.w1": ".mlp.gate_proj",
        ".feed_forward.w2": ".mlp.down_proj",
        ".feed_forward.w3": ".mlp.up_proj",
        ".shared_experts.w1": ".mlp.shared_experts.gate_proj",
        ".shared_experts.w2": ".mlp.shared_experts.down_proj",
        ".shared_experts.w3": ".mlp.shared_experts.up_proj",
        ".gate": ".mlp.gate",
    },
)

_ROUTED_EXPERTS = re.compile(r"layers\.(\d+)\.experts")
_PACKED_SHARDS = {".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"}

_KV_PROJECTION = re.compile(r"layers\.(\d+)\.attention\.(?:wkv_a_with_mqa|kv_a_norm)\.")
# The Pixtral wrapper loads these itself; a text-only config leaves them unused.
_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


def mistral_large_4_weight_name(
    name: str, *, kv_sources: list[int], block_quant: bool
) -> Optional[str]:
    """Map a consolidated checkpoint tensor to its parameter, or None to skip it."""
    if name.startswith(("mtp_", *_VISION_PREFIXES)):
        return None
    if block_quant and name.endswith(".qscale_act"):
        # Block FP8 quantizes activations dynamically.
        return None

    # ~98.5% of checkpoint tensors are routed expert weights/scales; match them in one shot.
    expert_match = _EXPERT_WEIGHT_RE.fullmatch(name)
    if expert_match is not None:
        layer_id, expert_id, proj, suffix = expert_match.groups()
        if suffix == "qscale_weight":
            suffix = "weight_scale_inv" if block_quant else "weight_scale"
        elif suffix == "qscale_act":
            suffix = "input_scale"
        return (
            f"model.layers.{layer_id}.mlp.experts.{expert_id}"
            f".{_EXPERT_PROJ_MAP[proj]}.{suffix}"
        )

    projection = _KV_PROJECTION.match(name)
    if projection is not None:
        layer_id = int(projection.group(1))
        if kv_sources[layer_id] != layer_id:
            return None

    for regex, target in _COMPILED_ML4_REMAPPING:
        match = regex.fullmatch(name)
        if match is not None:
            name = match.expand(target)
            break
    else:
        raise ValueError(f"Unrecognized Mistral Large 4 weight: {name}")

    if name.endswith(".qscale_weight"):
        suffix = "weight_scale_inv" if block_quant else "weight_scale"
        return name.removesuffix(".qscale_weight") + f".{suffix}"
    if name.endswith(".qscale_act"):
        return name.removesuffix(".qscale_act") + ".input_scale"
    return name


def mistral_large_4_modelopt_layers(quantized_layers: dict) -> dict:
    """Rename a ModelOpt ``quantized_layers`` map from checkpoint modules
    (``layers.1.attention.wq``, ``layers.1.experts``) to this model's modules."""
    mapped: dict = {}
    for name, info in quantized_layers.items():
        experts = _ROUTED_EXPERTS.fullmatch(name)
        if experts is not None:
            modules = [f"model.layers.{experts.group(1)}.mlp.experts"]
        else:
            weight = f"{name}.weight"
            for regex, target in _COMPILED_ML4_REMAPPING:
                match = regex.fullmatch(weight)
                if match is not None:
                    module = match.expand(target).removesuffix(".weight")
                    break
            else:
                raise ValueError(f"Unrecognized Mistral Large 4 ModelOpt layer: {name}")
            modules = [module]
            for shard, fused in _PACKED_SHARDS.items():
                if module.endswith(shard):
                    modules.append(module.removesuffix(shard) + fused)
        for module in modules:
            if mapped.setdefault(module, info) != info:
                raise ValueError(
                    f"ModelOpt layers fused into {module} use different "
                    f"quantization: {mapped[module]} and {info}"
                )
    return mapped


def _check_context_parallel_layout() -> None:
    parallel = get_parallel()
    if parallel.dcp_enabled and parallel.pp_size > 1:
        raise NotImplementedError(
            "Mistral Large 4 does not support decode context parallelism "
            "with pipeline parallelism."
        )
    if parallel.attn_cp_size <= 1:
        return
    # Zigzag writes the gathered KV inside the strategy and returns nothing,
    # so the DSA MLA forward has no KV to unpack.
    if parallel.cp_strategy != "interleave":
        raise NotImplementedError(
            "Mistral Large 4 prefill context parallelism requires "
            f"--cp-strategy interleave, got {parallel.cp_strategy!r}."
        )
    if parallel.enable_dsa_cache_layer_split:
        raise NotImplementedError(
            "Mistral Large 4 does not support --enable-dsa-cache-layer-split: "
            "its KV-sharing layers read another layer's cache."
        )
    if parallel.pp_size > 1:
        raise NotImplementedError(
            "Mistral Large 4 does not support prefill context parallelism "
            "with pipeline parallelism."
        )


def _is_quark_checkpoint(hf_config: PretrainedConfig) -> bool:
    text_config = getattr(hf_config, "text_config", None) or hf_config
    quant_config = getattr(text_config, "quantization_config", None) or getattr(
        hf_config, "quantization_config", None
    )
    if quant_config is not None and not isinstance(quant_config, dict):
        quant_config = quant_config.to_dict()
    return bool(quant_config) and quant_config.get("quant_method") == "quark"


class MistralLarge4ForCausalLM(DeepseekV3ForCausalLM):
    model_cls = MistralLarge4Model
    # Fused modules a Quark config must unfuse to find the per-shard layer specs.
    # Own dict: the DeepSeek base mutates its class-level mapping.
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    @classmethod
    def get_hf_to_sglang_mapper(
        cls, hf_config: PretrainedConfig
    ) -> Optional[WeightsMapper]:
        # ModelOpt and FP8 configs already carry this model's module names (see
        # mistral_large_4_modelopt_layers and _remap_mistral_large_4_args).
        return MISTRAL_LARGE_4_QUARK_MAPPER if _is_quark_checkpoint(hf_config) else None

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        if config.index_kv_dtype != "fp8":
            raise NotImplementedError(
                f"index_kv_dtype={config.index_kv_dtype!r} is not supported; "
                "the DSA indexer cache is FP8."
            )
        _check_context_parallel_layout()
        if isinstance(quant_config, ModelOptMixedPrecisionConfig):
            quant_config.quantized_layers = mistral_large_4_modelopt_layers(
                quant_config.quantized_layers
            )
        super().__init__(config, quant_config, prefix=prefix)
        self.logits_processor.final_logit_softcapping = config.softmax_tanh_gating

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        loaded_names: set[str] = set()
        super().load_weights(self._remap_weights(weights, loaded_names))
        if self.model.lerope_alpha is not None and _LEROPE_ALPHA not in loaded_names:
            raise ValueError(
                "The config enables LeRoPE but the checkpoint has no lerope.alpha."
            )

    def post_load_weights(
        self, is_nextn: bool = False, weight_names: Optional[Iterable[str]] = None
    ) -> None:
        super().post_load_weights(is_nextn=is_nextn, weight_names=weight_names)
        # Weight updates that bypass load_weights (P2P/RDMA) run only this hook.
        if self.model.lerope_alpha is not None:
            self._refresh_lerope()
        self._check_indexer_ssmax_positive()
        for attn in self.model.local_attention_layers():
            if attn._dcp_v_weights is not None:
                attn._prepare_dcp_v_weights(get_parallel().dcp_group)

    def _remap_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], loaded_names: set[str]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        kv_sources = kv_source_layer_ids(self.config)
        # Online requantization configs (e.g. nvfp4_online) still load the dense
        # layers of this block-FP8 checkpoint through the block-FP8 linear method.
        quant_config = self.quant_config
        fp8_checkpoint = isinstance(quant_config, Fp8Config) or getattr(
            quant_config, "is_checkpoint_fp8_serialized", False
        )
        block_quant = (
            fp8_checkpoint
            and getattr(quant_config, "weight_block_size", None) is not None
        )
        mixed_precision = isinstance(quant_config, ModelOptMixedPrecisionConfig)
        # Quark names every scale ``weight_scale``; block-FP8 modules (attention,
        # shared experts, dense layer) keep theirs in ``weight_scale_inv``, while
        # the routed MXFP4 experts keep ``weight_scale``.
        is_block_fp8_layer = getattr(quant_config, "is_block_fp8_layer", None)
        for name, tensor in weights:
            target = mistral_large_4_weight_name(
                name, kv_sources=kv_sources, block_quant=block_quant
            )
            if (
                mixed_precision
                and target is not None
                and target.endswith(".weight_scale")
                and quant_config.resolve_quant_algo(
                    target.removesuffix(".weight_scale")
                )
                in _BLOCK_FP8_ALGOS
            ):
                # ModelOpt stores block-FP8 scales as [out_blocks, 1, in_blocks, 1].
                target = target.removesuffix(".weight_scale") + ".weight_scale_inv"
                tensor = tensor.squeeze(-1).squeeze(1)
            if (
                is_block_fp8_layer is not None
                and target is not None
                and target.endswith(".weight_scale")
                and ".mlp.experts." not in target
                and is_block_fp8_layer(target.removesuffix(".weight_scale"))
            ):
                target = target.removesuffix(".weight_scale") + ".weight_scale_inv"
            if target is not None:
                loaded_names.add(target)
                yield target, tensor

    def _refresh_lerope(self) -> None:
        rotary_embs = {}
        for attn in self.model.local_attention_layers():
            for rotary_emb in (
                attn.rotary_emb,
                attn.indexer.rotary_emb if attn.indexer is not None else None,
            ):
                if rotary_emb is None or isinstance(
                    rotary_emb, IdentityRotaryEmbedding
                ):
                    continue
                if not isinstance(rotary_emb, DeepseekScalingRotaryEmbedding):
                    raise NotImplementedError(
                        f"LeRoPE does not support {type(rotary_emb).__name__}."
                    )
                rotary_embs[id(rotary_emb)] = rotary_emb
        for rotary_emb in rotary_embs.values():
            rotary_emb.set_lerope_alpha(self.model.lerope_alpha)

    def _check_indexer_ssmax_positive(self) -> None:
        log_max_position = math.log(self.config.max_position_embeddings)
        for attn in self.model.local_attention_layers():
            if attn.indexer is None or attn.indexer.ssmax_scaling_s is None:
                continue
            s = attn.indexer.ssmax_scaling_s
            b = attn.indexer.ssmax_scaling_b
            # The factor is affine in log(pos + 1), so its minimum is at an endpoint.
            min_factor = torch.minimum(b, b + log_max_position * s).min().item()
            if min_factor <= 0:
                raise ValueError(
                    f"Layer {attn.layer_id} indexer SSMax factor reaches {min_factor}; "
                    "folding it into the head gates requires a positive factor."
                )


EntryClass = MistralLarge4ForCausalLM
