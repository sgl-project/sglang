"""DSpark draft with MLA attention, cached as per-head K/V (V zero-padded to
the K head dim) because the draft pool indexed by target ids is an MHA pool."""

from __future__ import annotations

import re
from typing import Callable, Iterable, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
from sglang.kernels.ops.speculative.inkling2_mtp import rnn_gates
from sglang.srt.configs.model_config import compute_mla_mscale_scaling
from sglang.srt.distributed.communication_op import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
    recommended_max_tokens,
)
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    flashinfer_ar_fusion_applies,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
    quant_weight_ue8m0,
    transform_scale_ue8m0,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, layer_window_locs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.dflash import (
    DFlashDecoderLayer,
    DFlashDraftModel,
    DFlashMLP,
    _get_dflash_layer_attention_params,
)
from sglang.srt.models.dspark import (
    DSparkDraftMixin,
    DSparkDraftModel,
    GatedMarkovHead,
    RNNHead,
    VanillaMarkov,
)
from sglang.srt.runtime_context import get_exec, get_parallel, get_platform


def _attn_tp_allreduce_add_rmsnorm(
    norm: RMSNorm,
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    use_ar_fusion: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_ar_fusion:
        return norm.forward_with_allreduce_fusion(x, residual, use_attn_tp_group=True)
    return norm(get_parallel().attn_tp_group.all_reduce(x), residual)


def _dspark_draft_fp8_available() -> bool:
    return (
        envs.SGLANG_DSPARK_DRAFT_FP8.get()
        and get_platform().is_sm100
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
    )


def _reuse_storage(old: Optional[torch.Tensor], new: torch.Tensor) -> torch.Tensor:
    # A weight reload copies into the old tensor, which captured CUDA graphs still read.
    if (
        old is None
        or old.shape != new.shape
        or old.stride() != new.stride()
        or old.dtype != new.dtype
    ):
        return new
    old.copy_(new)
    return old


class _Fp8BlockDraftWeight:
    """Load-time [128, 128] UE8M0 block-FP8 copy of a BF16 drafter projection."""

    __slots__ = ("weight", "scale")

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        self.weight = weight
        self.scale = scale

    @classmethod
    def maybe_pack(
        cls, weight: torch.Tensor, *, into: Optional[_Fp8BlockDraftWeight] = None
    ) -> Optional[_Fp8BlockDraftWeight]:
        if (
            not _dspark_draft_fp8_available()
            or weight.ndim != 2
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.shape[0] % 64 != 0
            or weight.shape[1] % 128 != 0
        ):
            return None
        qweight, scale = quant_weight_ue8m0(weight.detach().contiguous(), [128, 128])
        scale = transform_scale_ue8m0(scale, mn=qweight.shape[-2], block_mn=128)
        if into is not None:
            qweight = _reuse_storage(old=into.weight, new=qweight)
            scale = _reuse_storage(old=into.scale, new=scale)
        return cls(qweight, scale)

    def linear(self, x: torch.Tensor) -> torch.Tensor:
        return deepgemm_w8a8_block_fp8_linear_with_fallback(
            x, self.weight, [128, 128], self.scale
        )


def _fp8_linear(
    x: torch.Tensor,
    fp8_copy: Optional[_Fp8BlockDraftWeight],
    fallback: Callable[[torch.Tensor], torch.Tensor],
    *,
    all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """fallback(x), run on the block-FP8 copy for a CUDA BF16 x; all_reduce then
    stands in for the reduction a row-parallel fallback does itself."""
    if fp8_copy is None or not x.is_cuda or x.dtype != torch.bfloat16:
        return fallback(x)
    out = fp8_copy.linear(x)
    return out if all_reduce is None else all_reduce(out)


class MistralDSparkMLAAttention(nn.Module):
    build_rotary_emb: bool = True

    def __init__(
        self, config, layer_id: int, quant_config=None, prefix: str = ""
    ) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        # Heads shard by attention TP, as the draft KV pool does; attention CP
        # makes it narrower than TP.
        attn_tp_size = int(get_parallel().attn_tp_size)
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % attn_tp_size:
            raise ValueError(
                f"MLA DSpark draft needs num_attention_heads={self.total_num_heads} "
                f"divisible by the attention TP size {attn_tp_size}."
            )
        self.hidden_size = hidden_size
        self.num_heads = self.total_num_heads // attn_tp_size
        self.num_kv_heads = self.num_heads
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.v_head_dim = int(config.v_head_dim)
        self.head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.q_size = self.num_heads * self.head_dim
        self._q_kv_a_weight: Optional[torch.Tensor] = None
        self._q_kv_a_fp8: Optional[_Fp8BlockDraftWeight] = None
        self._o_proj_fp8: Optional[_Fp8BlockDraftWeight] = None
        if self.v_head_dim > self.head_dim:
            raise ValueError(
                f"MLA DSpark draft caches V in the K head dim {self.head_dim}; "
                f"v_head_dim={self.v_head_dim} does not fit."
            )
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        def sub(name: str) -> str:
            return f"{prefix}.{name}" if prefix else name

        self.q_proj = ColumnParallelLinear(
            hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=sub("q_proj"),
            parallel_group="attn_tp",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=sub("kv_a_proj_with_mqa"),
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.total_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=sub("kv_b_proj"),
            parallel_group="attn_tp",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=sub("o_proj"),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )

        rope_theta, rope_scaling = get_rope_config(config)
        if self.build_rotary_emb:
            self.rotary_emb = get_rope(
                self.qk_rope_head_dim,
                rotary_dim=self.qk_rope_head_dim,
                max_position=int(getattr(config, "max_position_embeddings", 32768)),
                base=rope_theta,
                rope_scaling=rope_scaling,
                is_neox_style=not getattr(config, "rope_interleave", True),
            )
        else:
            self.rotary_emb = None
        self.scaling = self.head_dim**-0.5
        if rope_scaling and rope_scaling.get("apply_yarn_scaling", True):
            self.scaling = compute_mla_mscale_scaling(rope_scaling, self.scaling)

        self.sliding_window_size, self.attn_type = _get_dflash_layer_attention_params(
            config, layer_id
        )
        self.attn = RadixAttention(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            scaling=self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=self.sliding_window_size,
            attn_type=self.attn_type,
            quant_config=quant_config,
        )

    def build_merged_q_kv_a_weight(self) -> None:
        """Pack [q_proj; kv_a_proj_with_mqa] into one contiguous weight for a single GEMM."""
        previous, self._q_kv_a_weight = self._q_kv_a_weight, None
        if not (
            isinstance(self.q_proj.quant_method, UnquantizedLinearMethod)
            and isinstance(
                self.kv_a_proj_with_mqa.quant_method, UnquantizedLinearMethod
            )
        ):
            return
        qw, kw = self.q_proj.weight, self.kv_a_proj_with_mqa.weight
        if (
            self.q_proj.bias is None
            and self.kv_a_proj_with_mqa.bias is None
            and qw.dtype == kw.dtype
            and qw.dtype in (torch.bfloat16, torch.float16)
            and qw.shape == (self.q_size, self.hidden_size)
            and kw.shape
            == (self.kv_lora_rank + self.qk_rope_head_dim, self.hidden_size)
        ):
            merged = _reuse_storage(
                old=previous, new=torch.cat([qw.data, kw.data], dim=0).contiguous()
            )
            self.q_proj.weight.data = merged[: self.q_size]
            self.kv_a_proj_with_mqa.weight.data = merged[self.q_size :]
            self._q_kv_a_weight = merged

    def project_q(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)
        return q.view(-1, self.num_heads, self.head_dim)

    def _project_kv_raw(
        self, latent_pe: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        latent, k_pe = latent_pe.split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        # RMSNorm takes the row-strided latent slice without a copy.
        kv, _ = self.kv_b_proj(self.kv_a_layernorm(latent))
        return kv.view(
            -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        ), k_pe

    def _project_kv_from_latent_pe(
        self, latent_pe: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv, k_pe = self._project_kv_raw(latent_pe)
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], -1)
        if self.v_head_dim < self.head_dim:
            v = F.pad(v, (0, self.head_dim - self.v_head_dim))
        else:
            v = v.contiguous()
        return k_nope, k_pe.unsqueeze(1).contiguous(), v

    def project_kv(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-head K without RoPE, the shared un-rotated k_pe, and padded V."""
        latent_pe, _ = self.kv_a_proj_with_mqa(hidden_states)
        return self._project_kv_from_latent_pe(latent_pe)

    def assemble_k(self, k_nope: torch.Tensor, k_pe: torch.Tensor) -> torch.Tensor:
        return torch.cat([k_nope, k_pe.expand(-1, self.num_heads, -1)], dim=-1)

    def _can_use_fused_qkv_rope_pad(self, x: torch.Tensor) -> bool:
        return (
            x.is_cuda
            and isinstance(self.rotary_emb, RotaryEmbedding)
            and self.rotary_emb.cos_sin_cache.is_cuda
            and self.qk_rope_head_dim > 0
            and (self.qk_rope_head_dim & (self.qk_rope_head_dim - 1)) == 0
            and not torch.compiler.is_compiling()
        )

    def context_kv_from_latent_pe(
        self, positions: torch.Tensor, latent_pe: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._can_use_fused_qkv_rope_pad(latent_pe):
            from sglang.kernels.ops.speculative.dspark_mla_qkv_rope_pad import (
                fused_dspark_mla_context_kv,
            )

            kv, k_pe = self._project_kv_raw(latent_pe)
            return fused_dspark_mla_context_kv(
                kv,
                k_pe,
                positions,
                self.rotary_emb.cos_sin_cache,
                qk_nope_head_dim=self.qk_nope_head_dim,
                qk_rope_head_dim=self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                is_neox_style=self.rotary_emb.is_neox_style,
            )
        k_nope, k_pe, v = self._project_kv_from_latent_pe(latent_pe)
        dummy_q = k_pe.new_empty(k_pe.shape)
        _, k_pe = self.rotary_emb(positions, dummy_q, k_pe)
        return self.assemble_k(k_nope, k_pe), v

    def context_kv(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        latent_pe, _ = self.kv_a_proj_with_mqa(hidden_states)
        return self.context_kv_from_latent_pe(positions, latent_pe)

    def build_fp8_weight_copies(self) -> None:
        self._q_kv_a_fp8 = (
            _Fp8BlockDraftWeight.maybe_pack(self._q_kv_a_weight, into=self._q_kv_a_fp8)
            if self._q_kv_a_weight is not None
            else None
        )
        self._o_proj_fp8 = (
            _Fp8BlockDraftWeight.maybe_pack(self.o_proj.weight, into=self._o_proj_fp8)
            if isinstance(self.o_proj.quant_method, UnquantizedLinearMethod)
            and self.o_proj.bias is None
            else None
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if self._q_kv_a_weight is not None:
            q_kv_a = _fp8_linear(
                hidden_states,
                self._q_kv_a_fp8,
                lambda x: F.linear(x, self._q_kv_a_weight),
            )
            q_flat, latent_pe = q_kv_a.split(
                [self.q_size, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
            )
            q = q_flat.view(-1, self.num_heads, self.head_dim)
        else:
            q = self.project_q(hidden_states)
            latent_pe, _ = self.kv_a_proj_with_mqa(hidden_states)
        if self._can_use_fused_qkv_rope_pad(hidden_states):
            from sglang.kernels.ops.speculative.dspark_mla_qkv_rope_pad import (
                fused_dspark_mla_qkv_rope_pad,
            )

            kv, k_pe = self._project_kv_raw(latent_pe)
            q, k, v = fused_dspark_mla_qkv_rope_pad(
                q,
                kv,
                k_pe,
                positions,
                self.rotary_emb.cos_sin_cache,
                qk_nope_head_dim=self.qk_nope_head_dim,
                qk_rope_head_dim=self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                is_neox_style=self.rotary_emb.is_neox_style,
            )
        else:
            k_nope, k_pe, v = self._project_kv_from_latent_pe(latent_pe)
            q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
            q_pe, k_pe = self.rotary_emb(positions, q_pe.contiguous(), k_pe)
            q = torch.cat([q_nope, q_pe], dim=-1)
            k = self.assemble_k(k_nope, k_pe)
        attn_output = self.attn(q, k, v, forward_batch)
        if self.v_head_dim < self.head_dim:
            attn_output = attn_output.view(-1, self.num_heads, self.head_dim)[
                ..., : self.v_head_dim
            ]
        attn_flat = attn_output.reshape(-1, self.num_heads * self.v_head_dim)
        return _fp8_linear(
            attn_flat,
            self._o_proj_fp8,
            lambda x: self.o_proj(x)[0],
            all_reduce=(
                get_parallel().attn_tp_group.all_reduce
                if self.o_proj.reduce_results
                and get_group_rank_size(self.o_proj.tp_group)[1] > 1
                else None
            ),
        )


class MistralDSparkMLADecoderLayer(DFlashDecoderLayer):
    attention_cls = MistralDSparkMLAAttention


_STACKED_MLP_WEIGHTS = (
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
)
_HEAD_PREFIXES = ("markov_head.", "confidence_head.")


class MistralDSparkMLADraftModel(DFlashDraftModel):
    decoder_layer_cls = MistralDSparkMLADecoderLayer
    supports_fused_context_kv = False

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        # Strict: a silently random draft parameter only shows up as low acceptance.
        params_dict = dict(self.named_parameters())
        modules = dict(self.named_modules())
        loaded_shards = {}
        for name, loaded_weight in weights:
            name = name.removeprefix("model.")
            for param_name, weight_name, shard_id in _STACKED_MLP_WEIGHTS:
                if f".{weight_name}." in name:
                    target, shard = name.replace(weight_name, param_name), shard_id
                    break
            else:
                target, shard = name, None
            param = params_dict.get(target)
            if param is None:
                raise ValueError(
                    f"MLA DSpark draft checkpoint weight {name!r} has no matching "
                    "model parameter."
                )
            module_name, _, attr = target.rpartition(".")
            expected = _checkpoint_shape(modules.get(module_name), attr, shard, param)
            if tuple(loaded_weight.shape) != expected:
                raise ValueError(
                    f"MLA DSpark draft weight {name!r} has shape "
                    f"{tuple(loaded_weight.shape)}, expected {expected}."
                )
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                weight_loader(param, loaded_weight)
            else:
                weight_loader(param, loaded_weight, shard)
            loaded_shards.setdefault(target, set()).add(shard)

        missing = []
        for name in params_dict:
            if name.startswith(_HEAD_PREFIXES):
                continue
            shards = loaded_shards.get(name, set())
            if None in shards:
                continue
            module = modules.get(name.rpartition(".")[0])
            if isinstance(module, MergedColumnParallelLinear):
                missing += [
                    f"{name}[shard {i}]"
                    for i in range(len(module.output_sizes))
                    if i not in shards
                ]
            elif not shards:
                missing.append(name)
        if missing:
            raise ValueError(
                f"MLA DSpark draft checkpoint is missing weights: {missing}."
            )
        for layer in self.layers:
            layer.self_attn.build_merged_q_kv_a_weight()


def _checkpoint_shape(
    module: Optional[nn.Module], attr: str, shard: Optional[int], param: nn.Parameter
) -> Tuple[int, ...]:
    """The unsharded shape a checkpoint stores; TP loaders slice it per rank."""
    if not isinstance(module, LinearBase) or attr not in ("weight", "bias"):
        return tuple(param.shape)
    output_size = module.output_size if shard is None else module.output_sizes[shard]
    return (output_size, module.input_size) if attr == "weight" else (output_size,)


class MLADSparkModel(DSparkDraftMixin, MistralDSparkMLADraftModel):
    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._stacked_kv_a_weight: Optional[torch.Tensor] = None
        self._stacked_kv_a_fp8: Optional[_Fp8BlockDraftWeight] = None
        self._stacked_kv_a_width: int = 0

    def _build_stacked_kv_a_weight(self) -> None:
        if (
            len(self.layers) <= 1
            or type(self).prepare_context_hidden_for_kv
            is not DFlashDraftModel.prepare_context_hidden_for_kv
        ):
            self._stacked_kv_a_weight = None
            return
        weights = []
        width = None
        dtype = None
        for layer in self.layers:
            attn = layer.self_attn
            proj = attn.kv_a_proj_with_mqa
            if not isinstance(proj.quant_method, UnquantizedLinearMethod):
                self._stacked_kv_a_weight = None
                return
            w = proj.weight
            w_dim = attn.kv_lora_rank + attn.qk_rope_head_dim
            if (
                proj.bias is not None
                or w.dtype not in (torch.bfloat16, torch.float16)
                or w.shape != (w_dim, attn.hidden_size)
                or (width is not None and w_dim != width)
                or (dtype is not None and w.dtype != dtype)
            ):
                self._stacked_kv_a_weight = None
                return
            width = w_dim
            dtype = w.dtype
            weights.append(w.data)
        self._stacked_kv_a_weight = _reuse_storage(
            old=self._stacked_kv_a_weight, new=torch.cat(weights, dim=0).contiguous()
        )
        self._stacked_kv_a_width = int(width)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        weights = list(weights)
        super().load_weights(weights)
        names = {name for name, _ in weights}
        missing = sorted(
            name
            for name, _ in self.markov_head.named_parameters(prefix="markov_head")
            if name not in names
        )
        if missing:
            raise ValueError(
                f"MLA DSpark draft checkpoint is missing Markov head weights: {missing}."
            )
        self._refresh_derived_weights()

    def _refresh_derived_weights(self) -> None:
        self._build_stacked_kv_a_weight()
        if isinstance(self.markov_head, VanillaMarkov):
            self.markov_head.refresh_mxfp8_bias_weight()
        if isinstance(self.markov_head, MistralLarge4RNNHead):
            self.markov_head.refresh_split_joint_weights()

    def _refresh_after_direct_weight_update(self) -> None:
        # Direct tensor updates write param.data without going through load_weights.
        self._refresh_derived_weights()

    prune_to_ctx_kv_injection = DSparkDraftModel.prune_to_ctx_kv_injection

    def write_target_hidden_kv(
        self,
        *,
        target_hidden: torch.Tensor,
        pool,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
        target_hidden_is_projected: bool = False,
        swa_loc: Optional[torch.Tensor] = None,
    ) -> None:
        ctx_hidden = (
            target_hidden
            if target_hidden_is_projected
            else self.project_target_hidden(target_hidden)
        )
        stacked_kv_a_weight = getattr(self, "_stacked_kv_a_weight", None)
        latent_pe_all = (
            None
            if stacked_kv_a_weight is None
            else _fp8_linear(
                ctx_hidden,
                self._stacked_kv_a_fp8,
                lambda x: F.linear(x, stacked_kv_a_weight),
            )
        )
        kv_a_width = getattr(self, "_stacked_kv_a_width", 0)
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            if latent_pe_all is not None:
                k, v = attn.context_kv_from_latent_pe(
                    positions,
                    latent_pe_all[:, i * kv_a_width : (i + 1) * kv_a_width],
                )
            else:
                k, v = attn.context_kv(
                    positions, self.prepare_context_hidden_for_kv(layer, ctx_hidden)
                )
            if cache_loc_2d is not None and commit_lens is not None:
                pool.layer_router.layer(attn.attn.layer_id).store_prefix(
                    attn.attn,
                    KVWriteLoc(
                        cache_loc_2d,
                        window_locs=layer_window_locs(
                            pool,
                            attn.attn.layer_id,
                            None if swa_loc is None else swa_loc.view_as(cache_loc_2d),
                        ),
                        physical=True,
                    ),
                    commit_lens,
                    k,
                    v,
                    attn.attn.k_scale,
                    attn.attn.v_scale,
                )
            else:
                pool.layer_router.layer(attn.attn.layer_id).store(
                    attn.attn,
                    KVWriteLoc(
                        cache_loc,
                        window_locs=layer_window_locs(
                            pool, attn.attn.layer_id, swa_loc
                        ),
                        physical=True,
                    ),
                    k,
                    v,
                    attn.attn.k_scale,
                    attn.attn.v_scale,
                )


# fmt: off
_MTP_DSPARK_NAMES = (
    (r"backbone\.layers\.(\d+)\.attention\.wq\.(\w+)", r"layers.\1.self_attn.q_proj.\2"),
    (r"backbone\.layers\.(\d+)\.attention\.wkv_a_with_mqa\.(\w+)", r"layers.\1.self_attn.kv_a_proj_with_mqa.\2"),
    (r"backbone\.layers\.(\d+)\.attention\.kv_a_norm\.(\w+)", r"layers.\1.self_attn.kv_a_layernorm.\2"),
    (r"backbone\.layers\.(\d+)\.attention\.wkv_b\.(\w+)", r"layers.\1.self_attn.kv_b_proj.\2"),
    (r"backbone\.layers\.(\d+)\.attention\.wo\.(\w+)", r"layers.\1.self_attn.o_proj.\2"),
    (r"backbone\.layers\.(\d+)\.attention_norm\.(\w+)", r"layers.\1.input_layernorm.\2"),
    (r"backbone\.layers\.(\d+)\.ffn_norm\.(\w+)", r"layers.\1.post_attention_layernorm.\2"),
    (r"backbone\.layers\.(\d+)\.feed_forward\.w1\.(\w+)", r"layers.\1.mlp.gate_proj.\2"),
    (r"backbone\.layers\.(\d+)\.feed_forward\.w3\.(\w+)", r"layers.\1.mlp.up_proj.\2"),
    (r"backbone\.layers\.(\d+)\.feed_forward\.w2\.(\w+)", r"layers.\1.mlp.down_proj.\2"),
    (r"backbone\.target_projection\.(\w+)", r"fc.\1"),
    (r"backbone\.target_norm\.(\w+)", r"hidden_norm.\1"),
    (r"backbone\.final_norm\.(\w+)", r"norm.\1"),
    (r"backbone\.mask_embedding", r"mask_embedding"),
    (r"autoregressive_head\.embedding\.(\w+)", r"markov_head.markov_w1.\1"),
    (r"autoregressive_head\.output\.(\w+)", r"markov_head.markov_w2.\1"),
    (r"autoregressive_head\.joint_proj\.(\w+)", r"markov_head.joint_proj.\1"),
)
# fmt: on
_MTP_DSPARK_PREFIX = "mtp_dspark."


def mistral_large_4_dspark_weight_name(name: str) -> Optional[str]:
    """Map a consolidated checkpoint tensor to its draft parameter, or None
    for the target's tensors."""
    if not name.startswith(_MTP_DSPARK_PREFIX):
        return None
    name = name.removeprefix(_MTP_DSPARK_PREFIX)
    for pattern, target in _MTP_DSPARK_NAMES:
        if re.fullmatch(pattern, name):
            return re.sub(pattern, target, name)
    raise ValueError(f"Unrecognized Mistral Large 4 DSpark weight: mtp_dspark.{name}")


def _plain_yarn_rope(config) -> DeepseekScalingRotaryEmbedding:
    # get_rope would return the target's cached module, whose cos/sin cache
    # the target rewrites in place with LeRoPE; the draft is trained without it.
    rope_theta, rope_scaling = get_rope_config(config)
    return DeepseekScalingRotaryEmbedding(
        config.qk_rope_head_dim,
        config.qk_rope_head_dim,
        rope_scaling["original_max_position_embeddings"],
        rope_theta,
        not getattr(config, "rope_interleave", True),
        rope_scaling["factor"],
        torch.get_default_dtype(),
        device=torch.get_default_device(),
        **{
            key: value
            for key, value in rope_scaling.items()
            if key
            in (
                "extrapolation_factor",
                "attn_factor",
                "beta_fast",
                "beta_slow",
                "mscale",
                "mscale_all_dim",
            )
        },
    )


class _MistralLarge4DSparkMLP(DFlashMLP):
    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._gate_up_proj_fp8: Optional[_Fp8BlockDraftWeight] = None
        self._down_proj_fp8: Optional[_Fp8BlockDraftWeight] = None

    def build_fp8_weight_copies(self) -> None:
        self._gate_up_proj_fp8 = (
            _Fp8BlockDraftWeight.maybe_pack(
                self.gate_up_proj.weight, into=self._gate_up_proj_fp8
            )
            if isinstance(self.gate_up_proj.quant_method, UnquantizedLinearMethod)
            and self.gate_up_proj.bias is None
            else None
        )
        self._down_proj_fp8 = (
            _Fp8BlockDraftWeight.maybe_pack(
                self.down_proj.weight, into=self._down_proj_fp8
            )
            if isinstance(self.down_proj.quant_method, UnquantizedLinearMethod)
            and self.down_proj.bias is None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = _fp8_linear(
            x, self._gate_up_proj_fp8, lambda t: self.gate_up_proj(t)[0]
        )
        return _fp8_linear(
            self.act_fn(gate_up),
            self._down_proj_fp8,
            lambda t: self.down_proj(t)[0],
            all_reduce=(
                tensor_model_parallel_all_reduce
                if self.down_proj.reduce_results
                and get_group_rank_size(self.down_proj.tp_group)[1] > 1
                else None
            ),
        )


class _MistralLarge4DSparkMLAAttention(MistralDSparkMLAAttention):
    build_rotary_emb = False


class _MistralLarge4DSparkMLADecoderLayer(MistralDSparkMLADecoderLayer):
    attention_cls = _MistralLarge4DSparkMLAAttention

    def __init__(
        self,
        config,
        layer_id,
        attention_cls,
        *args,
        quant_config=None,
        prefix="",
        **kwargs,
    ):
        super().__init__(
            config,
            layer_id,
            attention_cls,
            *args,
            quant_config=quant_config,
            prefix=prefix,
            **kwargs,
        )
        mlp_prefix = f"{prefix}.mlp" if prefix else ""
        self.mlp = _MistralLarge4DSparkMLP(
            config=config, quant_config=quant_config, prefix=mlp_prefix
        )


class RNNHeadState(NamedTuple):
    # [bs, markov_rank]; None before the block's first step.
    state: Optional[torch.Tensor]
    # [bs, steps, 3 * markov_rank]: joint_proj of each step's hidden, bias included.
    hidden_proj: torch.Tensor
    step: int


class MistralLarge4RNNHead(RNNHead):
    """RNNHead that projects a whole block's hidden states once in init_state."""

    _split_joint_weights: Optional[
        Tuple[Tuple[int, int], torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None

    def _get_split_joint_weights(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.joint_proj.weight
        key = (w.data_ptr(), w._version)
        cached = self._split_joint_weights
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], cached[3]
        r = self.markov_rank
        w_state_prev = w[:, : 2 * r].contiguous()
        w_prev = w_state_prev[:, r : 2 * r].contiguous()
        w_hidden = w[:, 2 * r :].contiguous()
        if not (w.is_cuda and torch.cuda.is_current_stream_capturing()):
            self._split_joint_weights = (key, w_state_prev, w_prev, w_hidden)
        return w_state_prev, w_prev, w_hidden

    def refresh_split_joint_weights(self) -> None:
        """Refresh cached split copies in place after load_weights updates param.data."""
        if self._split_joint_weights is None:
            return
        w = self.joint_proj.weight
        r = self.markov_rank
        _, old_state_prev, old_prev, old_hidden = self._split_joint_weights
        w_state_prev = _reuse_storage(
            old=old_state_prev, new=w[:, : 2 * r].contiguous()
        )
        w_prev = _reuse_storage(
            old=old_prev, new=w_state_prev[:, r : 2 * r].contiguous()
        )
        w_hidden = _reuse_storage(old=old_hidden, new=w[:, 2 * r :].contiguous())
        self._split_joint_weights = (
            (w.data_ptr(), w._version),
            w_state_prev,
            w_prev,
            w_hidden,
        )

    def init_state(
        self, hidden_states: Optional[torch.Tensor]
    ) -> Union[torch.Tensor, RNNHeadState]:
        if hidden_states is None or hidden_states.ndim != 3:
            return super().init_state(hidden_states)
        _, _, w_hidden = self._get_split_joint_weights()
        hidden_proj = F.linear(hidden_states, w_hidden, self.joint_proj.bias)
        return RNNHeadState(state=None, hidden_proj=hidden_proj, step=0)

    @staticmethod
    def _gates(
        proj: torch.Tensor, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # rnn_gates rounds each op to BF16 like the eager BF16 ops below.
        if (
            proj.is_cuda
            and proj.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            return rnn_gates(proj, state)
        gate_raw, candidate_raw, output_raw = proj.chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        candidate = torch.tanh(candidate_raw)
        return gate * state + (1.0 - gate) * candidate, torch.tanh(output_raw)

    def step_bias(
        self,
        prev_tokens: torch.Tensor,
        *,
        hidden_states: Optional[torch.Tensor],
        state: Union[torch.Tensor, RNNHeadState],
    ) -> Tuple[torch.Tensor, Union[torch.Tensor, RNNHeadState]]:
        if not isinstance(state, RNNHeadState):
            return super().step_bias(
                prev_tokens, hidden_states=hidden_states, state=state
            )
        prev_emb = self.get_prev_embeddings(prev_tokens)
        w_state_prev, w_prev, _ = self._get_split_joint_weights()
        hidden_proj = state.hidden_proj[:, state.step]
        if state.state is None:
            proj = torch.addmm(hidden_proj, prev_emb, w_prev.t())
            rnn_state = proj.new_zeros(proj.shape[0], self.markov_rank)
        else:
            rnn_in = torch.cat([state.state, prev_emb], dim=-1)
            proj = torch.addmm(hidden_proj, rnn_in, w_state_prev.t())
            rnn_state = state.state
        new_state, latent = self._gates(proj, rnn_state)
        next_state = state._replace(state=new_state, step=state.step + 1)
        return self.project_bias(latent), next_state


class MistralLarge4DSparkModel(MLADSparkModel):
    """The DSpark draft bundled in a Mistral Large 4 checkpoint (``mtp_dspark.*``).

    Each block is ``[anchor, mask_1, ..., mask_{D-1}]``; a ``position_specific``
    checkpoint stores one mask row per slot. Base logits take the target's
    soft cap before the Markov bias is added.
    """

    decoder_layer_cls = _MistralLarge4DSparkMLADecoderLayer
    supports_vocab_parallel_draft_logits = True
    vocab_sharded_markov_heads = (VanillaMarkov, GatedMarkovHead, MistralLarge4RNNHead)
    quantize_markov_bias = True
    rnn_head_cls = MistralLarge4RNNHead
    supports_pre_gather_target_hidden_projection = False

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        hidden_size = int(config.hidden_size)
        parallel = get_parallel()
        # Under DP attention draft_tp_context clears attn_dp_enabled, while
        # is_dp_attention_enabled() still reports it.
        plain_tp = (
            not parallel.attn_dp_enabled
            and not is_dp_attention_enabled()
            and parallel.attn_cp_size == 1
            and parallel.tp_size > 1
        )
        self._fc_fp8: Optional[_Fp8BlockDraftWeight] = None
        self._fc_gatherer: Optional[MultimemAllGatherer] = None
        if plain_tp and hidden_size % parallel.tp_size == 0:
            self.fc = ColumnParallelLinear(
                self.num_context_features * hidden_size,
                hidden_size,
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fc" if prefix else "fc",
            )
            # Rows are the injected target tokens, up to a prefill chunk (as DSparkMiniMax).
            self._fc_gatherer = MultimemAllGatherer(
                max_tokens=recommended_max_tokens(include_prefill=True, floor=512)
            )
        mask_shape = (hidden_size,)
        if config.dspark_draft_input == "position_specific":
            mask_shape = (int(config.dspark_block_size) - 1, hidden_size)
        self.mask_embedding = nn.Parameter(torch.empty(mask_shape), requires_grad=False)
        self.final_logit_softcapping = config.softmax_tanh_gating
        rotary_emb = _plain_yarn_rope(config)
        for layer in self.layers:
            layer.self_attn.rotary_emb = rotary_emb
        self._use_fused_allreduce_norm = (
            plain_tp
            and get_exec().comm.flashinfer_allreduce_fusion_backend is not None
            and parallel.attn_tp_size == parallel.tp_size
            and isinstance(self.norm, RMSNorm)
            and all(
                layer.attention_conv is None
                and layer.mlp_conv is None
                and layer.post_self_attn_layernorm is None
                and layer.post_feedforward_layernorm is None
                and isinstance(layer.input_layernorm, RMSNorm)
                and isinstance(layer.post_attention_layernorm, RMSNorm)
                for layer in self.layers
            )
        )
        if self._use_fused_allreduce_norm:
            for layer in self.layers:
                layer.self_attn.o_proj.reduce_results = False
                layer.mlp.down_proj.reduce_results = False

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        if self._fc_gatherer is None and self._fc_fp8 is None:
            return super().project_target_hidden(target_hidden)
        if (
            target_hidden.ndim != 2
            or int(target_hidden.shape[-1]) != self.fc.input_size
        ):
            raise ValueError(
                "DFLASH target_hidden feature dim mismatch. "
                f"Expected shape [N, {self.fc.input_size}], "
                f"but got shape={tuple(target_hidden.shape)}."
            )
        fc_out = _fp8_linear(target_hidden, self._fc_fp8, lambda x: self.fc(x)[0])
        if self._fc_gatherer is not None:
            fc_out = self._fc_gatherer(fc_out)
        return self.hidden_norm(fc_out)

    def attach_shared_modules(
        self, *, embed_tokens: nn.Module, lm_head: nn.Module
    ) -> None:
        super().attach_shared_modules(embed_tokens=embed_tokens, lm_head=lm_head)
        target_dtype = embed_tokens.weight.dtype
        if self.mask_embedding.dtype != target_dtype:
            self.mask_embedding.data = self.mask_embedding.data.to(dtype=target_dtype)

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        block_size = self.gamma if self.sample_from_anchor else self.gamma + 1
        return self.embed_blocks(input_ids, block_size)

    def embed_blocks(self, input_ids: torch.Tensor, block_size: int) -> torch.Tensor:
        if self.mask_embedding.ndim == 2 and block_size != len(self.mask_embedding) + 1:
            raise ValueError(
                "The DSpark checkpoint has position-specific masks for "
                f"{len(self.mask_embedding) + 1}-token blocks, got {block_size}; "
                "do not override --speculative-num-draft-tokens."
            )
        blocks = input_ids.view(-1, block_size)
        anchors = self.embed_tokens(blocks[:, 0].contiguous())
        mask = self.mask_embedding
        if mask.dtype != anchors.dtype:
            mask = mask.to(anchors.dtype)
        masks = mask.expand(anchors.shape[0], block_size - 1, -1)
        return torch.cat((anchors.unsqueeze(1), masks), dim=1).flatten(0, 1)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        # A caller-embedded block looks the mask slots up in the target vocab.
        if input_ids.numel():
            input_embeds = self.embed_blocks(
                input_ids, input_ids.numel() // forward_batch.batch_size
            )
        if not self._use_fused_allreduce_norm:
            return super().forward(
                input_ids, positions, forward_batch, input_embeds=input_embeds, **kwargs
            )
        hidden_states = input_embeds
        if hidden_states is None:
            hidden_states = self.forward_embed(input_ids)
        if hidden_states.numel() == 0:
            return LogitsProcessorOutput(
                next_token_logits=None, hidden_states=hidden_states
            )
        use_ar_fusion = flashinfer_ar_fusion_applies(hidden_states.shape[0])
        residual: Optional[torch.Tensor] = None
        for layer in self.layers:
            if residual is None:
                residual = hidden_states
                hidden_states = layer.input_layernorm(hidden_states)
            else:
                hidden_states, residual = _attn_tp_allreduce_add_rmsnorm(
                    layer.input_layernorm,
                    hidden_states,
                    residual,
                    use_ar_fusion=use_ar_fusion,
                )
            attn_out = layer.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
            hidden_states, residual = _attn_tp_allreduce_add_rmsnorm(
                layer.post_attention_layernorm,
                attn_out,
                residual,
                use_ar_fusion=use_ar_fusion,
            )
            hidden_states = layer.mlp(hidden_states)
        hidden_states, _ = _attn_tp_allreduce_add_rmsnorm(
            self.norm, hidden_states, residual, use_ar_fusion=use_ar_fusion
        )
        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=hidden_states
        )

    def compute_base_logits(
        self, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        base_logits, confidence_features = super().compute_base_logits(hidden)
        cap = self.final_logit_softcapping
        if cap:
            if base_logits.is_cuda:
                softcap_inplace_logits(base_logits, cap)
            else:
                base_logits = torch.tanh(base_logits / cap) * cap
        return base_logits, confidence_features

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        super().load_weights(
            (target, weight)
            for name, weight in weights
            if (target := mistral_large_4_dspark_weight_name(name)) is not None
        )

    def _refresh_derived_weights(self) -> None:
        super()._refresh_derived_weights()
        self._build_fp8_weight_copies()

    def _build_fp8_weight_copies(self) -> None:
        for layer in self.layers:
            # prune_to_ctx_kv_injection drops o_proj and the MLP; fc and KV-a still inject context.
            if layer.self_attn.o_proj is not None:
                layer.self_attn.build_fp8_weight_copies()
            if isinstance(layer.mlp, _MistralLarge4DSparkMLP):
                layer.mlp.build_fp8_weight_copies()
        self._stacked_kv_a_fp8 = (
            _Fp8BlockDraftWeight.maybe_pack(
                self._stacked_kv_a_weight, into=self._stacked_kv_a_fp8
            )
            if self._stacked_kv_a_weight is not None
            else None
        )
        self._fc_fp8 = (
            _Fp8BlockDraftWeight.maybe_pack(self.fc.weight, into=self._fc_fp8)
            if isinstance(self.fc, LinearBase)
            and isinstance(self.fc.quant_method, UnquantizedLinearMethod)
            and self.fc.bias is None
            else None
        )


EntryClass = [MistralLarge4DSparkModel]
