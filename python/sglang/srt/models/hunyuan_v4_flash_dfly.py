import copy
import dataclasses
from typing import Iterable, Optional, Tuple

import msgspec
import torch
from torch import nn

from sglang.srt.configs.hy_v4_dfly import DFLY_CHECKPOINT_PREFIX as CHECKPOINT_PREFIX
from sglang.srt.configs.hy_v4_dfly import (
    check_dfly_tp_divisibility,
)
from sglang.srt.configs.hy_v4_flash import HYV4FlashDFlyConfig, HYV4FlashTextConfig
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layer_boundary.adapters.attention import AttentionInputs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptQuantConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_attn_backend,
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP
from sglang.srt.models.hunyuan_v4_dfly import (
    DFlyDecoderLayer,
    DFlyDraftModel,
    HYV4DFlyConfidenceHead,
    HYV4DFlyFusion,
    HYV4DFlyHiddenCorrection,
    HYV4DFlyLogitCorrection,
    _check_draft_linear_schemes,
    _dfly_quant_config,
)
from sglang.srt.models.hunyuan_v4_flash import HYV4FlashAttention
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dfly_utils import (
    DFlyRequestState,
    build_draft_topk,
    split_dfly_drafts_for_verify,
)


class DFlyExternalIndexer(nn.Module):
    def __init__(self):
        super().__init__()
        self.rows: Optional[torch.Tensor] = None

    def forward(
        self, x, q_lora, positions, forward_batch, layer_id, return_indices=True
    ):
        return self.rows[: q_lora.shape[0]]


class HYV4FlashDFlyLayer(DFlyDecoderLayer):
    def __init__(
        self,
        config: HYV4FlashTextConfig,
        index: int,
        target_layer_id: int,
        quant_config,
        *,
        attn_post_proj_norm: Optional[bool] = None,
        declared_intermediate_size: Optional[int] = None,
    ):
        super().__init__()
        self.prefix = f"{CHECKPOINT_PREFIX}{index}"
        self.quant_config = quant_config
        self.hidden_size = config.hidden_size
        self.hidden_act = config.hidden_act
        self.indexer = DFlyExternalIndexer()
        # The target layer id makes RadixAttention address that layer's KV pages.
        self.self_attn = HYV4FlashAttention(
            config,
            target_layer_id,
            quant_config,
            f"{self.prefix}.self_attn",
            alt_stream=None,
            external_indexer=self.indexer,
        )
        if attn_post_proj_norm is False:
            self.self_attn.post_proj_norm = None
        elif attn_post_proj_norm is True and self.self_attn.post_proj_norm is None:
            self.self_attn.post_proj_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        self._init_norms(config)
        self.mlp: Optional[DeepseekV2MLP] = None
        if declared_intermediate_size is not None:
            ref = self.input_layernorm.weight
            self.materialize_mlp(declared_intermediate_size, ref.device, ref.dtype)

    def materialize_mlp(self, width: int, device, dtype) -> None:
        if self.mlp is not None:
            if self.mlp.gate_up_proj.output_sizes[0] != width:
                raise ValueError("Inconsistent DFly FFN widths in the checkpoint")
            return
        if width % get_parallel().tp_size:
            raise ValueError("DFly FFN width must be divisible by TP")
        previous = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device(device):
                self.mlp = DeepseekV2MLP(
                    hidden_size=self.hidden_size,
                    intermediate_size=width,
                    hidden_act=self.hidden_act,
                    quant_config=self.quant_config,
                    reduce_results=True,
                    prefix=f"{self.prefix}.mlp",
                )
        finally:
            torch.set_default_dtype(previous)

    def forward(self, positions, hidden, residual, forward_batch, zero_allocator):
        if residual is not None:
            hidden = hidden + residual
        residual = hidden
        x = self.input_layernorm(hidden)
        context = get_attn_tp_context()
        context.set_attn_inputs(
            AttentionInputs(x, forward_batch, self.self_attn.prepare_qkv_latent)
        )
        x = self._attend(positions, x, forward_batch, zero_allocator)
        hidden = x + residual
        residual = hidden
        return self.mlp(self.post_attention_layernorm(hidden)), residual


class HYV4FlashDFlyFusion(HYV4DFlyFusion):
    def __init__(
        self, config: HYV4FlashTextConfig, *, mode: str = "slot0", quant_config=None
    ):
        super().__init__(
            config,
            quant_config=quant_config,
            prefix=f"{CHECKPOINT_PREFIX}mtp_fusion",
            mode=mode,
        )


class HYV4FlashDFlyHiddenCorrection(HYV4DFlyHiddenCorrection):
    def __init__(
        self,
        config: HYV4FlashTextConfig,
        width: Optional[int] = None,
        *,
        quant_config=None,
    ):
        resolved_width = (
            width
            or getattr(config, "dfly_hidden_correction_intermediate_size", None)
            or config.hidden_size
        )
        super().__init__(
            config,
            resolved_width,
            quant_config=quant_config,
            prefix=f"{CHECKPOINT_PREFIX}hidden_correction",
        )


class HYV4FlashDFlyLogitCorrection(HYV4DFlyLogitCorrection):
    def __init__(
        self,
        config: HYV4FlashTextConfig,
        *,
        rank: int,
        intermediate_size: int,
        num_slots: Optional[int],
        quant_config=None,
    ):
        super().__init__(
            config,
            rank=rank,
            intermediate_size=intermediate_size,
            num_slots=num_slots,
            quant_config=quant_config,
            prefix=f"{CHECKPOINT_PREFIX}logit_correction",
        )


class HYV4FlashDFly(DFlyDraftModel):
    def __init__(
        self,
        config: HYV4FlashTextConfig,
        dfly_config: HYV4FlashDFlyConfig,
        quant_config=None,
    ):
        super().__init__()
        self.dfly_config = dfly_config
        spec = dfly_config.spec
        tp_size = get_parallel().tp_size
        violations = check_dfly_tp_divisibility(
            spec,
            num_attention_heads=config.num_attention_heads,
            vocab_size=config.vocab_size,
            tp_size=tp_size,
            check_ffn=spec.declared_intermediate_size is not None,
        )
        if violations:
            raise ValueError(
                f"DFly heads, FFN and vocab dimensions must be divisible by TP: "
                f"{', '.join(violations)}"
            )
        draft_config = copy.copy(config)
        draft_config.rms_norm_eps = spec.rms_norm_eps
        self.config = draft_config
        self.quant_config = _dfly_quant_config(
            quant_config,
            getattr(config, "quantization_config", None),
            for_flash=True,
        )
        # Standard Fp8Config quantizes every linear not listed in ignored_layers
        # (and Hy4-flash-FP8 leaves mtp_fusion/hidden_correction unquantized),
        # whereas CompressedTensorsConfig matches explicit target regexes.
        aux_quant = (
            self.quant_config
            if isinstance(
                self.quant_config, (CompressedTensorsConfig, ModelOptQuantConfig)
            )
            else None
        )
        self.layers = nn.ModuleList(
            HYV4FlashDFlyLayer(
                draft_config,
                i,
                target_layer,
                self.quant_config,
                attn_post_proj_norm=spec.attn_post_proj_norm,
                declared_intermediate_size=spec.declared_intermediate_size,
            )
            for i, target_layer in enumerate(dfly_config.target_kv_layers)
        )
        self.norm = RMSNorm(draft_config.hidden_size, eps=draft_config.rms_norm_eps)
        self.mtp_fusion = HYV4FlashDFlyFusion(
            draft_config, mode=spec.mtp_fusion, quant_config=aux_quant
        )
        self.hidden_correction = (
            HYV4FlashDFlyHiddenCorrection(
                draft_config,
                spec.hidden_correction_intermediate_size,
                quant_config=aux_quant,
            )
            if spec.enable_hidden_correction
            else None
        )
        self.logit_correction = (
            HYV4FlashDFlyLogitCorrection(
                draft_config,
                rank=spec.logit_correction_rank,
                intermediate_size=spec.logit_correction_intermediate_size,
                num_slots=spec.logit_correction_num_slots,
                quant_config=aux_quant,
            )
            if spec.enable_logit_correction
            else None
        )
        self.confidence_head_with_lc = (
            spec.enable_confidence_head and spec.confidence_head_with_lc
        )
        conf_in = draft_config.hidden_size + (
            self.logit_correction.rank
            if self.confidence_head_with_lc and self.logit_correction is not None
            else 0
        )
        self.confidence_head = (
            HYV4DFlyConfidenceHead(conf_in) if spec.enable_confidence_head else None
        )
        self.has_own_lm_head = spec.has_own_lm_head
        self.embed_tokens = None
        if self.has_own_lm_head:
            self.lm_head = ColumnParallelLinear(
                draft_config.hidden_size,
                draft_config.vocab_size,
                bias=False,
                gather_output=False,
                quant_config=aux_quant,
                prefix=f"{CHECKPOINT_PREFIX}lm_head",
            )
        else:
            self.lm_head = None
        _check_draft_linear_schemes(self)
        self.state: Optional[DFlyRequestState] = None
        self.draft_rows: Optional[torch.Tensor] = None
        self.draft_counts: Optional[torch.Tensor] = None
        self.candidates_out: Optional[torch.Tensor] = None
        self.live_buf: Optional[torch.Tensor] = None

    def bind_target(self, embed_tokens, lm_head) -> None:
        self.__dict__["embed_tokens"] = embed_tokens
        if not self.has_own_lm_head:
            self.__dict__["lm_head"] = lm_head

    def bind_buffers(
        self,
        *,
        state: DFlyRequestState,
        draft_rows: torch.Tensor,
        draft_counts: torch.Tensor,
        candidates_out: torch.Tensor,
        live_buf: Optional[torch.Tensor] = None,
    ) -> None:
        self.state = state
        self.draft_rows = draft_rows
        self.draft_counts = draft_counts
        self.candidates_out = candidates_out
        self.live_buf = live_buf
        for i, layer in enumerate(self.layers):
            layer.indexer.rows = draft_rows[i]

    def stage_live(self, live: torch.Tensor) -> None:
        if self.live_buf is None:
            return
        bs = live.shape[0]
        self.live_buf[:bs].copy_(live)
        self.live_buf[bs:].zero_()

    def unstage_live(self) -> None:
        if self.live_buf is not None:
            self.live_buf.zero_()

    def draft_into_verify(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        backend = get_attn_backend()
        if getattr(backend, "use_fused_topk", True) is False:
            raise ValueError(
                "HYV4FlashDFly requires fused DSA top-k (use_fused_topk=True) "
                "because build_draft_topk emits physical KV slots."
            )
        num_verify_rows = input_ids.shape[0]
        verify_width = self.dfly_config.verify_block_size
        query_width = self.dfly_config.query_width
        bs = num_verify_rows // verify_width
        num_draft_rows = bs * query_width
        req_pool_indices = forward_batch.req_pool_indices[:bs]
        verify_slots = forward_batch.out_cache_loc[:num_verify_rows].view(
            bs, verify_width
        )
        draft_slots = verify_slots[:, :query_width].contiguous()
        live = self.live_buf[:bs] if self.live_buf is not None else None
        build_draft_topk(
            state_topk=self.state.topk,
            req_pool_indices=req_pool_indices,
            verify_slots=draft_slots,
            out_rows=self.draft_rows,
            out_counts=self.draft_counts,
            live=live,
        )
        verify_ids = input_ids.view(bs, verify_width)
        bonus_tokens = verify_ids[:, 0].clone()
        draft_block_ids = verify_ids[:, :query_width].contiguous()
        if query_width == verify_width:
            draft_positions = positions
            draft_forward_batch = forward_batch
        else:
            draft_positions = (
                positions.unflatten(-1, (bs, verify_width))[..., :query_width]
                .contiguous()
                .flatten(-2)
            )
            draft_mrope = (
                forward_batch.mrope_positions.unflatten(-1, (bs, verify_width))[
                    ..., :query_width
                ]
                .contiguous()
                .flatten(-2)
                if forward_batch.mrope_positions is not None
                else None
            )
            draft_forward_batch = dataclasses.replace(
                forward_batch,
                input_ids=draft_block_ids.view(-1),
                positions=draft_positions,
                out_cache_loc=draft_slots.view(-1),
                origin_out_cache_loc=None,
                mrope_positions=draft_mrope,
            )
        metadata = backend.forward_metadata
        backend.forward_metadata = (
            msgspec.structs.replace(
                metadata, dsa_cache_seqlens_int32=self.draft_counts[:num_draft_rows]
            )
            if isinstance(metadata, msgspec.Struct)
            else dataclasses.replace(
                metadata, dsa_cache_seqlens_int32=self.draft_counts[:num_draft_rows]
            )
        )
        try:
            if has_forward_context() and draft_forward_batch is not forward_batch:
                with forward_context(
                    get_forward_context(), forward_batch=draft_forward_batch
                ):
                    drafts = self.propose(
                        block_ids=draft_block_ids,
                        positions=draft_positions,
                        target_hidden=self.state.hidden[req_pool_indices],
                        forward_batch=draft_forward_batch,
                    )
            else:
                drafts = self.propose(
                    block_ids=draft_block_ids,
                    positions=draft_positions,
                    target_hidden=self.state.hidden[req_pool_indices],
                    forward_batch=draft_forward_batch,
                )
        finally:
            backend.forward_metadata = metadata
        if live is not None:
            drafts = torch.where(live[:, None], drafts, -1)
        candidates, flat_verify_ids = split_dfly_drafts_for_verify(
            bonus_tokens=bonus_tokens, draft_tokens=drafts
        )
        input_ids.copy_(flat_verify_ids)
        self.candidates_out[:num_verify_rows].copy_(candidates.flatten())

    @torch.no_grad()
    def propose(
        self,
        block_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        forward_batch: ForwardBatch,
        confidence_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, width = block_ids.shape
        hidden, zero_allocator = self._embed_block(block_ids, target_hidden, width)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(
                positions, hidden, residual, forward_batch, zero_allocator
            )
        hidden = self.norm(hidden + residual).view(bs, width, -1)
        return self._propose_drafts(
            hidden,
            block_ids[:, 0],
            spec=self.dfly_config.spec,
            lm_head=self.lm_head,
            vocab_size=self.config.vocab_size,
            confidence_out=confidence_out,
        )

    def _is_unused_checkpoint_weight(self, name: str) -> bool:
        if self.confidence_head is None and name.startswith("confidence_head."):
            return True
        if not self.has_own_lm_head and name.startswith("lm_head."):
            return True
        return False

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        pending_mlp: list[Tuple[str, torch.Tensor]] = []
        qkv_a: dict[str, dict[str, torch.Tensor]] = {}
        loaded: set[str] = set()
        device = self.norm.weight.device
        dtype = self.norm.weight.dtype
        spec = self.dfly_config.spec

        prefer_inv = not isinstance(
            self.quant_config, (CompressedTensorsConfig, ModelOptQuantConfig)
        ) or bool(getattr(self.quant_config, "is_nvfp4_online", False))

        def resolve_name(target: str) -> Optional[str]:
            if (
                target.endswith(".weight_scale")
                and prefer_inv
                and f"{target}_inv" in params
            ):
                return f"{target}_inv"
            if target in params:
                return target
            if target.endswith(".weight_scale") and f"{target}_inv" in params:
                return f"{target}_inv"
            if (
                target.endswith(".weight_scale_inv")
                and target.removesuffix("_inv") in params
            ):
                return target.removesuffix("_inv")
            if (
                target.endswith(".weight_shape")
                and target.replace(".weight_shape", ".weight_packed") in params
            ):
                return None
            raise ValueError(f"Unexpected DFly weight {target!r}")

        def load(name, value, shard_id=None):
            resolved = resolve_name(name)
            if resolved is None:
                return
            param = params[resolved]
            if (
                resolved.endswith((".weight_scale", ".weight_scale_inv"))
                and param.dtype == torch.float32
                and value.dtype == torch.bfloat16
            ):
                value = value.to(torch.float32)
            elif (
                resolved.endswith((".weight_shape", ".weight_packed"))
                and param.dtype in (torch.int32, torch.int64)
                and value.dtype in (torch.int32, torch.int64)
            ):
                value = value.to(param.dtype)
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard_id is None:
                loader(param, value)
            else:
                loader(param, value, shard_id)
            loaded.add(resolved)

        for name, value in weights:
            if self._is_unused_checkpoint_weight(name):
                continue
            if (
                name == "confidence_head.proj.weight"
                and self.confidence_head is not None
                and not spec.confidence_head_with_lc_explicit
                and self.logit_correction is not None
                and tuple(value.shape)
                == (1, self.config.hidden_size + self.logit_correction.rank)
                and self.confidence_head.proj.in_features != value.shape[1]
            ):
                ref = self.confidence_head.proj.weight
                self.confidence_head = HYV4DFlyConfidenceHead(value.shape[1]).to(
                    device=ref.device, dtype=ref.dtype
                )
                self.confidence_head_with_lc = True
                params = dict(self.named_parameters())
            if name.startswith("final_norm."):
                name = name.replace("final_norm.", "norm.", 1)
            elif name.split(".", 1)[0].isdigit():
                name = f"layers.{name}"
            if ".mlp." in name and name.startswith("layers."):
                layer = self.layers[int(name.split(".")[1])]
                if name.endswith(
                    (
                        ".gate_proj.weight",
                        ".up_proj.weight",
                        ".gate_proj.weight_packed",
                        ".up_proj.weight_packed",
                    )
                ):
                    layer.materialize_mlp(value.shape[0], device, dtype)
                elif name.endswith(".down_proj.weight"):
                    layer.materialize_mlp(value.shape[1], device, dtype)
                elif name.endswith(
                    (".gate_proj.weight_shape", ".up_proj.weight_shape")
                ):
                    layer.materialize_mlp(int(value[0].item()), device, dtype)
                if layer.mlp is None:
                    pending_mlp.append((name, value))
                    continue
                params = dict(self.named_parameters())
                for pending_name, pending_value in pending_mlp:
                    self._load_mapped(load, pending_name, pending_value)
                pending_mlp.clear()
            if ".q_a_proj." in name or ".kv_a_proj_with_mqa." in name:
                kind = "q" if ".q_a_proj." in name else "kv"
                fused = name.replace(".q_a_proj.", ".fused_qkv_a_proj_with_mqa.")
                fused = fused.replace(
                    ".kv_a_proj_with_mqa.", ".fused_qkv_a_proj_with_mqa."
                )
                parts = qkv_a.setdefault(fused, {})
                parts[kind] = value
                if len(parts) == 2:
                    load(fused, torch.cat([parts["q"], parts["kv"]], dim=0))
                    del qkv_a[fused]
                continue
            self._load_mapped(load, name, value)
        if pending_mlp or qkv_a:
            raise ValueError("Incomplete DFly checkpoint: missing paired weights")
        params = dict(self.named_parameters())
        missing = {
            name for name in params if not name.endswith((".k_scale", ".v_scale"))
        } - loaded
        norm_names = {
            f"layers.{i}.self_attn.post_proj_norm.weight"
            for i in range(len(self.layers))
            if f"layers.{i}.self_attn.post_proj_norm.weight" in params
        }
        loaded_norms = norm_names & loaded
        if loaded_norms and loaded_norms != norm_names:
            raise ValueError("Inconsistent DFly attention post-projection norms")
        if not loaded_norms and spec.attn_post_proj_norm is not True:
            missing -= norm_names
            for layer in self.layers:
                layer.self_attn.post_proj_norm = None
        if missing:
            raise ValueError(f"Missing DFly weights: {sorted(missing)}")
        for layer in self.layers:
            _split_kv_b_proj(layer.self_attn)

    @staticmethod
    def _load_mapped(load, name, value):
        for shard, shard_id in ((".gate_proj.", 0), (".up_proj.", 1)):
            if shard in name:
                load(name.replace(shard, ".gate_up_proj."), value, shard_id)
                return
        load(name, value)


def _split_kv_b_proj(attn) -> None:
    w = attn.kv_b_proj.weight
    if w.dtype != torch.bfloat16:
        raise ValueError("The DFly kv_b_proj must be bf16")
    w_kc, w_vc = w.unflatten(0, (-1, attn.qk_nope_head_dim + attn.v_head_dim)).split(
        [attn.qk_nope_head_dim, attn.v_head_dim], dim=1
    )
    attn.w_kc = w_kc.transpose(1, 2).contiguous().transpose(1, 2)
    attn.w_vc = w_vc.contiguous().transpose(1, 2)
