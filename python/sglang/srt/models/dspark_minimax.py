# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from functools import wraps
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
    recommended_max_tokens,
)
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.factories import layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.models.dspark import DSparkDraftMixin
from sglang.srt.models.minimax_m3 import MiniMaxM3Attention, MiniMaxM3DecoderLayer
from sglang.srt.speculative.dflash_utils import (
    can_dflash_slice_qkv_weight,
    get_dflash_attention_sliding_window_size,
)


class DSparkMiniMaxAttention(MiniMaxM3Attention):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # All queries inside a diffusion draft block attend to one another.
        self.attn.attn_type = AttentionType.ENCODER_ONLY
        self.attn_type = AttentionType.ENCODER_ONLY
        self.sliding_window_size = (
            get_dflash_attention_sliding_window_size(kwargs["config"]) or -1
        )
        self.attn.sliding_window_size = self.sliding_window_size

    def kv_proj_only(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project hidden_states to K/V only (skip Q).

        Used by the DFlash worker to materialize ctx tokens into the draft KV
        cache: only K/V are needed for cached tokens; Q is never consumed.
        """
        can_slice_qkv_weight, _ = can_dflash_slice_qkv_weight(self.qkv_proj)
        if can_slice_qkv_weight:
            kv_slice = slice(self.q_size, self.q_size + 2 * self.kv_size)
            weight = self.qkv_proj.weight[kv_slice]
            bias = (
                self.qkv_proj.bias[kv_slice] if self.qkv_proj.bias is not None else None
            )
            kv = F.linear(hidden_states, weight, bias)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
            return k, v

        qkv, _ = self.qkv_proj(hidden_states)
        _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        return k, v

    def apply_k_norm(self, k: torch.Tensor) -> torch.Tensor:
        k_by_head = k.reshape(-1, self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        return k_by_head.view_as(k)

    def apply_k_rope(self, positions: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # Match K's shape so num_q_heads == num_kv_heads (required under TP>1),
        # as DFlash.apply_k_rope does.
        dummy_q = k.new_empty(k.shape)
        _, k = self.rotary_emb(positions, dummy_q, k)
        return k


class DSparkMiniMaxDecoder(MiniMaxM3DecoderLayer):
    attention_cls = DSparkMiniMaxAttention


class DSparkMiniMaxLayer(nn.Module):
    attention_conv = mlp_conv = None

    def __init__(self, decoder_layer: DSparkMiniMaxDecoder):
        super().__init__()
        self.decoder_layer = decoder_layer

    @property
    def self_attn(self):
        return self.decoder_layer.self_attn

    def forward(self, positions, hidden_states, forward_batch):
        return self.decoder_layer(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )


class MiniMaxDraftBackbone(DFlashDraftModel):
    supports_fused_context_kv = False
    _m31_tp4 = False

    def __init__(self, config, quant_config=None, prefix=""):
        nn.Module.__init__(self)
        self.config = config
        if torch.version.hip:
            from sglang.srt.kernel_plugins.amd.minimax_m31 import tp4_enabled

            self._m31_tp4 = tp4_enabled()
        self.is_nemotron_35_draft = False
        self.embed_tokens = None
        self.candidate_selector = None
        self.block_size = config.block_size
        # Skips DFlashDraftModel.__init__, so set what the decode graph reads.
        self.input_embeds_hidden_size = config.hidden_size
        self.num_context_features = len(config.dflash_config["target_layer_ids"])
        norm = GemmaRMSNorm if config.use_gemma_norm else RMSNorm
        with layer_stack():
            self.layers = nn.ModuleList(
                [
                    DSparkMiniMaxLayer(
                        DSparkMiniMaxDecoder(
                            config=config,
                            layer_id=i,
                            quant_config=quant_config,
                            prefix=f"language_model.model.dspark.layers.{i}.decoder_layer",
                        )
                    )
                    for i in range(config.num_hidden_layers)
                ]
            )
        self.norm = norm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = norm(config.hidden_size, eps=config.rms_norm_eps)
        # Each rank projects its hidden columns; the gather rebuilds the row.
        self.fc = ColumnParallelLinear(
            config.hidden_size * self.num_context_features,
            config.hidden_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix="language_model.model.dspark.fc",
        )
        # Rows are the injected target tokens, up to a prefill chunk.
        self._fc_gatherer = MultimemAllGatherer(
            max_tokens=recommended_max_tokens(include_prefill=True, floor=512)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        # DFlashDraftModel.forward threads (hidden, residual) through its layers;
        # the target's decoder layers keep that pair on the forward batch's stream.
        if self._m31_tp4:
            from sglang.srt.models.minimax_common.amd import m31_akr_draft

            fused = m31_akr_draft.forward_fused(
                self, input_ids, positions, forward_batch, input_embeds
            )
            if fused is not None:
                return LogitsProcessorOutput(
                    next_token_logits=None, hidden_states=fused
                )
        hidden_states = (
            self.forward_embed(input_ids) if input_embeds is None else input_embeds
        )
        residual_batch.start(forward_batch)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, forward_batch)
        hidden_states = residual_batch.final_norm(
            hidden_states, forward_batch, self.norm, skip_empty=True
        )
        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=hidden_states
        )

    @property
    def target_hidden_width(self) -> int:
        return int(self.fc.input_size)

    def project_sp_local_taps(self, taps):
        """Project sequence-parallel taps before gathering the narrower result."""
        weight = getattr(self, "_m31_fc_full_w", None)
        if weight is None or len(taps) != self.num_context_features:
            return None
        blocks = weight.t().chunk(self.num_context_features)
        projected = torch.mm(taps[0], blocks[0])
        for tap, block in zip(taps[1:], blocks[1:], strict=True):
            projected.addmm_(tap, block)
        return self.hidden_norm(projected)

    def _project_packed_taps(self, taps, packed):
        from sglang.kernels.plugin_kernels.amd.ops import require_op

        op = require_op("gemm.minimax_m31.bf16.concat_n1536_k30720.host")
        rows = taps[0].shape[0]
        comm = getattr(self, "_m31_fc_comm", None)
        # Captured batches use the graph-safe gather already owned by the model.
        if torch.cuda.is_current_stream_capturing():
            comm = None
        result = packed.new_empty((rows, 6144 if comm is not None else 1536))
        for start in range(0, rows, op.MAX_ROWS):
            part = slice(start, start + op.MAX_ROWS)
            block = [tap[part] for tap in taps]
            if comm is not None:
                comm(block, result[part])
            else:
                op.bf16_concat_linear(block, packed, out=result[part])
        return self.hidden_norm(
            result if comm is not None else self._fc_gatherer(result)
        )

    def project_target_hidden(self, target_hidden):
        packed = getattr(self, "_m31_fc_packed", None)
        separated = isinstance(target_hidden, (list, tuple))
        if packed is not None:
            taps = target_hidden if separated else target_hidden.split(6144, dim=-1)
            if len(taps) == 5 and all(
                t.ndim == 2
                and t.shape == (taps[0].shape[0], 6144)
                and t.dtype == torch.bfloat16
                and t.stride(1) == 1
                and t.stride(0) % 8 == 0
                and t.device == packed.device
                for t in taps
            ):
                return self._project_packed_taps(taps, packed)
        if separated:
            target_hidden = torch.cat(target_hidden, dim=-1)
        if target_hidden.shape[-1] != self.target_hidden_width:
            raise ValueError(
                "DSpark target hidden features do not match checkpoint projection"
            )
        return self.hidden_norm(self._fc_gatherer(self.fc(target_hidden)[0]))


class DSparkMiniMaxDraftModel(DSparkDraftMixin, MiniMaxDraftBackbone):
    supports_vocab_parallel_draft_logits = True

    def _precompile_tp4(self) -> None:
        from sglang.kernels.plugin_kernels.amd.ops import require_op
        from sglang.srt.distributed.communication_op import (
            tensor_model_parallel_all_gather,
        )
        from sglang.srt.models.minimax_common.amd import (
            m31_akr_draft,
            m31_akr_post_norm,
        )
        from sglang.srt.runtime_context import get_parallel

        m31_akr_draft.install_fused_runtime(self)
        weight = getattr(self.fc, "weight", None)
        if (
            weight is None
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.shape != (1536, 30720)
        ):
            return
        op = require_op("gemm.minimax_m31.bf16.concat_n1536_k30720.host")
        weight = weight.detach().contiguous()
        packed = op.pack_weight(weight)
        full = tensor_model_parallel_all_gather(weight, dim=0).contiguous()
        if hasattr(self, "_m31_fc_packed"):
            # The eager communicator and captured projections retain these pointers.
            self._m31_fc_packed.copy_(packed)
            self._m31_fc_full_w.copy_(full)
            return
        self._m31_fc_packed = packed
        self._m31_fc_full_w = full
        dummy = weight.new_empty((op.MAX_ROWS, 30720))
        op.warmup_concat_linear(
            list(dummy.split(6144, dim=-1)), self._m31_fc_packed, max_rows=op.MAX_ROWS
        )
        parallel = get_parallel()
        if m31_akr_post_norm._supported(parallel):
            tp = parallel.tp_group
            comm = require_op("gemm.minimax_m31.bf16.concat_n1536_k30720.comm")
            self._m31_fc_comm = comm.ConcatLinearComm(
                self._m31_fc_packed,
                tp.rank_in_group,
                tp.cpu_group,
                max_rows=op.MAX_ROWS,
            )
            tp.on_destroy(self._m31_fc_comm.close)
            self._m31_fc_comm.warm_up()

    def attach_shared_modules(self, *, embed_tokens, lm_head) -> None:
        super().attach_shared_modules(embed_tokens=embed_tokens, lm_head=lm_head)
        if self._m31_tp4:
            from sglang.srt.models.minimax_common.amd import m31_akr_draft

            m31_akr_draft.warmup_vocab_gather_norm(self)

    @wraps(DSparkDraftMixin.write_target_hidden_kv)
    def _write_tp4_kv(self, **kwargs):
        from sglang.srt.models import m31_context_live

        return m31_context_live.commit(self, super().write_target_hidden_kv, kwargs)

    def prune_to_ctx_kv_injection(self) -> None:
        self.markov_head = None
        self.confidence_head = None
        for layer in self.layers:
            layer.decoder_layer.mlp = None
            layer.self_attn.o_proj = None
        torch.cuda.empty_cache()

    def _fused_k_norm_weights(self) -> list[torch.Tensor]:
        # GemmaRMSNorm scales by 1 + w, formed in fp32 like its reference.
        return [
            1.0 + n.weight.float() if isinstance(n, GemmaRMSNorm) else n.weight.data
            for n in (layer.self_attn.k_norm for layer in self.layers)
        ]

    def _build_fused_kv_write_bundle(self, pool):
        stacked = self._stacked_ctx_kv_params()
        if stacked is None:
            return super()._build_fused_kv_write_bundle(pool)
        method, projection = stacked["method"], stacked["projection"]
        return self._fused_kv_write_layout(
            pool, project=lambda x: method.apply(projection, x)
        )

    def _stacked_ctx_kv_params(self):
        if not envs.SGLANG_DSPARK_STACKED_CTX_KV.get():
            return None
        cached = getattr(self, "_mxfp8_ctx_kv_cache", False)
        if cached is not False:
            return cached
        self._mxfp8_ctx_kv_cache = None
        weights, scales, widths = [], [], []
        method0 = None
        for layer in self.layers:
            attn = layer.self_attn
            proj = attn.qkv_proj
            method = proj.quant_method
            if not (
                isinstance(method, Fp8LinearMethod)
                and method.use_mxfp8
                and not method.use_marlin
                and method.mxfp8_dense_backend is not None
                and (
                    method.mxfp8_dense_backend.is_flashinfer_cutlass()
                    or method.mxfp8_dense_backend.is_flashinfer_cutedsl()
                )
                and proj.bias is None
                and attn.q_size % 128 == 0
                and (2 * attn.kv_size) % 128 == 0
                and proj.weight.dtype == torch.float8_e4m3fn
                and proj.weight.is_cuda
            ):
                return None
            if method0 is None:
                method0 = method
            elif (
                method.mxfp8_dense_backend != method0.mxfp8_dense_backend
                or proj.weight.shape[1] != weights[0].shape[1]
                or proj.weight.device != weights[0].device
            ):
                return None
            kv_slice = slice(attn.q_size, attn.q_size + 2 * attn.kv_size)
            sf_cols = ((proj.weight.shape[1] + 127) // 128) * 4
            weights.append(proj.weight[kv_slice])
            scales.append(
                proj.weight_scale_inv_swizzled.view(-1, sf_cols)[kv_slice].reshape(-1)
            )
            widths.append(2 * attn.kv_size)
        if not weights:
            return None
        self._mxfp8_ctx_kv_cache = {
            "method": method0,
            "projection": SimpleNamespace(
                weight=torch.cat(weights, dim=0),
                weight_scale_inv_swizzled=torch.cat(scales),
            ),
            "widths": widths,
        }
        return self._mxfp8_ctx_kv_cache

    def _project_ctx_kv_stacked(self, *, ctx_hidden, positions, stacked):
        kv_all = stacked["method"].apply(stacked["projection"], ctx_hidden)
        ks, vs = [], []
        for layer, kv in zip(self.layers, kv_all.split(stacked["widths"], dim=-1)):
            attn = layer.self_attn
            k, v = kv.split(attn.kv_size, dim=-1)
            k = attn.apply_k_norm(k)
            k = attn.apply_k_rope(positions, k)
            ks.append(k.view(-1, attn.num_kv_heads, attn.head_dim))
            vs.append(v.view(-1, attn.num_kv_heads, attn.head_dim))
        return ks, vs

    def load_weights(self, weights):
        self._mxfp8_ctx_kv_cache = False
        self._m31_prefix_write = None
        # The fused write bundle snapshots stacked weights and k-norm multipliers.
        self._fused_kv_write_cache = None
        params = dict(self.named_parameters())
        loaded = set()
        loaded_shards = {}
        prefixes = ("language_model.model.dspark.", "model.dspark.", "dspark.")
        stacked = (
            (".q_proj.", ".qkv_proj.", "q"),
            (".k_proj.", ".qkv_proj.", "k"),
            (".v_proj.", ".qkv_proj.", "v"),
            (".gate_proj.", ".gate_up_proj.", 0),
            (".up_proj.", ".gate_up_proj.", 1),
        )
        for raw_name, weight in weights:
            name = next(
                (raw_name[len(p) :] for p in prefixes if raw_name.startswith(p)), None
            )
            if name is None or "rotary_emb." in name:
                continue
            if name.startswith("confidence_head.") and self.confidence_head is None:
                continue
            name = name.replace("block_sparse_moe", "mlp").replace("final_norm", "norm")
            shard = None
            for source, target, shard_id in stacked:
                if source in name:
                    name = name.replace(source, target)
                    shard = shard_id
                    break
            if name not in params:
                raise ValueError(f"Unexpected DSpark checkpoint tensor: {raw_name}")
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, weight)
            else:
                loader(param, weight, shard)
                loaded_shards.setdefault(name, set()).add(shard)
            loaded.add(name)
        for name, shards in loaded_shards.items():
            expected = {"q", "k", "v"} if ".qkv_proj." in name else {0, 1}
            if shards != expected:
                raise ValueError(
                    f"Missing DSpark checkpoint shards for {name}: {expected - shards}"
                )
        missing = {
            name
            for name, param in params.items()
            if name not in loaded and not getattr(param, "_skip_weight_check", False)
        }
        if missing:
            raise ValueError(f"Missing DSpark checkpoint tensors: {sorted(missing)}")
        if self._m31_tp4:
            from sglang.srt.models.minimax_common.amd import m31_akr_draft

            m31_akr_draft.prepare(self)
            # Simply exposing a precompile hook synchronizes the GPU before
            # and after it. Keep both hooks local to selected draft instances.
            self.precompile_kernels_after_loading = self._precompile_tp4
            self.write_target_hidden_kv = self._write_tp4_kv
        return loaded


EntryClass = DSparkMiniMaxDraftModel
