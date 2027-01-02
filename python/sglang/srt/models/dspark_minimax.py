# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools
import logging
from types import SimpleNamespace

import msgspec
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
from sglang.srt.layers.quantization.fp8_utils import (
    aiter_block_fp8_preshuffles,
    aiter_w8a8_block_fp8_linear,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.models.dspark import DSparkDraftMixin
from sglang.srt.models.minimax_m3 import MiniMaxM3Attention, MiniMaxM3DecoderLayer
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dflash_utils import (
    can_dflash_slice_qkv_weight,
    get_dflash_attention_sliding_window_size,
)
from sglang.srt.utils import is_gfx95_supported, is_hip

logger = logging.getLogger(__name__)


@functools.cache
def _warn_once(message: str) -> None:
    logger.warning(message)


def _draft_ar_norm() -> bool:
    """SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM (default off, gfx950 TP4 only): the draft layers' input norms quantize
    for qkv_proj, so the TP all-reduce of the previous MLP output joins the norm and the quant
    in one kernel as at the target's boundaries (it needs SGLANG_OPT_MINIMAX_AR_NORM_QUANT), and
    the final norm completes the last layer's all-reduce the same way. Read at model build. The
    decision depends on the switches, the arch and the TP size only, so it is the same on every rank."""
    if not (
        envs.SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM.get()
        and is_hip()
        and is_gfx95_supported()
    ):
        return False
    if get_parallel().tp_size != 4:
        _warn_once(
            "SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM is tuned for TP4 only: ignored"
        )
        return False
    if not envs.SGLANG_OPT_MINIMAX_AR_NORM_QUANT.get():
        _warn_once(
            "SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM needs SGLANG_OPT_MINIMAX_AR_NORM_QUANT, which is off: ignored"
        )
        return False
    return True


def _quantizes_qkv_input(hidden_size: int) -> bool:
    """The draft input norm quantizes for qkv_proj exactly where its boundary fuses the
    all-reduce (SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM and every condition of the target's fusion)."""
    if not _draft_ar_norm():
        return False
    from sglang.srt.models.minimax_common.amd.minimax_m3_hip import _fuses_ar_norm

    return _fuses_ar_norm(hidden_size)


def _ar_norm_final_read(config):
    if not (_draft_ar_norm() and config.use_gemma_norm):
        return None
    from sglang.srt.models.minimax_common.amd.minimax_m3_hip import (
        ar_norm_final_read,
    )

    return ar_norm_final_read(config.hidden_size)


def _stack_tensors(stacked) -> list:
    weight = stacked["projection"].weight
    tensors = [weight, stacked["projection"].weight_scale_inv]
    ptpc = getattr(weight, "_ptpc_weight", None)
    if ptpc is not None:
        tensors += [ptpc, weight._ptpc_scale]
    return tensors


def _copy_stack_in_place(old, new) -> bool:
    """Copy the rebuilt stack ``new`` into ``old``'s tensors when every one matches in
    shape, dtype and device (and the layer widths are the same); False otherwise."""
    old_tensors, new_tensors = _stack_tensors(old), _stack_tensors(new)
    if old["widths"] != new["widths"] or len(old_tensors) != len(new_tensors):
        return False
    if any(
        (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device)
        for a, b in zip(old_tensors, new_tensors)
    ):
        return False
    for a, b in zip(old_tensors, new_tensors):
        a.copy_(b)
    return True


def _bundle_tensor_pairs(old, new) -> list:
    return [
        (old.meta, new.meta),
        (old.k_norm_weights, new.k_norm_weights),
        (old.cos_sin, new.cos_sin),
    ]


def _copy_bundle_in_place(old, new) -> bool:
    """Copy the rebuilt fused-write bundle ``new``'s tensors (pointer table, K-norm multipliers, cos/sin) into
    ``old``'s when its scalar layout is the same and every tensor matches in shape, dtype and device; False otherwise."""
    scalars = lambda b: (  # noqa: E731
        b.eps,
        b.num_layers,
        b.kv_size,
        b.head_dim,
        b.rotary_dim,
        b.is_neox_style,
        b.rope_bf16_ops,
    )
    pairs = _bundle_tensor_pairs(old, new)
    if scalars(old) != scalars(new) or any(
        (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device) for a, b in pairs
    ):
        return False
    for a, b in pairs:
        a.copy_(b)
    return True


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

    def __init__(self, config, *args, **kwargs):
        # gfx950: the input norm quantizes for qkv_proj. The parent's constructor reads it to build the layer's
        # boundaries, so it is set first; a plain bool is safe to set before nn.Module.__init__.
        self.quantize_qkv_input = _quantizes_qkv_input(config.hidden_size)
        super().__init__(config, *args, **kwargs)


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

    def __init__(self, config, quant_config=None, prefix=""):
        nn.Module.__init__(self)
        self.config = config
        self.is_nemotron_35_draft = False
        self.embed_tokens = None
        self.candidate_selector = None
        self.block_size = config.block_size
        # Skips DFlashDraftModel.__init__, so set what the decode graph and
        # post_load_weights read.
        self.input_embeds_hidden_size = config.hidden_size
        self.corrector = None
        self.num_context_features = len(config.dflash_config["target_layer_ids"])
        norm = GemmaRMSNorm if config.use_gemma_norm else RMSNorm
        # None: the last layer completes its sum and the final norm runs after it.
        self._final_read = _ar_norm_final_read(config)
        with layer_stack(final_read=self._final_read):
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
        hidden_states = (
            self.forward_embed(input_ids) if input_embeds is None else input_embeds
        )
        residual_batch.start(forward_batch)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, forward_batch)
        if self._final_read is None:
            hidden_states = residual_batch.final_norm(
                hidden_states, forward_batch, self.norm, skip_empty=True
            )
        else:
            # Never zero rows here: the fused final read is not built under attention DP.
            hidden_states, _ = residual_batch.read_output(
                hidden_states, forward_batch, self._final_read, self.norm
            )
        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=hidden_states
        )

    @property
    def target_hidden_width(self) -> int:
        return int(self.fc.input_size)

    def project_target_hidden(self, target_hidden):
        if target_hidden.shape[-1] != self.target_hidden_width:
            raise ValueError(
                "DSpark target hidden features do not match checkpoint projection"
            )
        return self.hidden_norm(self._fc_gatherer(self.fc(target_hidden)[0]))


class DSparkMiniMaxDraftModel(DSparkDraftMixin, MiniMaxDraftBackbone):
    supports_vocab_parallel_draft_logits = True
    # False: not built yet; None: the layers' projections cannot be stacked.
    _block_fp8_ctx_kv_cache = False
    # _ctx_kv_weight_key() of the weights the stack was built from
    _block_fp8_ctx_kv_key = None
    # id(pool) -> the last fused write bundle built for it; load_weights keeps it so a rebuild copies into it
    _fused_kv_write_live = None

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

    def _ctx_kv_weight_key(self):
        return tuple(
            (w.data_ptr(), w._version)
            for w in (layer.self_attn.qkv_proj.weight for layer in self.layers)
        )

    def _fused_kv_write_bundle(self, pool):
        if not envs.SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV.get():
            return super()._fused_kv_write_bundle(pool)
        # The bundle holds the stacked projection, so it is keyed on the weights it was built from as well as
        # the pool. A per-layer decision made under graph capture (where the stack is never built) is not kept.
        key = (id(pool), self._ctx_kv_weight_key())
        cached = self._fused_kv_write_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        bundle = self._build_fused_kv_write_bundle(pool)
        capturing = torch.cuda.is_current_stream_capturing()
        if bundle is not None and not capturing:
            bundle = self._keep_bundle_tensors(pool, bundle)
        if bundle is not None or not capturing:
            self._fused_kv_write_cache = (key, bundle)
        return bundle

    def _keep_bundle_tensors(self, pool, bundle):
        """Graphs captured with this pool's previous bundle read its tensors by address: copy the rebuilt
        bundle's tensors into them and return it holding them, or (shapes changed) keep the new tensors and
        warn that graphs captured before must be re-captured."""
        if self._fused_kv_write_live is None:
            self._fused_kv_write_live = {}
        old = self._fused_kv_write_live.get(id(pool))
        if old is not None and old is not bundle:
            if _copy_bundle_in_place(old, bundle):
                bundle = msgspec.structs.replace(
                    bundle,
                    meta=old.meta,
                    k_norm_weights=old.k_norm_weights,
                    cos_sin=old.cos_sin,
                )
            else:
                # graphs captured before may still read the old tensors: keep them alive
                self._retire_ctx_kv(old)
                _warn_once(
                    "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV: the fused K/V write bundle changed shape; its tensors are "
                    "reallocated, and graphs captured before must be re-captured"
                )
        self._fused_kv_write_live[id(pool)] = bundle
        return bundle

    def _retire_ctx_kv(self, old):
        """Keep a replaced stack or bundle alive: graphs captured with it read its tensors until re-captured."""
        retired = getattr(self, "_ctx_kv_retired", None)
        if retired is None:
            retired = self._ctx_kv_retired = []
        retired.append(old)

    def _build_fused_kv_write_bundle(self, pool):
        stacked = self._stacked_ctx_kv_params()
        if stacked is None:
            return super()._build_fused_kv_write_bundle(pool)
        method, projection = stacked["method"], stacked["projection"]
        bundle = self._fused_kv_write_layout(
            pool,
            project=lambda x: method.apply(projection, x),
            rope_bf16_ops=stacked["rope_bf16_ops"],
        )
        from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
            ROPE_BF16_OPS_LAYOUTS,
        )

        if (
            bundle is not None
            and bundle.rope_bf16_ops
            and (bundle.is_neox_style, bundle.rotary_dim, bundle.head_dim)
            not in ROPE_BF16_OPS_LAYOUTS
        ):
            _warn_once(
                "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV: the bf16 RoPE rounding is tested only for neox, rotary dim 64, "
                "head dim 128: the stack is not used (the base fused K/V write with per-layer projections runs)"
            )
            return super()._build_fused_kv_write_bundle(pool)
        return bundle

    def _stacked_ctx_kv_params(self):
        if not envs.SGLANG_DSPARK_STACKED_CTX_KV.get():
            if envs.SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV.get():
                _warn_once(
                    "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV needs SGLANG_DSPARK_STACKED_CTX_KV: ignored"
                )
            return None
        if envs.SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV.get():
            block = self._stacked_block_fp8_ctx_kv_params()
            if block is not None:
                return block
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
            "rope_bf16_ops": False,
        }
        return self._mxfp8_ctx_kv_cache

    def _stacked_block_fp8_ctx_kv_params(self):
        """SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV: the stacked projection, or None (logged once) where
        the draft layers cannot be stacked; the per-layer path then runs.

        The stack is a second copy of the K/V rows of every layer's qkv weights (about 16 MB per rank), built
        on the first eager call after the weights are loaded and post-processed (they are shuffled after
        load_weights, so it cannot be built inside it). The graph runner's eager warmup that precedes each
        capture is such a call, so captured graphs take the stack. When any layer's weight tensor is replaced or
        bumps its version counter, or load_weights runs again, the next eager call refreshes the stack (writes
        through .data outside load_weights are not detected): in place
        (copy_ into the same tensors, so graphs captured with it read the new weights) when the stacked shapes
        are unchanged, else by a new allocation, with a warning that graphs captured before must be re-captured.
        The fused write bundle holding it is refreshed the same way (_keep_bundle_tensors). It is
        never built while a graph is being captured (a copy made there would be recorded into the graph and run
        on every replay): a capture that finds no stack captures the per-layer path and logs a warning once
        saying so, without caching that decision. An exception in the build is not cached."""
        key = self._ctx_kv_weight_key()
        cached = self._block_fp8_ctx_kv_cache
        if cached is not False and self._block_fp8_ctx_kv_key == key:
            return cached
        if not is_gfx95_supported():
            _warn_once(
                "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV is gfx950 only: ignored"
            )
            self._block_fp8_ctx_kv_cache, self._block_fp8_ctx_kv_key = None, key
            return None
        if torch.cuda.is_current_stream_capturing():
            _warn_once(
                "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV: no stacked projection before this graph capture (no eager "
                "draft call since the weights were loaded): the per-layer path is captured and replayed"
            )
            return None
        stacked = self._build_block_fp8_ctx_kv()
        if stacked is None:
            _warn_once(
                "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV is on but the draft layers' qkv projections "
                "cannot be stacked (block-fp8 aiter layout expected): per-layer path kept"
            )
        elif isinstance(cached, dict):
            if _copy_stack_in_place(cached, stacked):
                stacked = cached
            else:
                self._retire_ctx_kv(cached)
                _warn_once(
                    "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV: the draft's qkv weights changed shape; the stacked "
                    "projection is reallocated, and graphs captured before must be re-captured"
                )
        self._block_fp8_ctx_kv_cache, self._block_fp8_ctx_kv_key = stacked, key
        return stacked

    def _build_block_fp8_ctx_kv(self):
        """Every layer's K/V rows of its block-fp8 qkv_proj, and of the rowwise copy
        the small-M GEMM reads, stacked into one projection. Each output row keeps
        its scales (its 128-row scale block, its rowwise scale), so only the GEMM's
        accumulation order can change."""
        rows, scale_rows, ptpc_rows, ptpc_scale_rows, widths = [], [], [], [], []
        first = None
        for layer in self.layers:
            attn = layer.self_attn
            proj = attn.qkv_proj
            method = proj.quant_method
            weight = proj.weight
            if not (
                isinstance(method, Fp8LinearMethod)
                and method.block_quant
                and not method.use_mxfp8
                and not method.use_marlin
                and not method.block_fp8_as_mxfp8
                and method.weight_block_size == [128, 128]
                and method.w8a8_block_fp8_linear is aiter_w8a8_block_fp8_linear
                and proj.bias is None
                and attn.q_size % 128 == 0
                and (2 * attn.kv_size) % 128 == 0
                and weight.dtype == torch.float8_e4m3fn
                and weight.is_cuda
                # The e8m0 copy of SGLANG_DSV4_DENSE_MXSCALE is not stacked.
                and getattr(weight, "_mxscale_w_scale", None) is None
            ):
                return None
            ptpc = getattr(weight, "_ptpc_weight", None)
            layout = (
                bool(getattr(proj, "aiter_bpreshuffled", False)),
                ptpc is not None,
                weight.shape[1],
                weight.device,
            )
            if first is None:
                first = layout
            elif layout != first:
                return None
            kv_rows = slice(attn.q_size, attn.q_size + 2 * attn.kv_size)
            rows.append(weight[kv_rows])
            scale_rows.append(
                proj.weight_scale_inv[kv_rows.start // 128 : kv_rows.stop // 128]
            )
            if ptpc is not None:
                ptpc_rows.append(ptpc[kv_rows])
                ptpc_scale_rows.append(weight._ptpc_scale[kv_rows])
            widths.append(2 * attn.kv_size)
        if first is None:
            return None
        shuffled, has_ptpc, k, _ = first
        # The GEMM re-derives the (16, 16) preshuffle from the weight shape; the
        # shuffle is local to 16-row tiles, so stacked rows keep it only if the
        # stacked shape takes the same kernel family.
        if shuffled != aiter_block_fp8_preshuffles(sum(widths), k):
            return None
        stacked_weight = torch.cat(rows)
        if has_ptpc:
            stacked_weight._ptpc_weight = torch.cat(ptpc_rows)
            stacked_weight._ptpc_scale = torch.cat(ptpc_scale_rows)
        return {
            "method": self.layers[0].self_attn.qkv_proj.quant_method,
            # Fp8LinearMethod.apply reads the per-layer small-M W8A16 flag
            # (#45862); that kernel is SM10x only, so the stand-in is never eligible.
            "projection": SimpleNamespace(
                weight=stacked_weight,
                weight_scale_inv=torch.cat(scale_rows),
                small_m_w8a16=False,
            ),
            "widths": widths,
            # The per-layer path ropes with HIP's bf16 rotary_embedding kernel.
            "rope_bf16_ops": True,
        }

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

    def _drop_ctx_kv_snapshots(self) -> None:
        """The next context KV write rebuilds both copies of the projection weights.
        Copying here would be too early: a weight-update session reaches
        post_load_weights before the MXFP8 scales are re-swizzled."""
        self._mxfp8_ctx_kv_cache = False
        # The block-fp8 stack is kept: the next eager call refreshes it in place (see
        # _stacked_block_fp8_ctx_kv_params), so graphs captured with it stay valid.
        self._block_fp8_ctx_kv_key = None
        # The fused write bundle snapshots stacked weights and k-norm multipliers; with the stack switch
        # its rebuild copies into the previous bundle's tensors (_keep_bundle_tensors).
        self._fused_kv_write_cache = None

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self._drop_ctx_kv_snapshots()

    _refresh_after_direct_weight_update = _drop_ctx_kv_snapshots

    def load_weights(self, weights):
        self._drop_ctx_kv_snapshots()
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
        return loaded


EntryClass = DSparkMiniMaxDraftModel
