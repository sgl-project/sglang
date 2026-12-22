# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx950: the monokernel spec and its forward (RFC
sgl-project/sglang#43949).

Every covered layer is one launch for the whole decoder layer (``gfx950/kernel.py``):
the input norm, q_a | kv_a, the q and kv norms, the cache writes, q_b, the indexer
(on the layers that run it) and its exact top-2048, the sparse MLA, o_proj and its
TP reduce, the post-attention norm, the router, the routed and shared experts and
the MoE TP reduce, adding both outputs to the hidden stream.

The dense layers 0 to 2 run the same launch with their SwiGLU MLP in place of the
MoE, on the experts' path. The MLPs are the checkpoint's: FP8 (per-128 FP8
activations, as SGLang's FP8 linears) or MXFP4 (MXFP4 activations, as SGLang's
MXFP4 ops). Layer 0 starts from the step's tokens: SGLang's embedding is not run.
After layer 77 the tail launch runs the final norm, the LM head and the logits'
all-gather; SGLang's final norm is not run, and its logits processor returns the
tail's logits (``_get_logits``) and stores the final norm's rows.

The forward is ``DeepseekV2ForCausalLM.forward`` for a routed decode or MTP verify
step (a verify step's rows are its requests' draft chains). A pad row (SGLang's
padding slot 0, or a width's row past the step) writes no cache and attends no key.
The waits of a step's first launch (layer 0's, where the ranks' hosts meet) have half
the watchdog timeout as their deadline; every other wait keeps the framework's.

The kernels read SGLang's weights in place, except the copies logged at startup:
W_UK and W_UV packed from SGLang's per-tensor FP8 w_kc and w_vc, the router and the
indexer's weights_proj packed for the MFMA tiles, the indexer's k LayerNorm in f32,
one bf16 rotary table, and the dense layers' MLPs as expert-shaped slices.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Optional

import msgspec
import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.glm53 import HF_CONFIG

logger = logging.getLogger(__name__)

# kernel widths; a step of fewer rows runs at the next width, the rest pad rows (a
# one-row launch never completes on gfx950)
WIDTHS = (2, 4, 8, 12, 16)
ROWS = tuple(range(1, max(WIDTHS) + 1))
TP_SIZES = (2, 4, 8)
# At TP2 the indexer faults below width 4. Only the A4W4 target has wider launches
# at TP2; the ordinary decode and NextN paths stay at width 4. At TP4 a 16-row
# launch outgrows the LDS, so a step past 12 rows runs SGLang's path.
TP_WIDTHS = {2: (4,), 4: (2, 4, 8, 12)}
TP2_DEFAULT_DRAFT_TOKENS = 4
TP2_WIDE_DRAFT_TOKENS = 6
TP2_MXFP4_WIDTHS = (4, 8, 12)
# the rows MXFP4 experts on MXFP8 rows (GLM-5.2, the FP4 MFMA) launch up to at a TP
# size: past them the launches do not beat SGLang's path (100K keys, 4 rows a
# request, ms a token: TP8 12 rows 3.17 against 3.97, 16 rows 4.11 against 4.13;
# TP4 12 rows 4.47 against 4.81). A TP size that is not here launches them at every
# width it has
NATIVE_FP4_ROWS = {4: 12, 8: 12}


def tp_widths(
    tp: int, native_fp4: bool = False, *, a4w4: bool = False, draft_tokens: int = 0
) -> tuple:
    if (
        tp == 2
        and a4w4
        and not native_fp4
        and draft_tokens
        in (
            TP2_DEFAULT_DRAFT_TOKENS,
            TP2_WIDE_DRAFT_TOKENS,
        )
    ):
        return TP2_MXFP4_WIDTHS
    widths = TP_WIDTHS.get(tp, WIDTHS)
    if not native_fp4:
        return widths
    cap = NATIVE_FP4_ROWS.get(tp, max(widths))
    return tuple(w for w in widths if w <= cap)


# SGLang's DSA cache on ROCm: 64-token pages
PAGE_SIZE = 64
TOPK = 2048


def _width(rows: int, widths: tuple = WIDTHS) -> int:
    return next(w for w in widths if w >= rows)


# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/arg_groups/fields/*.py": (
        "page_size",
        "enable_hisparse",
        "enable_lmcache",
        "enable_flexkv",
        "disaggregation_decode_enable_offload_kvcache",
        "expert_distribution_recorder_mode",
        "kv_cache_dtype",
        "speculative_algorithm",
        "speculative_eagle_topk",
        "speculative_num_steps",
        "speculative_num_draft_tokens",
        "tp_size",
        "watchdog_timeout",
    ),
    "srt/distributed/parallel_state.py": ("cpu_group",),
    "srt/environ.py": (
        "SGLANG_DSA_FUSE_TOPK",
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    ),
    "srt/configs/model_config.py": ("context_len",),
    "srt/layers/attention/dsa/dsa_indexer.py": ("use_gfx950_fused_indexer",),
    "srt/layers/attention/dsa_backend.py": ("forward_metadata", "real_page_table"),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": ("maybe_input_scattered",),
    "srt/layers/layer_boundary/residual/batch.py": ("start", "clear"),
    # the logits, replaced on a routed step by the tail's
    "srt/layers/logits_processor.py": (
        "_get_logits",
        "_get_logits(hidden_states)",
        "_get_logits(lm_head)",
        "_get_logits(logits_metadata)",
        "do_tensor_parallel_all_gather",
        "do_tensor_parallel_all_gather_dp_attn",
        "use_attn_tp_group",
        "use_fp32_lm_head",
        "use_fp32_lm_head_output",
        "logit_scale",
        "final_logit_softcapping",
    ),
    "srt/mem_cache/memory_pool.py": ("get_key_buffer", "get_index_k_with_scale_buffer"),
    "srt/model_executor/forward_batch_info.py": (
        "out_cache_loc",
        "seq_lens",
        "forward_mode",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_idle",
    ),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/models/deepseek_v2.py": (
        "model",
        "embed_tokens",
        "layers",
        "start_layer",
        "end_layer",
        "norm",
        "self_attn",
        "input_layernorm",
        "indexer",
        "mlp",
        "logits_processor",
        "lm_head",
        "forward(prev_topk_indices)",
    ),
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "widths",
        "deadline_s",
        "copies",
    ),
    "srt/runtime_context.py": (
        "get_device",
        "get_model",
        "get_parallel",
        "get_spec",
        "process_model_config",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
    ),
}

# Each covered layer against SGLang's normal layer on the same input and caches
# (SGLANG_AMD_MONO_CHECK): the stream it writes and the cache rows.
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "layer.streams.cosine": 0.95,
        "layer.kv.cosine": 0.995,
        "layer.index.cosine": 0.999,
        # an indexer layer selects every key of a row's own draft chain SGLang selects
        "layer.topk_own.max_abs": 0.0,
        # and exactly the top-k of its own scores (score descending, then position)
        "layer.topk_exact.max_abs": 0.0,
        # A dense layer's MLP (check.dense), every rank's shard summed: its mid against
        # an f32 gate | up on its own FP8 activations, its output against the f32 down
        # projection of its own per-128 FP8 mid, and its distance to an f32 MLP on its
        # FFN input over SGLang's MLP's on the same input, less one. 3x the largest
        # the serving check measured (TP8, FP8 KV, 1-8 rows, positions to 8.2K: 5.5e-5,
        # 9.2e-3, 0.036); a down or gate | up scale x2 on one rank fails them. An MXFP4
        # MLP reports the last only (serving max 4.4e-3).
        # Its input, the post-attention norm of its FFN input, against SGLang's MLP's
        # input (both bf16): the dense launch's attention, o_proj and residual. 3x
        # the largest the serving check measured (0.029, layer 0 at 108K keys).
        "dense.mlp_in.rel": 0.09,
        # Its o_proj output (its TP partials summed in rank order) against SGLang's:
        # the dense launch's attention and o_proj. The serving max is 0.068 (108K
        # keys, where the top-k already parts at the threshold; 0.020 below 9K); the
        # o_proj scales x1.2 give 0.197 to 0.21, so the bound sits between them.
        "dense.attn.rel": 0.15,
        "dense.mid.rel": 1.7e-4,
        "dense.x.rel": 2.8e-2,
        "dense.excess.rel": 0.11,
        # The tail's logits against SGLang's final norm, LM head and all-gather on the
        # same rows (serving max 5.6e-4), and against an f32 tail (serving max 2.5e-3,
        # SGLang's own distance alike); 3x those. The final norm x1.01 gives 9.2e-3.
        "head.logits.rel": 1.7e-3,
        "head.logits_vs_fp32.rel": 7.5e-3,
        # The MTP draft (draft.py, check.draft). Its NextN entry x against SGLang's
        # eh_proj on its own enorm | hnorm rows, and against an f32 entry: 3x the
        # serving check's maxima (TP8, FP8 KV, 1-2 requests, 1K-64K: 4.3e-3 on the
        # MXFP4 checkpoint, where SGLang's own eh_proj is 4.4e-3 off f32, and 5.5e-4
        # on the FP8 one; 2.9e-3, SGLang's own 2.9e-3); the enorm and hnorm weights
        # swapped give 0.58. A draft decode row attends exactly the seed's valid
        # entries, and the seed SGLang gets is the draft extend's top-k; a count from
        # the row's position or every seed row row 0's gives 1-2 and 4-936.
        "draft.eh.rel": 1.3e-2,
        "draft.eh_vs_fp32.rel": 8.8e-3,
        "draft.topk_extra.max_abs": 0.0,
        "draft.seed.max_abs": 0.0,
        # The NextN layer on the launch's x, as a target layer's (its kernel checks:
        # equal to the plain launch fed the same x, bitwise). Its stream is x plus one
        # layer's attention and MLP, not a residual of 78 layers, so it carries the
        # distance of SGLang's NextN attention in full: the serving check's minimum
        # cosine 0.963 (TP8, FP8 KV, 1-2 requests, 1K-8K), 3x the distance gives 0.89.
        # The NextN layer rotated 4096 positions off fails it and nextn.kv.
        "nextn.streams.cosine": 0.89,
        "nextn.kv.cosine": 0.995,
        "nextn.index.cosine": 0.999,
        "nextn.topk_own.max_abs": 0.0,
        "nextn.topk_exact.max_abs": 0.0,
    },
)


def _covered_layers(config) -> list[int]:
    """Every layer: the dense ones below ``first_k_dense_replace``, then the MoE ones."""
    return list(range(config.num_hidden_layers))


def _deadline(key, deadline_s: float, longest_s: int) -> float:
    """A step's first launch waits up to half the watchdog, at most ``longest_s``."""
    from sglang.srt.runtime_context import get_device

    if not key.tokens:
        return deadline_s
    return min(max(deadline_s, 0.5 * get_device().watchdog_timeout), longest_s)


def _quant_reason(quant: dict) -> Optional[str]:
    """Why the checkpoint's quantization is not one the kernels run, or None: the FP8
    block-128 checkpoint, or the MXFP4 one (static FP4 weights, dynamic FP4
    activations, an E8M0 a 32 values). Each layer's tensors are checked as loaded."""
    method = quant.get("quant_method")
    if method == "fp8" and list(quant.get("weight_block_size") or ()) == [128, 128]:
        return None
    if method == "quark":
        g = quant.get("global_quant_config") or {}

        def mx(spec: dict, dynamic: bool) -> bool:
            return (
                spec.get("dtype") == "fp4"
                and spec.get("qscheme") == "per_group"
                and spec.get("group_size") == 32
                and spec.get("scale_format", "e8m0") == "e8m0"
                and bool(spec.get("is_dynamic")) == dynamic
            )

        if mx(g.get("weight") or {}, False) and mx(g.get("input_tensors") or {}, True):
            return None
        return (
            "needs the MXFP4 checkpoint (E2M1 a 32 with an E8M0, dynamic "
            f"MXFP4 activations), got weight {g.get('weight')!r} input "
            f"{g.get('input_tensors')!r}"
        )
    return (
        "needs the FP8 block-128 or the MXFP4 checkpoint, got "
        f"{method!r} {quant.get('weight_block_size')!r}"
    )


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    reasons = [
        f"needs GLM-5.3's {key} = {want!r}, got {getattr(hf_config, key, None)!r}"
        for key, want in HF_CONFIG.items()
        if getattr(hf_config, key, None) != want
    ]
    if getattr(hf_config, "moe_layer_freq", 1) != 1:
        reasons.append("needs every layer after the dense ones to be MoE")
    # SGLang scales the softmax by YaRN's mscale; the kernel's scale is fixed
    rope = (
        getattr(hf_config, "rope_parameters", None)
        or getattr(hf_config, "rope_scaling", None)
        or {}
    )
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        reasons.append(f"RoPE {rope_type!r}: the kernel's softmax scale is unscaled")
    if cfg.page_size not in (None, PAGE_SIZE):
        reasons.append(f"--page-size {cfg.page_size}: the DSA caches need {PAGE_SIZE}")
    # a verify row sees the keys up to its own position: one draft chain per request
    if cfg.speculative_algorithm is not None and (
        cfg.speculative_eagle_topk != 1
        or cfg.speculative_num_draft_tokens != cfg.speculative_num_steps + 1
    ):
        reasons.append("MTP verifies one draft chain: topk 1, draft tokens = steps + 1")
    if (
        cfg.speculative_algorithm is not None
        and cfg.tp_size == 2
        and (cfg.speculative_num_draft_tokens or 0) > TP2_DEFAULT_DRAFT_TOKENS
        and cfg.speculative_num_draft_tokens != TP2_WIDE_DRAFT_TOKENS
    ):
        reasons.append(
            "TP2 MTP supports up to 4 draft tokens, or exactly 6 with A4W4 dense layers and experts"
        )
    # HiCache keeps SGLang's device DSA pool and loads a layer before its getters
    # return; the other offloads are untested
    if cfg.enable_lmcache or cfg.enable_flexkv or cfg.disaggregation_decode_enable_offload_kvcache:  # fmt: skip
        reasons.append("KV offload other than HiCache")
    why = _quant_reason(getattr(hf_config, "quantization_config", None) or {})
    if why is not None:
        reasons.append(why)
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons


def _where(ids: list) -> str:
    return f"layer {ids[0]}" if len(ids) == 1 else f"{len(ids)} layers from {ids[0]}"


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.glm53.gfx950.weights import (
        dense_reason,
        embedding,
        experts_reason,
        head_weights,
        is_dense,
        unshuffled_projections,
    )

    p = get_parallel()
    reasons = []
    covered = _covered_layers(hf_config)
    row_major, unrotated = {}, []
    for i in covered:
        layer = model.model.layers[i]
        if is_dense(layer):
            why = dense_reason(layer, p.tp_size)
        else:
            why = experts_reason(layer.mlp)
        if why is not None:
            reasons.append(f"layer {i}: {why}")
        for name in unshuffled_projections(layer):
            row_major.setdefault(name, []).append(i)
        indexer = layer.self_attn.indexer
        if indexer is not None and not indexer.use_gfx950_fused_indexer:
            unrotated.append(i)
    reasons += [
        f"{name} of {_where(ids)}: needs AITER's (16, 16) FP8 layout, which SGLang "
        "applies for its AITER block-FP8 GEMM"
        for name, ids in row_major.items()
    ]
    if unrotated:
        reasons.append(
            f"the indexer of {_where(unrotated)}: needs SGLang's gfx950 fused DSA "
            "indexer, which caches rotated index keys"
        )
    if model.model.layers[covered[0]].self_attn.indexer is None:
        reasons.append(f"layer {covered[0]} reuses a top-k no layer computed")
    lp = model.logits_processor
    if (
        not lp.do_tensor_parallel_all_gather
        or lp.do_tensor_parallel_all_gather_dp_attn
        or lp.use_attn_tp_group
    ):
        reasons.append(
            "the tail all-gathers the logits over the TP group, as the logits "
            "processor does without DP attention or a DP LM head"
        )
    if lp.use_fp32_lm_head or lp.use_fp32_lm_head_output:
        reasons.append("the tail runs the LM head in bf16, not f32")
    for name, value in (
        ("logit_scale", lp.logit_scale),
        ("final_logit_softcapping", lp.final_logit_softcapping),
    ):
        if value:
            reasons.append(f"the tail does not apply the logits processor's {name}")
    for name, weights in (("LM head", head_weights), ("embedding", embedding)):
        try:
            weights(model, p.tp_size, p.tp_rank)
        except ValueError as e:
            reasons.append(f"{name}: {e}")
    return reasons


class _Layer:
    """One covered layer: its module, weights and per-width ops; its caches bind at
    its first launch and rebind if they move."""

    def __init__(self, i: int, module, weights):
        self.i, self.module, self.w = i, module, weights
        self.ops: dict = {}  # width -> Glm53LayerOp
        self.caches = None  # Glm53Caches


class _Built:
    """One rank's monokernels: the runtimes per (width, kind), each covered layer's
    ops, the tail's op per width, the step's rows per width, and the forward."""

    def __init__(
        self,
        lm,
        layers: dict,
        runtimes: dict,
        heads: dict,
        cos,
        sin,
        device,
        context_len,
        epochs=None,
    ):
        from sgl_amd_mono.glm53.gfx950.runner import Glm53Step

        self.lm, self.model = lm, lm.model
        self._layers, self.runtimes, self.heads = layers, runtimes, heads
        # per width, the guard blocks of its runtimes: a step advances them at once
        self.epochs = epochs
        self.max_position = context_len - 1
        # the launch widths built, and the rows a step runs on them at most
        self.widths = tuple(sorted({w for w, _ in runtimes}))
        self.max_rows = self.widths[-1]
        self.check_layers = os.environ.get("SGLANG_AMD_MONO_CHECK") == "1"
        self.cos, self.sin = cos, sin
        self.steps, self.ids = {}, {}
        i32, i64 = torch.int32, torch.int64
        for w in {w for w, _ in runtimes}:
            self.steps[w] = Glm53Step(
                positions=torch.zeros(w, dtype=i64, device=device),
                slots=torch.full((w,), -1, dtype=i64, device=device),
                indptr=torch.zeros(w + 1, dtype=i32, device=device),
                req_ids=torch.zeros(w, dtype=i32, device=device),
                page_table=torch.zeros(w, 1, dtype=i32, device=device),
                # the last entry takes the copies of a row's unused keys
                topk=torch.zeros(w * TOPK + 1, dtype=i32, device=device),
            )
            # layer 0's input: the step's token ids, -1 for a pad row
            self.ids[w] = torch.full((w,), -1, dtype=i32, device=device)
        # the logits processor returns the tail's logits on a routed step
        lp = lm.logits_processor
        self._own_logits, self._logits = lp._get_logits, None
        lp._get_logits = self._get_logits

    def _get_logits(self, hidden_states, lm_head, logits_metadata, *args, **kwargs):
        """The logits processor's logits: the tail's on a routed step (f32 [rows,
        vocab], as SGLang's LM head, all-gather and logits buffer leave them), else
        its own."""
        if self._logits is None:
            return self._own_logits(
                hidden_states, lm_head, logits_metadata, *args, **kwargs
            )
        return self._logits[: hidden_states.shape[0]]

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        """``DeepseekV2ForCausalLM.forward`` for a routed decode or verify step."""
        lm = self.lm
        if input_embeds is not None or plan.key.rows > self.max_rows:
            return type(lm).forward(
                lm, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            normed, self._logits = self._backbone(
                plan, input_ids, positions, forward_batch
            )
        try:
            # the logits processor stores the final norm's rows as SGLang's forward
            # hands them over
            return lm.logits_processor(
                input_ids, normed, lm.lm_head, forward_batch, None
            )
        finally:
            self._logits = None

    def _backbone(self, plan, input_ids, positions, forward_batch):
        """``DeepseekV2Model.forward`` with every layer a launch, layer 0 from the
        tokens, then the tail: the final norm's rows and the gathered logits."""
        from sglang.srt.layers.layer_boundary.residual.batch import clear, start

        start(forward_batch)
        S = plan.key.rows
        W = _width(S, self.widths)
        step = self._step(plan, input_ids, positions, forward_batch, S, W)
        h = self.ids[W]
        for i in sorted(self._layers):
            h = self._layer(
                self._layers[i], plan, input_ids, positions, h, forward_batch, step
            )
        logits, normed = self.heads[W].launch(h)
        if self.check_layers and not torch.cuda.is_current_stream_capturing():
            from sgl_amd_mono.glm53 import check

            check.tail(self.lm, h[:S], logits[:S], normed[:S])
        self.epochs[W].advance()
        clear(forward_batch)
        return normed[:S], logits

    def _layer(self, L: _Layer, plan, input_ids, positions, h, forward_batch, step):
        """The previous launch's output (layer 0: the token ids) in; the launch's
        output out."""
        S = plan.key.rows
        W = _width(S, self.widths)
        self._bind(L, kv_dtype=L.ops[W].rt.kv_dtype)
        checking = self.check_layers and not torch.cuda.is_current_stream_capturing()
        if checking:
            from sgl_amd_mono.glm53 import check

            x = self.model.embed_tokens(input_ids[:S]) if L.i == 0 else h[:S].clone()
            prev = None if L.w.index is not None else plan.state.get("ref_topk")
            ref = check.reference(L, positions, x, forward_batch, S, prev)
            if ref["topk"] is not None:
                plan.state["ref_topk"] = ref["topk"]
        out = L.ops[W].launch(h, L.caches, self.cos, self.sin, step)
        if checking:
            rt = L.ops[W].rt
            scores = check.launch_scores(rt, S) if L.w.index is not None else None
            check.compare(
                L, ref, out[:S], positions, forward_batch, S, step=step, scores=scores
            )
            if L.w.dense:
                check.dense(L, L.ops[W], ref, out[:S], S)
        return out

    @staticmethod
    def _bind(L: _Layer, kv_dtype: torch.dtype) -> None:
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        from sgl_amd_mono.glm53.gfx950.runner import (
            INDEX_PAGE_TOKENS,
            KV_ROW,
            Glm53Caches,
        )

        pool = get_token_to_kv_pool()
        # every launch: the getter waits for HiCache's H2D load of the layer
        kv = pool.get_key_buffer(L.i)
        # a layer that reuses the previous top-k keeps no index cache
        idx = pool.get_index_k_with_scale_buffer(L.i) if L.w.index is not None else None
        if (
            L.caches is not None
            and L.caches.kv.data_ptr() == kv.data_ptr()
            and (idx is None or L.caches.idx.data_ptr() == idx.data_ptr())
        ):
            return
        # an E4M3 row is SGLang's HIP DSA layout: 576 values, no block scales
        if kv.dtype != kv_dtype or kv.shape[-1] != KV_ROW or not kv.is_contiguous():
            raise RuntimeError(
                f"GLM-5.3 monokernel: layer {L.i}: MLA cache {kv.dtype} "
                f"{tuple(kv.shape)}; needs contiguous {kv_dtype} [slots, 1, {KV_ROW}]"
            )
        if idx is not None and (idx.dtype != torch.uint8 or not idx.is_contiguous()):
            raise RuntimeError(
                f"GLM-5.3 monokernel: layer {L.i}: index cache {idx.dtype} "
                f"{tuple(idx.shape)}; needs contiguous uint8"
            )
        L.caches = Glm53Caches(
            kv=kv.view(kv.shape[0], KV_ROW),
            idx=None if idx is None else idx.view(idx.shape[0], INDEX_PAGE_TOKENS, -1),
        )

    def _step(self, plan, input_ids, positions, forward_batch, S: int, W: int):
        """The step's rows for every launch (``Glm53Step``) and layer 0's token ids:
        built once a step (one launch, ``tables.step_rows``), in the graph when
        captured. A row sees keys 0 ..= its position (in TARGET_VERIFY seq_lens holds
        each request's prefix, not each row's keys); verify rows past the context are
        lookahead the scheduler discards, and the rotary table and the indexer's
        score rows end at the context."""
        if "step" not in plan.state:
            from sglang.srt.model_executor.forward_context import get_attn_backend

            from sgl_amd_mono.glm53 import tables

            st = self.steps[W]
            tables.step_rows(
                st,
                forward_batch.out_cache_loc,
                positions,
                S,
                self.max_position,
                ids_in=input_ids,
                ids=self.ids[W],
            )
            # the DSA backend repeats a verify request's page-table row for each row
            md = get_attn_backend().forward_metadata
            plan.state["step"] = msgspec.structs.replace(
                st, page_table=md.real_page_table[:S]
            )
        return plan.state["step"]


def _build(model, hf_config, ctx) -> _Built:
    from sglang.srt.runtime_context import (
        get_model,
        get_parallel,
        get_spec,
        process_model_config,
    )

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.glm53.gfx950.layout import INDEX_KEYS_PER_TASK
    from sgl_amd_mono.glm53.gfx950.runner import (
        Glm53Build,
        Glm53Epochs,
        Glm53HeadOp,
        Glm53LayerOp,
        Glm53Runtime,
    )
    from sgl_amd_mono.glm53.gfx950.weights import (
        embedding,
        head_weights,
        layer_weights,
        rope_tables,
    )

    p = get_parallel()
    tp, rank = p.tp_size, p.tp_rank
    device = model.model.layers[0].input_layernorm.weight.device
    copies = ctx.copies
    covered = _covered_layers(hf_config)
    layers = {
        i: _Layer(
            i,
            model.model.layers[i],
            layer_weights(model.model.layers[i], i, tp, copies),
        )
        for i in covered
    }
    emb = embedding(model, tp, rank)
    vocab_rows = emb.shape[0]
    head = head_weights(model, tp, rank)
    if head.w_head.shape[0] != vocab_rows:
        raise ValueError("GLM-5.3 monokernel: the LM head and embedding shards differ")
    # layer 0 reads its embedding rows where a layer reads its router
    layers[0].w = msgspec.structs.replace(layers[0].w, w_r=emb)
    cos, sin = rope_tables([model.model.layers[i] for i in covered], copies)
    shuffled = {L.w.shuffled for L in layers.values()}
    if len(shuffled) != 1:
        raise ValueError("GLM-5.3 monokernel: the layers' FP8 layouts differ")
    fp8_shuffled = shuffled.pop()
    # Each kind's runtime takes its own layers' form, so the dense layers and the
    # MoE ones need not agree: GLM-5.2's MXFP4 checkpoint keeps its dense MLPs in
    # bf16 (copied as block FP8) next to MXFP4 experts. A dense MLP that is itself
    # MXFP4 is the MXFP4 checkpoint's, whose rows run MXFP4 too.
    dense_mxfp4 = any(L.w.mxfp4 for L in layers.values() if L.w.dense)
    native_fp4 = not dense_mxfp4 and any(
        L.w.mxfp4 for L in layers.values() if not L.w.dense
    )
    a4w4, draft_tokens = False, 0
    if tp == 2:
        spec_args = get_spec()
        if spec_args.speculative_algorithm == "EAGLE":
            draft_tokens = spec_args.speculative_num_draft_tokens or 0
        a4w4 = dense_mxfp4 and all(L.w.mxfp4 for L in layers.values())
        if draft_tokens == TP2_WIDE_DRAFT_TOKENS and not a4w4:
            raise ValueError(
                "GLM-5.3 monokernel: TP2 MTP6 needs A4W4 dense layers and experts"
            )
    dense = {L.w.dense for L in layers.values() if L.w.dense}
    if len(dense) > 1 or not layers[0].w.dense or layers[0].w.index is None:
        raise ValueError(
            "GLM-5.3 monokernel: needs layer 0 a dense indexer layer, every dense MLP "
            "in one slicing"
        )
    # layer 0 (from the tokens) has its own runtime; the other dense layers share one
    kinds = {
        "embed": [0],
        "dense": [i for i in covered if i and layers[i].w.dense],
        "index": [
            i
            for i in covered
            if not layers[i].w.dense and layers[i].w.index is not None
        ],
        "shared": [i for i in covered if layers[i].w.index is None],
    }
    if any(layers[i].w.index is None for i in kinds["dense"]):
        raise ValueError(
            "GLM-5.3 monokernel: needs the dense layers to run the indexer"
        )
    fault_site, fault_after = guard.fault_injection(rank) or (0, 0)
    kv_fp8 = get_model().kv_cache_dtype == "fp8_e4m3"
    context_len = process_model_config().context_len
    # the copied table is SGLang's at build; a longer served context reads past it
    if cos.shape[0] < context_len:
        raise ValueError(
            f"GLM-5.3 monokernel: the rotary table holds {cos.shape[0]} positions, "
            f"the server's context is {context_len}"
        )
    # the keys an indexer row scores at most: the served context's, in whole tasks
    tasks = -(-context_len // INDEX_KEYS_PER_TASK)
    max_seq = tasks * INDEX_KEYS_PER_TASK
    allowed = tp_widths(tp, native_fp4, a4w4=a4w4, draft_tokens=draft_tokens)
    cap = max(allowed)
    widths = sorted({_width(r, allowed) for r in ctx.widths if r <= cap})
    if not widths:
        raise ValueError(
            f"GLM-5.3 monokernel: TP{p.tp_size} runs at most {cap} rows on the "
            f"kernels, and this server's decode graphs route {sorted(ctx.widths)}"
        )
    runtimes, heads = {}, {}
    epochs = {w: Glm53Epochs(len(kinds) + 1, device) for w in widths}

    def runtime(key):
        rt = Glm53Runtime(key, rank, p.tp_group.cpu_group, device, epochs[key.rows])
        # at most the guard's longest deadline, in whole seconds
        rt.set_deadline(
            _deadline(key, ctx.deadline_s, guard.MAX_DEADLINE_TICKS // guard.CLOCK_HZ)
        )
        return rt

    # each runtime's peer handshake is collective: every rank builds them in one order
    for w in widths:
        for kind, ids in kinds.items():
            if not ids:
                continue
            indexer = layers[ids[0]].w.index is not None
            key = Glm53Build(
                rows=w,
                tp=tp,
                launches_per_step=len(ids),
                with_indexer=indexer,
                # an unpaged launch keeps index_max_seq words in LDS
                index_max_seq=max_seq if indexer else 0,
                fp8_shuffled=fp8_shuffled,
                kv_fp8=kv_fp8,
                fault_site=fault_site,
                fault_after=fault_after,
                dense=layers[ids[0]].w.dense,
                tokens=kind == "embed",
                vocab_rows=vocab_rows if kind == "embed" else 0,
                mxfp4=layers[ids[0]].w.mxfp4,
                # MXFP4 experts on MXFP8 rows (ATOM's layout, the FP4 MFMA): at 6
                # rows and 64K keys 69 us a shared layer, the bf16 rows' dequant
                # path 106 us. The MXFP4 checkpoint's own MLPs run MXFP4 rows.
                native_fp4=native_fp4 and layers[ids[0]].w.mxfp4,
            )
            rt = runtime(key)
            runtimes[w, kind] = rt
            for n, i in enumerate(ids):
                layers[i].ops[w] = Glm53LayerOp(rt, layers[i].w, n)
        key = Glm53Build(
            rows=w,
            tp=tp,
            launches_per_step=1,
            with_indexer=False,
            index_max_seq=0,
            fp8_shuffled=fp8_shuffled,
            fault_site=fault_site,
            fault_after=fault_after,
            head=True,
            vocab_rows=vocab_rows,
        )
        runtimes[w, "head"] = rt = runtime(key)
        heads[w] = Glm53HeadOp(rt, head)
    # Every rank builds every width. FlyDSL's disk cache hands a rank the kernels
    # another rank built (a lock per kernel), so each rank starts at its own share.
    start = len(widths) * rank // tp
    for w in widths[start:] + widths[:start]:
        for (rw, _), rt in runtimes.items():
            if rw == w:
                rt.precompile()
    # SGLang's startup lines list every routed row count (the spec's widths are not
    # per TP size): say which ones this TP size's launches take
    fallback = sorted(r for r in ctx.widths if r > cap)
    logger.info(
        "monokernel %s: TP%d builds the launches at widths %s; steps of up to %d "
        "rows run them%s",
        SPEC.name,
        p.tp_size,
        widths,
        cap,
        f", and the routed steps of {fallback} rows run SGLang's forward"
        if fallback
        else "",
    )
    return _Built(
        model,
        layers,
        runtimes,
        heads,
        cos,
        sin,
        device,
        context_len=context_len,
        epochs=epochs,
    )


SPEC = MonoSpec(
    name="glm53_hip",
    devices={
        "gfx950": DeviceLimits(widths=ROWS, tp_sizes=TP_SIZES, resident_blocks=BLOCKS)
    },
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.KV_OFFLOAD}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"dsa"}),
        server_args={
            "kv_cache_dtype": frozenset({"auto", "bfloat16", "fp8_e4m3"}),
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            # MTP: the NextN draft's verify steps (NEXTN resolves to EAGLE)
            "speculative_algorithm": frozenset({None, "EAGLE"}),
            # HiSparse maps the logical KV slots to device rows; the kernels write raw slots
            "enable_hisparse": frozenset({False}),
            # the launches record no expert distribution (SGLang's forward sets it per layer)
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        env={
            # layer 3 reads layer 2's top-k as KV slots; unfused top-k hands out positions
            "SGLANG_DSA_FUSE_TOPK": True,
            # benchmark routing overrides: the kernels route with the model's own router
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
)
