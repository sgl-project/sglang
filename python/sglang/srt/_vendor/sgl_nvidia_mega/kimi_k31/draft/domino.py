# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""K3.1 DFlash2 Domino draft (the v2 corrector draft) layers on the megakernel chain.

The draft graph's forward of a TARGET_VERIFY batch of B requests x block rows (B1..8,
any block size, any TP the kernels serve) runs ``DraftLayerChain`` (sm103/draft/
layers.py) in place of SGLang's decoder layers: the conv projections and convs, the
o-projection and down projection with their all-reduce, residual add and RMSNorm, and
gate_up, as one PDL chain. The attention sublayer runs fused_a, the query (q_a norm,
Q_B, W_UK, RoPE, FP8) with the block rows' KV insert, and W_UV on MK blocks
(attention.DraftAttention) when the draft's window attention is rank-local (no DCP, or
an SGLang that runs it rank-local over a replicated pool under DCP); its core stays
SGLang's rank-local sliding-window MLA over the draft cache. Under DCP-sharded draft KV,
or a pool that is not plain FP8 MLA, the chain runs SGLang's whole MLA sublayer as its
attention (logged once with the reason). The corrector head and rollout after the layers are
the K3.1 DFlash runtime's (kimi_k31/dflash/), unchanged.

Every other draft forward (prefill, other widths, eager batches past the graphs) runs
SGLang's. The draft's aux append and head stay where the runtime puts them: this build
offers the runtime no aux and no head (it is not one of ``DRAFT_CHAINS``).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

try:
    from sglang.kernels.plugin_kernels.nvidia.spec import (
        Feature,
        MegakernelSpec,
        Numerics,
        NumericsKind,
        Requirements,
        Step,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.megakernels.spec import (
        Feature,
        MegakernelSpec,
        Numerics,
        NumericsKind,
        Requirements,
        Step,
    )

from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31 import spec as target

# The SGLang names this module reads, by file under the sglang package; test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": (
        "Feature",
        "MegakernelSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "Step",
    ),
    "srt/distributed/parallel_state.py": (
        "get_tp_group",
        "rank_in_group",
        "device_group",
    ),
    "srt/layers/communication/k3_ar_fusion.py": ("_BUFS",),
    "srt/layers/layer_boundary/__init__.py": ("AttentionInputs", "get_attn_tp_context"),
    "srt/models/deepseek_common/attention_forward_methods/__init__.py": (
        "AttnForwardMethod",
    ),
    "srt/utils/common.py": ("BumpAllocator",),
    "srt/layers/logits_processor.py": ("LogitsProcessorOutput",),
    "srt/layers/layernorm.py": ("variance_epsilon",),
    "srt/models/dflash.py": (
        "attention_conv",
        "mlp_conv",
        "kernel_projection",
        "base_kernel",
        "taps",
        "group_size",
        "input_layernorm",
        "post_attention_layernorm",
        "gate_up_proj",
        "down_proj",
        "norm",
        "draft_config",
    ),
    # the MK attention: the draft's KV pool, its rank-local window core
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/flashinfer_mla_backend.py": ("token_to_kv_pool",),
    "srt/layers/attention/trtllm_mla_backend.py": (
        "prebuilt_fp8_query",
        "forward_window_latent",
    ),
    "srt/layers/rotary_embedding/base.py": ("cos_sin_cache",),
    "srt/mem_cache/memory_pool.py": (
        "MLATokenToKVPool",
        "kv_buffer",
        "start_layer",
        "dsa_kv_cache_store_fp8",
        "dcp_replicated",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/model_executor/forward_batch_info.py": ("out_cache_loc",),
    "srt/models/deepseek_v2.py": (
        "attn_mqa",
        "rotary_emb",
        "forward_prepare",
        "forward_core",
        "fused_qkv_a_proj_with_mqa",
        "q_a_layernorm",
        "q_b_proj",
        "kv_a_layernorm",
        "kv_b_proj",
        "o_proj",
        "prepare_qkv_latent",
    ),
}

logger = logging.getLogger(__name__)

MAX_REQUESTS = 8  # B1..8 (the target's verify coverage)
# The widest draft batch (rows) the chain serves, per TP; wider draft graphs keep SGLang's
# layers. The chain's hops run one producer pass per 8-token tile and a 7-CTA consumer
# cluster per row, so they grow with rows faster than SGLang's GEMM + two-shot all-reduce.
# GB300 TP8/DCP8 (~100k context, golden AL, same-node step p50 vs SGLang's layers over the
# window ring): 40 rows (K4 x 8) -0.44..-0.62 ms; 64 rows (K7 x 8) +0.05..+0.63 ms (three
# pairs); 32 rows: draft graph -280 us (nsys). 48 and 56 rows were not measured.
MAX_CHAIN_ROWS = {8: 40}
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        # the draft's final hidden against an FP32 evaluation of the same layers (the
        # yardstick SGLang's BF16 path is measured against too): the side-1 conv on each
        # rank's partial before the all-reduce (SGLang: after it), the all-reduce's FP32
        # rank-order sum, the fast-math silu and the consumers' BF16 rounding points.
        # Held by test/kernels/test_kimi_k31_domino_draft_layers.py.
        "draft_hidden.rel": 2**-5,
    },
)
# Test hook (tests only, never set in serving): every draft forward the chain serves
# also runs SGLang's layers on the same inputs first (inside the captured graphs too) and
# accumulates the chain's error against them per width; TP rank 0 logs the window deltas.
PARITY_ENV = "SGLANG_NVIDIA_MEGAKERNEL_DRAFT_LAYERS_PARITY"
# Test hook (tests only): keep SGLang's whole MLA sublayer as the chain's attention, to
# measure the layer chain's own error under PARITY_ENV.
ATTENTION_HOOK_ENV = "SGLANG_NVIDIA_MEGAKERNEL_DRAFT_ATTENTION_HOOK"
PARITY_LOG_S = 30.0
# A/B switch (to be removed before merge): 0 keeps the attention module's window core
# (its LSE, zero-key fixup and latent copy) instead of the backend's in-place call.
WINDOW_LATENT_ENV = "SGLANG_NVIDIA_MEGAKERNEL_DRAFT_WINDOW_LATENT"
WINDOW_LATENT = os.environ.get(WINDOW_LATENT_ENV, "1") != "0"


class _NoOproj(torch.nn.Module):
    """Stands in for the attention's o_proj during the hook: the chain's hop does o_proj + all-reduce."""

    def forward(self, x):
        return x, None


def chain_widths(widths, block, max_requests=MAX_REQUESTS, tp=None, heads=None):
    """The batch widths (rows) the chain builds: ``widths`` rows of whole blocks of up to
    ``max_requests`` requests, within the mailbox cap and the TP's measured row cap.
    With ``heads`` (draft attention heads per rank), also at least the rows the draft's
    tiled MLA query kernel serves (DraftMlaQuery: TILED_FROM[heads]; 6 rows at TP16's 6
    heads, so K4's 5-row block at B=1 keeps SGLang's layers, as rows beyond the cap do)."""
    from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.sm103.draft.layers import MAX_ROWS
    from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.sm103.k3.mla.query import (
        TILED_FROM,
    )

    cap = min(MAX_ROWS, MAX_CHAIN_ROWS.get(tp, MAX_ROWS))
    floor = TILED_FROM.get(heads, 0) if heads is not None else 0
    return tuple(
        rows
        for rows in widths
        if rows % block == 0
        and rows // block <= max_requests
        and floor <= rows <= cap
    )


def refusal_reasons(model, block) -> list[str]:
    """Why the loaded draft cannot run on the chain (empty: it can). The block is the
    server's draft tokens per request, which the worker sets on the convs only after the
    build (``set_block_size``), so the convs' own block is not checked."""
    from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.sm103.draft.kernels import GROUP, HIDDEN, TAPS

    reasons = []
    config = getattr(model, "draft_config", None)
    if config is None or not getattr(config, "is_mla", False):
        reasons.append("the draft attention is not MLA")
    layers = list(getattr(model, "layers", ()))
    if not layers:
        reasons.append("no draft layers")
    for i, layer in enumerate(layers):
        convs = (
            getattr(layer, "attention_conv", None),
            getattr(layer, "mlp_conv", None),
        )
        if any(conv is None for conv in convs):
            reasons.append(f"layer {i} has no grouped conv")
            continue
        for conv in convs:
            if (conv.taps, conv.group_size) != (TAPS, GROUP):
                reasons.append(
                    f"layer {i} conv taps/group {conv.taps}/{conv.group_size}, the chain "
                    f"serves {TAPS}/{GROUP}"
                )
        if int(layer.input_layernorm.weight.shape[0]) != HIDDEN:
            reasons.append(
                f"hidden {layer.input_layernorm.weight.shape[0]} != {HIDDEN}"
            )
        attn = layer.self_attn
        if getattr(attn, "q_lora_rank", None) is None:
            reasons.append(f"layer {i} has no q_lora path")
        if layer.mlp.gate_up_proj.weight.dtype != torch.bfloat16:
            reasons.append(f"layer {i} MLP is not BF16")
        if attn.o_proj.weight.shape[1] % 128:
            reasons.append(f"layer {i} o_proj K {attn.o_proj.weight.shape[1]}")
    eps = {float(l.input_layernorm.variance_epsilon) for l in layers}  # noqa: E741
    eps |= {float(l.post_attention_layernorm.variance_epsilon) for l in layers}  # noqa: E741
    if layers:
        eps.add(float(model.norm.variance_epsilon))
    if len(eps) > 1:
        reasons.append(f"the draft norms' eps differ: {sorted(eps)}")
    return sorted(set(reasons))


class DominoDraftLayers:
    """The draft spec's built object: ``DraftLayerChain`` over the loaded draft's per-rank
    weights."""

    widths: tuple[int, ...] = ()
    # What the DFlash runtime's phase line names (it runs no head or aux of its own).
    draft_layers_on_chain = "domino layer chain"
    draft_sampler = None
    speculative_runtime_hooks = None
    draft_loop = draft_extend = begin_draft_round = graph_variants = None
    draft_aux_rows: tuple[int, ...] = ()
    draft_head_requests: tuple[int, ...] = ()
    draft_head_sampling = False

    def __init__(self, model, hf_config, ctx):
        from sglang.srt.distributed.parallel_state import get_tp_group

        from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.sm103.draft.chain import DEADLINE_NS
        from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.sm103.draft.layers import (
            DraftLayerChain,
            LayerComm,
            LayerShapes,
        )
        from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.verify_executor import INSTANCES

        group = get_tp_group()
        self.model = model
        block = int(ctx.tokens_per_request)
        widths = chain_widths(
            tuple(ctx.widths),
            block,
            tp=group.world_size,
            heads=int(model.layers[0].self_attn.o_proj.weight.shape[1]) // 128,
        )
        self.block, self._layers = block, len(model.layers)
        self.device = device = model.norm.weight.device
        reasons = refusal_reasons(model, block)
        # rank-uniform: every rank loaded the same draft config (only shards differ)
        if reasons or not widths:
            # The whole setup is refused at build, on every rank, with every reason.
            why = (
                "; ".join(reasons) or f"no width of whole blocks in {list(ctx.widths)}"
            )
            raise RuntimeError(f"DFlash2 Domino draft layers on the MK chain: {why}")
        first = model.layers[0]
        shapes = LayerShapes(
            tp=group.world_size,
            rank=group.rank_in_group,
            block=block,
            widths=widths,
            heads=int(first.self_attn.o_proj.weight.shape[1]) // 128,
            inter=int(first.mlp.down_proj.weight.shape[1]),
            eps=float(first.input_layernorm.variance_epsilon),
        )
        # Serving replays parity 0 every round: one parity, the widest batch's rows.
        comm = LayerComm(
            group.device_group,
            device,
            shapes.tp,
            shapes.rank,
            layers=self._layers,
            rows=max(widths),
            parities=1,
        )
        targets = (*INSTANCES, self._ar_fusion_buffers()) if INSTANCES else ()
        self.chain = DraftLayerChain(
            shapes,
            [self._layer_weights(layer) for layer in model.layers],
            model.norm.weight,
            comm,
            targets=targets,
            deadline_ns=DEADLINE_NS,
        )
        self.outs = {
            rows: torch.empty(
                rows, model.norm.weight.shape[0], dtype=torch.bfloat16, device=device
            )
            for rows in widths
        }
        self.widths = widths
        self.draft_layers_on_chain = f"domino layer chain at rows {list(widths)}"
        self._stream: Optional[int] = None
        # The attention, decided at the first draft forward (_decide): None = undecided.
        self._serve = None
        self._core_logged: set = set()
        self._tp_rank = group.rank_in_group
        self._cos_sin = first.self_attn.rotary_emb.cos_sin_cache
        self._parity = os.environ.get(PARITY_ENV, "0") == "1"
        if self._parity:
            self._start_parity(group.rank_in_group)
        if group.rank_in_group == 0:
            logger.info(
                "NVIDIA megakernel: DFlash2 Domino draft layers on the MK chain "
                "(%d layers, TP%d, block %d, rows %s; the attention's MK blocks are "
                "decided at the first forward, from the draft KV pool)",
                self._layers,
                shapes.tp,
                block,
                list(widths),
            )

    @staticmethod
    def _ar_fusion_buffers():
        from sglang.srt.layers.communication.k3_ar_fusion import _BUFS

        return list(_BUFS)

    @staticmethod
    def _layer_weights(layer):
        from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.sm103.draft.chain import DraftLayerWeights

        attn = layer.self_attn
        return DraftLayerWeights(
            input_norm=layer.input_layernorm.weight,
            attn_conv_proj=layer.attention_conv.kernel_projection.weight,
            attn_conv_base=layer.attention_conv.base_kernel,
            fused_a=attn.fused_qkv_a_proj_with_mqa.weight,
            q_a_norm=attn.q_a_layernorm.weight,
            q_b=attn.q_b_proj.weight,
            kv_a_norm=attn.kv_a_layernorm.weight,
            kv_b=attn.kv_b_proj.weight,
            o_proj=attn.o_proj.weight,
            post_norm=layer.post_attention_layernorm.weight,
            mlp_conv_proj=layer.mlp_conv.kernel_projection.weight,
            mlp_conv_base=layer.mlp_conv.base_kernel,
            gate_up=layer.mlp.gate_up_proj.weight,
            down=layer.mlp.down_proj.weight,
        )

    def summary(self) -> str:
        return (
            f"DFlash2 Domino draft: {self._layers} layers on the MK chain at rows "
            f"{list(self.widths)}"
        )

    def plan(self, input_ids, forward_batch, *args, **kwargs):
        if self.chain is None or not forward_batch.forward_mode.is_target_verify():
            return None
        rows = int(input_ids.shape[0])
        if rows not in self.widths:
            return None
        if self._serve is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("draft MK: the first draft forward is a capture")
            self._serve = self._decide()
        return Step(mode="target_verify", rows=rows)

    def _attention(self, positions, forward_batch):
        """The chain's hook: SGLang's MLA sublayer of layer i on the conv-prepared
        input, up to W_UV (its o_proj stands aside; the chain's hop runs it)."""
        from sglang.srt.layers.layer_boundary import (
            AttentionInputs,
            get_attn_tp_context,
        )
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            AttnForwardMethod,
        )
        from sglang.srt.utils import BumpAllocator

        def attn(i, x):
            module = self.model.layers[i].self_attn
            context = get_attn_tp_context()
            context.set_attn_inputs(
                AttentionInputs(x, forward_batch, module.prepare_qkv_latent)
            )
            o_proj = module.o_proj
            try:
                zero = BumpAllocator(
                    buffer_size=2, dtype=torch.float32, device=x.device
                )
                state = module.forward_prepare(
                    positions=positions,
                    hidden_states=x,
                    forward_batch=forward_batch,
                    zero_allocator=zero,
                )
                if state[1] != AttnForwardMethod.MLA:
                    raise RuntimeError(
                        f"draft MK: the draft attention runs {state[1]}, not MLA"
                    )
                module.o_proj = _NoOproj()
                value = module.forward_core(state)
            finally:
                module.o_proj = o_proj
                context.clear_attn_inputs()
            if isinstance(value, tuple):
                value = value[0]
            return value.contiguous()

        return attn

    def forward(
        self,
        step,
        original,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        *args,
        **kwargs,
    ):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            stream = torch.cuda.current_stream().cuda_stream
            if self._stream is None:
                self._stream = stream
            elif stream != self._stream:
                raise RuntimeError(
                    "draft MK: a draft hop from a second stream (all-reduce program order)"
                )
        rows = int(input_ids.shape[0])
        out = self.outs[rows]
        if input_embeds is None or input_embeds.shape != out.shape:
            raise RuntimeError(
                f"draft MK: input_embeds {None if input_embeds is None else tuple(input_embeds.shape)}"
            )
        reference = None
        if self._parity:
            # SGLang's layers first: they write the same block KV the chain rewrites.
            # Its layer 0 adds into input_embeds in place (the residual aliases it), so
            # both run on a copy taken before.
            x0 = input_embeds.clone()
            reference = original(
                input_ids, positions, forward_batch, input_embeds, *args, **kwargs
            ).hidden_states
            input_embeds = x0
        if self._serve == "hook":
            self.chain.run(
                input_embeds, out, 0, self._attention(positions, forward_batch)
            )
        else:
            self.chain.run(
                input_embeds, out, 0, mla=self._mla_args(positions, forward_batch)
            )
        if reference is not None:
            self._accumulate_parity(reference, out, rows)
        hidden = out if capturing else out.clone()
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)

    # ---- the MK attention

    def _decide(self):
        """How the chain's attention runs, decided once at the first draft forward (an
        eager warm-up: it needs the draft KV pool), rank-uniformly (every rank built the
        same pool), logged once: True runs the MK attention around SGLang's rank-local
        window core; "hook" runs SGLang's whole MLA sublayer (a pool that is not plain
        FP8 MLA, draft KV sharded under DCP, or the test hook)."""
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.runtime_context import get_parallel

        if os.environ.get(ATTENTION_HOOK_ENV, "0") == "1":
            self._log(
                "NVIDIA megakernel: draft MK attention off (%s=1, a test hook)",
                ATTENTION_HOOK_ENV,
            )
            return "hook"
        pool = get_attn_backend().token_to_kv_pool
        parallel = get_parallel()
        plain = (
            type(pool) is MLATokenToKVPool
            and pool.dtype == torch.float8_e4m3fn
            and not pool.dsa_kv_cache_store_fp8
        )
        if not plain:
            reason = f"the draft KV pool is {type(pool).__name__} {pool.dtype}"
        elif int(parallel.attn_dcp_size) > 1 and not (
            pool.dcp_replicated and self._attention_dcp() == 1
        ):
            # Measured (GB300 TP8/DCP8, K4 and K7, b=1-8): the MK attention around
            # SGLang's DCP core (an FP8 query all-gather, the rank-local window core,
            # the all-to-all LSE combine) gained nothing over SGLang's sublayer, whose
            # replicated Q projection needs no query all-gather.
            reason = "the draft's window attention runs under DCP"
        else:
            reason = None
        if reason is not None:
            self._log(
                "NVIDIA megakernel: draft MK attention off (%s): SGLang's MLA sublayer "
                "inside the MK layer chain",
                reason,
            )
            return "hook"
        caches = []
        for layer in self.model.layers:
            cache = pool.kv_buffer[layer.self_attn.attn_mqa.layer_id - pool.start_layer]
            caches.append(
                cache.view(-1, 1, cache.shape[-1]) if cache.dim() == 2 else cache
            )
        self._caches = caches
        self._log(
            "NVIDIA megakernel: draft MK attention on (fused_a, query + KV insert, value "
            "on MK; core = SGLang's rank-local window MLA over %s rows)",
            "replicated or window-ring" if int(parallel.attn_dcp_size) > 1 else "rank-local",
        )
        return True

    def _log(self, *args):
        if self._tp_rank == 0:
            logger.info(*args)

    def _attention_dcp(self) -> int:
        """The DCP width the draft's MLA modules execute (1: rank-local)."""
        return int(getattr(self.model.layers[0].self_attn, "dcp_size", 1))

    def _mla_args(self, positions, forward_batch):
        """The MK attention's arguments: (positions, cos_sin, caches, the block rows'
        KV slots, core)."""
        loc = forward_batch.out_cache_loc.to(torch.int64)
        return (positions, self._cos_sin, self._caches, loc, self._core(forward_batch))

    def _core(self, forward_batch):
        """The attention core on the MK query [rows, heads, 576] FP8 (absorbed, RoPE'd),
        into latent [rows, heads, 512] BF16: SGLang's rank-local sliding-window MLA over
        the draft cache. The backend's ``forward_window_latent`` writes the latent in
        place (the same trtllm-gen decode without the LSE, the zero-key fixup and the
        output copy, which a rank-local window does not need); a backend without it, or
        a call it declines, runs the attention module (the backend takes the prebuilt
        FP8 query) and copies its output."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        window = getattr(get_attn_backend(), "forward_window_latent", None)
        if not WINDOW_LATENT:
            window = None

        def core(i, query, latent):
            attn = self.model.layers[i].self_attn.attn_mqa
            query = query.view(torch.float8_e4m3fn)
            served = window is not None and window(query, attn, forward_batch, latent)
            self._log_core(served)
            if served:
                return
            out = attn(query, None, None, forward_batch, save_kv_cache=False)
            latent.copy_(out.view(latent.shape))

        return core

    def _log_core(self, served: bool) -> None:
        """Logs the window core's path once per path (TP rank 0)."""
        if served in self._core_logged:
            return
        self._core_logged.add(served)
        self._log(
            "NVIDIA megakernel: draft window core %s",
            "in place (backend forward_window_latent: no LSE, fixup or copy)"
            if served
            else "through the attention module (+ latent copy)%s"
            % ("" if WINDOW_LATENT else f" ({WINDOW_LATENT_ENV}=0)"),
        )

    # ---- test hook (PARITY_ENV)

    def _start_parity(self, tp_rank):
        import threading
        import time

        n = len(self.widths)
        self._stats = torch.zeros(n, 4, dtype=torch.float64, device=self.device)
        self._host = torch.zeros(n, 4, dtype=torch.float64).pin_memory()

        def report():
            last = self._host.clone()
            while True:
                time.sleep(PARITY_LOG_S)
                now = self._host.clone()
                for i, rows in enumerate(self.widths):
                    d = now[i] - last[i]
                    if d[3] > 0:
                        logger.info(
                            "draft MK parity rows=%d: %d forwards, rel %.3e, max-row rel "
                            "%.3e (cumulative %d)",
                            rows,
                            int(d[3]),
                            float((d[0] / max(float(d[1]), 1e-30)) ** 0.5),
                            float(now[i, 2]),
                            int(now[i, 3]),
                        )
                last = now

        if tp_rank == 0:
            threading.Thread(target=report, daemon=True, name="draft-mk-parity").start()
        logger.info("draft MK: parity test hook on (%s=1)", PARITY_ENV)

    def _accumulate_parity(self, reference, out, rows):
        """Graph-safe: device ops only, then one async copy into pinned memory."""
        i = self.widths.index(rows)
        ref, got = reference.double(), out.double()
        diff = (got - ref).pow(2)
        row_rel = (diff.sum(-1) / ref.pow(2).sum(-1).clamp_min(1e-30)).sqrt().max()
        self._stats[i, 0] += diff.sum()
        self._stats[i, 1] += ref.pow(2).sum()
        self._stats[i, 2] = torch.maximum(self._stats[i, 2], row_rel)
        self._stats[i, 3] += 1
        self._host.copy_(self._stats, non_blocking=True)


def _build(model, hf_config, ctx) -> DominoDraftLayers:
    return DominoDraftLayers(model, hf_config, ctx)


SPEC = MegakernelSpec(
    name="kimi_k31_dflash2_domino_draft_layers_nvidia",
    # the target's devices: the draft shares its GPUs; the hops' producers serve any TP
    # whose per-rank o_proj / down widths are whole 128-wide K blocks (TP8, TP16)
    requires=Requirements(
        isas=target.SPEC.requires.isas,
        tp_sizes=frozenset({8, 16}),
        decode_graph_backends=frozenset({"full"}),
    ),
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    numerics=NUMERICS,
    max_rows=64,
    build=_build,
    api_version=target.SPEC.api_version,
)
