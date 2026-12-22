# SPDX-License-Identifier: Apache-2.0
"""Muse Spark on gfx950, TLX kernels: the opt-in alternative monokernel spec
(``--enable-amd-monokernel tlx``; the bare flag uses FlyDSL).

The forward follows the FlyDSL spec's (``muse_spark/spec.py``), copied here so that
neither implementation depends on the other: the embedding and layer 0's norm in one
launch, one runner launch per decoder layer, check mode, and SGLang's logits
processor. What differs is the runner (``runner.MuseTlxRunner``) and what the spec
accepts:

* widths: 1, 2, 4, 8 and 16 rows (up to 16 one-token decode requests, a batch between
  two widths replaying the next width's graph with padded rows); larger decode
  batches and every other step run the model's own forward;
* the KV caches: FP8 e4m3 in 16-key pages (the cookbook's) or bf16 in 64-key pages;
* TLX (``triton.language.extra.tlx``) instead of FlyDSL;
* no unread step metadata: layers 0 and 61 run SGLang's attention, which reads it.

The build packs the dense weights (``pack``), compiles every launch variant of the
served widths for the server's KV format, and agrees on the outcome across ranks;
the first bind builds the expert slices (``experts``).
"""

from __future__ import annotations

import importlib
import logging
import math
import os

import torch
import triton
import triton.language as tl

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
from sgl_amd_mono.muse_spark import HF_CONFIG, TP
from sgl_amd_mono.muse_spark.muse_tlx import check
from sgl_amd_mono.muse_spark.muse_tlx.runner import (
    MAX_REQUESTS,
    WINDOW,
    MuseTlxRunner,
    kv_format,
)
from sgl_amd_mono.muse_spark.muse_tlx.setup import setup_phase
from sgl_amd_mono.muse_spark.weights import expert_kind, layer_reasons

logger = logging.getLogger(__name__)

# The SGLang names this glue reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "batch_size",
        "forward_mode",
        "rows",
        "tokens_per_request",
    ),
    "srt/arg_groups/fields/*.py": (
        "kv_cache_dtype",
        "page_size",
        "ep_size",
        "speculative_algorithm",
        "expert_distribution_recorder_mode",
    ),
    "srt/environ.py": (
        "SGLANG_USE_AITER",
        "SGLANG_AITER_KV_CACHE_LAYOUT",
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    ),
    "srt/runtime_context.py": (
        "get_model",
        "get_parallel",
        "get_schedule",
        '"tp_size"',
        '"tp_rank"',
        '"tp_group"',
        '"attn_tp_size"',
        '"moe_tp_size"',
        '"moe_ep_size"',
    ),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/model_executor/forward_batch_info.py": ("out_cache_loc",),
    "srt/models/muse_spark_omni.py": (
        "MuseSparkForConditionalGeneration",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "get_input_embeddings",
        '"_embedding"',
        '"_norm"',
    ),
    "srt/layers/vocab_parallel_embedding.py": (
        "shard_indices",
        "org_vocab_start_index",
        "org_vocab_end_index",
        "org_vocab_size",
        "num_embeddings",
    ),
    "srt/rocm_muse_spark/model.py": (
        "MuseSpark1xModel",
        "model",
        "language_model",
        "layers",
        "norm",
        "_ffn_boundaries",
        "residual_dtype",
        "logits_processor",
        "lm_head",
        "nvfp4_checkpoint",
    ),
    "srt/configs/muse_spark.py": ("text_config", "layer_types", "mlp_layer_types"),
}

# Stage 0 is the normal path; the bounds are the check-mode gate the kernels must
# meet (cosine >= 0.996 per layer on the live rows). At width 16 the full-attention
# task split depends on the batch, and its FP32 reduction order can move a near-tied
# expert across the top-eight cutoff.
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "layer.stream.rel": 0.05,
        "layer.stream.cosine": 0.996,
        "layer.attn_input.rel": 0.05,
        "layer.attn_input.cosine": 0.996,
    },
)

# The one-token decode widths compiled before serving.
WIDTHS = (1, 2, 4, 8, 16)

# The KV caches the kernels read, (--kv-cache-dtype, --page-size, SGLANG_AITER_KV_CACHE_LAYOUT)
_TLX_KV = frozenset(
    {
        (
            "fp8_e4m3",
            16,
            "nhd",
        ),  # the cookbook's caches: the FP8 / 16-key-page attention
        ("bf16", 64, "nhd"),  # bf16 in 64-key pages
        ("bfloat16", 64, "nhd"),
    }
)


def _has_tlx() -> bool:
    """Whether ``triton.language.extra.tlx`` imports. fbtriton ships it as a module; uTLX
    (triton-ext) adds it at import through Triton's extension hook, so ``find_spec``
    finds nothing there and only an import tells."""
    try:
        importlib.import_module("triton.language.extra.tlx")
    except ImportError:
        return False
    return True


def _text(hf_config):
    """The text model's config: the released checkpoint nests it."""
    return getattr(hf_config, "text_config", None) or hf_config


def _same(got, want) -> bool:
    if isinstance(want, float):
        return got is not None and math.isclose(float(got), want, rel_tol=1e-6)
    return got == want


def _kv_layout() -> str:
    return os.environ.get("SGLANG_AITER_KV_CACHE_LAYOUT", "nhd").lower()


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``SPEC.requires`` cannot state: the nested text config, the layer kinds,
    TLX, and the cache format as a whole."""
    t = _text(hf_config)
    reasons = [
        f"config {k}={getattr(t, k, None)!r}, the kernels are built for {v!r}"
        for k, v in HF_CONFIG.items()
        if not _same(getattr(t, k, None), v)
    ]
    if set(getattr(t, "mlp_layer_types", None) or ()) != {"sparse"}:
        reasons.append("mlp_layer_types: the kernels run routed experts in every layer")
    if not set(getattr(t, "layer_types", None) or ()) <= {
        "sliding_attention",
        "full_attention",
    }:
        reasons.append(f"layer_types {sorted(set(t.layer_types))}")
    if cfg.speculative_algorithm is not None:
        reasons.append(
            "the TLX Muse Spark monokernel serves plain decode; "
            "use the default FlyDSL implementation for DFlash2"
        )
    if not _has_tlx():
        reasons.append("needs TLX (triton.language.extra.tlx: fbtriton or uTLX)")
    kv = (cfg.kv_cache_dtype, cfg.page_size, _kv_layout())
    if kv not in _TLX_KV:
        reasons.append(
            f"KV cache {kv[0]}, page size {kv[1]}, layout {kv[2]}: the TLX kernels read "
            f"{' or '.join(' / '.join(map(str, k)) for k in sorted(_TLX_KV))}"
        )
    return reasons


def _model_mismatch_reasons(model) -> list[str]:
    """The FlyDSL spec's model checks: the ROCm model, the fused FFN boundary, Quark
    MXFP4 experts, attention TP / MoE TP / EP = 8 / 1 / 8, every layer's names, dtypes
    and shapes."""
    from sglang.srt.rocm_muse_spark.model import MuseSpark1xModel
    from sglang.srt.runtime_context import get_parallel

    lm = model.model.language_model
    if not isinstance(lm, MuseSpark1xModel):
        return [f"{type(lm).__name__}; the kernels mirror the ROCm Muse Spark model"]
    reasons = []
    if lm._ffn_boundaries is None:
        reasons.append(
            "MUSE_FUSE_FFN_BOUNDARY=0; the launches hand on the fused FFN boundary"
        )
    if model.nvfp4_checkpoint:
        reasons.append("NVFP4 experts; the kernels read Quark MXFP4 experts")
    p = get_parallel()
    if (p.attn_tp_size, p.moe_tp_size, p.moe_ep_size) != (TP, 1, TP):
        reasons.append(
            f"attention TP {p.attn_tp_size} / MoE TP {p.moe_tp_size} / EP {p.moe_ep_size}: "
            f"the kernels shard attention over TP {TP} and experts over EP {TP}"
        )
    if len(lm.layers) != HF_CONFIG["num_hidden_layers"]:
        reasons.append(
            f"{len(lm.layers)} layers, built for {HF_CONFIG['num_hidden_layers']}"
        )
    for i, layer in enumerate(lm.layers):
        reasons += layer_reasons(layer, i)
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    """The FlyDSL spec's model checks, and MXFP4 experts in the layers the kernels run
    (1-60)."""
    reasons = _model_mismatch_reasons(model)
    if reasons:
        return reasons
    lm = model.model.language_model
    return [
        f"layer {i}: the TLX kernel requires MXFP4 experts, got native BF16 experts"
        for i, layer in enumerate(lm.layers[1:-1], start=1)
        if expert_kind(layer) == "bf16"
    ]


@triton.jit
def _embed_norm_kernel(E, W, S, A, eps, H: tl.constexpr):
    """Row t: the fp32 residual stream of the embedding E, and its RMS norm with weight
    W in bf16 (``pre_attn_norm(stream).to(bfloat16)``: fp32 math, one rounding)."""
    t = tl.program_id(0)
    h = tl.arange(0, H)
    x = tl.load(E + t * H + h).to(tl.float32)
    tl.store(S + t * H + h, x)
    r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(A + t * H + h, (x * r * tl.load(W + h).to(tl.float32)).to(tl.bfloat16))


def _embed_norm(input_embeds: torch.Tensor, norm, residual_dtype):
    """(fp32 stream, layer 0's bf16 attention input) of the embedded rows, one launch."""
    rows, h = input_embeds.shape
    # F.rms_norm with weight (no input scale)
    plain = type(norm).__name__ == "MuseSpark1xRMSNorm"
    weight = norm._get_effective_weight() if plain else None
    if not (
        residual_dtype == torch.float32
        and input_embeds.is_contiguous()
        and h & (h - 1) == 0
        and weight is not None
    ):
        stream = input_embeds.to(residual_dtype).contiguous()
        return stream, norm(stream).to(torch.bfloat16).contiguous()
    stream = torch.empty((rows, h), dtype=torch.float32, device=input_embeds.device)
    attn_input = torch.empty(
        (rows, h), dtype=torch.bfloat16, device=input_embeds.device
    )
    _embed_norm_kernel[(rows,)](
        input_embeds, weight, stream, attn_input, float(norm.eps), h, num_warps=8
    )
    return stream, attn_input


def _replicate_embedding(model, group) -> None:
    """The vocab-parallel input embedding's whole table on every rank, as the inner
    embedding's ``replicated_weight`` (``_embed`` then looks rows up without the
    all-reduce). Built at bind, after SGLang sized the KV cache (~3.3 GB a rank).
    Every rank reports its local outcome before the next collective."""
    import torch.distributed as dist

    if group.world_size == 1:
        return
    with setup_phase(group.cpu_group, group.world_size, "embedding preparation"):
        module = model.get_input_embeddings()
        inner = getattr(module, "_embedding", module)
        shard = getattr(inner, "shard_indices", None)
        span = None
        if getattr(inner, "replicated_weight", None) is not None:
            mode = "replicated"
        elif shard is None or inner.num_embeddings != inner.org_vocab_size:
            mode = "stock"  # added vocabulary: keep the module's lookup
        else:
            mode = "sharded"
            span = (shard.org_vocab_start_index, shard.org_vocab_end_index)
    offers = [None] * group.world_size
    dist.all_gather_object(offers, (mode, span), group=group.cpu_group)
    if any(peer_mode != mode for peer_mode, _ in offers):
        raise RuntimeError(
            "Muse Spark monokernels: ranks disagree on embedding replication"
        )
    if mode != "sharded":
        return
    with setup_phase(group.cpu_group, group.world_size, "embedding allocation"):
        local = inner.weight.data.contiguous()
        parts = [torch.empty_like(local) for _ in range(group.world_size)]
        full = torch.empty(
            (inner.org_vocab_size, local.shape[1]),
            dtype=local.dtype,
            device=local.device,
        )
    dist.all_gather(parts, local, group=group.device_group)
    with setup_phase(group.cpu_group, group.world_size, "embedding assembly"):
        for (_, (start, end)), part in zip(offers, parts):
            full[start:end] = part[: end - start]
    inner.replicated_weight = full


def _embed(module, input_ids: torch.Tensor) -> torch.Tensor:
    """``module(input_ids)`` for the (normalized) vocab-parallel input embedding; with its
    ``replicated_weight`` the rows are looked up whole (exact: one rank owns each row and
    the all-reduce adds zeros to it), then the module's own norm."""
    inner = getattr(module, "_embedding", module)
    full = getattr(inner, "replicated_weight", None)
    if full is None:
        return module(input_ids)
    x = torch.nn.functional.embedding(input_ids, full)
    norm = getattr(module, "_norm", None)
    return norm(x) if norm is not None else x


class _TlxBuilt:
    """One rank's TLX monokernels: the runner, the layers, and the forward."""

    def __init__(self, lm, runner, original):
        self.lm, self.model, self.runner = lm, lm.model.language_model, runner
        self.original = original  # the model class's own forward, for other steps
        self.check = os.environ.get("SGLANG_AMD_MONO_CHECK", "0") == "1"
        self._bound = False

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        *args,
        **kwargs,
    ):
        """``MuseSparkForConditionalGeneration.forward``: plain decode of up to
        ``MAX_REQUESTS`` requests on the launches, every other step on the model's."""
        if (
            plan.key.forward_mode != "decode"
            or plan.key.tokens_per_request != 1
            or plan.key.batch_size > MAX_REQUESTS
        ):
            return self.original(
                input_ids, positions, forward_batch, input_embeds=input_embeds
            )
        lm = self.lm
        if input_embeds is None:
            input_embeds = _embed(lm.get_input_embeddings(), input_ids)
        hidden = self._backbone(plan, positions, forward_batch, input_embeds)
        return lm.logits_processor(input_ids, hidden, lm.lm_head, forward_batch, None)

    def _backbone(self, plan, positions, forward_batch, input_embeds):
        """``MuseSpark1xModel.forward`` on a one-token decode step: every layer one
        launch."""
        m, r = self.model, self.runner
        if not self._bound:
            self._bind()
            self._bound = True
        rows = plan.key.rows
        stream, attn_input = _embed_norm(
            input_embeds, m.layers[0].self_attn.pre_attn_norm, m.residual_dtype
        )
        last = len(m.layers) - 1
        checking = self.check and not torch.cuda.is_current_stream_capturing()
        live = forward_batch.out_cache_loc[:rows] > 0 if checking else None
        for i in range(len(m.layers)):
            pre_norm_dtype = torch.bfloat16 if i == last else None
            ref = self._reference(i, positions, forward_batch, stream, attn_input, pre_norm_dtype) if checking else None  # fmt: skip
            kv_ref = self._kv_rows(i, forward_batch, rows) if checking else None
            stream, attn_input = r.launch(
                i=i, rows=rows, q_len=1, positions=positions, forward_batch=forward_batch,
                stream=stream, attn_input=attn_input, pre_norm_dtype=pre_norm_dtype,
            )  # fmt: skip
            if ref is not None:
                check.log_check(i, live, (stream, attn_input), ref)
                # the K / V rows come as fp32; their ULPs count in the cache's dtype
                check.log_kv_check(i, live, self._kv_rows(i, forward_batch, rows), kv_ref, r.kv[0] if r.kv else None)  # fmt: skip
        r.end_step()
        return attn_input

    def _kv_rows(self, i, forward_batch, rows):
        """Check mode: layer ``i``'s K / V cache rows of this step's slots (through the
        sliding pool's slot table on sliding layers), as fp32 copies."""
        r = self.runner
        if r.pool is None or r.caches is None:
            return None
        slots = forward_batch.out_cache_loc[:rows].long()
        _, _, is_swa = r.caches[i]
        if is_swa:
            slots = r.swa_map[slots.clamp_min(0)].long()
        slots = slots.clamp_min(0)
        k, v = r.pool.get_kv_buffer(self.model.layers[i].self_attn.attn.layer_id)
        return k[slots].float().clone(), v[slots].float().clone()

    def _reference(
        self, i, positions, forward_batch, stream, attn_input, pre_norm_dtype
    ):
        """Check mode: SGLang's layer ``i`` on copies of the launch's inputs, returning
        (stream, next attention input) as the launch does. It writes the same KV
        slots with the same values, which the launch then writes again."""
        m = self.model
        return m.layers[i](
            positions, stream.clone(), forward_batch, attn_input=attn_input.clone(),
            ffn_boundary=m._ffn_boundaries[i], pre_norm_dtype=pre_norm_dtype,
        )  # fmt: skip

    def _bind(self) -> None:
        """At the first plain-decode forward, which every rank runs eagerly together: the
        caches SGLang sized after the build, checked, agreed across ranks, bound."""
        import torch.distributed as dist
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().tp_group
        failure = None
        try:
            backend = get_attn_backend()
            pool = backend.token_to_kv_pool
            reasons = self.runner.cache_reasons(backend, pool)
        except Exception as err:
            # A local cache lookup failure must still reach the admission collective.
            failure = err
            reasons = [f"cache validation failed: {type(err).__name__}: {err}"]
        every = [None] * group.world_size
        dist.all_gather_object(every, reasons, group=group.cpu_group)
        bad = [f"rank {k}: {why}" for k, rs in enumerate(every) for why in rs]
        if bad:
            raise ValueError("Muse Spark monokernels: " + "; ".join(bad)) from failure
        self.runner.bind(backend, pool)
        _replicate_embedding(self.lm, group)


def _build(model, hf_config, ctx) -> _TlxBuilt:
    from sglang.srt.runtime_context import (
        get_model,
        get_parallel,
        get_schedule,
    )

    lm = model.model.language_model
    p = get_parallel()
    copies = {}
    # the launches' KV format: the server's cache, SGLang's sliding window (compiled in)
    kv = kv_format(get_model().kv_cache_dtype, get_schedule().page_size, WINDOW)
    # the peer handshake is collective: every rank gets here (attach agreed first)
    runner = MuseTlxRunner(
        modules=list(lm.layers),
        boundaries=lm._ffn_boundaries,
        rank=p.tp_rank,
        npes=p.tp_size,
        cpu_group=p.tp_group.cpu_group,
        device=lm.norm.weight.device,
        device_group=p.tp_group.device_group,
        kv=kv,
        copies=copies,
    )
    # A launch's first wait must not time out on a rank still compiling.
    with setup_phase(p.tp_group.cpu_group, p.tp_size, "precompile"):
        # the build's log counts the copies: SGLang-side norm / gate copies and the packs
        ctx.copies.update(copies)
        for i, w in (runner.layers or {}).items():
            for name, t in w.tensors().items():
                ctx.copies[("tlx dense pack", i, name)] = t
        runner.set_deadline(ctx.deadline_s)
        for rows in ctx.widths:
            runner.precompile(rows)
    # the class's forward, bound now: attach replaces the instance's afterwards
    original = type(model).forward.__get__(model, type(model))
    return _TlxBuilt(model, runner, original)


SPEC = MonoSpec(
    name="muse_spark_tlx",
    devices={
        "gfx950": DeviceLimits(widths=WIDTHS, tp_sizes=(TP,), resident_blocks=BLOCKS)
    },
    features=frozenset({Feature.EXPERT_PARALLEL}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"aiter"}),
        server_args={
            # (the pairs of ``_TLX_KV``, checked together in ``_config_disable_reasons``)
            "kv_cache_dtype": frozenset({"fp8_e4m3", "bf16", "bfloat16"}),
            "page_size": frozenset({16, 64}),
            "ep_size": frozenset({TP}),
            # the launches record no expert distribution
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config={"model_type": "muse_spark"},
        env={
            "SGLANG_USE_AITER": True,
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
    # layers 0 and 61 run SGLang's attention, which reads every step metadata
    unread_metadata=frozenset(),
)
