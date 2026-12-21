# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next's MTP draft on gfx950: its spec and forward (RFC #43949).

The NEXTN draft runs its own steps: a draft extend of R requests x 4 rows
(DRAFT_EXTEND_V2) and the chain's draft decode steps of R x 1 (DECODE on the
draft's runner). Monokernel API version 1 routes a draft model by the target's
key, ("target_verify", R, draft tokens), which the draft never runs, so the spec
routes the draft's own steps itself: at build, ``_route_draft_steps`` puts a
wrapper in front of the model's forward, before the runtime installs its own
over it. The wrapper routes a step by its forward mode, batch size, rows and
hidden-state buffer alone, so a captured graph replays the decision made at
capture, as a routed step does. It relies on every draft call site calling the
instance attribute ``model.forward`` (pinned by a unit test), and does itself
what the runtime does for a routed step, checking the draft's attention backend
("qsa") once per step mode. It can move to SGLang if a later monokernel API
routes a draft's own steps.

Every draft extend and draft decode step at a covered width runs the launch: one
the launch cannot read raises instead of running SGLang's forward; larger steps
run SGLang's forward. The FP8 draft shares QSA indices with SGLang when the
backend enables sharing. The MXFP4 draft does not publish shared indices, so
``_build`` disables sharing for it. SGLang's capture check never sees a draft
step, so this module logs each draft key the first time it launches. Check mode
(``SGLANG_AMD_MONO_CHECK``) does not cover the draft yet, and fault injection arms
the target's launches only.

A draft step is one launch (``gfx950/runner.DraftRunner``): the MTP input fusion
(the token embedding and the target's hyper-connection hidden states, each
normalized and projected), the QSA decoder layer and the draft's mixer;
``_Draft.forward`` returns what ``Qwen4ExpForCausalLMMTP.forward`` does. The
weights are SGLang's, read in place, except the copies logged at startup: the
hyper-connection mixers, router and input-fusion projections packed for the MFMA
tiles, and the Quark FP8 projections SGLang keeps row-major, zero-padded in AITER's
shuffle.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.qwen38_flash_next import HF_CONFIG
from sgl_amd_mono.qwen38_flash_next import spec as target

logger = logging.getLogger(__name__)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Requirements",
    ),
    "srt/models/qwen4_exp_mtp.py": (
        "Qwen4ExpForCausalLMMTP",
        "model",
        "lm_head",
        "logits_processor",
        "_set_hc_logits_hidden_states",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
    ),
    "srt/models/qwen3_5.py": ("layers", "embed_tokens", "rotary_emb"),
    "srt/layers/radix_attention.py": ("layer_id",),
    "srt/model_executor/forward_batch_info.py": (
        "spec_info",
        "forward_mode",
        "batch_size",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_draft_extend_v2",
        "is_decode",
    ),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/base_attn_backend.py": ("decode_attention_backend_str",),
    # resolve_qsa_sparse_backend is inlined below: ROCm CI images' SGLang often
    # predates sglang.srt.layers.attention.qsa.glue.resolve_qsa_sparse_backend
    "srt/layers/attention/qwen_sparse_attn_backend.py": (
        "_mtp_shared_sparse_indices",
        "indices",
        "captured_len",
    ),
    "srt/configs/qwen4_exp.py": ("text_config", "index_share_for_mtp_iteration"),
    # the draft worker reads the flag from the draft's config, text_config first,
    # when it sets up the draft's attention backends, after the draft's build
    "srt/speculative/eagle_worker_v2.py": (
        '"index_share_for_mtp_iteration"',
        "_configure_qsa_mtp_index_share",
    ),
    "srt/speculative/draft_utils.py": ('"qsa"',),
    "srt/speculative/*.py": ("hidden_states",),
    "srt/runtime_context.py": ("get_parallel", '"tp_size"'),
    "srt/configs/qwen3_next.py": ("hidden_size", "num_experts"),
}

# The draft runs on its own QSA backends whatever --speculative-draft-attention-backend
# says (speculative/draft_utils.py stamps them "qsa"); the launch writes their caches.
DRAFT_ATTENTION_BACKENDS = frozenset({"qsa"})


def _tokens_per_request(model) -> int:
    """A draft extend's rows a request: the target's verify rows."""
    return target.TOKENS


def _shape_mismatch(hf_config) -> list[str]:
    """Why this draft is not Flash-Next's. SGLang's guard reads ``requires.hf_config``
    off the top level of the config, and a Qwen4-Exp config keeps these fields in
    ``text_config``, so the draft checks them itself: another Qwen4-Exp checkpoint's
    draft (Qwen4-35B-A3B's) is not this launch's model, and SGLang keeps its forward."""
    text = target._text(hf_config)
    return [
        f"config.{key} {getattr(text, key, None)!r} is not {HF_CONFIG[key]!r}"
        for key in ("hidden_size", "num_experts")
        if getattr(text, key, None) != HF_CONFIG[key]
    ]


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    if _shape_mismatch(hf_config):
        return []  # not this launch's model: _build keeps SGLang's forward
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.qwen38_flash_next.gfx950 import weights

    block_fp8 = target._block_fp8(hf_config)
    if block_fp8 is None:
        return [target._QUANTIZATION_REASON]
    reasons = []
    if get_parallel().tp_size != 1:
        reasons.append("the draft launch runs the MTP layer on one GPU")
    return reasons + weights.mtp_reasons(model, block_fp8=block_fp8)


def _step_backend() -> Optional[str]:
    """The decode attention backend the current step runs on."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend().decode_attention_backend_str


def _resolve_qsa_sparse_backend(attn_backend):
    """Backend that owns QSA MTP sparse-selection hooks.

    Matches ``sglang.srt.layers.attention.qsa.glue.resolve_qsa_sparse_backend``
    when that helper exists; older ROCm CI SGLang trees omit it, so the draft
    keeps the same unwrap here instead of importing a missing name at startup.
    """
    if hasattr(attn_backend, "set_mtp_shared_sparse_indices"):
        return attn_backend
    full_attn_backend = getattr(attn_backend, "full_attn_backend", None)
    if full_attn_backend is not None and hasattr(
        full_attn_backend, "set_mtp_shared_sparse_indices"
    ):
        return full_attn_backend
    return attn_backend


def _mtp_sparse_indices():
    """The current step's QSA backend's shared MTP selection (None: index sharing
    off)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = _resolve_qsa_sparse_backend(get_attn_backend())
    return getattr(backend, "_mtp_shared_sparse_indices", None)


def _turn_off_mtp_index_share(hf_config) -> None:
    """Turn SGLang's QSA MTP index sharing off for the draft (see the module
    docstring). The draft worker reads the flag from the draft's own config,
    text_config first, after the build and before it sets up the draft's
    attention backends, so no shared selection is ever created."""
    text = target._text(hf_config)
    was = getattr(text, "index_share_for_mtp_iteration", None)
    for config in (text, hf_config):
        config.index_share_for_mtp_iteration = False
    logger.info(
        "monokernel qwen38_flash_next MTP draft: SGLang's QSA MTP index sharing off "
        "(index_share_for_mtp_iteration %r -> False), so every draft decode "
        "selects its own blocks",
        was,
    )


class _Draft:
    """The draft's launch and its forward."""

    def __init__(self, lm, runner):
        self.lm, self.runner = lm, runner
        self.seen: set = set()
        self.backend_checked: set = set()

    def takes(self, forward_batch, input_embeds=None) -> bool:
        """Whether the launch runs this step: static properties of the step only
        (mode, batch size, rows, the hidden-state buffer), so graph-capture safe.

        A draft extend or draft decode of 1 to ``max_reqs`` requests the launch
        cannot read raises, eager or in capture: SGLang's forward must not run a
        draft step the launch serves (see the module docstring)."""
        from sgl_amd_mono.qwen38_flash_next.gfx950.runner import (
            HC_DIM,
            draft_eligible,
        )

        r, fb = self.runner, forward_batch
        hidden = None if fb.spec_info is None else fb.spec_info.hidden_states
        if input_embeds is None and draft_eligible(fb, hidden, r.L_ext, r.max_reqs):
            return True
        mode, R = fb.forward_mode, int(fb.batch_size)
        is_extend = mode.is_draft_extend_v2()
        if not (is_extend or mode.is_decode()) or not 1 <= R <= r.max_reqs:
            return False
        if input_embeds is not None:
            what = "input embeddings"
        elif hidden is None:
            what = "no hidden states"
        else:
            strided = "" if hidden.is_contiguous() else " (strided)"
            what = f"hidden states {hidden.dtype} {tuple(hidden.shape)}{strided}"
        key = (mode.name, R, int(fb.input_ids.numel()))
        rows = R * r.L_ext if is_extend else R
        raise ValueError(
            f"Qwen3.8-Flash-Next MTP draft step {key} has {what}: the launch takes "
            f"every draft step of 1 to {r.max_reqs} requests, {rows} rows of "
            f"contiguous bf16 [rows, {HC_DIM}] hidden states and no input "
            "embeddings; refusing to run SGLang's draft forward"
        )

    def check_backend(self, forward_batch) -> None:
        """Check the backend and cache contract once per step mode."""
        mode = forward_batch.forward_mode.name
        if mode in self.backend_checked:
            return
        backend = _step_backend()
        if backend not in DRAFT_ATTENTION_BACKENDS:
            raise ValueError(
                f"monokernel {SPEC.name} needs a draft attention "
                f"backend in {sorted(DRAFT_ATTENTION_BACKENDS)}, this {mode} step's "
                f"is {backend!r}"
            )
        if not self.runner.block_fp8 and _mtp_sparse_indices() is not None:
            raise ValueError(
                f"monokernel {SPEC.name}: this {mode} step's QSA "
                "backend shares one sparse selection across the MTP draft steps "
                "(index_share_for_mtp_iteration on); SGLang's draft decode would "
                "read a selection the launched draft extend never writes"
            )
        self.backend_checked.add(mode)

    def step(self, input_ids, forward_batch):
        """``Qwen4ExpForCausalLMMTP.forward`` for a step the launch takes."""
        lm, fb = self.lm, forward_batch
        key = (fb.forward_mode.name, int(fb.batch_size), int(input_ids.numel()))
        if key not in self.seen:
            self.seen.add(key)
            logger.info("monokernel qwen38_flash_next MTP draft runs %s", key)
        state = _mtp_sparse_indices() if self.runner.block_fp8 else None
        buffers = (state.indices, state.captured_len) if state is not None else None
        x, hc = self.runner.launch(fb, fb.spec_info.hidden_states, buffers)
        out = lm.logits_processor(input_ids, x, lm.lm_head, fb)
        lm._set_hc_logits_hidden_states(out, hc, fb)
        return out

    def forward(
        self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **kw
    ):
        """A step the runtime routes: the launch, or SGLang's forward. The draft's
        own steps reach the launch through ``_route_draft_steps``."""
        if self.takes(forward_batch, input_embeds):
            return self.step(input_ids, forward_batch)
        lm = self.lm
        return type(lm).forward(
            lm, input_ids, positions, forward_batch, input_embeds, **kw
        )


def _route_draft_steps(model, draft: _Draft) -> None:
    """The draft-step wrapper in front of the model's forward (see the module
    docstring); every other step runs the forward it wraps. Runs in build, so the
    runtime's forward wraps this one."""
    standard = model.forward

    # Graph runners inspect the original parameters to select forward arguments.
    @functools.wraps(standard)
    def forward(*args, **kwargs):
        # (input_ids, positions, forward_batch, input_embeds=None, ...)
        fb = kwargs["forward_batch"] if "forward_batch" in kwargs else args[2]
        embeds = kwargs.get("input_embeds", args[3] if len(args) > 3 else None)
        if draft.takes(fb, embeds):
            draft.check_backend(fb)
            ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
            return draft.step(ids, fb)
        return standard(*args, **kwargs)

    model.forward = forward


class _Standard:
    """The draft of another Qwen4-Exp checkpoint: SGLang's forward, every step."""

    def __init__(self, lm):
        self.lm = lm

    def forward(
        self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **kw
    ):
        return type(self.lm).forward(
            self.lm, input_ids, positions, forward_batch, input_embeds, **kw
        )


def _build(model, hf_config, ctx):
    import torch

    mismatch = _shape_mismatch(hf_config)
    if mismatch:
        logger.info(
            "monokernel qwen38_flash_next MTP draft: %s: the normal forward",
            "; ".join(mismatch),
        )
        return _Standard(model)

    from sgl_amd_mono.qwen38_flash_next.gfx950 import weights
    from sgl_amd_mono.qwen38_flash_next.gfx950.runner import DraftRunner

    block_fp8 = target._block_fp8(hf_config)
    assert block_fp8 is not None
    if not block_fp8:
        _turn_off_mtp_index_share(hf_config)
    params = weights.param_ptrs(model)
    views = weights.mtp_views(model, ctx.copies, params, block_fp8=block_fp8)
    layer = model.model.layers[0]
    rope = layer.rotary_emb
    runner = DraftRunner(
        views=views,
        embed_w=model.model.embed_tokens.weight,
        cos_sin=lambda: rope.cos_sin_cache_as(torch.bfloat16),
        layer_id=layer.attn.layer_id,
        ntok_extend=target.TOKENS,
        max_reqs=target._serving_max_reqs(hf_config),
        eos_token_id=int(target._text(hf_config).eos_token_id),
        device=model.model.embed_tokens.weight.device,
        # SGLANG_AMD_MONO_FAULT_INJECT stalls the target's launches only, so the
        # fault-injection test knows which launch stopped
        fault=None,
        block_fp8=block_fp8,
    )
    runner.set_deadline(ctx.deadline_s)
    draft = _Draft(model, runner)
    _route_draft_steps(model, draft)
    logger.info(
        "monokernel qwen38_flash_next MTP draft: draft extend steps of up to %d x %d "
        "rows and draft decode steps of up to %d x 1 are routed by the spec's "
        "wrapper of the draft's forward, and one it cannot launch raises; each key "
        "logs 'MTP draft runs' at its first launch",
        runner.max_reqs,
        runner.L_ext,
        runner.max_reqs,
    )
    return draft


SPEC = MonoSpec(
    name="qwen38_flash_next_mtp_draft_hip",
    devices={
        "gfx950": DeviceLimits(
            widths=tuple(range(1, target.MAX_R * target.TOKENS + 1)),
            tp_sizes=(target.TP,),
            resident_blocks=BLOCKS,
        )
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    # the launcher checks the target's requirements; a draft step is checked
    # against these by the draft-step wrapper. The draft's shape is checked in
    # _shape_mismatch.
    requires=Requirements(attention_backends=DRAFT_ATTENTION_BACKENDS),
    numerics=target.NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    tokens_per_request=_tokens_per_request,
)
