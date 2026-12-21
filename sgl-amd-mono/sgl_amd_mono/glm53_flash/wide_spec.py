# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash's spec on a server with ``--enable-linear-replayssm-spec``
(``spec.SPEC`` hands its checks and build here): MTP verify steps of more than
``wide.NARROW`` rows run ``wide.Wide.backbone``; narrower steps run SGLang's forward.
The wide KDA stage is SGLang's ReplaySSM ring verify, which the narrow launches'
verify scratch excludes, so one server runs one of the two."""

from __future__ import annotations

import importlib.util

import torch

from sgl_amd_mono.glm53_flash import (
    checkpoint_reasons,
    state_dtypes,
    state_reasons,
    wide,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/arg_groups/fields/*.py": (
        "speculative_algorithm",
        "speculative_eagle_topk",
        "speculative_num_steps",
        "speculative_num_draft_tokens",
        "watchdog_timeout",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/runtime_context.py": ("get_device", "get_parallel", "get_spec"),
}


def config_disable_reasons(cfg, hf_config) -> list[str]:
    reasons = checkpoint_reasons(hf_config) + state_reasons(state_dtypes())
    # the target's verify steps of the NextN draft (NEXTN resolves to EAGLE)
    if cfg.speculative_algorithm != "EAGLE":
        reasons.append(
            f"the ReplaySSM ring verify serves MTP (EAGLE), got "
            f"{cfg.speculative_algorithm!r}"
        )
    tokens = cfg.speculative_num_draft_tokens
    if (
        cfg.speculative_eagle_topk != 1
        or tokens != cfg.speculative_num_steps + 1
        or tokens not in wide.SUPPORTED_L
    ):
        reasons.append(
            f"MTP verifies one draft chain of {list(wide.SUPPORTED_L)} tokens: topk 1, "
            "draft tokens = steps + 1"
        )
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons


def model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.glm53_flash.gfx950.weights import kda_weights

    reasons = []
    if get_parallel().tp_size != wide.TP:
        reasons.append(f"the wide launch is built for TP{wide.TP}")
    if model.is_mrope_enabled:
        reasons.append("multimodal rotary positions")
    if getattr(model.model, "layers_to_capture", None):
        reasons.append("auxiliary hidden-state capture (EAGLE3 / DFLASH)")
    layers = model.model.layers
    covered = [i for i, ly in enumerate(layers) if wide.is_covered(ly)]
    if not covered:
        reasons.append("no KDA layer with the routed MoE")
    for i in covered:
        try:
            kda_weights(layers[i], i, wide.TP, {})
        except ValueError as e:
            reasons.append(f"layer {i}: {e}")
        why = wide.moe_reason(layers[i].mlp)
        if why:
            reasons.append(f"layer {i}: the launch's top-k does not fit: {why}")
    return reasons


class _Built:
    def __init__(self, lm, runner):
        self.lm, self.wide = lm, runner

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        lm = self.lm
        if (
            plan.key.rows <= wide.NARROW
            or plan.key.tokens_per_request != self.wide.L
            or input_embeds is not None
            or getattr(forward_batch, "ragged_verify_layout", None) is not None
        ):
            return type(lm).forward(
                lm, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            try:
                hidden = self.wide.backbone(input_ids, positions, forward_batch)
            except BaseException as e:
                import traceback

                wide._say(
                    f"wide backbone raised {type(e).__name__}: {e}\n"
                    f"{traceback.format_exc()[-2000:]}"
                )
                raise
        return lm.logits_processor(input_ids, hidden, lm.lm_head, forward_batch, None)


def build(model, hf_config, ctx):
    from sglang.srt.runtime_context import get_device, get_parallel, get_spec

    from sgl_amd_mono.common import guard

    p = get_parallel()
    L = int(get_spec().speculative_num_draft_tokens)
    device = model.model.layers[0].input_layernorm.weight.device
    state_bf16 = state_dtypes().temporal == torch.bfloat16
    # a launch may be a step's first, whose peers enter late: up to half the
    # watchdog, as the narrow ones' first launch
    deadline_s = min(
        max(ctx.deadline_s, 0.5 * get_device().watchdog_timeout),
        guard.MAX_DEADLINE_TICKS // guard.CLOCK_HZ,
    )
    w = wide.Wide(
        model,
        p.tp_rank,
        p.tp_group.cpu_group,
        device,
        L,
        state_bf16,
        ctx.copies,
        deadline_s,
    )
    w.warmup()
    torch.cuda.empty_cache()
    return _Built(model, w)
