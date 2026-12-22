# SPDX-License-Identifier: Apache-2.0
"""The monokernel spec of the Qwen4-Exp architecture
(``Qwen4ExpForConditionalGeneration``), which Qwen3.8-Flash-Next (Quark MXFP4 / FP8;
``qwen38_flash_next``) and Qwen4-35B-A3B (BF16; ``qwen4_35b_a3b``) share. SGLang
registers one spec an architecture and both normalize to the ``qwen4_exp`` model type,
so this one selects each checkpoint's own by its shape: its requirements, checks and
build.

Only what both models need is stated in ``requires``; each model's own requirements
are checked in ``config_disable_reasons`` as SGLang checks a spec's.
"""

from __future__ import annotations

import logging

try:
    from sglang.kernels.plugin_kernels.amd.spec import MonoSpec, Requirements
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import MonoSpec, Requirements

from sgl_amd_mono.qwen4_35b_a3b import spec as a3b
from sgl_amd_mono.qwen38_flash_next import spec as q38

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "MonoSpec",
        "Requirements",
    ),
    "srt/kernel_plugins/amd/binding.py|srt/monokernels/guards.py": ("features_in_use",),
    "srt/arg_groups/model_override_base.py|srt/arg_groups/overrides.py": (
        "attention_backends_of",
    ),
    "srt/environ.py": ("envs",),
}


def model_spec(hf_config):
    """The spec module that serves a Qwen4-Exp checkpoint."""
    return a3b if a3b.is_35b_a3b(hf_config) else q38


def _requirement_reasons(spec: MonoSpec, cfg, hf_config) -> list[str]:
    """``spec``'s requirements and features, as SGLang's monokernel guard checks them
    (``monokernel_disable_reasons``); dtype and TP are checked against this spec's."""
    from sglang.srt.environ import envs

    try:
        from sglang.srt.arg_groups.model_override_base import attention_backends_of
        from sglang.srt.kernel_plugins.amd.binding import features_in_use
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.arg_groups.overrides import attention_backends_of
        from sglang.srt.monokernels.guards import features_in_use

    req = spec.requires
    reasons = [
        f"{f.value} is in use and {spec.name} does not accept it"
        for f in sorted(features_in_use(cfg) - spec.features, key=lambda f: f.name)
    ]
    _, decode_backend = attention_backends_of(cfg)
    one_of = [("decode attention backend", decode_backend, req.attention_backends)]
    one_of += [(arg, getattr(cfg, arg), ok) for arg, ok in req.server_args.items()]
    exactly = [
        (f"config.{key}", getattr(hf_config, key, None), want)
        for key, want in req.hf_config.items()
    ] + [(name, getattr(envs, name).get(), want) for name, want in req.env.items()]
    reasons += [
        f"{what} {value!r} is not one of {sorted(map(str, allowed))}"
        for what, value, allowed in one_of
        if allowed and value not in allowed
    ]
    reasons += [
        f"{what} {value!r} is not {want!r}"
        for what, value, want in exactly
        if value != want
    ]
    return reasons


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    spec = model_spec(hf_config).SPEC
    reasons = _requirement_reasons(spec, cfg, hf_config)
    if spec.config_disable_reasons is not None:
        reasons += spec.config_disable_reasons(cfg, hf_config)
    return reasons


def _model_disable_reasons(model, hf_config, copies) -> list[str]:
    return model_spec(hf_config).SPEC.model_disable_reasons(model, hf_config, copies)


def _build(model, hf_config, ctx):
    spec = model_spec(hf_config).SPEC
    # SGLang logs the routed steps under the family's name
    logger.info("monokernel %s: %s serves this checkpoint", SPEC.name, spec.name)
    return spec.build(model, hf_config, ctx)


# SGLang routes both models by these limits; test_qwen4_35b_a3b_spec checks they agree.
# The Flash-Next spec class narrows the widths for a block-FP8 checkpoint.
SPEC = q38._FlashNextMonoSpec(
    name="qwen4_exp_family",
    devices=q38.SPEC.devices,
    features=q38.SPEC.features | a3b.SPEC.features,
    requires=Requirements(dtypes=frozenset({"bfloat16"})),
    numerics=q38.SPEC.numerics,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # the spec module's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
)
