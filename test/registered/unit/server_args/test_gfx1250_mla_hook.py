"""gfx1250 launch defaults of DeepSeek-V3 style MLA MoE models."""

import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from sglang.srt.arg_groups import gfx1250_mla_hook as hook
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

STREAM = envs.SGLANG_ROCM_USE_MULTI_STREAM.name
DECODE = envs.SGLANG_AITER_MLA_DECODE_BACKEND.name


def _run(env=None, arch="gfx1250", model="DeepseekV3ForCausalLM", heads=64, **cfg):
    """The two variables after the hook, on Kimi-K2's DP4 x TP2 launch by default."""
    view = SimpleNamespace(
        **{
            **dict(
                moe_a2a_backend="none",
                speculative_algorithm=None,
                tp_size=8,
                attn_dp_size=4,
                attn_cp_size=1,
                dcp_size=2,
                attention_backend="aiter",
                prefill_attention_backend=None,
                decode_attention_backend=None,
                kv_cache_dtype="fp8_e4m3",
                page_size=64,
                disaggregation_mode="null",
                enable_hierarchical_cache=False,
                disaggregation_decode_enable_offload_kvcache=False,
                disaggregation_decode_retraction_backup=None,
            ),
            **cfg,
        }
    )
    hf_config = SimpleNamespace(
        architectures=[model],
        num_attention_heads=heads,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    with (
        mock.patch.dict(os.environ, {envs.SGLANG_USE_AITER.name: "1"}),
        mock.patch.object(hook, "get_platform", lambda: SimpleNamespace(is_hip=True)),
        mock.patch.object(
            hook,
            "current_arch",
            lambda: SimpleNamespace(hip=SimpleNamespace(gcn_arch=arch)),
        ),
        mock.patch.object(hook, "resolving_view", lambda args: args),
        mock.patch.object(
            hook, "model_config_of", lambda args: SimpleNamespace(hf_config=hf_config)
        ),
    ):
        for name in (STREAM, DECODE):
            os.environ.pop(name, None)
        os.environ.update(env or {})
        hook.handle_gfx1250_mla_defaults(view)
        return os.environ.get(STREAM), os.environ.get(DECODE)


def test_kimi_k2_launch():
    assert _run() == ("True", "asm")


def test_user_values_win():
    env = {STREAM: "0", DECODE: "auto"}
    assert _run(env) == ("0", "auto")


@pytest.mark.parametrize("kw", [dict(arch="gfx950"), dict(model="LlamaForCausalLM")])
def test_other_targets_unchanged(kw):
    assert _run(**kw) == (None, None)


def test_side_stream_needs_the_none_backend():
    assert _run(moe_a2a_backend="mori") == (None, "asm")


@pytest.mark.parametrize(
    "kw",
    [
        dict(dcp_size=1),
        dict(kv_cache_dtype="bf16"),
        dict(page_size=128),
        dict(decode_attention_backend="triton"),
        dict(disaggregation_mode="decode"),
        dict(enable_hierarchical_cache=True),
        dict(disaggregation_decode_retraction_backup="host_pool"),
        dict(heads=40),
    ],
)
def test_asm_decode_needs_a_supported_pool(kw):
    assert _run(**kw) == ("True", None)


def test_speculation_keeps_both_off():
    assert _run(speculative_algorithm="EAGLE") == (None, None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
