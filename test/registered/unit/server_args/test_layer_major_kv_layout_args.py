"""`--enable-layer-major-kv-layout`: what it sets and what it refuses.

The layout is read only by kernels that take a page stride and a row stride
from the per-layer views, so a configuration that would read the pages any
other way must fail at startup rather than read the wrong rows.
"""

import unittest
from types import SimpleNamespace

import msgspec

from sglang.srt.arg_groups.kv_cache_hook import handle_page_major_kv_layout
from sglang.srt.arg_groups.model_hook import handle_mamba_radix_cache
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.overrides import (
    _layer_major_kv_page_size,
    _page_size_default,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _refusal(*, backend="triton", use_mla=False, unified=True, **overrides):
    """The startup refusal of a layer-major configuration, or None."""
    sa = ServerArgs(model_path="dummy")
    for name, value in {
        "enable_unified_memory": unified,
        "enable_layer_major_kv_layout": True,
        "layer_major_kv_page_tokens": 64,
        "page_size": 64,
        "attention_backend": backend,
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
        "linear_attn_backend": "triton",
        "linear_attn_decode_backend": None,
        "linear_attn_prefill_backend": None,
        "mamba_backend": "triton",
        "speculative_draft_attention_backend": None,
        **overrides,
    }.items():
        msgspec.Struct.__setattr__(sa, name, value)
    setattr(
        sa,
        "_model_config",
        SimpleNamespace(
            attention_arch=AttentionArch.MLA if use_mla else AttentionArch.MHA,
            has_asymmetric_kv=False,
            head_dim=128,
            v_head_dim=128,
            swa_head_dim=128,
            swa_v_head_dim=128,
            hf_config=SimpleNamespace(architectures=["DeepseekV2ForCausalLM"]),
        ),
    )
    try:
        handle_page_major_kv_layout(sa)
    except ValueError as e:
        return str(e)
    return None


class TestLayerMajorKVLayoutArgs(unittest.TestCase):
    def test_triton_mha_is_accepted(self):
        self.assertIsNone(_refusal())

    def test_the_flag_sets_the_page_size(self):
        """An unset page size takes the layout's page tokens; a set one is
        left for the validation to compare."""
        view = SimpleNamespace(
            page_size=None,
            enable_layer_major_kv_layout=True,
            layer_major_kv_page_tokens=32,
        )
        self.assertEqual(_layer_major_kv_page_size(view), {"page_size": 32})
        view.page_size = 16
        self.assertEqual(_layer_major_kv_page_size(view), {})

    def test_the_default_page_size_pass_takes_the_layout_page_tokens(self):
        """The pipeline calls passes by name; a model that never reaches the
        Mamba handler gets the layout's page size from the default pass."""
        view = SimpleNamespace(
            page_size=None,
            enable_layer_major_kv_layout=True,
            layer_major_kv_page_tokens=32,
        )
        self.assertEqual(_page_size_default(view), {"page_size": 32})

    def test_the_mamba_policy_sees_the_layout_page_size(self):
        """With the overlap scheduler off, the auto Mamba radix cache strategy
        picks no_buffer for an unset page size, which a 64-token page cannot
        run with. The layout's page size has to be resolved before it."""
        sa = ServerArgs(model_path="dummy")
        for name, value in {
            "enable_unified_memory": True,
            "enable_layer_major_kv_layout": True,
            "layer_major_kv_page_tokens": 64,
            "disable_overlap_schedule": True,
        }.items():
            msgspec.Struct.__setattr__(sa, name, value)
        hf_config = SimpleNamespace(architectures=["Qwen3_5ForCausalLM"])
        setattr(sa, "_model_config", SimpleNamespace(hf_config=hf_config))
        # extra_buffer needs a platform with Mamba state snapshots; CPU runners have none.
        with override_platform(is_cuda=True):
            handle_mamba_radix_cache(sa, hf_config)
        view = resolved_view(sa)
        self.assertEqual(view.page_size, 64)
        self.assertEqual(view.mamba_radix_cache_strategy, "extra_buffer")

    def test_another_page_size_is_refused(self):
        self.assertIn("sets the page size", _refusal(page_size=32))
        self.assertIsNone(_refusal(page_size=32, layer_major_kv_page_tokens=32))

    def test_a_one_token_page_is_refused(self):
        refusal = _refusal(page_size=1, layer_major_kv_page_tokens=1)
        self.assertIn("must be above 1", refusal)

    def test_needs_unified_memory(self):
        self.assertIn("--enable-unified-memory", _refusal(unified=False))

    def test_backends_without_two_stride_reads_are_refused(self):
        for backend in ("fa3", "fa4", "flashinfer", "trtllm_mha"):
            self.assertIn("Triton attention backend only", _refusal(backend=backend))

    def test_mla_is_refused(self):
        self.assertIn("MLA is not supported", _refusal(use_mla=True))

    def test_unsupported_features_are_named(self):
        for overrides, name in (
            ({"speculative_algorithm": "EAGLE"}, "speculative decoding"),
            ({"disaggregation_mode": "prefill"}, "PD disaggregation"),
            ({"enable_hierarchical_cache": True}, "--enable-hierarchical-cache"),
            ({"kv_cache_dtype": "mxfp8"}, "--kv-cache-dtype mxfp8"),
        ):
            self.assertIn(name, _refusal(**overrides))


if __name__ == "__main__":
    unittest.main()
