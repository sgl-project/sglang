"""GPT-OSS cannot serve decode context parallelism on the Triton backend.

Every GPT-OSS layer carries attention sinks and a sliding window. The Triton
DCP extend path rejects both (`NotImplementedError`), and the decode KV-write
branch replaces the caller's write loc with one that has no window sub-pool ids,
so the first forward asserts after model/KV allocation. The combination has to
be refused at argument resolution instead (#59733).

These cases pin the GPT-OSS argument-resolution branch, not the kernels: they
assert that the unsupported backend/DCP combination is rejected before launch,
and that single-width DCP and non-Triton backends still resolve.
"""

from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import model_hook
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _hf_config():
    return SimpleNamespace(
        architectures=["GptOssForCausalLM"],
        model_type="gpt_oss",
        sliding_window=128,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
    )


def _resolve_gpt_oss(*, dcp_size, prefill, decode):
    """Run the real GptOss branch with resolved Ampere-CUDA platform facts."""
    model_config = SimpleNamespace(
        hf_config=_hf_config(),
        decision_config=None,
        is_embedding_gemma=False,
        is_multimodal=False,
        is_multimodal_chunked_prefill_supported=True,
        joint_head_config=None,
        pointer_head=None,
    )
    cfg = SimpleNamespace(
        model_path="openai/gpt-oss-20b",
        dcp_size=dcp_size,
        tp_size=4,
        pp_size=1,
        ep_size=1,
        enable_deterministic_inference=False,
        enable_dsa_cache_layer_split=False,
        cp_decode_attn_mode=None,
        enable_prefill_cp=False,
        attention_backend="triton",
        prefill_attention_backend=prefill,
        decode_attention_backend=decode,
    )
    platform = SimpleNamespace(is_npu=False, is_xpu=False, is_cuda=True, is_hip=False)
    server_args = SimpleNamespace(_resolved_overrides=[])
    with patch.object(model_hook, "resolving_view", return_value=cfg), patch.object(
        model_hook, "model_config_of", return_value=model_config
    ), patch.object(model_hook, "get_platform", return_value=platform), patch.object(
        model_hook, "attention_backends_of", return_value=(prefill, decode)
    ), patch.object(
        model_hook, "parse_connector_type", return_value=object()
    ), patch.object(
        model_hook, "is_nemotron_decision", return_value=False
    ), patch.object(
        model_hook, "collect_model_override_declarations", return_value=[]
    ), patch.object(
        model_hook, "validate_declarations", return_value=None
    ), patch.object(
        model_hook, "declare_resolution", return_value=None
    ), patch.object(
        model_hook, "run_post_process_pass", return_value=None
    ):
        model_hook.handle_model_specific_adjustments(server_args)


class TestGptOssTritonDcpAtResolution(CustomTestCase):
    def test_reported_config_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "--decode-context-parallel-size=1"
        ):
            _resolve_gpt_oss(dcp_size=2, prefill="triton", decode="triton")

    def test_each_phase_with_triton_is_rejected(self):
        for prefill, decode in (
            ("triton", "fa3"),
            ("fa3", "triton"),
        ):
            with self.subTest(prefill=prefill, decode=decode):
                with self.assertRaisesRegex(
                    ValueError, "--decode-context-parallel-size=1"
                ):
                    _resolve_gpt_oss(dcp_size=2, prefill=prefill, decode=decode)

    def test_single_width_triton_still_resolves(self):
        _resolve_gpt_oss(dcp_size=1, prefill="triton", decode="triton")

    def test_non_triton_dcp_still_resolves(self):
        _resolve_gpt_oss(dcp_size=2, prefill="fa3", decode="fa3")


if __name__ == "__main__":
    import unittest

    unittest.main()
