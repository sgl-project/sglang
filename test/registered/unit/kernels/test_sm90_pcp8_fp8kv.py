import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.glm_loop_hook import validate_glm_loop_server_args
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _hf_config():
    return SimpleNamespace(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        index_topk=2048,
        text_config=SimpleNamespace(
            loop_prelude_layers=26,
            loop_layers=28,
            loop_cycles=2,
            loop_coda_layers=24,
            loop_swa_window=128,
            index_topk=2048,
        ),
    )


def _server_args(**overrides):
    args = SimpleNamespace(
        encoder_only=False,
        pp_size=1,
        pp_stage_tp_sizes=None,
        pp_stage_cp_sizes=None,
        pp_stage_ep_sizes=None,
        enable_two_batch_overlap=False,
        enable_prefill_cp=True,
        attn_cp_size=8,
        cp_strategy="interleave",
        cp_kv_layout=None,
        enable_dsa_cache_layer_split=False,
        enable_kv_cache_sharding=False,
        dcp_size=1,
        enable_eplb=False,
        init_expert_location="trivial",
        cpu_offload_gb=0,
        enable_flashinfer_allreduce_fusion=False,
        enable_aiter_allreduce_fusion=False,
        attention_backend="dsa",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        dsa_prefill_backend="flashmla_sparse",
        dsa_decode_backend="flashmla_sparse",
        kv_cache_dtype="fp8_e4m3",
        speculative_eagle_topk=1,
        swa_full_tokens_ratio=None,
        disable_hybrid_swa_memory=False,
        disaggregation_mode="null",
        enable_unified_memory=False,
        enable_hisparse=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class TestSm90Pcp8Fp8KvGate(CustomTestCase):
    def test_sm90_allows_interleave_pcp_with_packed_fp8_kv(self):
        with override_platform(
            is_cuda=True,
            is_npu=False,
            is_xpu=False,
            is_hip=False,
            is_sm90=True,
            is_sm100=False,
            device_sm=90,
        ):
            validate_glm_loop_server_args(_server_args(), _hf_config())
            for overrides in (
                dict(cp_strategy="zigzag"),
                dict(enable_unified_memory=True),
                dict(enable_hisparse=True),
                dict(disaggregation_mode="prefill"),
            ):
                with self.subTest(sm90_reject=overrides):
                    with self.assertRaises(ValueError):
                        validate_glm_loop_server_args(
                            _server_args(**overrides), _hf_config()
                        )

    def test_non_sm90_keeps_packed_fp8_prefill_cp_rejected(self):
        for name, platform_kwargs in (
            ("sm80", dict(is_cuda=True, is_sm90=False, is_sm100=False, device_sm=80)),
            ("sm89", dict(is_cuda=True, is_sm90=False, is_sm100=False, device_sm=89)),
            ("sm100", dict(is_cuda=True, is_sm90=False, is_sm100=True, device_sm=100)),
            ("sm103", dict(is_cuda=True, is_sm90=False, is_sm100=False, device_sm=103)),
            (
                "rocm_cap90",
                dict(
                    is_cuda=False,
                    is_hip=True,
                    is_sm90=False,
                    is_sm100=False,
                    device_sm=90,
                ),
            ),
            (
                "rocm_cap0",
                dict(
                    is_cuda=False,
                    is_hip=True,
                    is_sm90=False,
                    is_sm100=False,
                    device_sm=0,
                ),
            ),
            (
                "cpu",
                dict(
                    is_cuda=False,
                    is_hip=False,
                    is_sm90=False,
                    is_sm100=False,
                    device_sm=0,
                ),
            ),
        ):
            with self.subTest(arch=name):
                with override_platform(
                    is_npu=False,
                    is_xpu=False,
                    **{
                        "is_hip": False,
                        **platform_kwargs,
                    },
                ):
                    with self.assertRaises(ValueError):
                        validate_glm_loop_server_args(_server_args(), _hf_config())

    def test_dsa_backend_sm90_cp_interleave_requires_cuda_capability_90(self):
        backend = SimpleNamespace()
        dummy_batch = SimpleNamespace()
        with patch(
            "sglang.srt.layers.attention.dsa_backend.can_dsa_prefill_cp_interleave",
            return_value=True,
        ):
            for name, cap, plat_kw, expected in (
                ("cuda_sm90", (9, 0), dict(is_cuda=True, is_hip=False), True),
                ("cuda_sm89", (8, 9), dict(is_cuda=True, is_hip=False), False),
                ("cuda_sm100", (10, 0), dict(is_cuda=True, is_hip=False), False),
                ("rocm_cap90", (9, 0), dict(is_cuda=False, is_hip=True), False),
                ("cpu", (9, 0), dict(is_cuda=False, is_hip=False), False),
            ):
                with self.subTest(case=name):
                    backend.device_capability = cap
                    with override_platform(**plat_kw):
                        self.assertIs(
                            DeepseekSparseAttnBackend._is_sm90_cp_interleave(
                                backend, dummy_batch
                            ),
                            expected,
                        )


if __name__ == "__main__":
    unittest.main()
