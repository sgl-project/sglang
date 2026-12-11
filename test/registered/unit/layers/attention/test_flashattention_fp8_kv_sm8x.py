"""The fa3 backend rejects an FP8 KV cache on SM8x when it is built.

FlashAttention on SM8x takes FP16/BF16 inputs only, so without the check the
first forward fails inside the kernel instead of at startup.
"""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.model_executor.model_runner as model_runner_module
import sglang.srt.speculative.spec_utils as spec_utils
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import flashattention_backend as flashattention_module
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


class _ModelRunner:
    decode_num_tokens_per_req = ModelRunner.decode_num_tokens_per_req

    def __init__(self, kv_cache_dtype, kv_cache_dtype_str):
        self.is_draft_worker = False
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.model_config = SimpleNamespace(
            is_encoder_decoder=False,
            is_local_attention_model=False,
            context_len=128,
            attention_arch=AttentionArch.MHA,
            head_dim=128,
            hf_config=SimpleNamespace(sample_from_anchor=False),
            hf_text_config=SimpleNamespace(
                num_attention_heads=1, attn_logit_softcapping=None
            ),
            get_num_kv_heads=lambda _tp_size: 1,
        )
        self.device = "cpu"
        self.req_to_token_pool = SimpleNamespace(
            row_width=128, req_to_token=torch.zeros((3, 128), dtype=torch.int32)
        )
        self.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(routes_to=lambda _kind: False)
        )
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_cache_dtype_str = kv_cache_dtype_str
        self.page_size = 1
        self.sliding_window_size = None
        self.runner_ids = SimpleNamespace(is_translating=False)
        self.attention_chunk_size = None
        self.prefill_aware_swa = False
        self.server_args = SimpleNamespace()


def _fake_attention_module(name, *, with_scheduler_metadata=False):
    module = ModuleType(name)
    module.flash_attn_varlen_func = lambda: None
    module.flash_attn_with_kvcache = lambda: None
    if with_scheduler_metadata:
        module.get_scheduler_metadata = lambda: None
    return module


def _make_backend(kv_cache_dtype, kv_cache_dtype_str, device_capability):
    spec = SimpleNamespace(
        speculative_algorithm=None,
        speculative_eagle_topk=None,
        speculative_num_draft_tokens=None,
    )
    parallel = SimpleNamespace(
        attn_cp_size=1, attn_tp_size=1, enable_prefill_cp=False, attn_dp_enabled=False
    )
    execution = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    modules = {
        "sgl_fa3": _fake_attention_module("sgl_fa3", with_scheduler_metadata=True),
        "sglang.kernels.ops.attention.flash_attention_v4": _fake_attention_module(
            "sglang.kernels.ops.attention.flash_attention_v4"
        ),
    }
    with (
        patch.dict(sys.modules, modules),
        patch.object(flashattention_module, "get_spec", return_value=spec),
        patch.object(model_runner_module, "get_spec", return_value=spec),
        patch.object(spec_utils, "get_spec", return_value=spec),
        patch.object(flashattention_module, "get_parallel", return_value=parallel),
        patch.object(flashattention_module, "get_exec", return_value=execution),
        patch.object(
            flashattention_module,
            "get_model",
            return_value=SimpleNamespace(is_embedding=False),
        ),
        patch.object(
            flashattention_module,
            "get_schedule",
            return_value=SimpleNamespace(
                chunked_prefill_size=-1, prefill_only_disable_kv_cache=False
            ),
        ),
        patch.object(
            flashattention_module,
            "get_memory",
            return_value=SimpleNamespace(disable_radix_cache=False),
        ),
        patch.object(flashattention_module, "get_kv_shard_pool", return_value=None),
        patch.object(
            flashattention_module,
            "get_device_capability",
            return_value=device_capability,
        ),
    ):
        return FlashAttentionBackend(
            _ModelRunner(kv_cache_dtype, kv_cache_dtype_str), fa_impl_ver=3
        )


class TestFlashAttentionFp8KvOnSm8x(CustomTestCase):
    def test_fp8_kv_cache_is_rejected_on_sm8x(self):
        # "fp8_e4m3" is also the label of an auto KV cache whose checkpoint
        # declares kv_cache_quant_algo FP8.
        for capability, dtype, label in (
            ((8, 9), torch.float8_e4m3fn, "fp8_e4m3"),
            ((8, 0), torch.float8_e4m3fn, "fp8_e4m3"),
            ((8, 6), torch.float8_e5m2, "fp8_e5m2"),
        ):
            with self.subTest(capability=capability, label=label):
                with self.assertRaisesRegex(ValueError, f"cannot read a {label}"):
                    _make_backend(dtype, label, capability)

    def test_supported_combinations_still_build(self):
        for capability, dtype, label in (
            ((8, 9), torch.bfloat16, "auto"),
            ((8, 0), torch.float16, "auto"),
            ((9, 0), torch.float8_e4m3fn, "fp8_e4m3"),
        ):
            with self.subTest(capability=capability, label=label):
                backend = _make_backend(dtype, label, capability)
                self.assertEqual(backend.kv_cache_dtype, dtype)


if __name__ == "__main__":
    unittest.main()
