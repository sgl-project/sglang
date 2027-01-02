import unittest
from types import SimpleNamespace

import torch

from sglang.srt.arg_groups.kv_cache_hook import (
    handle_cache_compatibility,
    handle_int8_kv_cache_compatibility,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.platform_hook import (
    handle_mlu_attention_backend_compatibility,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=5, suite="extra-test-1-mlu")


class TestMLUAttentionArgs(CustomTestCase):
    def test_mlu_attention_model_dtype(self):
        def check(dtype, backend="mlu", *, dtype_override=None):
            args = ServerArgs(
                model_path="dummy", device="mlu", attention_backend=backend, dtype=dtype
            )
            args._model_config = SimpleNamespace(
                dtype=getattr(torch, dtype),
                hf_config=SimpleNamespace(),
                hf_text_config=SimpleNamespace(dtype=torch.bfloat16),
            )
            if dtype_override is not None:
                declare_resolution(args, "model_override", dtype=dtype_override)
            with envs.SGLANG_USE_HND_KVCACHE.override(backend == "mlu"):
                handle_mlu_attention_backend_compatibility(args)

        with self.assertRaisesRegex(ValueError, "does not support float32"):
            check("float32")
        check("float16")
        check("bfloat16")
        check("float32", dtype_override="bfloat16")
        check("float32", backend="triton")

    @override_platform(is_mlu=True)
    def test_mlu_int8_rejects_cpu_device(self):
        args = ServerArgs(model_path="dummy", device="cpu", kv_cache_dtype="int8")
        with self.assertRaisesRegex(ValueError, "Ascend NPU or Cambricon MLU"):
            handle_int8_kv_cache_compatibility(args)

    @override_platform(is_mlu=True)
    def test_mlu_int8_requires_mlu_attention(self):
        args = dict(model_path="dummy", device="mlu", kv_cache_dtype="int8")
        mlu = ServerArgs(**args, attention_backend="mlu")
        mlu._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(dtype=torch.bfloat16),
        )
        handle_int8_kv_cache_compatibility(mlu)
        with envs.SGLANG_USE_HND_KVCACHE.override(True):
            handle_mlu_attention_backend_compatibility(mlu)

        with self.assertRaisesRegex(ValueError, "requires the mlu attention backend"):
            handle_mlu_attention_backend_compatibility(
                ServerArgs(**args, attention_backend="triton")
            )

    @override_platform(is_mlu=True)
    def test_mlu_int8_rejects_lmcache(self):
        args = ServerArgs(
            model_path="dummy", kv_cache_dtype="int8", enable_lmcache=True
        )
        with self.assertRaisesRegex(
            ValueError, "--enable-lmcache.*int8 kv cache on MLU"
        ):
            handle_cache_compatibility(args)


if __name__ == "__main__":
    unittest.main()
