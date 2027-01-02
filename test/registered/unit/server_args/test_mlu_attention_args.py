import unittest
from types import SimpleNamespace

import torch

from sglang.srt.arg_groups.kv_cache_hook import (
    handle_cache_compatibility,
    handle_int8_kv_cache_compatibility,
)
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.platform_hook import (
    handle_mlu_attention_backend_compatibility,
    handle_mlu_backends,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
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
    def test_mlu_kv_cache_transfer_compatibility(self):
        def check(arch=AttentionArch.MLA, backend="mlu", mode="decode", **options):
            args = ServerArgs(
                model_path="dummy",
                device="mlu",
                attention_backend=backend,
                disaggregation_mode=mode,
                cuda_graph_config=CudaGraphConfig(),
                **options,
            )
            args._model_config = SimpleNamespace(
                attention_arch=arch,
                hf_config=SimpleNamespace(),
                hf_text_config=SimpleNamespace(dtype=torch.bfloat16),
            )
            with envs.SGLANG_USE_HND_KVCACHE.override(backend == "mlu"):
                handle_mlu_backends(args)
                handle_mlu_attention_backend_compatibility(args)
            return resolving_view(args).disaggregation_decode_retraction_backup

        for reason, options in (
            ("HiCache", dict(mode="null", enable_hierarchical_cache=True)),
            ("offload", dict(disaggregation_decode_enable_offload_kvcache=True)),
            ("host-pool", dict(disaggregation_decode_retraction_backup="host_pool")),
            ("INT8", dict(mode="prefill", kv_cache_dtype="int8")),
            ("HND", dict(arch=AttentionArch.MHA)),
        ):
            with (
                self.subTest(**options),
                self.assertRaisesRegex(NotImplementedError, reason),
            ):
                check(**options)

        for arch, backend in (
            (AttentionArch.MLA, "mlu"),
            (AttentionArch.MHA, "triton"),
        ):
            with self.subTest(arch=arch, backend=backend):
                self.assertEqual(check(arch=arch, backend=backend), "cpu_tensor")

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
