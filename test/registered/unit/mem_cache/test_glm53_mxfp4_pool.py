"""CPU: the ``mxfp4_ds_mla`` (GLM-5.3 MXFP4) KV cache on the standard MLA/DSA pools.

Covers the 400-byte row width selection, the pool flag and its write/read doors.
"""

import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt.mem_cache import kv_cache_configurator as configurator
from sglang.srt.mem_cache import kv_cache_dtype as dtype
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _device_pool(store_dtype=torch.uint8, kv_dim=400, layers=2, *, use_dsa=True):
    return MLATokenToKVPool(
        size=128,
        page_size=64,
        dtype=store_dtype,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        layer_num=layers,
        device="cpu",
        enable_memory_saver=False,
        use_dsa=use_dsa,
        override_kv_cache_dim=kv_dim,
    )


class TestMXFP4KVCacheDim(CustomTestCase):
    def _dim(self, *, hip, server_dtype, store_dtype=torch.uint8, dsa=True):
        model_config = NS(hf_config=NS(), kv_lora_rank=512, qk_rope_head_dim=64)
        kernel = NS(dsa_prefill_backend="tilelang", dsa_decode_backend="tilelang")
        with (
            mock.patch.object(configurator, "_is_hip", hip),
            mock.patch.object(configurator, "is_deepseek_dsa", return_value=dsa),
            mock.patch.object(configurator, "is_kimi_k31", return_value=False),
            mock.patch.object(
                configurator,
                "get_model",
                return_value=NS(kv_cache_dtype=server_dtype),
            ),
            mock.patch.object(
                configurator,
                "get_disagg",
                return_value=NS(disaggregation_mode="null"),
            ),
            mock.patch.object(configurator, "get_exec", return_value=NS(kernel=kernel)),
        ):
            return configurator.calculate_mla_kv_cache_dim(
                model_config=model_config, kv_cache_dtype=store_dtype
            )

    def test_only_hip_dsa_mxfp4_selects_the_400_byte_row(self):
        self.assertEqual(self._dim(hip=True, server_dtype="mxfp4_ds_mla"), 400)
        for change in (
            dict(hip=False),
            dict(dsa=False),
            dict(server_dtype="fp8_e4m3", store_dtype=torch.float8_e4m3fn),
        ):
            kw = {"hip": True, "server_dtype": "mxfp4_ds_mla", **change}
            with self.subTest(change=change):
                self.assertEqual(self._dim(**kw), 576)

    def test_glm53_mxfp4_eagle_draft_predicate(self):
        eagle = NS(is_eagle=lambda: True, is_eagle3=lambda: False)
        eagle3 = NS(is_eagle=lambda: True, is_eagle3=lambda: True)
        other = NS(is_eagle=lambda: False, is_eagle3=lambda: False)
        base = dict(
            kv_cache_dtype="mxfp4_ds_mla",
            is_draft_worker=True,
            architecture="GlmMoeDsaForCausalLMNextN",
        )
        self.assertTrue(dtype.is_glm53_mxfp4_eagle_draft(**base, spec_algorithm=eagle))
        for change, spec_algorithm in (
            (dict(), eagle3),
            (dict(), other),
            (dict(), None),
            (dict(is_draft_worker=False), eagle),
            (dict(architecture="GlmMoeDsaForCausalLM"), eagle),
            (dict(kv_cache_dtype="fp8_e4m3"), eagle),
        ):
            with self.subTest(change=change, spec_algorithm=spec_algorithm):
                self.assertFalse(
                    dtype.is_glm53_mxfp4_eagle_draft(
                        **{**base, **change}, spec_algorithm=spec_algorithm
                    )
                )

    def test_mxfp4_resolves_to_byte_storage_only_for_the_eagle_draft(self):
        base = dict(
            server_args_kv_cache_dtype="mxfp4_ds_mla",
            quant_config=None,
            model_dtype=torch.bfloat16,
            is_dflash=False,
            speculative_draft_attention_backend="dsa",
        )
        self.assertEqual(
            dtype.configure_kv_cache_dtype(**base, is_draft_worker=False),
            ("mxfp4_ds_mla", torch.uint8),
        )
        with self.assertRaises(ValueError):
            dtype.configure_kv_cache_dtype(**base, is_draft_worker=True)
        self.assertEqual(
            dtype.configure_kv_cache_dtype(
                **base, is_draft_worker=True, is_glm53_mxfp4_eagle_draft=True
            ),
            ("mxfp4_ds_mla", torch.uint8),
        )


class TestMXFP4Pool(CustomTestCase):
    def setUp(self):
        cm = get_parallel().override(attn_dcp_size=1)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def test_flag_requires_dsa_byte_storage_and_the_400_byte_row(self):
        pool = _device_pool()
        self.assertTrue(pool.dsa_kv_cache_store_mxfp4)
        self.assertEqual(pool.kv_cache_dim, 400)
        self.assertEqual(tuple(pool.get_key_buffer(0).shape), (192, 1, 400))
        self.assertEqual(pool.get_key_buffer(0).dtype, torch.uint8)
        self.assertFalse(_device_pool(torch.bfloat16, None).dsa_kv_cache_store_mxfp4)
        self.assertFalse(_device_pool(torch.uint8, 576).dsa_kv_cache_store_mxfp4)
        self.assertFalse(
            _device_pool(torch.uint8, 400, use_dsa=False).dsa_kv_cache_store_mxfp4
        )
        with mock.patch.object(
            memory_pool,
            "current_platform",
            NS(is_out_of_tree=lambda: True),
        ):
            self.assertFalse(_device_pool().dsa_kv_cache_store_mxfp4)

    def test_writes_go_to_the_mxfp4_writer_and_raw_doors_refuse(self):
        pool = _device_pool()
        self.assertFalse(pool.supports_external_mla_kv_write)
        loc = torch.tensor([3, 4])
        k = torch.zeros((2, 1, 512), dtype=torch.bfloat16)
        kr = torch.zeros((2, 1, 64), dtype=torch.bfloat16)
        with mock.patch.object(memory_pool, "set_mla_kv_buffer_mxfp4") as write:
            pool.set_mla_kv_buffer(NS(layer_id=1), loc, k, kr)
        dst, got_loc, got_k, got_kr = write.call_args.args
        self.assertIs(dst, pool.kv_buffer[1])
        self.assertIs(got_loc, loc)
        self.assertIs(got_k, k)
        self.assertIs(got_kr, kr)
        with self.assertRaises(NotImplementedError):
            pool.set_kv_buffer(NS(layer_id=0), loc, k, k)
        with self.assertRaises(NotImplementedError):
            pool.get_mla_kv_buffer(NS(layer_id=0), loc)


if __name__ == "__main__":
    unittest.main()
