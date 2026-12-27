"""MXFP4 DSA prefill must route any batch with a cached prefix to sparse MLA.

Dense ``MHA_ONE_SHOT`` cannot expand 400-byte packed MXFP4 prefix rows, so on
gfx950 Triton DSA only all-cold batches (every ``extend_prefix_len == 0``) may
select ``use_mha=True`` / ``AttnForwardMethod.MHA_ONE_SHOT``; mixed-prefix and
all-cached batches must select ``use_mha=False`` / ``AttnForwardMethod.MLA``,
while FP8 KV caches keep ``MHA_ONE_SHOT`` on mixed-prefix batches.
"""

import unittest

import torch

from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_backend_handler import (
    handle_attention_dsa,
)
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
    AttnForwardMethod,
)
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DEFAULT_DEVICE,
    DEFAULT_HIDDEN_SIZE,
    _make_forward_batch,
)
from sglang.test.kits.attention_unittest.attention_methods.dsa_attention import (
    DSA_INDEX_HEAD_DIM,
    DSA_PAGE_SIZE,
    DSA_SPARSE_INDEX_TOPK,
    DSA_SPARSE_QK_NOPE_HEAD_DIM,
    DSA_SPARSE_QK_ROPE_HEAD_DIM,
    DSAAttentionCase,
    DSAMockModelRunner,
    TinyDSAModelConfig,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")

_ON_GFX950 = is_hip() and torch.cuda.is_available() and is_gfx95_supported()
_MXFP4_KV_CACHE_DIM = 400
_FP8_KV_CACHE_DIM = (
    DSA_SPARSE_QK_NOPE_HEAD_DIM
    + (DSA_SPARSE_QK_NOPE_HEAD_DIM // DSATokenToKVPool.quant_block_size) * 4
    + DSA_SPARSE_QK_ROPE_HEAD_DIM * 2
)


def _make_case(
    name: str, prefix_lens: tuple[int, ...], extend_lens: tuple[int, ...]
) -> DSAAttentionCase:
    return DSAAttentionCase(
        name=name,
        backend="dsa",
        forward_mode=ForwardMode.EXTEND,
        num_heads=12,
        num_kv_heads=1,
        page_size=DSA_PAGE_SIZE,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
    )


def _build_backend(
    testcase: CustomTestCase,
    case: DSAAttentionCase,
    *,
    kv_format: str,
) -> tuple[DSAMockModelRunner, DeepseekSparseAttnBackend, int]:
    max_context_len = max(case.seq_lens)
    head_dim = DSA_SPARSE_QK_NOPE_HEAD_DIM + DSA_SPARSE_QK_ROPE_HEAD_DIM
    model_config = TinyDSAModelConfig(
        num_heads=case.num_heads,
        num_kv_heads=case.num_kv_heads,
        head_dim=head_dim,
        hidden_size=DEFAULT_HIDDEN_SIZE,
        context_len=max_context_len,
        qk_nope_head_dim=DSA_SPARSE_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=DSA_SPARSE_QK_ROPE_HEAD_DIM,
        kv_lora_rank=DSA_SPARSE_QK_NOPE_HEAD_DIM,
        index_topk=DSA_SPARSE_INDEX_TOPK,
    )
    model_config.hf_config.architectures = ["KimiK31ForConditionalGeneration"]
    runner = DSAMockModelRunner(
        case=case,
        model_config=model_config,
        dtype=torch.bfloat16,
        device=DEFAULT_DEVICE,
        max_context_len=max_context_len,
        head_dim=head_dim,
        dsa_prefill_backend="triton",
        dsa_decode_backend="triton",
        fp8_kv_cache=(kv_format == "fp8"),
    )
    testcase.addCleanup(runner._server_args_override.restore)
    if kv_format == "mxfp4":
        max_token_loc = case.page_size + case.batch_size * max_context_len
        runner.kv_cache_dtype = torch.uint8
        runner.token_to_kv_pool = DSATokenToKVPool(
            size=max_token_loc + case.page_size,
            page_size=case.page_size,
            kv_lora_rank=model_config.kv_lora_rank,
            dtype=torch.uint8,
            qk_rope_head_dim=model_config.qk_rope_head_dim,
            layer_num=1,
            device=DEFAULT_DEVICE,
            index_head_dim=DSA_INDEX_HEAD_DIM,
            enable_memory_saver=False,
            kv_cache_dim=_MXFP4_KV_CACHE_DIM,
        )
        runner.init_runner_ids()
    backend = DeepseekSparseAttnBackend(runner)
    pool = runner.token_to_kv_pool
    if kv_format == "mxfp4":
        testcase.assertTrue(pool.dsa_kv_cache_store_mxfp4)
        testcase.assertEqual(pool.dtype, torch.uint8)
        testcase.assertEqual(pool.kv_cache_dim, _MXFP4_KV_CACHE_DIM)
        testcase.assertTrue(backend.dsa_kv_cache_store_mxfp4)
    else:
        testcase.assertTrue(pool.dsa_kv_cache_store_fp8)
        testcase.assertEqual(pool.dtype, torch.float8_e4m3fn)
        testcase.assertEqual(pool.kv_cache_dim, _FP8_KV_CACHE_DIM)
        testcase.assertFalse(backend.dsa_kv_cache_store_mxfp4)
    testcase.assertTrue(backend.supports_mha_one_shot)
    testcase.assertEqual(backend.dsa_prefill_impl, "triton")
    testcase.assertEqual(backend.dsa_decode_impl, "triton")
    return runner, backend, max_context_len


@unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
class TestDSAMxfp4PrefillDispatch(CustomTestCase):
    def _assert_prefill_dispatch(
        self,
        *,
        name: str,
        prefix_lens: tuple[int, ...],
        extend_lens: tuple[int, ...],
        kv_format: str,
        expected_use_mha: bool,
        expected_method: AttnForwardMethod,
    ) -> None:
        case = _make_case(name, prefix_lens, extend_lens)
        runner, backend, max_context_len = _build_backend(
            self, case, kv_format=kv_format
        )
        forward_batch = _make_forward_batch(
            case,
            runner,
            max_context_len=max_context_len,
            device=DEFAULT_DEVICE,
        )
        with forward_context(ForwardContext(attn_backend=backend)):
            backend.init_forward_metadata(forward_batch)
            method = handle_attention_dsa(None, forward_batch)
        self.assertIs(backend.use_mha, expected_use_mha)
        self.assertIs(method, expected_method)

    def test_mxfp4_cold_prefill_uses_mha_one_shot(self):
        self._assert_prefill_dispatch(
            name="dsa_mxfp4_cold",
            prefix_lens=(0, 0),
            extend_lens=(128, 128),
            kv_format="mxfp4",
            expected_use_mha=True,
            expected_method=AttnForwardMethod.MHA_ONE_SHOT,
        )

    def test_mxfp4_mixed_prefix_uses_mla(self):
        self._assert_prefill_dispatch(
            name="dsa_mxfp4_mixed_prefix",
            prefix_lens=(0, 64),
            extend_lens=(128, 64),
            kv_format="mxfp4",
            expected_use_mha=False,
            expected_method=AttnForwardMethod.MLA,
        )

    def test_mxfp4_all_cached_prefix_uses_mla(self):
        self._assert_prefill_dispatch(
            name="dsa_mxfp4_all_cached",
            prefix_lens=(64, 64),
            extend_lens=(64, 64),
            kv_format="mxfp4",
            expected_use_mha=False,
            expected_method=AttnForwardMethod.MLA,
        )

    def test_fp8_mixed_prefix_uses_mha_one_shot(self):
        self._assert_prefill_dispatch(
            name="dsa_fp8_mixed_prefix",
            prefix_lens=(0, 64),
            extend_lens=(128, 64),
            kv_format="fp8",
            expected_use_mha=True,
            expected_method=AttnForwardMethod.MHA_ONE_SHOT,
        )


if __name__ == "__main__":
    unittest.main()
