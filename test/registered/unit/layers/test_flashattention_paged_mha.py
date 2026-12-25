import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

for _module in ("sgl_kernel", "sgl_kernel.quantization", "sgl_kernel.scalar_type"):
    sys.modules.setdefault(_module, MagicMock())

from sglang.srt.layers.attention import flashattention_backend  # noqa: E402
from sglang.srt.layers.attention.flashattention_backend import (  # noqa: E402
    FlashAttentionBackend,
    _forward_splitkv_policy,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _backend():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.page_size = 1
    backend.kv_cache_dtype = torch.float16
    backend.kv_cache_dtype_str = "float8_e4m3fn"
    backend.kv_cache_is_mxfp8 = False
    backend.fa4_casts_fp8_kv = False
    backend.fa_impl_ver = 3
    backend.num_splits = 4
    return backend


def _pool_reading(k_buffer, v_buffer):
    """A pool whose every layer reads the given K and V through its router."""
    kv = SimpleNamespace(kv=Mock(return_value=(k_buffer, v_buffer)))
    return SimpleNamespace(layer_router=SimpleNamespace(read=Mock(return_value=kv)))


def _layer():
    return SimpleNamespace(
        layer_id=0,
        tp_k_head_num=2,
        tp_v_head_num=2,
        head_dim=16,
        v_head_dim=16,
    )


class TestFlashAttentionPagedMHA(unittest.TestCase):
    def test_target_verify_uses_decode_splitkv_policy_only_when_eligible(self):
        common = {
            "prefill_num_splits": 4,
            "decode_num_splits": 0,
        }
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.EXTEND,
                target_verify_uses_decode_policy=True,
                max_seqlen_k=1024,
                **common,
            ),
            (4, None),
        )
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.TARGET_VERIFY,
                target_verify_uses_decode_policy=True,
                max_seqlen_k=1024,
                **common,
            ),
            (0, 1024),
        )
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.TARGET_VERIFY,
                target_verify_uses_decode_policy=False,
                max_seqlen_k=1024,
                **common,
            ),
            (4, None),
        )
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.TARGET_VERIFY,
                prefill_num_splits=4,
                decode_num_splits=1,
                target_verify_uses_decode_policy=True,
                max_seqlen_k=1024,
            ),
            (1, 1024),
        )

    def test_get_paged_mha_kv_cache_refuses_head_groups_on_a_strided_pool(self):
        # A unified pool's slots are a whole ENTRY apart, and no view of the
        # head dim can regroup pages over that stride: refuse it loudly.
        layer = _layer()
        H, D, slots = layer.tp_k_head_num, layer.head_dim, 8
        entry = 64 * H * D  # every layer's K and V share the slot
        backing = torch.zeros(slots * entry)
        strided = backing.as_strided((slots, H, D), (entry, D, 1))
        self.assertFalse(strided.is_contiguous())

        backend = _backend()
        backend.token_to_kv_pool = _pool_reading(strided, strided)

        with self.assertRaises(AssertionError) as caught:
            backend.get_paged_mha_kv_cache(layer, head_group_num=2)
        self.assertIn("contiguous paged KV", str(caught.exception))

        key_cache, _ = backend.get_paged_mha_kv_cache(layer)
        self.assertEqual(key_cache.shape, (slots, 1, H, D))

    def test_dense_kv_slots_follow_each_request_through_its_pages(self):
        # Both requests end mid-page; request 1 starts on a page below request 0's.
        slots = flashattention_backend._dense_kv_slots(
            page_table=torch.tensor([[5, 2, 0], [1, 6, 3]]),
            seq_lens=torch.tensor([6, 9]),
            cu_seqlens_k=torch.tensor([0, 6, 15]),
            num_keys=15,
            page_size=4,
        )

        self.assertEqual(
            slots.tolist(),
            [20, 21, 22, 23, 8, 9, 4, 5, 6, 7, 24, 25, 26, 27, 12],
        )

    def test_dense_extend_wins_only_while_the_attention_pays_for_the_copy(self):
        # Qwen3-30B-A3B heads on one of four TP ranks.
        heads = dict(num_q_heads=8, num_kv_heads=1, head_dim=128)
        wins = flashattention_backend._dense_extend_wins

        self.assertTrue(wins(extend_lens=[4096], prefix_lens=[8192], **heads))
        # The work is too little for the copy's launch.
        self.assertFalse(wins(extend_lens=[1536], prefix_lens=[2048], **heads))
        # The copy would pass 256 MiB.
        self.assertFalse(wins(extend_lens=[8192], prefix_lens=[600_000], **heads))

    def test_fp8_query_dtype_is_decode_only(self):
        # A prefill graph captured on text is replayed for image batches, which
        # run FA4 on an unquantized q, so only decode takes fp8 q from RoPE.
        backend = _backend()
        backend.kv_cache_dtype = torch.float8_e4m3fn
        backend.use_mla = False
        swa = SimpleNamespace(head_dim=256, v_head_dim=256, is_cross_attention=False)
        full = SimpleNamespace(head_dim=512, v_head_dim=512, is_cross_attention=False)
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        extend = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        spec = SimpleNamespace(speculative_algorithm=None)
        with patch.object(flashattention_backend, "get_spec", return_value=spec):
            self.assertEqual(backend.fp8_query_dtype(swa, decode), torch.float8_e4m3fn)
            self.assertIsNone(backend.fp8_query_dtype(swa, extend))
            self.assertIsNone(backend.fp8_query_dtype(full, decode))
            backend.kv_cache_dtype = torch.float8_e5m2
            self.assertIsNone(backend.fp8_query_dtype(swa, decode))
            backend.kv_cache_dtype = torch.float8_e4m3fn
            spec.speculative_algorithm = "EAGLE"
            self.assertIsNone(backend.fp8_query_dtype(swa, decode))

    def test_an_auto_draft_over_an_fp8_target_passes_no_descales(self):
        """BUG REGRESSION. A draft whose own `auto` KV cache dtype resolves to
        its compute dtype under an FP8 target holds a BF16 cache, and its layers
        may still carry KV scales (FP8 weight quantization installs them). It
        was labelled with the target's FP8 flag, so the backend passed descales
        for BF16 inputs, which FA4 rejects."""
        backend = _backend()
        backend.kv_cache_dtype = torch.bfloat16
        backend.kv_cache_dtype_str = "auto"
        layer = SimpleNamespace(
            head_dim=128, k_scale=torch.tensor(1.0), v_scale=torch.tensor(1.0)
        )
        q = torch.ones(2, 128, dtype=torch.bfloat16)
        q_out, _, _, k_descale, v_descale = backend.prepare_paged_mha_query(
            q,
            None,
            None,
            layer,
            logical_batch_size=2,
            kv_head_num=1,
            is_prefill=False,
            ver=3,
        )
        self.assertIs(q_out, q)
        self.assertIsNone(k_descale)
        self.assertIsNone(v_descale)


def _load_fa4_kernels(*, deterministic):
    batch_invariance = MagicMock()
    modules = {
        "sglang.kernels.ops.attention.flash_attention_v4": MagicMock(),
        "sglang.kernels.ops.attention.flash_attn": MagicMock(),
        "sglang.kernels.ops.attention.flash_attn.cute": MagicMock(),
        "sglang.kernels.ops.attention.flash_attn.cute.batch_invariance": (
            batch_invariance
        ),
    }
    exec_config = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )
    with (
        patch.dict(sys.modules, modules),
        patch.object(flashattention_backend, "get_exec", return_value=exec_config),
    ):
        flashattention_backend._load_fa4_kernels((9, 0))
    return batch_invariance.set_batch_invariant


if __name__ == "__main__":
    unittest.main()
