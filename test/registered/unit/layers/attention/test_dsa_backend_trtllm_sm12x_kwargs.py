"""Hermetic unit tests for DeepseekSparseAttnBackend._forward_trtllm's SM12x
kwarg selection to flashinfer's dispatcher.

On SM120/SM121 (consumer Blackwell) there is no trtllm-gen kernel; the dsa
"trtllm" backend must instead route to flashinfer's native sparse-MLA kernel:
`backend="auto"` (flashinfer's dispatcher then picks its "sparse" kernel for
cc==12 + sparse_mla_top_k>0), a `torch.uint8` view of the packed KV buffer,
`kv_scale_format="arbitrary_fp32"` (sglang's quantize_k_cache writes
amax/448 arbitrary fp32 tile scales, not pow2/ue8m0), and
`skip_softmax_threshold_scale_factor=None` and
`multi_ctas_kv_counter_buffer=None` (both unsupported by the sparse
backend, which raises on non-None values). On any other arch/config the
call must stay byte-identical to upstream ("trtllm-gen" / "auto" scale
format / the raw kv view / the skip-softmax env value / the persistent
counter buffer).

This is exercised by monkeypatching flashinfer.decode's dispatcher (via
sys.modules, so the test does not require flashinfer to be installed) and
calling `_forward_trtllm` against a lightweight fake backend object -- no
GPU, no real model weights.

`get_platform()` is patched directly, the same way as the other module-level
accessors below (`dsa_use_prefill_cp`, `grow_multi_ctas_kv_counter_buffer_
if_needed`): upstream's platform-facts refactor removed the module-level
`_IS_SM120` and folded it into a live `get_platform().is_sm120` read.
"""

from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend as db
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _install_fake_flashinfer_decode(captured: dict):
    """Replace flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla with a
    kwarg-capturing stub via sys.modules, independent of whether the real
    flashinfer package is installed in this environment."""

    def _fake_call(**kwargs):
        captured.update(kwargs)
        return torch.zeros(1)

    fake_decode = types.ModuleType("flashinfer.decode")
    fake_decode.trtllm_batch_decode_with_kv_cache_mla = _fake_call
    fake_flashinfer = types.ModuleType("flashinfer")
    fake_flashinfer.decode = fake_decode
    return mock.patch.dict(
        sys.modules, {"flashinfer": fake_flashinfer, "flashinfer.decode": fake_decode}
    )


def _fake_backend(*, dsa_kv_cache_store_fp8: bool):
    """A minimal stand-in for a DeepseekSparseAttnBackend instance, providing
    just enough surface for _forward_trtllm to reach the flashinfer call
    without touching a GPU or real model weights."""
    physical_page_size = 1
    kv_cache_dim = 8
    num_tokens = 4  # decode: one token per sequence

    k_cache = torch.zeros(
        num_tokens, physical_page_size, kv_cache_dim, dtype=torch.bfloat16
    )
    page_table = torch.zeros((num_tokens, 1), dtype=torch.int32)
    counter_buffer = torch.zeros(8, dtype=torch.uint8)

    return SimpleNamespace(
        forward_metadata=SimpleNamespace(max_seq_len_k=128),
        # bf16, not fp8: keeps the (unrelated) fused rope+fp8-quantize branch
        # off regardless of _sparse_sm120, isolating the kwarg selection.
        kv_cache_dtype=torch.bfloat16,
        dsa_kv_cache_store_fp8=dsa_kv_cache_store_fp8,
        kv_layers=SimpleNamespace(
            read=lambda layer_id: SimpleNamespace(key=lambda: k_cache)
        ),
        physical_page_size=physical_page_size,
        kv_cache_dim=kv_cache_dim,
        use_fused_topk=True,
        _get_fused_topk_page_table=lambda topk_indices: page_table,
        _pad_topk_indices=lambda topk_indices, rows: topk_indices,
        _pad_trtllm_sparse_page_table=lambda table: (table, table.shape[1]),
        _trtllm_fused_q=False,
        dsa_shards_index_k=False,
        attn_dcp_size=1,
        workspace_buffer=object(),
        qk_nope_head_dim=6,
        kv_lora_rank=2,
        qk_rope_head_dim=2,
        dsa_index_topk=2048,
        device="cpu",
        num_q_heads=1,
        _multi_ctas_kv_counter_buffer=counter_buffer,
        _multi_ctas_kv_counter_for=lambda num_query_rows: counter_buffer,
    )


def _fake_layer():
    return SimpleNamespace(
        tp_q_head_num=1,
        head_dim=4,
        v_head_dim=4,
        scaling=1.0,
        is_cross_attention=False,
        layer_id=0,
    )


def _fake_forward_batch():
    return SimpleNamespace(attn_cp_metadata=None)


class TestForwardTrtllmSM12xKwargs(CustomTestCase):
    def _run(self, *, is_sm120: bool, dsa_kv_cache_store_fp8: bool):
        captured: dict = {}
        num_tokens = 4
        q = torch.zeros(num_tokens, 4)
        seq_lens = torch.ones(num_tokens, dtype=torch.int32)
        backend = _fake_backend(dsa_kv_cache_store_fp8=dsa_kv_cache_store_fp8)
        fake_platform = SimpleNamespace(is_sm120=is_sm120)

        with (
            mock.patch.object(db, "get_platform", lambda: fake_platform),
            mock.patch.object(db, "dsa_use_prefill_cp", lambda forward_batch: False),
            _install_fake_flashinfer_decode(captured),
        ):
            db.DeepseekSparseAttnBackend._forward_trtllm(
                backend,
                q=q,
                k=None,
                v=None,
                layer=_fake_layer(),
                forward_batch=_fake_forward_batch(),
                seq_lens=seq_lens,
                save_kv_cache=False,
                q_rope=None,
                k_rope=None,
            )
        return captured, backend

    def test_sm12x_fp8_pool_selects_sparse_kwargs(self):
        captured, _ = self._run(is_sm120=True, dsa_kv_cache_store_fp8=True)
        self.assertEqual(captured["backend"], "auto")
        self.assertEqual(captured["kv_scale_format"], "arbitrary_fp32")
        self.assertIsNone(captured["skip_softmax_threshold_scale_factor"])
        # flashinfer's sparse backend raises on a non-None counter buffer
        # (trtllm-gen only).
        self.assertIsNone(captured["multi_ctas_kv_counter_buffer"])
        self.assertEqual(captured["kv_cache"].dtype, torch.uint8)

    def test_sm100_fp8_pool_keeps_upstream_kwargs(self):
        # Datacenter Blackwell: is_sm120 False -> byte-identical to upstream
        # even though the pool happens to hold the packed fp8 layout.
        captured, backend = self._run(is_sm120=False, dsa_kv_cache_store_fp8=True)
        self.assertEqual(captured["backend"], "trtllm-gen")
        self.assertEqual(captured["kv_scale_format"], "auto")
        self.assertEqual(
            captured["skip_softmax_threshold_scale_factor"],
            envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
        )
        self.assertIs(
            captured["multi_ctas_kv_counter_buffer"],
            backend._multi_ctas_kv_counter_buffer,
        )
        self.assertNotEqual(captured["kv_cache"].dtype, torch.uint8)

    def test_sm12x_bf16_pool_keeps_upstream_kwargs(self):
        # SM12x but dsa_kv_cache_store_fp8 False (e.g. bf16 KV cache): the
        # pool does not hold the packed layout the sparse kernel needs, so
        # the gate (is_sm120 AND dsa_kv_cache_store_fp8) must stay False.
        captured, backend = self._run(is_sm120=True, dsa_kv_cache_store_fp8=False)
        self.assertEqual(captured["backend"], "trtllm-gen")
        self.assertEqual(captured["kv_scale_format"], "auto")
        self.assertEqual(
            captured["skip_softmax_threshold_scale_factor"],
            envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
        )
        self.assertIs(
            captured["multi_ctas_kv_counter_buffer"],
            backend._multi_ctas_kv_counter_buffer,
        )
        self.assertNotEqual(captured["kv_cache"].dtype, torch.uint8)

    def test_sm12x_sparse_route_rejects_prefill_cp(self):
        # Prefill context parallelism has only been exercised against the
        # trtllm-gen fp8-quantize-fused-rope path, which the SM12x sparse
        # route skips entirely -- must fail loudly, not silently mis-route.
        # flashinfer is stubbed too even though the dispatcher is never
        # reached: `import flashinfer.decode` is the function's first
        # statement, executed before this guard.
        fake_platform = SimpleNamespace(is_sm120=True)
        with (
            mock.patch.object(db, "get_platform", lambda: fake_platform),
            mock.patch.object(db, "dsa_use_prefill_cp", lambda forward_batch: True),
            _install_fake_flashinfer_decode({}),
        ):
            with self.assertRaises(NotImplementedError):
                db.DeepseekSparseAttnBackend._forward_trtllm(
                    _fake_backend(dsa_kv_cache_store_fp8=True),
                    q=torch.zeros(4, 4),
                    k=None,
                    v=None,
                    layer=_fake_layer(),
                    forward_batch=_fake_forward_batch(),
                    seq_lens=torch.ones(4, dtype=torch.int32),
                    save_kv_cache=False,
                    q_rope=None,
                    k_rope=None,
                )


if __name__ == "__main__":
    unittest.main()
