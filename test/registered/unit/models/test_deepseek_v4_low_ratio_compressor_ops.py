"""CPU unit tests for DeepseekV4AttnBackend low-ratio compressor_ops binding."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.layers.attention import deepseek_v4_backend as dsv4_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_backend(*, split_index_k: bool = False, draft_tokens: int = 6):
    backend = object.__new__(dsv4_backend.DeepseekV4AttnBackend)
    backend.tail_source_kv_layer_id = 99
    backend.is_dspark_draft = False
    backend.speculative_num_draft_tokens = draft_tokens
    backend.low_ratio_prefill_graph = False
    kv_cache = torch.zeros(4, 16, dtype=torch.uint8)
    index_k_cache = torch.zeros(4, 68, dtype=torch.uint8)
    kv_score = torch.zeros(8, 16, dtype=torch.float32)
    state = SimpleNamespace(
        kv_score_buffer=SimpleNamespace(kv_score=kv_score), ring_size=4
    )
    backend.token_to_kv_pool = SimpleNamespace(
        uniform_fp8=False,
        get_extra_key_buffer=lambda layer_id: kv_cache,
        get_extra_key_page_size=lambda layer_id: 128,
        get_extra_key_layout=lambda layer_id: KVLayout.V41_NEW,
        get_attention_compress_states=lambda layer_id: state,
        low_ratio_index_k_is_split=lambda layer_id: split_index_k,
        get_index_k_with_scale_buffer=lambda layer_id: index_k_cache,
    )
    backend.forward_metadata = SimpleNamespace(
        low_ratio_req_indices=torch.zeros(6, dtype=torch.int32),
        low_ratio_pos_i64=torch.arange(6, dtype=torch.int64),
        core_metadata=SimpleNamespace(
            raw_out_loc=torch.arange(6, dtype=torch.int64),
            c1_out_loc=torch.arange(6, dtype=torch.int64),
            c2_out_loc=torch.arange(6, dtype=torch.int64),
        ),
    )
    return backend, kv_cache, index_k_cache


def _make_layer(*, layer_id: int = 3, ratio: int = 2, owns_k: bool = True, calls: list):
    return SimpleNamespace(
        layer_id=layer_id,
        compress_ratio=ratio,
        freqs_cis=torch.ones(16, 32, dtype=torch.complex64),
        compressor=SimpleNamespace(
            use_fused_compress=True,
            use_fused_gate=True,
            norm=SimpleNamespace(weight=torch.ones(8), eps=1e-6),
            wkv=lambda x: calls.append("stock_wkv") or x + 1,
            project_fused=lambda x: calls.append("stock_project_fused") or x + 2,
        ),
        indexer=SimpleNamespace(
            owns_k=owns_k,
            k_norm=SimpleNamespace(weight=torch.ones(8), eps=1e-6),
            forward_wk=lambda latent: calls.append("stock_forward_wk") or latent,
        ),
    )


def _make_batch(
    mode: ForwardMode, *, batch_size: int = 1, encoder_swa_replay: bool = False
):
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=batch_size,
        encoder_swa_replay=encoder_swa_replay,
        ragged_verify_layout=None,
    )


class TestLowRatioCompressorOps(unittest.TestCase):
    def test_skip_checks_prevent_plugin_calls(self):
        calls = []
        backend, _, _ = _make_backend()
        ops = SimpleNamespace(
            project=lambda *a, **k: calls.append("project"),
            fused_compress_and_index_k=lambda **k: calls.append("fused_all") or True,
            fused_index_k=lambda **k: calls.append("fused_ik") or True,
        )
        x = torch.zeros(6, 8, dtype=torch.bfloat16)
        pos = torch.arange(6, dtype=torch.int64)

        for layer_id, fb in (
            (3, _make_batch(ForwardMode.IDLE)),
            (3, _make_batch(ForwardMode.DECODE, encoder_swa_replay=True)),
            (99, _make_batch(ForwardMode.DECODE)),
        ):
            layer = _make_layer(layer_id=layer_id, calls=calls)
            backend.forward_low_ratio_sources(
                layer=layer,
                x=x,
                q_lora=None,
                positions=pos,
                forward_batch=fb,
                run_indexer=False,
                compressor_ops=ops,
            )
        self.assertEqual(calls, [])

    def test_fused_compress_and_index_k_short_circuits_stock_kernels(self):
        calls = []
        seen = {}
        backend, kv_cache, index_k_cache = _make_backend(draft_tokens=6)
        layer = _make_layer(ratio=2, calls=calls)
        projected = torch.ones(6, 8, dtype=torch.float32)

        def fused_all(**kw):
            calls.append("fused_all")
            seen.update(kw)
            return True

        ops = SimpleNamespace(
            project=lambda lyr, x: calls.append(("project", lyr.layer_id)) or projected,
            fused_compress_and_index_k=fused_all,
            fused_index_k=lambda **k: calls.append("fused_ik") or True,
        )
        with (
            patch(
                "sglang.kernels.ops.attention.dsv4.low_ratio_compress.c2_decode_norm_rope_store",
                side_effect=AssertionError("stock c2 store should not run"),
            ),
            patch(
                "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope.index_k_norm_rope_pack_store",
                side_effect=AssertionError("stock index_k store should not run"),
            ),
        ):
            backend.forward_low_ratio_sources(
                layer=layer,
                x=torch.zeros(6, 8, dtype=torch.bfloat16),
                q_lora=None,
                positions=torch.arange(6, dtype=torch.int64),
                forward_batch=_make_batch(ForwardMode.TARGET_VERIFY, batch_size=1),
                run_indexer=False,
                compressor_ops=ops,
            )
        self.assertEqual(calls, [("project", 3), "fused_all"])
        self.assertIs(seen["projected"], projected)
        self.assertIs(seen["kv_cache"], kv_cache)
        self.assertIs(seen["index_k_cache"], index_k_cache)
        self.assertEqual(seen["draft_len"], 6)
        self.assertEqual(seen["ring_size"], 4)

    def test_declined_fused_compress_falls_back_to_fused_index_k_and_stock(self):
        calls = []
        backend, _, _ = _make_backend()
        layer = _make_layer(ratio=1, calls=calls)
        latent_tensor = torch.zeros(6, 8, dtype=torch.bfloat16)

        def make_ops(accept_ik: bool):
            return SimpleNamespace(
                project=lambda lyr, x: calls.append("project_none") or None,
                fused_compress_and_index_k=lambda **k: (
                    calls.append("fused_all_false") or False
                ),
                fused_index_k=lambda **k: (
                    calls.append(("fused_ik", accept_ik)) or accept_ik
                ),
            )

        with (
            patch(
                "sglang.kernels.ops.attention.dsv4.low_ratio_compress.c1_decode_norm_rope_store",
                side_effect=lambda *a, **k: calls.append("stock_c1") or latent_tensor,
            ),
            patch(
                "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope.index_k_norm_rope_pack_store",
                side_effect=lambda *a, **k: calls.append("stock_ik"),
            ),
        ):
            backend.forward_low_ratio_sources(
                layer=layer,
                x=torch.zeros(6, 8, dtype=torch.bfloat16),
                q_lora=None,
                positions=torch.arange(6, dtype=torch.int64),
                forward_batch=_make_batch(ForwardMode.DECODE),
                run_indexer=False,
                compressor_ops=make_ops(True),
            )
            self.assertEqual(
                calls,
                [
                    "project_none",
                    "stock_wkv",
                    "fused_all_false",
                    "stock_c1",
                    ("fused_ik", True),
                ],
            )

            calls.clear()
            backend.forward_low_ratio_sources(
                layer=layer,
                x=torch.zeros(6, 8, dtype=torch.bfloat16),
                q_lora=None,
                positions=torch.arange(6, dtype=torch.int64),
                forward_batch=_make_batch(ForwardMode.DECODE),
                run_indexer=False,
                compressor_ops=make_ops(False),
            )
            self.assertEqual(
                calls,
                [
                    "project_none",
                    "stock_wkv",
                    "fused_all_false",
                    "stock_c1",
                    ("fused_ik", False),
                    "stock_forward_wk",
                    "stock_ik",
                ],
            )

    def test_extend_offsets_and_split_index_k_bypass_plugin_stores(self):
        calls = []
        backend, _, _ = _make_backend(split_index_k=True)
        layer = _make_layer(ratio=2, calls=calls)
        ops = SimpleNamespace(
            project=lambda *a, **k: calls.append("project") or None,
            fused_compress_and_index_k=lambda **k: calls.append("fused_all") or True,
            fused_index_k=lambda **k: calls.append("fused_ik") or True,
        )
        with (
            patch(
                "sglang.kernels.ops.attention.dsv4.low_ratio_compress.c2_prefill_norm_rope_store",
                side_effect=lambda *a, **k: (
                    calls.append("stock_c2_prefill") or torch.zeros(6, 8)
                ),
            ),
            patch(
                "sglang.srt.layers.attention.dsv4.low_ratio_backend_hip.store_index_k_split",
                side_effect=lambda *a, **k: calls.append("stock_split_ik"),
            ),
        ):
            backend._low_ratio_compress_fused(
                layer,
                torch.zeros(6, 8, dtype=torch.bfloat16),
                torch.zeros(6, dtype=torch.int32),
                torch.arange(6, dtype=torch.int64),
                extend_offsets=(
                    torch.zeros(1, dtype=torch.int32),
                    torch.tensor([6], dtype=torch.int32),
                ),
                compressor_ops=ops,
            )
        self.assertEqual(
            calls, ["stock_project_fused", "stock_c2_prefill", "stock_split_ik"]
        )


if __name__ == "__main__":
    unittest.main()
