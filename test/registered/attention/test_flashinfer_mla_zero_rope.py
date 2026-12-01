import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.attention.flashinfer_mla_backend import (
    DecodeMetadata,
    FlashInferMLAAttnBackend,
    PrefillMetadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, stage="base-a-test-cpu")


def _make_stub_backend(qk_rope_head_dim: int, k_buf: torch.Tensor):
    backend = FlashInferMLAAttnBackend.__new__(FlashInferMLAAttnBackend)
    backend.qk_rope_head_dim = qk_rope_head_dim
    backend.enable_chunk_kv = False
    backend.prefill_wrapper_paged = MagicMock()
    backend.prefill_wrapper_ragged = MagicMock()
    backend.decode_wrapper = MagicMock()
    backend.indices_updater_prefill = MagicMock()
    kv_layers = MagicMock()
    kv_layers.read.return_value.key.return_value = k_buf
    backend.token_to_kv_pool = SimpleNamespace(layer_router=kv_layers)
    return backend


def _make_layer(tp_q_head_num: int, v_head_dim: int, rope_dim: int):
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=tp_q_head_num,
        tp_k_head_num=1,
        v_head_dim=v_head_dim,
        head_dim=v_head_dim + rope_dim,
        logit_cap=0.0,
        scaling=(v_head_dim + rope_dim) ** -0.5,
        attn_type=None,
    )


def _make_forward_batch(mode: ForwardMode = ForwardMode.EXTEND):
    return SimpleNamespace(
        forward_mode=mode,
        attn_attend_prefix_cache=None,
        extend_prefix_lens_cpu=[0],
        extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
        attn_dcp_metadata=None,
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        seq_lens_sum=4,
        seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
        spec_info=None,
        iteration_ids=None,
        batch_size=1,
    )


class TestFlashInferMLAZeroRope(unittest.TestCase):
    def test_forward_extend_paged_zero_width_q_rope(self):
        num_tokens, num_heads, v_dim = 4, 8, 512
        k_buf = torch.randn(16, 1, v_dim)
        backend = _make_stub_backend(qk_rope_head_dim=0, k_buf=k_buf)

        captured = {}

        def fake_run(q_nope, q_pe, ckv, kpe, out=None):
            captured["shapes"] = (q_nope.shape, q_pe.shape, ckv.shape, kpe.shape)
            return out.zero_()

        wrapper = MagicMock()
        wrapper.run.side_effect = fake_run
        backend.forward_metadata = PrefillMetadata(wrapper, use_ragged=False)

        layer = _make_layer(num_heads, v_dim, rope_dim=0)
        q = torch.randn(num_tokens, num_heads, v_dim)
        q_rope = torch.empty(num_tokens, num_heads, 0)
        out = backend.forward_extend(
            q,
            k=None,
            v=None,
            layer=layer,
            forward_batch=_make_forward_batch(ForwardMode.EXTEND),
            save_kv_cache=False,
            q_rope=q_rope,
            k_rope=None,
        )

        self.assertEqual(out.shape, (num_tokens, num_heads * v_dim))
        self.assertEqual(
            captured["shapes"],
            (
                (num_tokens, num_heads, v_dim),
                (num_tokens, num_heads, 0),
                (16, 1, v_dim),
                (16, 1, 0),
            ),
        )

    def test_forward_decode_zero_width_q_rope(self):
        num_tokens, num_heads, v_dim = 3, 8, 512
        k_buf = torch.randn(16, 1, v_dim)
        backend = _make_stub_backend(qk_rope_head_dim=0, k_buf=k_buf)

        captured = {}

        def fake_run(q_nope, q_pe, ckv, kpe, out=None, return_lse=False):
            captured["shapes"] = (q_nope.shape, q_pe.shape, ckv.shape, kpe.shape)
            return out.zero_()

        wrapper = MagicMock()
        wrapper.run.side_effect = fake_run
        backend.forward_metadata = DecodeMetadata(wrapper)

        layer = _make_layer(num_heads, v_dim, rope_dim=0)
        q = torch.randn(num_tokens, num_heads, v_dim)
        q_rope = torch.empty(num_tokens, num_heads, 0)
        with patch(
            "sglang.srt.layers.attention.flashinfer_mla_backend.get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ):
            out = backend.forward_decode(
                q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=_make_forward_batch(ForwardMode.DECODE),
                save_kv_cache=False,
                q_rope=q_rope,
                k_rope=None,
            )

        self.assertEqual(out.shape, (num_tokens, num_heads * v_dim))
        self.assertEqual(
            captured["shapes"],
            (
                (num_tokens, num_heads, v_dim),
                (num_tokens, num_heads, 0),
                (16, 1, v_dim),
                (16, 1, 0),
            ),
        )

    def test_forward_extend_and_decode_nonzero_q_rope_unchanged(self):
        num_tokens, num_heads, v_dim, rope_dim = 2, 8, 512, 64
        k_buf = torch.randn(16, 1, v_dim + rope_dim)
        backend = _make_stub_backend(qk_rope_head_dim=rope_dim, k_buf=k_buf)
        layer = _make_layer(num_heads, v_dim, rope_dim=rope_dim)
        q = torch.randn(num_tokens, num_heads * v_dim)
        q_rope = torch.randn(num_tokens, num_heads * rope_dim)

        captured = []

        def fake_run(q_nope, q_pe, ckv, kpe, out=None, **kwargs):
            captured.append((q_nope.shape, q_pe.shape, ckv.shape, kpe.shape))
            return out.zero_()

        wrapper = MagicMock()
        wrapper.run.side_effect = fake_run
        backend.forward_metadata = PrefillMetadata(wrapper, use_ragged=False)
        backend.forward_extend(
            q,
            k=None,
            v=None,
            layer=layer,
            forward_batch=_make_forward_batch(ForwardMode.EXTEND),
            save_kv_cache=False,
            q_rope=q_rope,
            k_rope=None,
        )

        backend.forward_metadata = DecodeMetadata(wrapper)
        with patch(
            "sglang.srt.layers.attention.flashinfer_mla_backend.get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ):
            backend.forward_decode(
                q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=_make_forward_batch(ForwardMode.DECODE),
                save_kv_cache=False,
                q_rope=q_rope,
                k_rope=None,
            )

        expected = (
            (num_tokens, num_heads, v_dim),
            (num_tokens, num_heads, rope_dim),
            (16, 1, v_dim),
            (16, 1, rope_dim),
        )
        self.assertEqual(captured, [expected, expected])

    def test_init_forward_metadata_disables_ragged_when_qk_rope_zero(self):
        k_buf = torch.empty(1, 1, 512)
        for rope_dim, expected_ragged in [(0, False), (64, True)]:
            backend = _make_stub_backend(qk_rope_head_dim=rope_dim, k_buf=k_buf)
            fb = _make_forward_batch(ForwardMode.EXTEND)
            with (
                patch(
                    "sglang.srt.layers.attention.flashinfer_mla_backend.get_exec",
                    return_value=SimpleNamespace(
                        kernel=SimpleNamespace(flashinfer_mla_disable_ragged=False)
                    ),
                ),
                patch(
                    "sglang.srt.layers.attention.flashinfer_mla_backend.is_in_tc_piecewise_cuda_graph",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.attention.flashinfer_mla_backend.is_in_breakable_cuda_graph",
                    return_value=False,
                ),
            ):
                backend.init_forward_metadata(fb)
            self.assertEqual(backend.forward_metadata.use_ragged, expected_ragged)


if __name__ == "__main__":
    unittest.main()
