"""Regression tests for FlashInferMLAAttnBackend with zero-width q_rope (NoPE MLA).

Covers GitHub issue #54350:
- forward_extend and forward_decode must not raise RuntimeError on
  q_rope.view(-1, num_heads, 0) when qk_rope_head_dim == 0 (head_dim == v_head_dim).
- init_forward_metadata must disable ragged prefill when qk_rope_head_dim == 0,
  matching attention_backend_handler._handle_attention_backend.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.flashinfer_mla_backend import (
    DecodeMetadata,
    FlashInferMLAAttnBackend,
    PrefillMetadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class _MockKVLayer:
    def __init__(self, kv_buf: torch.Tensor):
        self._kv_buf = kv_buf
        self.store_mla_calls = 0

    def key(self) -> torch.Tensor:
        return self._kv_buf

    def store_mla(self, layer, loc_info, k, k_rope) -> None:
        self.store_mla_calls += 1

    def store(self, layer, loc_info, k, v) -> None:
        pass


class _MockKVLayers:
    def __init__(self, kv_buf: torch.Tensor):
        self._layer = _MockKVLayer(kv_buf)

    def layer(self, layer_id: int):
        return self._layer

    def read(self, layer_id: int):
        return self._layer


class _RefMLAPagedWrapper:
    """Reference paged MLA attention on CUDA verifying exact tensor shapes."""

    def __init__(self):
        self.last_shapes = None

    def run(self, q_nope, q_rope, ckv, kpe, out=None, return_lse=False):
        self.last_shapes = (
            tuple(q_nope.shape),
            tuple(q_rope.shape),
            tuple(ckv.shape),
            tuple(kpe.shape),
        )
        assert q_nope.ndim == 3 and q_rope.ndim == 3
        assert q_nope.shape[:2] == q_rope.shape[:2]
        assert q_rope.shape[2] == kpe.shape[2]
        if q_nope.shape[0] == 0:
            res = q_nope.new_empty(q_nope.shape)
        else:
            k_ref = ckv[: q_nope.shape[0], 0, :]
            scores = torch.einsum("thd,sd->ths", q_nope.float(), k_ref.float())
            if q_rope.shape[2] > 0:
                kp_ref = kpe[: q_nope.shape[0], 0, :]
                scores = scores + torch.einsum(
                    "thd,sd->ths", q_rope.float(), kp_ref.float()
                )
            attn = torch.softmax(scores * (q_nope.shape[-1] ** -0.5), dim=-1)
            res = torch.einsum("ths,sd->thd", attn, k_ref.float()).to(q_nope.dtype)
        if out is not None:
            out.copy_(res)
            res = out
        if return_lse:
            lse = torch.zeros(
                q_nope.shape[:2], dtype=torch.float32, device=q_nope.device
            )
            return res, lse
        return res


def _make_backend_and_inputs(
    *,
    num_tokens: int = 4,
    num_heads: int = 8,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 0,
    q_rope_2d: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kv_buf = torch.randn(
        (max(16, num_tokens), 1, kv_lora_rank + qk_rope_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    wrapper = _RefMLAPagedWrapper()
    kv_layers = _MockKVLayers(kv_buf)

    backend = FlashInferMLAAttnBackend.__new__(FlashInferMLAAttnBackend)
    backend.qk_rope_head_dim = qk_rope_head_dim
    backend.token_to_kv_pool = SimpleNamespace(layer_router=kv_layers)
    backend.prefill_wrapper_paged = wrapper
    backend.decode_wrapper = wrapper

    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=num_heads,
        tp_k_head_num=1,
        v_head_dim=kv_lora_rank,
        head_dim=kv_lora_rank + qk_rope_head_dim,
        scaling=kv_lora_rank**-0.5,
        logit_cap=0.0,
    )
    q_nope = torch.randn(
        (num_tokens, num_heads, kv_lora_rank), dtype=torch.bfloat16, device=device
    )
    if q_rope_2d:
        q_rope = torch.empty(
            (num_tokens, num_heads * qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
    else:
        q_rope = torch.empty(
            (num_tokens, num_heads, qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
    if qk_rope_head_dim > 0:
        q_rope.normal_()
    k_nope = torch.randn(
        (num_tokens, 1, kv_lora_rank), dtype=torch.bfloat16, device=device
    )
    k_rope = torch.empty(
        (num_tokens, 1, qk_rope_head_dim), dtype=torch.bfloat16, device=device
    )
    if qk_rope_head_dim > 0:
        k_rope.normal_()
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        attn_attend_prefix_cache=None,
        extend_prefix_lens_cpu=[0],
        attn_dcp_metadata=None,
    )
    return backend, wrapper, layer, q_nope, q_rope, k_nope, k_rope, fb


class TestFlashInferMLAZeroRope(CustomTestCase):
    def test_forward_extend_zero_width_q_rope_matches_none(self):
        torch.manual_seed(42)
        for q_rope_2d in (False, True):
            with self.subTest(q_rope_2d=q_rope_2d):
                backend, wrapper, layer, q_nope, q_rope, k_nope, k_rope, fb = (
                    _make_backend_and_inputs(
                        num_tokens=6,
                        num_heads=8,
                        kv_lora_rank=512,
                        qk_rope_head_dim=0,
                        q_rope_2d=q_rope_2d,
                    )
                )
                backend.forward_metadata = PrefillMetadata(wrapper, use_ragged=False)

                out_zero = backend.forward_extend(
                    q_nope,
                    k_nope,
                    k_nope,
                    layer,
                    fb,
                    save_kv_cache=False,
                    q_rope=q_rope,
                    k_rope=k_rope,
                )
                self.assertEqual(tuple(out_zero.shape), (6, 8 * 512))
                self.assertEqual(wrapper.last_shapes[0], (6, 8, 512))
                self.assertEqual(wrapper.last_shapes[1], (6, 8, 0))
                self.assertEqual(wrapper.last_shapes[2], (16, 1, 512))
                self.assertEqual(wrapper.last_shapes[3], (16, 1, 0))

                out_none = backend.forward_extend(
                    q_nope,
                    k_nope,
                    k_nope,
                    layer,
                    fb,
                    save_kv_cache=False,
                    q_rope=None,
                    k_rope=None,
                )
                torch.testing.assert_close(out_zero, out_none, rtol=0, atol=0)

    def test_forward_decode_zero_width_q_rope_matches_none(self):
        torch.manual_seed(43)
        for q_rope_2d in (False, True):
            for dcp_enabled in (False, True):
                with self.subTest(q_rope_2d=q_rope_2d, dcp_enabled=dcp_enabled):
                    backend, wrapper, layer, q_nope, q_rope, k_nope, k_rope, fb = (
                        _make_backend_and_inputs(
                            num_tokens=4,
                            num_heads=8,
                            kv_lora_rank=512,
                            qk_rope_head_dim=0,
                            q_rope_2d=q_rope_2d,
                        )
                    )
                    fb.forward_mode = ForwardMode.DECODE
                    backend.forward_metadata = DecodeMetadata(wrapper)

                    with get_parallel().override(dcp_enabled=dcp_enabled):
                        out_zero = backend.forward_decode(
                            q_nope,
                            k_nope,
                            k_nope,
                            layer,
                            fb,
                            save_kv_cache=False,
                            q_rope=q_rope,
                            k_rope=k_rope,
                        )
                        out_none = backend.forward_decode(
                            q_nope,
                            k_nope,
                            k_nope,
                            layer,
                            fb,
                            save_kv_cache=False,
                            q_rope=None,
                            k_rope=None,
                        )

                    self.assertEqual(wrapper.last_shapes[0], (4, 8, 512))
                    self.assertEqual(wrapper.last_shapes[1], (4, 8, 0))
                    if dcp_enabled:
                        self.assertIsInstance(out_zero, tuple)
                        self.assertEqual(tuple(out_zero[0].shape), (4, 8 * 512))
                        self.assertEqual(tuple(out_zero[1].shape), (4, 8))
                        torch.testing.assert_close(
                            out_zero[0], out_none[0], rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            out_zero[1], out_none[1], rtol=0, atol=0
                        )
                    else:
                        self.assertEqual(tuple(out_zero.shape), (4, 8 * 512))
                        torch.testing.assert_close(out_zero, out_none, rtol=0, atol=0)

    def test_forward_extend_and_decode_empty_batch_zero_rope(self):
        backend, wrapper, layer, q_nope, q_rope, k_nope, k_rope, fb = (
            _make_backend_and_inputs(
                num_tokens=0,
                num_heads=8,
                kv_lora_rank=512,
                qk_rope_head_dim=0,
            )
        )
        backend.forward_metadata = PrefillMetadata(wrapper, use_ragged=False)
        out_ext = backend.forward_extend(
            q_nope,
            k_nope,
            k_nope,
            layer,
            fb,
            save_kv_cache=False,
            q_rope=q_rope,
            k_rope=k_rope,
        )
        self.assertEqual(tuple(out_ext.shape), (0, 8 * 512))
        self.assertEqual(wrapper.last_shapes[1], (0, 8, 0))

        fb.forward_mode = ForwardMode.DECODE
        backend.forward_metadata = DecodeMetadata(wrapper)
        with get_parallel().override(dcp_enabled=False):
            out_dec = backend.forward_decode(
                q_nope,
                k_nope,
                k_nope,
                layer,
                fb,
                save_kv_cache=False,
                q_rope=q_rope,
                k_rope=k_rope,
            )
        self.assertEqual(tuple(out_dec.shape), (0, 8 * 512))
        self.assertEqual(wrapper.last_shapes[1], (0, 8, 0))

    def test_nonzero_rope_non_regression(self):
        torch.manual_seed(44)
        backend, wrapper, layer, q_nope, q_rope, k_nope, k_rope, fb = (
            _make_backend_and_inputs(
                num_tokens=4,
                num_heads=8,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
            )
        )
        backend.forward_metadata = PrefillMetadata(wrapper, use_ragged=False)
        out_ext = backend.forward_extend(
            q_nope,
            k_nope,
            k_nope,
            layer,
            fb,
            save_kv_cache=False,
            q_rope=q_rope,
            k_rope=k_rope,
        )
        self.assertEqual(tuple(out_ext.shape), (4, 8 * 512))
        self.assertEqual(wrapper.last_shapes[1], (4, 8, 64))

        q_cat = torch.cat([q_nope, q_rope], dim=-1)
        out_ext_cat = backend.forward_extend(
            q_cat,
            k_nope,
            k_nope,
            layer,
            fb,
            save_kv_cache=False,
            q_rope=None,
            k_rope=None,
        )
        torch.testing.assert_close(out_ext, out_ext_cat, rtol=0, atol=0)

        fb.forward_mode = ForwardMode.DECODE
        backend.forward_metadata = DecodeMetadata(wrapper)
        with get_parallel().override(dcp_enabled=False):
            out_dec = backend.forward_decode(
                q_nope,
                k_nope,
                k_nope,
                layer,
                fb,
                save_kv_cache=False,
                q_rope=q_rope,
                k_rope=k_rope,
            )
            out_dec_cat = backend.forward_decode(
                q_cat,
                k_nope,
                k_nope,
                layer,
                fb,
                save_kv_cache=False,
                q_rope=None,
                k_rope=None,
            )
        torch.testing.assert_close(out_dec, out_dec_cat, rtol=0, atol=0)

    def test_init_forward_metadata_disables_ragged_when_qk_rope_head_dim_zero(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for rope_dim, expected_use_ragged in ((0, False), (64, True)):
            with self.subTest(qk_rope_head_dim=rope_dim):
                backend = FlashInferMLAAttnBackend.__new__(FlashInferMLAAttnBackend)
                backend.qk_rope_head_dim = rope_dim
                backend.prefill_wrapper_paged = object()
                recorded = {}

                class _RecorderUpdater:
                    def update(self, *args, **kwargs):
                        recorded["use_ragged"] = kwargs.get("use_ragged")

                backend.indices_updater_prefill = _RecorderUpdater()
                fb = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    spec_info=None,
                    extend_prefix_lens=torch.zeros(1, dtype=torch.int32, device=device),
                    extend_prefix_lens_cpu=[0],
                    req_pool_indices=torch.zeros(1, dtype=torch.int32, device=device),
                    seq_lens=torch.tensor([4], dtype=torch.int32, device=device),
                    seq_lens_sum=4,
                    seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
                    batch_size=1,
                    attn_dcp_metadata=None,
                    iteration_ids=None,
                )
                fake_exec = SimpleNamespace(
                    kernel=SimpleNamespace(flashinfer_mla_disable_ragged=False)
                )
                with patch(
                    "sglang.srt.layers.attention.flashinfer_mla_backend.get_exec",
                    return_value=fake_exec,
                ):
                    backend.init_forward_metadata(fb)
                self.assertEqual(
                    backend.forward_metadata.use_ragged, expected_use_ragged
                )
                self.assertEqual(recorded["use_ragged"], expected_use_ragged)


if __name__ == "__main__":
    unittest.main()
