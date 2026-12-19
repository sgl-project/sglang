"""Unit tests for the aiter extend (prefill) kernel dispatch.

With ``SGLANG_USE_AITER_UNIFIED_ATTN=1`` a plain extend can go to either the CK
paged ``mha_batch_prefill_func`` or the Triton ``unified_attention`` kernel.
The backend is constructed normally on CPU, including environment and architecture
resolution. Kernel entry points are replaced; no model is loaded.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_KV = (
    torch.zeros((8, 1, 128), dtype=torch.float32),
    torch.zeros((8, 1, 128), dtype=torch.float32),
)


def _layer(*, qk_head_dim=128, v_head_dim=None, sliding_window_size=None):
    return SimpleNamespace(
        qk_head_dim=qk_head_dim,
        head_dim=qk_head_dim,
        v_head_dim=qk_head_dim if v_head_dim is None else v_head_dim,
        sliding_window_size=sliding_window_size,
        is_cross_attention=False,
        tp_q_head_num=2,
        tp_k_head_num=1,
        tp_v_head_num=1,
        scaling=0.1,
        logit_cap=0.0,
        layer_id=0,
        k_scale=None,
        v_scale=None,
    )


def _batch(*, mode=ForwardMode.EXTEND, batch_size=1, seq_len=8):
    return SimpleNamespace(
        attn_attend_prefix_cache=False,
        out_cache_loc=None,
        forward_mode=mode,
        batch_size=batch_size,
        extend_prefix_lens_cpu=[0],
        extend_seq_lens=torch.tensor([4], dtype=torch.int32),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
        spec_info=None,
        _attn_output=None,
    )


def _backend(
    *,
    unified=True,
    swa_pool=False,
    extend_mode="auto",
    gfx1250=False,
    draft_unified=True,
):
    pool = SimpleNamespace(
        get_v_head_dim=lambda: 128,
        kv_cache_layout="nhd",
        requires_physical_write_loc=False,
        id_spaces=lambda: {},
        layer_router=SimpleNamespace(
            read=lambda _i: SimpleNamespace(kv=lambda: _KV),
            view=lambda _kind: pool,
            sub_pool=lambda kind: (
                pool if swa_pool and kind == IdSpaceKind.SLIDING_WINDOW else None
            ),
            routes_to=lambda kind: swa_pool and kind == IdSpaceKind.SLIDING_WINDOW,
        ),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(
            dtype=torch.float32,
            is_multimodal=False,
            num_attention_heads=2,
            head_dim=128,
            get_num_kv_heads=lambda _tp: 1,
            attention_arch=AttentionArch.MHA,
            hf_config=SimpleNamespace(model_type="test"),
        ),
        kv_cache_dtype=torch.float32,
        req_to_token_pool=SimpleNamespace(
            size=1,
            row_width=8,
            req_to_token=torch.arange(8, dtype=torch.int32).view(1, 8),
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(
            get_kvcache=lambda: pool, hands_out_virtual_ids=False
        ),
        runner_ids=None,
        is_draft_worker=False,
    )
    with (
        published_topology(device="cpu", page_size=1),
        envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(unified),
        envs.SGLANG_AITER_UNIFIED_EXTEND.override(extend_mode),
        envs.SGLANG_AITER_UNIFIED_DRAFT_EXTEND.override(draft_unified),
        mock.patch.object(aiter_backend, "is_gfx1250_supported", lambda: gfx1250),
        mock.patch.object(aiter_backend, "_muse_gfx95_like", lambda: False),
    ):
        be = aiter_backend.AiterAttnBackend(runner)
    be.forward_metadata = aiter_backend.ForwardMetadata(
        kv_indices=torch.arange(8, dtype=torch.int32),
        qo_indptr=torch.tensor([0, 4], dtype=torch.int32),
        kv_last_page_len=be.kv_last_page_len,
        max_q_len=4,
        batch_max_kv_len=8,
        kv_indptr=torch.tensor([0, 8], dtype=torch.int32),
        max_extend_len=4,
    )
    return be


def _dispatch(be, layer, fb):
    """Run forward_extend and report which entry point ran.

    Both fakes return exactly what the real kernels return: rows of width
    v_head_dim. A mismatch between that and the branch's view therefore shows up
    as a shape error instead of being papered over.
    """
    calls = []
    rows = 4

    def fake_unified(*_a, **_k):
        calls.append("unified")
        return torch.zeros((rows, layer.tp_q_head_num * layer.v_head_dim))

    def fake_ck(*_a, out=None, **_k):
        calls.append("ck")
        result = torch.zeros((rows, layer.tp_q_head_num, layer.v_head_dim))
        if out is not None:
            out.copy_(result)
            return out
        return result

    def fake_draft_unified(*, out, **_kwargs):
        calls.append("draft_unified")
        out.zero_()

    scatter = mock.MagicMock()
    scatter.__getitem__.return_value = lambda kv, _indptr, table, *_args, **_kwargs: (
        table.copy_(kv.view_as(table))
    )
    q = torch.zeros((rows, layer.tp_q_head_num * layer.qk_head_dim))
    with (
        mock.patch.object(be, "_forward_extend_unified", fake_unified),
        # aiter is optional on CPU, so the symbol may not exist after import.
        mock.patch.object(
            aiter_backend, "mha_batch_prefill_func", fake_ck, create=True
        ),
        mock.patch.object(
            aiter_backend, "unified_attention", fake_draft_unified, create=True
        ),
        mock.patch.object(
            aiter_backend, "scatter_ragged_to_page_table_kernel", scatter
        ),
        mock.patch.object(aiter_backend, "is_gfx95_supported", lambda: False),
    ):
        out = be.forward_extend(q, None, None, layer, fb, save_kv_cache=False)
    assert len(calls) == 1, calls
    return calls[0], out


class TestExtendDispatch(CustomTestCase):
    def test_hd128_with_unified_on_takes_ck(self):
        got, _ = _dispatch(_backend(), _layer(qk_head_dim=128), _batch())
        self.assertEqual(got, "ck")

    def test_hd256_takes_ck(self):
        got, _ = _dispatch(_backend(), _layer(qk_head_dim=256), _batch())
        self.assertEqual(got, "ck")

    def test_hd512_takes_unified(self):
        got, _ = _dispatch(_backend(), _layer(qk_head_dim=512), _batch())
        self.assertEqual(got, "unified")

    def test_v_head_dim_above_256_takes_unified(self):
        got, _ = _dispatch(
            _backend(), _layer(qk_head_dim=128, v_head_dim=512), _batch()
        )
        self.assertEqual(got, "unified")

    def test_swa_kv_pool_takes_unified(self):
        got, _ = _dispatch(_backend(swa_pool=True), _layer(qk_head_dim=128), _batch())
        self.assertEqual(got, "unified")

    def test_sliding_window_layer_without_swa_pool_takes_ck(self):
        # A windowed layer whose KV pool is not a sliding-window pool (so the
        # flag is env-driven, not forced) keeps the CK prefill.
        got, _ = _dispatch(
            _backend(), _layer(qk_head_dim=128, sliding_window_size=2048), _batch()
        )
        self.assertEqual(got, "ck")

    def test_unified_off_takes_ck(self):
        got, _ = _dispatch(_backend(unified=False), _layer(qk_head_dim=512), _batch())
        self.assertEqual(got, "ck")

    def test_draft_extend_v2_keeps_its_dedicated_unified_route(self):
        got, out = _dispatch(
            _backend(),
            _layer(qk_head_dim=128),
            _batch(mode=ForwardMode.DRAFT_EXTEND_V2),
        )
        self.assertEqual(got, "draft_unified")
        self.assertEqual(out.shape, (4, 256))


class TestExtendSwitch(CustomTestCase):
    """SGLANG_AITER_UNIFIED_EXTEND pins the prefill kernel explicitly."""

    def test_always_flag_forces_unified_for_hd128(self):
        got, _ = _dispatch(_backend(extend_mode="1"), _layer(qk_head_dim=128), _batch())
        self.assertEqual(got, "unified")

    def test_always_flag_still_excludes_draft_extend_v2(self):
        got, _ = _dispatch(
            _backend(extend_mode="1", draft_unified=False),
            _layer(qk_head_dim=128),
            _batch(mode=ForwardMode.DRAFT_EXTEND_V2),
        )
        self.assertEqual(got, "ck")

    def test_gfx1250_pins_to_unified_under_auto(self):
        got, _ = _dispatch(_backend(gfx1250=True), _layer(qk_head_dim=128), _batch())
        self.assertEqual(got, "unified")


class TestCKOutputWidth(CustomTestCase):
    """The CK branch returns v_head_dim-wide rows, not head_dim-wide."""

    def test_return_width_uses_v_head_dim(self):
        layer = _layer(qk_head_dim=128, v_head_dim=64)
        _, out = _dispatch(_backend(), layer, _batch())
        self.assertEqual(out.shape, (4, layer.tp_q_head_num * 64))

    def test_preallocated_output_uses_v_head_dim(self):
        layer = _layer(qk_head_dim=128, v_head_dim=64)
        fb = _batch()
        fb._attn_output = torch.full((4, layer.tp_q_head_num * 64), float("nan"))
        _, out = _dispatch(_backend(), layer, fb)
        self.assertEqual(out.shape, fb._attn_output.shape)
        self.assertEqual(out.data_ptr(), fb._attn_output.data_ptr())
        torch.testing.assert_close(out, torch.zeros_like(fb._attn_output))


if __name__ == "__main__":
    unittest.main()
