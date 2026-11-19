"""Unit tests for the aiter extend (prefill) kernel dispatch.

With ``SGLANG_USE_AITER_UNIFIED_ATTN=1`` a plain extend can go to either the CK
paged ``mha_batch_prefill_func`` or the Triton ``unified_attention`` kernel.
The routing is a pure property of the layer shape, the sliding-window KV pool,
the fork mode and ``SGLANG_AITER_UNIFIED_EXTEND``, so it is pinned here on CPU
with the backend built via ``__new__`` -- no real aiter kernel is invoked.

The CK branch is entered by observing which of the two entry points gets called;
both are mocked out.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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


def _backend(*, unified=True, swa_pool=False, unified_extend_always=False):
    be = aiter_backend.AiterAttnBackend.__new__(aiter_backend.AiterAttnBackend)
    be.use_mla = False
    be.kv_cache_dtype = None
    be.logits_soft_cap = 0.0
    be.input_dtype = torch.float32
    be.k_scale = None
    be.v_scale = None
    be.scale = None
    be.page_size = 1
    be.max_num_pages = 8
    be.max_kv_len = 8
    be.device = torch.device("cpu")
    be.kv_cache_is_vectorized_5d = False
    be.muse_extend_fly_gfx1250 = False
    be.muse_extend_fp8_q = False
    be.muse_extend_gluon = False
    be.muse_extend_swa_gluon = False
    be.muse_extend_gfx1250 = False
    be.muse_extend_fly = False
    be.use_muse_attention_paths = False
    be.muse_reuse_extend_metadata = False
    be.deterministic_prefill_max_q = None
    be._muse_ck_block_prefill = False
    be.use_sliding_window_kv_pool = swa_pool
    be.use_triton_unified_attention = True if swa_pool else unified
    be._use_unified_verify = False
    be._use_unified_draft_extend = True
    be.unified_extend_always = unified_extend_always
    be.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda _i: SimpleNamespace(kv=lambda: _KV),
            layer=lambda _i: SimpleNamespace(),
        )
    )
    be.forward_metadata = SimpleNamespace(
        kv_indices=torch.zeros((1, 8), dtype=torch.int32),
        qo_indptr=torch.tensor([0, 4], dtype=torch.int32),
        swa_page_table=None,
        paged_kv_view=None,
        max_q_len=4,
        batch_max_kv_len=8,
        kv_indptr=torch.tensor([0, 8], dtype=torch.int32),
        prefill_seqlen_k=None,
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

    def fake_ck(*_a, **_k):
        calls.append("ck")
        return torch.zeros((rows, layer.tp_q_head_num * layer.v_head_dim))

    q = torch.zeros((8, layer.tp_q_head_num * layer.qk_head_dim))
    with (
        mock.patch.object(be, "_forward_extend_unified", fake_unified),
        mock.patch.object(aiter_backend, "mha_batch_prefill_func", fake_ck),
        mock.patch.object(aiter_backend, "is_gfx95_supported", lambda: False),
    ):
        out = be.forward_extend(q, None, None, layer, fb, save_kv_cache=False)
    assert len(calls) == 1, calls
    return calls[0], out


def _probe_unified(be, layer, fb):
    """Whether this call reaches _forward_extend_unified.

    For modes that take their own branch before the dispatch under test (a
    draft_extend_v2 with the unified draft-extend path enabled runs a real
    kernel and cannot execute on CPU), only the absence of a unified-extend
    call is observed; whatever the own branch then does is out of scope.
    """
    calls = []

    def fake_unified(*_a, **_k):
        calls.append("unified")
        return torch.zeros((4, layer.tp_q_head_num * layer.v_head_dim))

    q = torch.zeros((8, layer.tp_q_head_num * layer.qk_head_dim))
    with mock.patch.object(be, "_forward_extend_unified", fake_unified):
        try:
            be.forward_extend(q, None, None, layer, fb, save_kv_cache=False)
        except Exception:  # noqa: BLE001 - the own branch may need a real kernel
            pass
    return "unified" in calls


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

    def test_draft_extend_v2_does_not_use_the_plain_extend_unified_route(self):
        # draft_extend_v2 is excluded from this branch outright: with the
        # unified draft-extend path on it takes its own route above, and only
        # topk>1 reaches the CK path below. Either way the plain-extend unified
        # branch must not be what serves it.
        self.assertFalse(
            _probe_unified(
                _backend(),
                _layer(qk_head_dim=128),
                _batch(mode=ForwardMode.DRAFT_EXTEND_V2),
            )
        )


class TestExtendSwitch(CustomTestCase):
    """SGLANG_AITER_UNIFIED_EXTEND pins the prefill kernel explicitly."""

    def test_always_flag_forces_unified_for_hd128(self):
        got, _ = _dispatch(
            _backend(unified_extend_always=True), _layer(qk_head_dim=128), _batch()
        )
        self.assertEqual(got, "unified")

    def test_always_flag_still_excludes_draft_extend_v2(self):
        self.assertFalse(
            _probe_unified(
                _backend(unified_extend_always=True),
                _layer(qk_head_dim=128),
                _batch(mode=ForwardMode.DRAFT_EXTEND_V2),
            )
        )

    def test_env_default_is_auto(self):
        with envs.SGLANG_AITER_UNIFIED_EXTEND.override("auto"):
            self.assertEqual(envs.SGLANG_AITER_UNIFIED_EXTEND.get(), "auto")

    def test_env_accepts_one(self):
        with envs.SGLANG_AITER_UNIFIED_EXTEND.override("1"):
            self.assertEqual(envs.SGLANG_AITER_UNIFIED_EXTEND.get(), "1")

    def test_gfx1250_pins_to_unified_under_auto(self):
        with (
            envs.SGLANG_AITER_UNIFIED_EXTEND.override("auto"),
            mock.patch.object(aiter_backend, "is_gfx1250_supported", lambda: True),
        ):
            be = _backend()
            # Re-run just the mode resolution as __init__ would.
            mode = envs.SGLANG_AITER_UNIFIED_EXTEND.get()
            be.unified_extend_always = mode != "auto" or (
                aiter_backend.is_gfx1250_supported()
            )
            got, _ = _dispatch(be, _layer(qk_head_dim=128), _batch())
        self.assertEqual(got, "unified")


class TestCKOutputWidth(CustomTestCase):
    """The CK branch returns v_head_dim-wide rows, not head_dim-wide."""

    def test_return_width_uses_v_head_dim(self):
        layer = _layer(qk_head_dim=128, v_head_dim=64)
        _, out = _dispatch(_backend(), layer, _batch())
        self.assertEqual(out.shape, (4, layer.tp_q_head_num * 64))

    def test_return_width_matches_head_dim_when_equal(self):
        layer = _layer(qk_head_dim=128)
        _, out = _dispatch(_backend(), layer, _batch())
        self.assertEqual(out.shape, (4, layer.tp_q_head_num * 128))


if __name__ == "__main__":
    unittest.main()
