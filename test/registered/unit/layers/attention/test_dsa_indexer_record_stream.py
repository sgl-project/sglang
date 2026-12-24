import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer, _record_stream
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_MOD = "sglang.srt.layers.attention.dsa.dsa_indexer"
_RECORDED: list[tuple[int, object]] = []


class _FakeCudaTensor(torch.Tensor):
    is_cuda = property(lambda self: True)

    def record_stream(self, stream) -> None:
        _RECORDED.append((self.data_ptr(), stream))


def _cuda(*shape, dtype=torch.float32) -> _FakeCudaTensor:
    return torch.zeros(shape, dtype=dtype).as_subclass(_FakeCudaTensor)


@contextlib.contextmanager
def _patch_env(main, active: list, **mod_patches):
    @contextlib.contextmanager
    def _stream_ctx(stream):
        active.append(stream)
        try:
            yield
        finally:
            active.pop()

    active[:] = [main]
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch("torch.cuda.current_stream", side_effect=lambda: active[-1])
        )
        stack.enter_context(patch("torch.cuda.stream", side_effect=_stream_ctx))
        for name, target in mod_patches.items():
            stack.enter_context(patch(f"{_MOD}.{name}", target))
        yield


class TestDSAIndexerRecordStream(CustomTestCase):
    def setUp(self):
        super().setUp()
        _RECORDED.clear()
        self.active: list[object] = []
        self.main = SimpleNamespace(wait_stream=lambda _s: None)
        self.alt = SimpleNamespace(wait_stream=lambda _s: None)

    def _indexer(self, **kw) -> SimpleNamespace:
        return SimpleNamespace(
            **(
                dict(
                    alt_stream=self.alt,
                    half_device_sm_count=1,
                    n_heads=2,
                    head_dim=8,
                    rope_head_dim=4,
                    use_dsa_indexer_fusion=True,
                    skip_rope=False,
                    ssmax_scaling_s=None,
                    fp4_index_k=False,
                    rotary_emb=lambda _p, q_r, k_r: (q_r, k_r),
                    _update_rope_guarded=Indexer._update_rope_guarded,
                    _project_q=lambda _q, num_tokens=None: _cuda(2, 16),
                    _apply_ssmax_to_head_gates=lambda w, *_a, **_kw: w,
                    _maybe_rotate=lambda t: t,
                )
                | kw
            )
        )

    def test_record_stream_skips_none_and_cpu_tensors(self):
        cuda_t = _cuda(2)
        _record_stream(self.main, None, torch.zeros(2), cuda_t)
        self.assertEqual(_RECORDED, [(cuda_t.data_ptr(), self.main)])

    def test_get_q_k_bf16_dual_stream(self):
        for fused, pos_shape in ((True, (3, 2)), (True, (2,)), (False, (2,))):
            with self.subTest(fused=fused, pos_shape=pos_shape):
                self._check_get_q_k_bf16_dual_stream(fused, pos_shape)

    def _check_get_q_k_bf16_dual_stream(self, fused: bool, pos_shape: tuple[int, ...]):
        _RECORDED.clear()
        k_raw, w_raw, k_norm, k_rot = _cuda(2, 8), _cuda(2, 2), _cuda(2, 8), _cuda(2, 8)
        idx = self._indexer(
            use_dsa_indexer_fusion=fused,
            _fused_k_weights=lambda _x: (k_raw, w_raw),
            wk=lambda _x: (k_raw, None),
            k_norm=lambda _k: k_norm,
            _maybe_rotate=lambda t: k_rot if t.ndim == 2 else t,
        )
        dg = SimpleNamespace(
            configure_deep_gemm_num_sms=lambda _n: contextlib.nullcontext()
        )
        pos, fb = torch.zeros(pos_shape, dtype=torch.int64), SimpleNamespace()
        with _patch_env(
            self.main, self.active, is_cp_active=lambda _: False, deep_gemm_wrapper=dg
        ):
            _, key, w_out = Indexer._get_q_k_bf16(
                idx, _cuda(2, 16), _cuda(2, 16), pos, True, fb
            )
        self.assertIs(key, k_rot)
        expected = [(k_norm.data_ptr(), self.main)]
        if fused:
            expected.append((w_raw.data_ptr(), self.main))
        else:
            self.assertIsNone(w_out)
        self.assertEqual(_RECORDED, [*expected, (k_rot.data_ptr(), self.main)])

    def test_get_q_k_bf16_cp_overlap(self):
        k_local, k_full = _cuda(2, 8), _cuda(4, 8)
        idx = self._indexer(
            use_dsa_indexer_fusion=False,
            wk=lambda _x: (k_local, None),
            k_norm=lambda k: k,
        )
        cp = SimpleNamespace(materialize_full_indexer_k_cache=lambda _k, _fb: k_full)
        pos, fb = torch.zeros(2, dtype=torch.int64), SimpleNamespace()
        with _patch_env(
            self.main,
            self.active,
            is_cp_active=lambda _: True,
            get_cp_strategy=lambda: cp,
        ):
            _, out_key, _ = Indexer._get_q_k_bf16(
                idx, _cuda(2, 16), _cuda(2, 16), pos, False, fb
            )
        self.assertIs(out_key, k_full)
        self.assertEqual(
            _RECORDED, [(k_local.data_ptr(), self.alt), (k_full.data_ptr(), self.main)]
        )

    def test_fused_q_prepare_and_store_dual_stream(self):
        q_proj, w_raw = _cuda(2, 16), _cuda(2, 2)
        seen_streams: dict[str, object] = {}

        def _proj_q(_q, num_tokens=None):
            seen_streams["q"] = self.active[-1]
            return q_proj

        def _fused_kw(_x):
            seen_streams["kw"] = self.active[-1]
            return _cuda(2, 8), w_raw

        idx = self._indexer(
            skip_rope=True,
            _fused_k_weights=_fused_kw,
            _project_q=_proj_q,
            _fused_q_quant=lambda *_a: (_cuda(2, 2, 8), _cuda(2, 2, 1)),
            _fused_k_prepare_and_store=lambda *_a, **_kw: None,
        )
        pos, fb = (
            _cuda(2, dtype=torch.int64),
            SimpleNamespace(out_cache_loc=_cuda(2, dtype=torch.int64)),
        )
        with _patch_env(self.main, self.active):
            Indexer._fused_q_prepare_and_store(
                idx, _cuda(2, 16), _cuda(2, 16), pos, fb, 0, None
            )
        self.assertEqual(seen_streams, {"q": self.main, "kw": self.alt})
        self.assertEqual(_RECORDED, [(w_raw.data_ptr(), self.main)])


if __name__ == "__main__":
    unittest.main()
