import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.quantization import unquant
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCudaTensor:
    def __init__(
        self, shape, dtype=torch.bfloat16, contiguous=True, requires_grad=False
    ):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = True
        self._contiguous = contiguous
        self.requires_grad = requires_grad

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def is_contiguous(self):
        return self._contiguous

    @property
    def T(self):
        return self

    def view(self, *shape):
        if len(shape) == 2 and shape[0] == -1:
            return _FakeCudaTensor(
                (self.numel() // shape[1], shape[1]),
                dtype=self.dtype,
                contiguous=self._contiguous,
                requires_grad=self.requires_grad,
            )
        return _FakeCudaTensor(
            shape,
            dtype=self.dtype,
            contiguous=self._contiguous,
            requires_grad=self.requires_grad,
        )

    def __getitem__(self, item):
        if isinstance(item, slice):
            stop = self.shape[0] if item.stop is None else min(item.stop, self.shape[0])
            return _FakeCudaTensor(
                (stop, *self.shape[1:]),
                dtype=self.dtype,
                contiguous=self._contiguous,
                requires_grad=self.requires_grad,
            )
        return self


def test_bf16_low_m_autotune_max_m_threshold():
    assert unquant._bf16_low_m_autotune_max_m(256) == 16
    assert unquant._bf16_low_m_autotune_max_m(1024) == 16
    assert unquant._bf16_low_m_autotune_max_m(2048) == 32
    assert unquant._bf16_low_m_autotune_max_m(6144) == 32


def test_prefer_bf16_splitk_over_fused_a_with_mm_bf16(monkeypatch):
    monkeypatch.setattr(unquant, "_use_sm107_splitk_tactics", False)
    monkeypatch.setattr(unquant, "_mm_bf16", object())
    monkeypatch.setattr(
        unquant, "_flashinfer_autotuner", SimpleNamespace(is_tuning_mode=False)
    )
    monkeypatch.setattr(unquant, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(unquant, "is_in_prefill_graph_scope", lambda: False)

    x_m4 = _FakeCudaTensor((4, 6144))
    w_qkv = _FakeCudaTensor((2624, 6144))
    assert unquant.prefer_bf16_splitk_over_fused_a(x_m4, w_qkv)

    x_m32 = _FakeCudaTensor((32, 6144))
    assert unquant.prefer_bf16_splitk_over_fused_a(x_m32, w_qkv)

    x_m32_small_k = _FakeCudaTensor((32, 256))
    w_sh_dn = _FakeCudaTensor((6144, 256))
    assert not unquant.prefer_bf16_splitk_over_fused_a(x_m32_small_k, w_sh_dn)

    x_m16_small_k = _FakeCudaTensor((16, 256))
    assert unquant.prefer_bf16_splitk_over_fused_a(x_m16_small_k, w_sh_dn)

    monkeypatch.setattr(unquant, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not unquant.prefer_bf16_splitk_over_fused_a(x_m4, w_qkv)

    monkeypatch.setattr(
        unquant, "_flashinfer_autotuner", SimpleNamespace(is_tuning_mode=True)
    )
    assert unquant.prefer_bf16_splitk_over_fused_a(x_m4, w_qkv)


def test_bf16_low_m_autotune_respects_splitk_table_above_16(monkeypatch):
    calls = []

    def fake_mm_bf16(a, b, bias, *, pdl, out, backend):
        calls.append((a.shape, backend, pdl))
        return _FakeCudaTensor((a.shape[0], b.shape[0]))

    monkeypatch.setattr(unquant, "_mm_bf16", fake_mm_bf16)
    monkeypatch.setattr(
        unquant, "_flashinfer_autotuner", SimpleNamespace(is_tuning_mode=False)
    )
    monkeypatch.setattr(unquant, "_enable_bf16_splitk_gemm", True)
    monkeypatch.setattr(unquant, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(unquant, "is_in_prefill_graph_scope", lambda: False)

    # Hand-tuned split-K table entry at M=32 must not be shadowed.
    x_table = _FakeCudaTensor((32, 4096))
    w_table = _FakeCudaTensor((2048, 4096))
    assert unquant.use_bf16_splitk_gemm(32, 2048, 4096)
    assert unquant._bf16_low_m_autotune(x_table, w_table, None) is None
    assert not calls

    # Unlisted K>=2048 shape at M=32 routes through cute-dsl autotuner.
    x_glm = _FakeCudaTensor((32, 6144))
    w_glm = _FakeCudaTensor((2624, 6144))
    assert not unquant.use_bf16_splitk_gemm(32, 2624, 6144)
    out = unquant._bf16_low_m_autotune(x_glm, w_glm, None)
    assert out is not None
    assert calls == [((32, 6144), "cute-dsl", True)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
