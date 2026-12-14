"""Nemotron Shortcut MoE under attention DP: the gather + reduce-scatter path
matches the plain path on a single simulated rank (CPU)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, L = 16, 8


class _Linear(nn.Module):
    def __init__(self, i, o, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(o, i, generator=g)

    def forward(self, x):
        return x @ self.w.t(), None


class _Shared(nn.Module):
    def forward(self, x):
        return x * 0.5


def _moe():
    moe = SimpleNamespace()
    moe.gate = SimpleNamespace(weight=torch.randn(4, H))
    moe.topk = lambda x, logits: logits
    moe.fc1_latent_proj = _Linear(H, L, 1)
    moe.experts = lambda latent, topk: latent * 2.0
    moe.fc2_norm = nn.LayerNorm(L, elementwise_affine=False)
    moe.fc2_latent_proj = _Linear(L, H, 2)
    moe.shared_experts = _Shared()
    moe.reduce_routed = False
    moe._routed_latent = lambda x: ns.NemotronShortcutMoE._routed_latent(moe, x)
    return moe


def _reduce_scatter(output, inp):
    output[: inp.shape[0]].copy_(inp)


class TestReduceScatterDpLatent(CustomTestCase):
    """The combine follows the batch's per-rank row counts (4 simulated ranks)."""

    def _combine(self, sizes, rank, max_len=False, attn_tp=1):
        partial = torch.arange(sum(sizes) * L, dtype=torch.float32).view(-1, L)
        local = torch.zeros(sizes[rank], L)
        calls = []
        group = SimpleNamespace(
            reduce_scatterv=lambda inp, output, sizes: calls.append(("v", sizes))
            or output.copy_(inp[sum(sizes[:rank]) : sum(sizes[: rank + 1])]),
        )
        par = SimpleNamespace(tp_group=group, attn_tp_size=attn_tp, attn_dp_rank=rank)

        def equal(out, inp):
            calls.append(("equal", None))
            out.copy_(inp[out.shape[0] * rank : out.shape[0] * (rank + 1)])

        with (
            mock.patch.object(ns, "get_parallel", lambda: par),
            mock.patch.object(ns, "get_dp_global_num_tokens", lambda: sizes),
            mock.patch.object(ns, "is_dp_max_padding", lambda: max_len),
            mock.patch.object(ns, "dp_reduce_scatter_tensor", equal),
        ):
            ns._reduce_scatter_dp_latent(local, partial, None)
        return local, partial, calls

    def test_uneven_sizes_use_variable_split(self):
        sizes = [7, 0, 3, 1]  # includes an idle (zero-row) rank
        for rank in range(4):
            local, partial, calls = self._combine(sizes, rank)
            start = sum(sizes[:rank])
            torch.testing.assert_close(local, partial[start : start + sizes[rank]])
            self.assertEqual(calls, [("v", sizes)])

    def test_equal_sizes_and_max_len_use_equal_split(self):
        _, _, calls = self._combine([2, 2, 2, 2], 1)
        self.assertEqual(calls, [("equal", None)])
        _, _, calls = self._combine([2, 2, 2, 2], 1, max_len=True)
        self.assertEqual(calls, [("equal", None)])


class TestDpMoeReduceScatter(CustomTestCase):
    def _run(self, rows):
        moe = _moe()
        x = torch.randn(rows, H)
        with (
            mock.patch.object(ns, "_gather_dp_tokens", lambda t, fb: t),
            mock.patch.object(
                ns,
                "get_local_dp_buffer",
                lambda g, hidden_size=None: torch.zeros(8, hidden_size),
            ),
            mock.patch.object(
                ns, "_reduce_scatter_dp_latent", lambda o, p, fb: _reduce_scatter(o, p)
            ),
            mock.patch.object(
                ns, "get_parallel", lambda: SimpleNamespace(tp_group=None)
            ),
        ):
            got = ns.NemotronShortcutMoE._forward_dp_reduce_scatter(moe, x, x, None)
        want = ns.NemotronShortcutMoE._forward(moe, x, x) if rows else None
        return got, want

    def test_matches_plain_path(self):
        torch.manual_seed(0)
        got, want = self._run(5)
        torch.testing.assert_close(got, want)

    def test_idle_rank_returns_empty(self):
        got, _ = self._run(0)
        self.assertEqual(tuple(got.shape), (0, H))


if __name__ == "__main__":
    unittest.main()
