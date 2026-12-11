"""Host side of the DSpark one-call top-p accept: the kernel's scratch buffer, the
structural gate (NVIDIA platform, top-p-only rows, FP32 contiguous logits) resolved
once and shared with the simulated-acceptance bonus, and the threshold search that
follows the stock renorm's deterministic rule. No kernel runs: the JIT module is
a stub."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept, top_p_probs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BYTES_PER_ROW = 1000


class _StubModule:
    def __init__(self):
        self.workspaces = []
        self.calls = []

    @staticmethod
    def workspace_bytes(rows, vocab):
        return rows * BYTES_PER_ROW

    def run(self, logits, temperatures, top_ps, probs, workspace, *args):
        self.workspaces.append(workspace)
        self.calls.append(args)


class TestWorkspace(CustomTestCase):
    def setUp(self):
        top_p_probs._WORKSPACES.clear()
        self.addCleanup(top_p_probs._WORKSPACES.clear)
        self.module = _StubModule()
        for name, value in (
            ("_jit_module", self.module),
            ("_plain_radix_default", False),
        ):
            patcher = mock.patch.object(top_p_probs, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _call(self, rows):
        top_p_probs.top_p_probs(
            logits=torch.zeros(rows, 4),
            temperatures=torch.ones(1, 1),
            top_ps=torch.full((1,), 0.9),
            rows_per_request=rows,
        )
        self.assertEqual(len(top_p_probs._WORKSPACES), 1)
        workspace = self.module.workspaces[-1]
        self.assertIs(top_p_probs._WORKSPACES[torch.device("cpu")], workspace)
        self.assertGreaterEqual(workspace.numel(), rows * BYTES_PER_ROW)
        return workspace

    def test_one_buffer_per_device_grows_and_is_reused(self):
        first = self._call(1)
        self.assertEqual(first.numel(), BYTES_PER_ROW)
        grown = self._call(48)
        self.assertEqual(grown.numel(), 48 * BYTES_PER_ROW)
        # A smaller batch reuses the grown buffer as it is.
        self.assertIs(self._call(8), grown)
        self.assertIs(self._call(48), grown)

    def test_growth_at_least_doubles(self):
        self._call(10)
        # 11 rows would fit in 11 000 bytes; the buffer doubles to 20 000 instead.
        self.assertEqual(self._call(11).numel(), 20 * BYTES_PER_ROW)
        # Rows 12..20 fit without another allocation.
        grown = self.module.workspaces[-1]
        for rows in range(12, 21):
            self.assertIs(self._call(rows), grown)


class TestPlainRadixFollowsTheStockRenorm(CustomTestCase):
    """The one-call chain takes AIR's plain search exactly where the stock renorm is not
    the deterministic one, and its deterministic search otherwise."""

    def setUp(self):
        top_p_probs._plain_radix_default.cache_clear()
        self.addCleanup(top_p_probs._plain_radix_default.cache_clear)
        self.module = _StubModule()
        patcher = mock.patch.object(
            top_p_probs, "_jit_module", return_value=self.module
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(top_p_probs._WORKSPACES.clear)

    def _plain_radix_passed(self, **kwargs):
        top_p_probs.top_p_probs(
            logits=torch.zeros(2, 4),
            temperatures=torch.ones(1, 1),
            top_ps=torch.full((1,), 0.9),
            rows_per_request=2,
            **kwargs,
        )
        # The entry's last argument.
        return self.module.calls[-1][-1]

    def test_follows_renorm_deterministic_resolved_once(self):
        from sglang.srt.layers import sampling_renorm

        for deterministic in (True, False):
            top_p_probs._plain_radix_default.cache_clear()
            with mock.patch.object(
                sampling_renorm, "renorm_deterministic", return_value=deterministic
            ) as rule:
                for _ in range(3):
                    self.assertEqual(self._plain_radix_passed(), int(not deterministic))
            rule.assert_called_once_with()

    def test_explicit_choice_wins(self):
        from sglang.srt.layers import sampling_renorm

        with mock.patch.object(
            sampling_renorm, "renorm_deterministic", return_value=False
        ):
            self.assertEqual(self._plain_radix_passed(plain_radix=False), 0)
            self.assertEqual(self._plain_radix_passed(plain_radix=True), 1)
            # The softmax-only call never needs a threshold search.
            top_p_probs.top_p_probs_softmax(
                logits=torch.zeros(2, 4),
                temperatures=torch.ones(1, 1),
                rows_per_request=2,
            )
            self.assertEqual(self.module.calls[-1][-1], 0)


class TestCanTopPProbs(CustomTestCase):
    @staticmethod
    def _logits(**overrides):
        fields = dict(is_cuda=True, dtype=torch.float32, ndim=2, stride=lambda d: 1)
        fields.update(overrides)
        return SimpleNamespace(**fields)

    def test_needs_the_nvidia_platform(self):
        with mock.patch.object(top_p_probs, "is_cuda", return_value=True):
            self.assertTrue(top_p_probs.can_top_p_probs(self._logits()))
        # ROCm: the tensor reports is_cuda, the platform is not NVIDIA.
        with mock.patch.object(top_p_probs, "is_cuda", return_value=False):
            self.assertFalse(top_p_probs.can_top_p_probs(self._logits()))

    def test_other_logits(self):
        with mock.patch.object(top_p_probs, "is_cuda", return_value=True):
            for bad in (
                dict(is_cuda=False),
                dict(dtype=torch.bfloat16),
                dict(ndim=3),
                dict(stride=lambda d: 2),
            ):
                self.assertFalse(top_p_probs.can_top_p_probs(self._logits(**bad)), bad)


class TestOneCallPlatformGate(CustomTestCase):
    def setUp(self):
        dspark_accept.top_p_one_call.cache_clear()
        self.addCleanup(dspark_accept.top_p_one_call.cache_clear)

    def test_on_for_nvidia_resolved_once(self):
        with mock.patch.object(dspark_accept, "is_cuda", return_value=True) as nv:
            for _ in range(5):
                self.assertTrue(dspark_accept.top_p_one_call())
        nv.assert_called_once_with()

    def test_off_elsewhere_without_a_warning(self):
        with (
            mock.patch.object(dspark_accept, "is_cuda", return_value=False) as nv,
            self.assertNoLogs(dspark_accept.logger, "WARNING"),
        ):
            for _ in range(3):
                self.assertFalse(dspark_accept.top_p_one_call())
        nv.assert_called_once_with()


class TestOneCallShapeGate(CustomTestCase):
    """``build_speculative_verify_target_probs(one_call_top_p=True)`` takes the one-call
    kernel only for top-p-only rows on logits the kernel accepts; every other batch takes
    the separate softmax and renorm, without a warning."""

    BS, ROWS, VOCAB = 2, 3, 5

    def _build(self, *, can_run=True, one_call=True, **facts):
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.speculative import dflash_utils

        bs, rows, vocab = self.BS, self.ROWS, self.VOCAB
        info = SimpleNamespace(
            temperatures=torch.ones(bs, 1),
            top_ps=torch.full((bs,), 0.9),
            top_ks=torch.full((bs,), 2, dtype=torch.int32),
            min_ps=torch.full((bs,), 0.1),
            sampling_seeds=None,
            facts=SamplingFacts(**facts),
        )
        kernel_out = torch.full((bs * rows, vocab), 7.0)
        identity = lambda probs, _values: probs  # noqa: E731
        with (
            mock.patch.object(top_p_probs, "can_top_p_probs", return_value=can_run),
            mock.patch.object(
                top_p_probs, "top_p_probs", return_value=kernel_out
            ) as kernel,
            mock.patch.object(dflash_utils, "_dflash_top_p_renorm_prob", identity),
            mock.patch.object(dflash_utils, "_dflash_top_k_renorm_prob", identity),
            mock.patch.object(dflash_utils, "min_p_renorm_prob", identity),
            self.assertNoLogs(level="WARNING"),
        ):
            out = dflash_utils.build_speculative_verify_target_probs(
                next_token_logits=torch.zeros(bs * rows, vocab),
                sampling_info=info,
                draft_token_num=rows,
                bs=bs,
                use_sparse_topk=False,
                one_call_top_p=one_call,
            )
        self.assertEqual(tuple(out.shape), (bs, rows, vocab))
        return kernel, out

    def test_top_p_only_rows_take_the_kernel(self):
        kernel, out = self._build(need_top_p=True)
        kernel.assert_called_once()
        self.assertEqual(kernel.call_args.kwargs["rows_per_request"], self.ROWS)
        self.assertTrue(bool((out == 7.0).all()))

    def test_other_batches_take_the_stock_path(self):
        for case in (
            dict(need_top_p=True, one_call=False),
            dict(need_top_p=True, can_run=False),
            dict(need_top_p=True, need_top_k=True),
            dict(need_top_p=True, need_min_p=True),
            dict(need_top_k=True),
            dict(need_min_p=True),
        ):
            kernel, out = self._build(**case)
            kernel.assert_not_called()
            # The stock softmax of all-zero logits: uniform rows.
            self.assertTrue(
                torch.allclose(out, torch.full_like(out, 1 / self.VOCAB)), case
            )


class TestSimulatedBonusSharesTheAcceptOptions(CustomTestCase):
    """SGLANG_SIMULATE_ACC_LEN with top-p: the bonus row's target distribution is
    formed with the accept's one-call choice, so it is drawn from the kept set the
    accept used."""

    def setUp(self):
        dspark_accept.top_p_one_call.cache_clear()
        self.addCleanup(dspark_accept.top_p_one_call.cache_clear)

    def test_bonus_takes_the_accept_choice(self):
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.speculative.dspark_components import dspark_verify

        bs, rows, vocab = 2, 3, 5
        seen = []

        def fake_target_probs(**kwargs):
            seen.append(kwargs)
            probs = torch.zeros(bs, vocab)
            probs[:, 4] = 1.0
            return probs

        for nvidia in (False, True):
            seen.clear()
            dspark_accept.top_p_one_call.cache_clear()
            with (
                mock.patch.object(dspark_accept, "is_cuda", return_value=nvidia),
                mock.patch.object(
                    dspark_verify,
                    "build_speculative_verify_target_probs",
                    side_effect=fake_target_probs,
                ),
            ):
                bonus = dspark_verify.sample_simulated_bonus(
                    target_logits=torch.zeros(bs * rows, vocab),
                    correct_len=torch.tensor([0, 2]),
                    greedy_bonus=torch.zeros(bs, dtype=torch.int64),
                    sampling_info=SimpleNamespace(
                        temperatures=torch.ones(bs, 1),
                        top_ps=torch.full((bs,), 0.9),
                        facts=SamplingFacts(need_top_p=True),
                    ),
                    bs=bs,
                    verify_num_draft_tokens=rows,
                    seed=0,
                )
                accept_choice = dspark_accept.top_p_one_call()
            self.assertEqual(len(seen), 1)
            self.assertIs(seen[0]["one_call_top_p"], nvidia)
            self.assertIs(seen[0]["one_call_top_p"], accept_choice)
            self.assertNotIn("fused_softmax", seen[0])
            self.assertTrue(torch.equal(bonus, torch.full((bs,), 4)))


if __name__ == "__main__":
    unittest.main()
