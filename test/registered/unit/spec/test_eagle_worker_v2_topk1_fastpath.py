"""Equivalence tests for the EagleDraftWorker topk=1 chain fast path.

For topk=1 the draft tree degenerates to a chain, so `draft_forward` skips the
cat/topk/sort/gather of the slow path and returns pre-allocated constants. These
tests check that the pre-allocated `parent_list` / `top_scores_index` match the
slow path (`organize_draft_results`) for num_steps in {1, 2, 3, 4}.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative import eagle as eagle_ops
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.layers.attention.verify_mask import VerifyMask
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.eagle_utils import organize_draft_results
from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker, EAGLEWorkerV2
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")


register_cpu_ci(est_time=13, suite="base-a-test-cpu")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _fake_server_args(**fields):
    """server_args stand-in: carries fields and the override() entry point."""
    ns = SimpleNamespace(**fields)

    def _override(source, **updates):
        for key, value in updates.items():
            setattr(ns, key, value)

    ns.override = _override
    return ns


def _make_chain_lists(num_steps: int, bs: int):
    """Build the (score, token, parents) lists a topk=1 chain produces.

    Shapes/values mirror `select_top_k_tokens` for topk=1: each step yields one
    token; the first step's parents are [-1, 0], later steps' parents are [i].
    """
    score_list, token_list, parents_list = [], [], []
    for i in range(num_steps):
        # Strictly decreasing scores, as a real chain produces (cumulative probs).
        score_list.append(torch.full((bs, 1, 1), float(num_steps - i), device=DEVICE))
        token_list.append(
            torch.arange(i * bs, (i + 1) * bs, device=DEVICE).unsqueeze(1)
        )
        if i == 0:
            parents_list.append(
                torch.tensor([-1, 0], dtype=torch.long, device=DEVICE).repeat(bs, 1)
            )
        else:
            parents_list.append(torch.full((bs, 1), i, dtype=torch.long, device=DEVICE))
    return score_list, token_list, parents_list


def _make_worker(num_steps: int, num_draft_tokens: int):
    worker = object.__new__(EagleDraftWorker)
    worker.topk = 1
    worker.device = DEVICE
    worker.speculative_num_steps = num_steps
    worker.speculative_num_draft_tokens = num_draft_tokens
    worker.server_args = _fake_server_args(
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=8)),
        max_running_requests=8,
    )
    return worker


class TestEagleWorkerV2Topk1FastPath(CustomTestCase):
    def setUp(self):
        # _rebuild_topk1_chain_buffers sizes its preallocation from the
        # published config: get_exec().graph.cuda_graph_config stays None on
        # the dummy-boundary publish (no resolution), so
        # get_schedule().max_running_requests alone sizes the buffers.
        override = get_context().override_server_args(max_running_requests=8)
        override.install()
        self.addCleanup(override.restore)

    def test_fast_path_matches_slow_path(self):
        bs = 3
        for num_steps in (1, 2, 3, 4):
            with self.subTest(num_steps=num_steps):
                num_draft_tokens = num_steps + 1
                worker = _make_worker(num_steps, num_draft_tokens)
                worker._rebuild_topk1_chain_buffers()

                score_list, token_list, parents_list = _make_chain_lists(num_steps, bs)
                ref_parent, ref_index, ref_tokens = organize_draft_results(
                    score_list, token_list, parents_list, num_draft_tokens
                )

                fast_parent = worker._topk1_parents_prealloc[:bs]
                fast_index = worker._topk1_score_indices_prealloc[:bs]
                fast_tokens = torch.cat(token_list, dim=1)

                self.assertEqual(fast_parent.shape, ref_parent.shape)
                self.assertEqual(fast_parent.tolist(), ref_parent.long().tolist())
                self.assertEqual(fast_index.tolist(), ref_index.long().tolist())
                self.assertEqual(fast_tokens.tolist(), ref_tokens.tolist())

    def test_idle_verify_input_keeps_required_layout_tensors(self):
        verify_input = EagleVerifyInput.create_idle_input(
            topk=1,
            spec_steps=3,
            num_verify_tokens=4,
            device=DEVICE,
        )

        self.assertEqual(verify_input.custom_mask.dtype, torch.bool)
        self.assertEqual(verify_input.custom_mask.shape, (0,))
        self.assertEqual(verify_input.positions.dtype, torch.int64)
        self.assertEqual(verify_input.positions.shape, (0,))


class TestEagleWorkerV2BackendFallback(CustomTestCase):
    def setUp(self):
        # The adaptive state-machine paths write live spec switches through
        # get_context().override, which needs a published config.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _make_adaptive_worker(self, runner_attn_backend):
        """An EAGLEWorkerV2 with a draft worker whose state-machine fields are
        filled with sentinels, sufficient to drive _override_worker_state /
        apply_runtime_state without touching the GPU."""
        draft_runner = SimpleNamespace(
            draft_attn_backend=object(),
            attn_backend=runner_attn_backend,
        )
        draft_worker = SimpleNamespace(
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            draft_attn_backend=object(),
            draft_extend_attn_backend=object(),
            cuda_graph_runner=object(),
            cuda_graph_runner_for_draft_extend=object(),
            draft_runner=draft_runner,
            # _override_worker_state / apply_runtime_state call this hook; the
            # topk=1 buffers are exercised by the fast-path tests above.
            _rebuild_topk1_chain_buffers=lambda: None,
        )
        worker = object.__new__(EAGLEWorkerV2)
        worker._draft_worker = draft_worker
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=object(), decode_cuda_graph_runner=object()
            )
        )
        worker.speculative_num_steps = 2
        worker.speculative_num_draft_tokens = 3
        worker.server_args = _fake_server_args(
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            cuda_graph_bs_decode=None,
            disable_cuda_graph=False,
        )
        return worker, draft_worker

    def test_override_worker_state_restores_runner_attn_backend(self):
        # build_adaptive_runtime_state runs init_attention_backend inside this
        # context for each candidate step; the runner backend it assigns must
        # not leak into the live worker.
        initial_backend = object()
        candidate_backend = object()
        worker, dw = self._make_adaptive_worker(initial_backend)

        with worker._override_worker_state(3, 4):
            dw.draft_runner.attn_backend = candidate_backend
            self.assertIs(dw.draft_runner.attn_backend, candidate_backend)

        self.assertIs(dw.draft_runner.attn_backend, initial_backend)


class _CudaSeqLensProxy:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor
        self.shape = tensor.shape
        self.device = tensor.device

    def numel(self) -> int:
        return self._tensor.numel()

    def stride(self, dim: int) -> int:
        return self._tensor.stride(dim)


class _FakeChainTreeKernel:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return _launch


class TestBuildChainTreeMaskSkip(CustomTestCase):
    def _run_verify_input(
        self,
        *,
        bs: int,
        num_steps: int,
        verify_mask: VerifyMask | None,
        watermark: bool = False,
    ):
        seq_lens = _CudaSeqLensProxy(torch.full((bs,), 16, dtype=torch.int64))
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            seq_lens=seq_lens,
            seq_lens_sum=None,
            req_pool_indices=torch.arange(bs, dtype=torch.int64),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros((bs, 32), dtype=torch.int32)
            ),
            multimodal_inputs=[None] * bs,
            sampling_info=SimpleNamespace(facts=SimpleNamespace(watermark=watermark)),
        )
        draft_input = SimpleNamespace(bonus_tokens=torch.arange(bs, dtype=torch.int64))
        draft_tokens = torch.arange(bs * num_steps, dtype=torch.int64).reshape(
            bs, num_steps
        )
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=SimpleNamespace(verify_mask=verify_mask),
                model_config=SimpleNamespace(model_is_mrope=False),
            )
        )
        fake_kernel = _FakeChainTreeKernel()
        with patch.object(eagle_ops, "_build_chain_tree_kernel", fake_kernel):
            verify_input = build_eagle_verify_input(
                batch,
                draft_input,
                parent_list=torch.empty((bs, 0), dtype=torch.int64),
                top_scores_index=torch.empty((bs, 0), dtype=torch.int64),
                draft_tokens=draft_tokens,
                draft_probs=None,
                target_worker=target_worker,
                topk=1,
                num_steps=num_steps,
                num_draft_tokens=num_steps + 1,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY,
                device="cpu",
            )
        self.assertEqual(len(fake_kernel.launches), 1)
        return verify_input, fake_kernel.launches[0]

    def test_unread_verify_mask_skips_chain_mask_writes(self):
        """An unread verify_mask without watermarking skips mask writes and
        launches only bs * width threads, both within max_bs and on overflow."""
        num_steps = 7
        width = num_steps + 1
        max_bs = 16
        buf = torch.full((max_bs * width * width,), False, dtype=torch.bool)
        verify_mask = VerifyMask(
            buffer=buf,
            mode=TreeMaskMode.QLEN_ONLY,
            max_bs=max_bs,
            is_read=False,
        )

        with self.subTest("preallocated_fits"):
            verify_input, (grid, args, kwargs) = self._run_verify_input(
                bs=16, num_steps=num_steps, verify_mask=verify_mask
            )
            self.assertIs(verify_input.custom_mask, buf)
            self.assertEqual(grid, (1,))
            self.assertIsNone(args[3])
            self.assertFalse(kwargs["WRITE_MASK"])

        with self.subTest("overflow_no_allocation"):
            verify_input, (grid, args, kwargs) = self._run_verify_input(
                bs=20, num_steps=num_steps, verify_mask=verify_mask
            )
            self.assertIsNone(verify_input.custom_mask)
            self.assertEqual(grid, (2,))
            self.assertIsNone(args[3])
            self.assertFalse(kwargs["WRITE_MASK"])

    def test_read_or_missing_verify_mask_and_watermark_write_chain_mask(self):
        """Readers, backends without verify_mask, and watermarked batches keep
        the full mask write and bs * width * width grid."""
        num_steps = 7
        width = num_steps + 1
        bs = 16
        buf = torch.zeros(bs * width * width, dtype=torch.bool)
        cases = (
            (
                "verify_mask_is_read",
                VerifyMask(
                    buffer=buf,
                    mode=TreeMaskMode.QLEN_ONLY,
                    max_bs=bs,
                    is_read=True,
                ),
                False,
                buf,
            ),
            ("verify_mask_none", None, False, None),
            (
                "watermark_needs_mask",
                VerifyMask(
                    buffer=buf,
                    mode=TreeMaskMode.QLEN_ONLY,
                    max_bs=bs,
                    is_read=False,
                ),
                True,
                buf,
            ),
        )
        for label, verify_mask, watermark, expected_buf in cases:
            with self.subTest(label):
                verify_input, (grid, args, kwargs) = self._run_verify_input(
                    bs=bs,
                    num_steps=num_steps,
                    verify_mask=verify_mask,
                    watermark=watermark,
                )
                self.assertEqual(grid, (8,))
                self.assertTrue(kwargs.get("WRITE_MASK", True))
                self.assertIsNotNone(args[3])
                if expected_buf is not None:
                    self.assertIs(verify_input.custom_mask, expected_buf)
                    self.assertIs(args[3], expected_buf)
                else:
                    self.assertEqual(
                        verify_input.custom_mask.shape, (bs * width * width,)
                    )
                    self.assertIs(args[3], verify_input.custom_mask)


if __name__ == "__main__":
    unittest.main()
