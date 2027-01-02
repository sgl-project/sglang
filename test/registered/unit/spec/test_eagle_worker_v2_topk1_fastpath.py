"""Equivalence tests for the EAGLEWorkerV2 topk=1 chain fast path.

For topk=1 the draft tree degenerates to a chain, so `draft_forward` skips the
cat/topk/sort/gather of the slow path and returns pre-allocated constants. These
tests check that the pre-allocated `parent_list` / `top_scores_index` match the
slow path (`organize_draft_results`) for num_steps in {1, 2, 3, 4}.
"""

import contextlib
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
from sglang.srt.speculative.eagle_utils import organize_draft_results
from sglang.srt.speculative.eagle_worker_common import (
    build_topk1_chain_buffers,
    build_trivial_verify_input,
)
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


class TestEagleWorkerV2Topk1FastPath(CustomTestCase):
    def setUp(self):
        # build_topk1_chain_buffers sizes its preallocation from the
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
                parents_prealloc, score_indices_prealloc = build_topk1_chain_buffers(
                    topk=1,
                    num_steps=num_steps,
                    num_draft_tokens=num_draft_tokens,
                    device=DEVICE,
                )

                score_list, token_list, parents_list = _make_chain_lists(num_steps, bs)
                ref_parent, ref_index, ref_tokens = organize_draft_results(
                    score_list, token_list, parents_list, num_draft_tokens
                )

                fast_parent = parents_prealloc[:bs]
                fast_index = score_indices_prealloc[:bs]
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


class TestEagleWorkerV2ZeroStepVerifyInput(CustomTestCase):
    def test_zero_step_verify_candidates_are_int64(self):
        """The steps=0 verify input must carry int64 candidates, the only dtype the
        greedy and sampling verify kernels accept."""
        bonus_tokens = torch.tensor([11, 22, 33], dtype=torch.int32, device=DEVICE)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=EagleDraftInput(bonus_tokens=bonus_tokens),
            seq_lens=torch.tensor([5, 6, 7], dtype=torch.int64, device=DEVICE),
            seq_lens_sum=18,
            seq_lens_cpu=None,
        )

        verify_input = build_trivial_verify_input(
            batch,
            attn_backend=SimpleNamespace(verify_mask=None),
            topk=1,
            device=DEVICE,
        )

        self.assertEqual(verify_input.draft_token.dtype, torch.int64)
        self.assertEqual(verify_input.draft_token.tolist(), [11, 22, 33])


class TestEagleWorkerV2BackendFallback(CustomTestCase):
    def setUp(self):
        # The adaptive state-machine paths write live spec switches through
        # get_context().override, which needs a published config.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _make_adaptive_worker(self, runner_attn_backend):
        """An EAGLEWorkerV2 whose state-machine fields are filled with sentinels,
        sufficient to drive _override_worker_state / apply_runtime_state without
        touching the GPU."""
        draft_runner = SimpleNamespace(
            draft_attn_backend=object(),
            attn_backend=runner_attn_backend,
        )
        worker = object.__new__(EAGLEWorkerV2)
        worker.draft_runner = draft_runner
        worker.draft_attn_backend = object()
        worker.draft_extend_attn_backend = object()
        worker.cuda_graph_runner = object()
        worker.cuda_graph_runner_for_draft_extend = object()
        # _override_worker_state / apply_runtime_state call this hook; the
        # topk=1 buffers are exercised by the fast-path tests above.
        worker._rebuild_topk1_chain_buffers = lambda: None
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=object(), decode_cuda_graph_runner=object()
            )
        )
        worker.speculative_num_steps = 2
        worker.speculative_num_draft_tokens = 3
        return worker

    def test_override_worker_state_restores_runner_attn_backend(self):
        # build_adaptive_runtime_state runs init_attention_backend inside this
        # context for each candidate step; the runner backend it assigns must
        # not leak into the live worker.
        initial_backend = object()
        candidate_backend = object()
        worker = self._make_adaptive_worker(initial_backend)

        with worker._override_worker_state(3, 4):
            worker.draft_runner.attn_backend = candidate_backend
            self.assertIs(worker.draft_runner.attn_backend, candidate_backend)

        self.assertIs(worker.draft_runner.attn_backend, initial_backend)

    def test_adaptive_tiers_capture_only_batch_sizes_that_reach_them(self):
        """Without --cuda-graph-bs, each adaptive tier captures only the default
        batch sizes routed to it, a tier no batch size reaches captures nothing,
        and the live graph config is unchanged afterwards."""
        config = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, bs=[1, 4, 8]),
            prefill=PhaseConfig(backend=Backend.DISABLED),
        )
        override = get_context().override_server_args(
            cuda_graph_bs_decode=None, cuda_graph_config=config
        )
        override.install()
        self.addCleanup(override.restore)

        worker = self._make_adaptive_worker(object())
        worker.draft_parallel_layout = None
        worker.draft_runner.init_cuda_graphs = lambda **kwargs: None
        worker.draft_runner.canary_manager = None
        worker._enable_vocab_shard_draft = lambda: False
        worker._capture_cuda_graphs = lambda: None
        captured = {}

        def build_state(speculative_num_steps, speculative_num_draft_tokens, **kwargs):
            with worker._override_worker_state(
                speculative_num_steps, speculative_num_draft_tokens, **kwargs
            ):
                # The gate and the list every decode graph runner reads.
                captured[speculative_num_steps] = (
                    []
                    if check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
                    else get_exec().graph.cuda_graph_config.decode.bs
                )
            return SpecRuntimeState(
                speculative_num_steps,
                speculative_num_draft_tokens,
                *[object() for _ in range(6)],
            )

        worker.build_adaptive_runtime_state = build_state
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [3]},
                    "5": {"candidate_steps": [4]},
                    "8": {"candidate_steps": [1]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=2, cfg_path=f.name)
        worker.adaptive_controller = AdaptiveController(worker, params)

        with patch.object(
            eagle, "draft_scope", lambda *args, **kwargs: contextlib.nullcontext()
        ):
            worker.init_cuda_graphs()

        self.assertEqual(captured, {1: [8], 3: [1, 4], 4: []})
        self.assertEqual(get_exec().graph.cuda_graph_config, config)
        self.assertIsNone(get_exec().graph.cuda_graph_bs_decode)


if __name__ == "__main__":
    unittest.main()
