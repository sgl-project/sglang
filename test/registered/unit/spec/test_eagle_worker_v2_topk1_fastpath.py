"""Equivalence tests for the EagleDraftWorker topk=1 chain fast path.

For topk=1 the draft tree degenerates to a chain, so `draft_forward` skips the
cat/topk/sort/gather of the slow path and returns pre-allocated constants. These
tests check that the pre-allocated `parent_list` / `top_scores_index` match the
slow path (`organize_draft_results`) for num_steps in {1, 2, 3, 4}.
"""

import unittest
from types import SimpleNamespace

import torch
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.eagle_utils import organize_draft_results
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker, EAGLEWorkerV2
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")


register_cpu_ci(est_time=3, suite="base-a-test-cpu")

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

    def test_steps_one_skips_draft_decode_capture_and_keeps_draft_extend_active(self):
        """At speculative_num_steps == 1, draft_decode capture and inner draft
        model forwards must NEVER run, while draft_extend CUDA graph capture and
        replay remain active (including after 1 -> 3 -> 1 adaptive switches)."""
        import contextlib
        from unittest.mock import MagicMock, patch

        from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        dw = object.__new__(EagleDraftWorker)
        dw.topk = 1
        dw.device = DEVICE
        dw.gpu_id = 0
        dw.speculative_num_steps = 1
        dw.speculative_num_draft_tokens = 2
        dw.hot_token_id = None
        dw.plan_stream = None
        dw.plan_stream_ctx = contextlib.nullcontext()
        dw.seed_dsa_topk_from_draft_extend = False
        dw.index_share_for_mtp_iteration = False
        dw.tree_mask_mode = None
        dw.req_to_token_pool = None
        dw.use_fused_draft_sample = False
        dw.draft_runtime = SimpleNamespace(
            note_draft_extend=lambda: None,
            extend_tokens=lambda *, runner, batch, stock, active: stock(),
        )
        dw._specialized_graph_memory_usage = {}
        dw._specialized_graph_time_usage = {}
        dw.server_args = _fake_server_args(max_running_requests=8)
        dw._rebuild_topk1_chain_buffers()

        dw.draft_attn_backend = None
        dw.draft_extend_attn_backend = object.__new__(FlashInferAttnBackend)
        dw.draft_runner = SimpleNamespace(
            canary_manager=None,
            runner_ids=SimpleNamespace(
                is_translating=False, needs_read_translate=False
            ),
            forward=MagicMock(
                side_effect=AssertionError("eager draft forward must NOT run")
            ),
        )
        dw.target_worker = SimpleNamespace(
            device="cuda",
            model_runner=SimpleNamespace(
                attn_backend=SimpleNamespace(verify_mask=None, max_context_len=16),
                runner_ids=None,
            ),
        )

        extend_runner_instance = MagicMock()
        extend_runner_instance.can_run_graph.return_value = True
        extend_runner_instance.execute.return_value = SimpleNamespace(
            next_token_logits=torch.zeros((2, 8), device=DEVICE),
            hidden_states=torch.zeros((2, 4), device=DEVICE),
        )

        def fail_draft_decode_runner(*_args, **_kwargs):
            raise AssertionError(
                "EAGLEDraftCudaGraphRunner must NOT be created for steps=1"
            )

        import sys
        import types

        fake_flashmla = types.ModuleType("sglang.srt.layers.attention.flashmla_backend")
        fake_flashmla.FlashMLABackend = type("FlashMLABackend", (), {})
        fake_fa = types.ModuleType("sglang.srt.layers.attention.flashattention_backend")
        fake_fa.FlashAttentionBackend = type("FlashAttentionBackend", (), {})
        fake_dsa = types.ModuleType("sglang.srt.layers.attention.dsa_backend")
        fake_dsa.DeepseekSparseAttnBackend = type("DeepseekSparseAttnBackend", (), {})
        fake_dsv4 = types.ModuleType("sglang.srt.layers.attention.deepseek_v4_backend")
        fake_dsv4.DeepseekV4AttnBackend = type("DeepseekV4AttnBackend", (), {})

        with (
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.layers.attention.flashmla_backend": fake_flashmla,
                    "sglang.srt.layers.attention.flashattention_backend": fake_fa,
                    "sglang.srt.layers.attention.dsa_backend": fake_dsa,
                    "sglang.srt.layers.attention.deepseek_v4_backend": fake_dsv4,
                },
            ),
            get_context().override_server_args(
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, bs=[1, 2], max_bs=2),
                    prefill=PhaseConfig(backend=Backend.DISABLED),
                ),
            ),
            patch("sglang.srt.speculative.eagle_worker_v2._is_cpu", False),
            patch("sglang.srt.speculative.eagle_worker_v2._is_cuda", True),
            patch("sglang.srt.speculative.eagle_worker_v2._is_npu", False),
            patch("sglang.srt.speculative.eagle_worker_v2._is_xpu", False),
            patch("sglang.srt.speculative.eagle_worker_v2._is_hip", False),
            patch("sglang.srt.speculative.eagle_worker_v2._is_musa", False),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.check_cuda_graph_backend",
                return_value=False,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.get_batch_sizes_to_capture",
                return_value=([1, 2], None),
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.get_available_gpu_memory",
                return_value=10.0,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.EAGLEDraftCudaGraphRunner",
                side_effect=fail_draft_decode_runner,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.EAGLEDraftExtendCudaGraphRunner",
                return_value=extend_runner_instance,
            ) as mock_extend_cls,
        ):
            dw._capture_cuda_graphs()

        self.assertIsNone(dw.cuda_graph_runner)
        self.assertIs(dw.cuda_graph_runner_for_draft_extend, extend_runner_instance)
        mock_extend_cls.assert_called_once_with(dw)

        # Run draft_forward at steps=1 -> 0 inner draft model forwards
        bs = 2
        spec_info = EagleDraftInput(
            topk_p=torch.ones((bs, 1), dtype=torch.float32, device=DEVICE),
            topk_index=torch.tensor([[3], [5]], dtype=torch.long, device=DEVICE),
            hidden_states=torch.zeros((bs, 4), device=DEVICE),
            bonus_tokens=torch.tensor([1, 2], dtype=torch.long, device=DEVICE),
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            out_cache_loc=torch.zeros((bs,), dtype=torch.long, device=DEVICE),
            spec_info=spec_info,
            sampling_info=SimpleNamespace(is_all_greedy=True),
            draft_step_fold=None,
        )
        parent_list, top_scores_index, draft_tokens, draft_probs = dw.draft_forward(
            fb, greedy=True
        )
        self.assertEqual(dw.draft_runner.forward.call_count, 0)
        self.assertEqual(draft_tokens.tolist(), [[3], [5]])
        self.assertIsNone(draft_probs)

        # Run _draft_extend_for_decode -> replays draft_extend CUDA graph (0 eager calls)
        next_draft_input = EagleDraftInput()
        batch = SimpleNamespace(
            seq_lens=torch.tensor([4, 5], dtype=torch.int32, device=DEVICE),
            sampling_info=SimpleNamespace(
                temperatures=torch.ones((bs, 1), device=DEVICE),
                top_ks=torch.ones((bs,), dtype=torch.int32, device=DEVICE),
                sampling_seed=None,
                sampling_seeds=None,
            ),
        )
        batch_result = SimpleNamespace(
            prepared_draft_extend_inputs=None,
            accept_lens=torch.tensor([1, 2], dtype=torch.int64, device=DEVICE),
            next_token_ids=torch.tensor([7, 8], dtype=torch.int64, device=DEVICE),
            new_seq_lens=torch.tensor([5, 7], dtype=torch.int32, device=DEVICE),
            logits_output=SimpleNamespace(
                hidden_states=torch.zeros((bs * 2, 4), device=DEVICE)
            ),
            next_draft_input=next_draft_input,
        )
        extend_fb = SimpleNamespace(
            input_ids=torch.zeros((bs * 2,), dtype=torch.long, device=DEVICE),
            spec_info=SimpleNamespace(),
        )
        with patch(
            "sglang.srt.speculative.eagle_worker_v2.prepare_for_draft_extend",
            return_value=extend_fb,
        ):
            dw._draft_extend_for_decode(batch, batch_result)

        extend_runner_instance.execute.assert_called_once()
        self.assertEqual(dw.draft_runner.forward.call_count, 0)
        self.assertIsNotNone(next_draft_input.topk_index)

        # Exercise actual adaptive steps=1 -> steps=3 -> steps=1 transition via apply_runtime_state
        from sglang.srt.speculative.adaptive_runtime_state import SpecRuntimeState

        worker = object.__new__(EAGLEWorkerV2)
        worker.speculative_num_steps = 1
        worker.speculative_num_draft_tokens = 2
        worker._draft_worker = dw
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=object(), decode_cuda_graph_runner=object()
            )
        )
        dw._rebuild_topk1_chain_buffers = MagicMock()

        state_s1 = SpecRuntimeState(
            speculative_num_steps=1,
            speculative_num_draft_tokens=2,
            draft_attn_backend=None,
            cuda_graph_runner=None,
            target_attn_backend=object(),
            target_graph_runner=object(),
            draft_extend_attn_backend=dw.draft_extend_attn_backend,
            cuda_graph_runner_for_draft_extend=extend_runner_instance,
        )
        s3_draft_graph = MagicMock()
        s3_extend_graph = MagicMock()
        state_s3 = SpecRuntimeState(
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            draft_attn_backend=MagicMock(),
            cuda_graph_runner=s3_draft_graph,
            target_attn_backend=object(),
            target_graph_runner=object(),
            draft_extend_attn_backend=MagicMock(),
            cuda_graph_runner_for_draft_extend=s3_extend_graph,
        )

        # Switch 1 -> 3
        worker.apply_runtime_state(state_s3)
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertIs(dw.cuda_graph_runner, s3_draft_graph)
        self.assertIs(dw.cuda_graph_runner_for_draft_extend, s3_extend_graph)

        # Switch 3 -> 1 and verify draft_forward still skips draft_decode & extend replays
        worker.apply_runtime_state(state_s1)
        self.assertEqual(worker.speculative_num_steps, 1)
        self.assertIsNone(dw.cuda_graph_runner)
        self.assertIs(dw.cuda_graph_runner_for_draft_extend, extend_runner_instance)
        dw.draft_forward(fb, greedy=True)
        self.assertEqual(dw.draft_runner.forward.call_count, 0)


if __name__ == "__main__":
    unittest.main()
