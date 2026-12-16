"""Unit tests for NGRAM adaptive speculative decoding worker and relay state."""

from array import array
import contextlib
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
from sglang.srt.managers.req import Req
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_exec, get_spec
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative import ngram_worker as nw
from sglang.srt.speculative.adaptive_runtime_state import AdaptiveController
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_info import SpecInputType, SpeculativeAlgorithm


def _make_stub_worker(
    *,
    initial_steps: int = 3,
    candidate_steps: list[int] | None = None,
    max_batch_size: int = 4,
    has_decode_graph: bool = True,
):
    worker = object.__new__(nw.NGRAMWorker)
    worker._additional_graph_memory_usage = {}
    worker._additional_graph_time_usage = {}
    worker.device = "cpu"
    worker.gpu_id = 0
    worker.max_batch_size = max_batch_size
    worker.max_trie_depth = 8
    worker.speculative_num_steps = initial_steps
    worker.speculative_num_draft_tokens = initial_steps + 1
    worker.draft_token_num = initial_steps + 1
    worker.max_draft_token_num = (
        max(candidate_steps) + 1 if candidate_steps else initial_steps + 1
    )
    worker._prev_decode_rids = set()
    worker.staged_tree_parts = None
    worker.prev_token_ids = []
    worker.prev_accept_lens = []
    worker.prev_token_stride = 0
    worker._batch_views = {}
    worker._has_target_decode_graph = has_decode_graph
    worker._zero_step_full_mask = None

    worker.ngram_corpus = MagicMock()
    worker.ngram_corpus.draft_token_num = worker.draft_token_num

    init_backend = SimpleNamespace(name="init_backend")
    init_runner = SimpleNamespace(name="init_runner") if has_decode_graph else None
    runner_ids = SimpleNamespace(bind_and_verify_backends=Mock())
    target_runner = SimpleNamespace(
        device="cuda",
        init_new_workspace=False,
        attn_backend=init_backend,
        decode_cuda_graph_runner=init_runner,
        decode_cuda_graph_capture_bs=[1, 2, 4, 8] if has_decode_graph else [],
        req_to_token_pool=SimpleNamespace(size=16),
        model_config=SimpleNamespace(hf_config=None),
        decode_graph_gather_requirements=Mock(return_value=(False, False)),
        prefill_attention_backend_str="triton",
        decode_attention_backend_str="triton",
        runner_ids=runner_ids,
        _get_attention_backend=Mock(
            side_effect=lambda **kwargs: SimpleNamespace(
                steps=get_spec().speculative_num_steps,
                draft_tokens=get_spec().speculative_num_draft_tokens,
                init_new_workspace=kwargs.get("init_new_workspace"),
            )
        ),
        _decode_cuda_graph_runner_cls=None,
    )
    worker._target_worker = SimpleNamespace(model_runner=target_runner)
    worker.model_runner = target_runner
    worker.adaptive_controller = None
    return worker


class TestNgramAdaptivePreallocatedBuffers(CustomTestCase):
    def test_views_are_contiguous_and_share_max_tier_storage(self):
        worker = _make_stub_worker(
            initial_steps=3, candidate_steps=[0, 1, 3, 7], max_batch_size=4
        )
        worker.adaptive_controller = SimpleNamespace(candidate_steps=[0, 1, 3, 7])
        worker._init_preallocated_tensors()

        self.assertEqual(worker.max_draft_token_num, 8)
        self.assertEqual(sorted(worker._batch_views.keys()), [1, 2, 4, 8])

        backing_ptrs = (
            worker.draft_tokens.data_ptr(),
            worker.retrieve_indexes.data_ptr(),
            worker.retrieve_next_token.data_ptr(),
            worker.retrieve_next_sibling.data_ptr(),
            worker.positions.data_ptr(),
            worker.tree_mask.data_ptr(),
        )

        for d in (1, 2, 4, 8):
            worker._activate_batch_views(d)
            for bs in range(1, 5):
                self.assertEqual(worker.draft_tokens_batch[bs].shape, (bs * d,))
                self.assertEqual(worker.retrieve_indexes_batch[bs].shape, (bs, d))
                self.assertEqual(worker.retrieve_next_token_batch[bs].shape, (bs, d))
                self.assertEqual(worker.retrieve_next_sibling_batch[bs].shape, (bs, d))
                self.assertEqual(worker.positions_batch[bs].shape, (bs * d,))
                self.assertEqual(worker.tree_mask_batch[bs].shape, (bs * d * d,))

                for tensor, expected_ptr in zip(
                    (
                        worker.draft_tokens_batch[bs],
                        worker.retrieve_indexes_batch[bs],
                        worker.retrieve_next_token_batch[bs],
                        worker.retrieve_next_sibling_batch[bs],
                        worker.positions_batch[bs],
                        worker.tree_mask_batch[bs],
                    ),
                    backing_ptrs,
                ):
                    self.assertTrue(tensor.is_contiguous())
                    self.assertEqual(tensor.data_ptr(), expected_ptr)

        with self.assertRaises(ValueError):
            worker._build_batch_views(9)
        with self.assertRaises(ValueError):
            worker._build_batch_views(0)


class TestNgramAdaptiveRuntimeState(CustomTestCase):
    @contextlib.contextmanager
    def _mock_runtime(self, *, cuda_graph_bs, disable_graph=False):
        cg_cfg = CudaGraphConfig(
            decode=PhaseConfig(
                backend=Backend.DISABLED if disable_graph else Backend.FULL,
                bs=list(cuda_graph_bs) if cuda_graph_bs else [],
            ),
            prefill=PhaseConfig(backend=Backend.DISABLED),
        )
        platform = SimpleNamespace(
            is_out_of_tree=Mock(return_value=False),
            capabilities=SimpleNamespace(graph_capture=True),
            get_graph_runner_cls=Mock(return_value=None),
        )
        captured_graphs = []

        def _fake_graph_runner(
            model_runner,
            *,
            attn_backend,
            speculative_num_steps,
            speculative_num_draft_tokens,
        ):
            runner = SimpleNamespace(
                attn_backend=attn_backend,
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                captured_bs=list(get_exec().graph.cuda_graph_config.decode.bs),
            )
            captured_graphs.append(runner)
            return runner

        with (
            get_context().override_server_args(
                speculative_algorithm="NGRAM",
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
                cuda_graph_config=cg_cfg,
                cuda_graph_bs_decode=list(cuda_graph_bs) if cuda_graph_bs else None,
                disable_cuda_graph=disable_graph,
            ),
            patch.object(nw, "get_available_gpu_memory", return_value=10.0),
            patch.object(nw, "current_platform", platform),
            patch.object(nw, "DecodeCudaGraphRunner", side_effect=_fake_graph_runner),
            patch.object(nw, "log_info_on_rank0"),
        ):
            yield captured_graphs, cg_cfg

    def test_init_cuda_graphs_prunes_bs_per_tier_and_swaps_atomically(self):
        cfg_data = {
            "1": {"candidate_steps": [1, 3, 7]},
            "8": {"candidate_steps": [0, 1]},
            "32": {"candidate_steps": [0]},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(cfg_data, f)
            f.flush()
            worker = _make_stub_worker(
                initial_steps=3,
                candidate_steps=[0, 1, 3, 7],
                max_batch_size=4,
                has_decode_graph=True,
            )
            worker.adaptive_controller = AdaptiveController(
                worker,
                AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name),
            )
            worker._init_preallocated_tensors()
            worker.model_runner.decode_cuda_graph_capture_bs = [1, 2, 4, 8]

            with self._mock_runtime(cuda_graph_bs=[1, 2, 4, 8]) as (
                captured_graphs,
                orig_cg_cfg,
            ):
                worker.init_cuda_graphs()

                # Initial state (step=3) was registered; tiers 0, 1, 7 were built.
                self.assertEqual(
                    sorted(worker.adaptive_controller._states.keys()), [0, 1, 3, 7]
                )
                by_steps = {g.speculative_num_steps: g for g in captured_graphs}
                self.assertEqual(by_steps[0].captured_bs, [8])
                self.assertEqual(by_steps[1].captured_bs, [1, 2, 4, 8])
                self.assertEqual(by_steps[7].captured_bs, [1, 2, 4])

                # Config restored to original after capture loop.
                self.assertEqual(
                    get_exec().graph.cuda_graph_config.decode.bs,
                    orig_cg_cfg.decode.bs,
                )
                self.assertEqual(get_spec().speculative_num_steps, 3)
                self.assertEqual(get_spec().speculative_num_draft_tokens, 4)

                # Bind-and-verify + backend strings stamped on every built backend.
                self.assertEqual(
                    worker.model_runner.runner_ids.bind_and_verify_backends.call_count,
                    3,
                )
                for s in (0, 1, 7):
                    st = worker.adaptive_controller._states[s]
                    self.assertEqual(
                        st.target_attn_backend.prefill_attention_backend_str, "triton"
                    )
                    self.assertEqual(
                        st.target_attn_backend.decode_attention_backend_str, "triton"
                    )

                # Switch to steps=0 via batch routing (bs=8 -> slot 8 -> median 1; bs=32 -> 0).
                worker.activate_step_by_batch(32)
                self.assertEqual(worker.speculative_num_steps, 0)
                self.assertEqual(worker.speculative_num_draft_tokens, 1)
                self.assertEqual(worker.draft_token_num, 1)
                self.assertEqual(worker.draft_tokens_batch[2].shape, (2,))
                worker.ngram_corpus.set_draft_token_num.assert_called_with(1)
                self.assertIs(
                    worker.model_runner.attn_backend,
                    worker.adaptive_controller._states[0].target_attn_backend,
                )
                self.assertIs(
                    worker.model_runner.decode_cuda_graph_runner,
                    worker.adaptive_controller._states[0].target_graph_runner,
                )
                self.assertEqual(get_spec().speculative_num_steps, 0)
                self.assertEqual(get_spec().speculative_num_draft_tokens, 1)

                # Switch to steps=7 directly.
                worker.apply_runtime_state(worker.adaptive_controller._states[7])
                self.assertEqual(worker.speculative_num_steps, 7)
                self.assertEqual(worker.draft_token_num, 8)
                self.assertEqual(worker.draft_tokens_batch[2].shape, (16,))
                worker.ngram_corpus.set_draft_token_num.assert_called_with(8)

    def test_empty_pruned_bs_skips_graph_capture_and_restores_config(self):
        # BS=64 slot owns step=0, but max captured graph BS is 8 -> pruned_bs=[].
        cfg_data = {
            "1": {"candidate_steps": [3]},
            "64": {"candidate_steps": [0]},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(cfg_data, f)
            f.flush()
            worker = _make_stub_worker(
                initial_steps=3,
                candidate_steps=[0, 3],
                max_batch_size=4,
                has_decode_graph=True,
            )
            worker.adaptive_controller = AdaptiveController(
                worker,
                AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name),
            )
            worker._init_preallocated_tensors()
            worker.model_runner.decode_cuda_graph_capture_bs = [1, 2, 4, 8]

            with self._mock_runtime(cuda_graph_bs=[1, 2, 4, 8]) as (
                captured_graphs,
                orig_cg_cfg,
            ):
                worker.init_cuda_graphs()
                self.assertEqual(captured_graphs, [])
                self.assertIsNone(
                    worker.adaptive_controller._states[0].target_graph_runner
                )
                self.assertEqual(
                    get_exec().graph.cuda_graph_config.decode.backend,
                    orig_cg_cfg.decode.backend,
                )
                self.assertEqual(
                    get_exec().graph.cuda_graph_config.decode.bs,
                    orig_cg_cfg.decode.bs,
                )

    def test_failed_build_restores_all_state_and_overrides(self):
        worker = _make_stub_worker(
            initial_steps=3, candidate_steps=[0, 3], has_decode_graph=True
        )
        with self._mock_runtime(cuda_graph_bs=[1, 2, 4]) as (_captured, orig_cg_cfg):
            with patch.object(
                nw, "DecodeCudaGraphRunner", side_effect=RuntimeError("capture boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "capture boom"):
                    worker.build_adaptive_runtime_state(0, 1, cuda_graph_bs=[1, 2])

            self.assertEqual(worker.speculative_num_steps, 3)
            self.assertEqual(worker.speculative_num_draft_tokens, 4)
            self.assertEqual(worker.draft_token_num, 4)
            self.assertEqual(get_spec().speculative_num_steps, 3)
            self.assertEqual(get_spec().speculative_num_draft_tokens, 4)
            self.assertEqual(
                get_exec().graph.cuda_graph_config.decode.bs, orig_cg_cfg.decode.bs
            )
            self.assertFalse(worker.model_runner.init_new_workspace)

    def test_disabled_cuda_graph_builds_backends_without_graph_runners(self):
        worker = _make_stub_worker(
            initial_steps=3, candidate_steps=[0, 3], has_decode_graph=False
        )
        with self._mock_runtime(cuda_graph_bs=[], disable_graph=True) as (
            captured_graphs,
            _orig,
        ):
            state = worker.build_adaptive_runtime_state(0, 1, cuda_graph_bs=None)
            self.assertIsNone(state.target_graph_runner)
            self.assertIsNotNone(state.target_attn_backend)
            self.assertEqual(captured_graphs, [])

    def test_alignment_filter_skips_graph_capture_when_no_bs_divisible_by_mul_base(self):
        worker = _make_stub_worker(
            initial_steps=3, candidate_steps=[0, 3], has_decode_graph=True
        )
        with (
            self._mock_runtime(cuda_graph_bs=[1, 2, 4, 8]) as (
                captured_graphs,
                orig_cg_cfg,
            ),
            patch.object(nw, "get_cuda_graph_batch_size_alignment", return_value=4),
        ):
            # bs=[1, 2] at draft_token_num=1 -> 1*1%4 != 0, 2*1%4 != 0 -> empty -> skip capture!
            state0 = worker.build_adaptive_runtime_state(0, 1, cuda_graph_bs=[1, 2])
            self.assertIsNone(state0.target_graph_runner)
            self.assertEqual(captured_graphs, [])
            self.assertEqual(
                get_exec().graph.cuda_graph_config.decode.bs, orig_cg_cfg.decode.bs
            )

            # bs=[1, 2] at draft_token_num=4 -> 1*4%4 == 0, 2*4%4 == 0 -> captures [1, 2].
            state3 = worker.build_adaptive_runtime_state(3, 4, cuda_graph_bs=[1, 2])
            self.assertIsNotNone(state3.target_graph_runner)
            self.assertEqual(len(captured_graphs), 1)
            self.assertEqual(captured_graphs[0].captured_bs, [1, 2])

    def test_get_attention_backend_supports_ssm_arch(self):
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.model_executor.model_runner_components import (
            attention_backend_setup,
        )

        fake_mamba_cls = Mock(return_value="mamba2_backend_instance")
        runner = SimpleNamespace(
            model_config=SimpleNamespace(attention_arch=AttentionArch.SSM)
        )
        with patch(
            "sglang.srt.layers.attention.hybrid_linear_attn_backend.Mamba2AttnBackend",
            fake_mamba_cls,
        ):
            backend = attention_backend_setup.get_attention_backend(
                model_runner=runner, init_new_workspace=True
            )
        self.assertEqual(backend, "mamba2_backend_instance")
        fake_mamba_cls.assert_called_once_with(runner)

    def test_reserve_rope_cache_uses_max_adaptive_draft_tokens(self):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        recorded = []

        class _FakeRope:
            cos_sin_cache = True

            def children(self):
                return ()

            def _ensure_cos_sin_cache_length(self, idx):
                recorded.append(idx)

        class _FakeModel:
            def children(self):
                return (_FakeRope(),)

        spec = SimpleNamespace(
            speculative_num_steps=0,
            speculative_num_draft_tokens=1,
            speculative_adaptive=True,
        )
        with (
            patch.object(
                load_model_utils,
                "get_model",
                return_value=SimpleNamespace(context_length=1024),
            ),
            patch.object(load_model_utils, "get_spec", return_value=spec),
            patch.object(
                load_model_utils, "max_speculative_num_draft_tokens", return_value=8
            ),
        ):
            load_model_utils.reserve_rope_cache_for_long_sequences(
                _FakeModel(), SimpleNamespace()
            )
        # Even when initial_steps == 0 / draft == 1, headroom covers max tier (7 * 8).
        self.assertEqual(len(recorded), 1)
        self.assertGreater(recorded[0], 1024 + 7 * 8)


class TestNgramZeroStepBypass(CustomTestCase):
    def _make_zero_step_worker(self):
        worker = _make_stub_worker(
            initial_steps=0, candidate_steps=[0, 3, 7], max_batch_size=4
        )
        worker.adaptive_controller = SimpleNamespace(candidate_steps=[0, 3, 7])
        worker._init_preallocated_tensors()
        return worker

    def test_zero_step_skips_corpus_lookup_and_warms_corpus_across_stride_change(self):
        worker = self._make_zero_step_worker()

        req0 = Req("r0", "", array("q", [10, 11, 12]), SamplingParams())
        req0.output_ids = array("q", [13])
        req0.inflight_steps = 2  # overlap pending from a previous d=4 round

        req1 = Req("r1", "", array("q", [20, 21]), SamplingParams())
        req1.output_ids = array("q", [22])
        req1.inflight_steps = 1  # non-overlap / already settled

        # Previous round had stride=4 (e.g. d=4 -> switched to d=1); req0 accepted 3 tokens.
        prev_spec_info = NgramVerifyInput(
            draft_token_num=4,
            accept_tokens_stride=4,
            new_seq_lens=torch.tensor([4, 3], dtype=torch.int64),
            accept_tokens=torch.tensor(
                [14, 15, 16, 0, 99, 0, 0, 0], dtype=torch.int32
            ),
            accept_lens=torch.tensor([3, 1], dtype=torch.int32),
        )
        batch = SimpleNamespace(
            reqs=[req0, req1],
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([7, 3], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([7, 3], dtype=torch.int64),
            seq_lens_sum=10,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
            req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros((8, 32), dtype=torch.int32)),
            spec_info=prev_spec_info,
            input_ids=None,
            out_cache_loc=None,
        )

        with (
            patch.object(
                nw,
                "assign_extend_cache_locs_func",
                return_value=torch.tensor([100, 200], dtype=torch.int64),
            ) as mock_assign,
            patch.object(nw, "prepare_mamba_track_for_verify"),
        ):
            worker._prepare_for_speculative_decoding(batch)

        # Must NOT touch corpus synchronize or batch_get during steps == 0!
        worker.ngram_corpus.synchronize.assert_not_called()
        worker.ngram_corpus.batch_get.assert_not_called()

        # Verify 1-node tree input rooted at exact last token of each request.
        self.assertEqual(batch.forward_mode, ForwardMode.TARGET_VERIFY)
        self.assertEqual(batch.input_ids.tolist(), [16, 22])
        self.assertEqual(batch.spec_info.draft_token_num, 1)
        self.assertEqual(batch.spec_info.max_tree_depth, 1)
        self.assertEqual(batch.spec_info.positions.tolist(), [7, 3])
        self.assertEqual(batch.spec_info.positions.data_ptr(), worker.positions.data_ptr())
        self.assertEqual(batch.spec_info.retrieve_index.tolist(), [[0], [1]])
        self.assertEqual(batch.spec_info.retrieve_next_token.tolist(), [[-1], [-1]])
        self.assertEqual(batch.spec_info.retrieve_next_sibling.tolist(), [[-1], [-1]])
        mock_assign.assert_called_once()
        self.assertEqual(mock_assign.call_args.kwargs["draft_token_num"], 1)

        # Host tree derivation for grammar works cleanly at draft_token_num=1.
        mask, req_drafts = worker.staged_tree_parts
        next_tok, next_sib = nw._derive_tree_links(mask, 2, 1)
        self.assertEqual(next_tok.tolist(), [[-1], [-1]])
        self.assertEqual(next_sib.tolist(), [[-1], [-1]])
        self.assertEqual(req_drafts.tolist(), [16, 22])

        # _update_ngram_corpus STILL feeds both requests' full tails (incl. spliced
        # 3 tokens [14, 15, 16] from the previous d=4 round!) into NgramCorpus.
        worker._update_ngram_corpus(batch)
        worker.ngram_corpus.batch_put.assert_called_once_with(
            [[10, 11, 12, 13, 14, 15, 16], [20, 21, 22]]
        )

    def test_static_ngram_with_zero_steps_does_not_bypass(self):
        """Static NGRAM with draft_tokens < max_bfs_breadth has steps=0, d>1."""
        worker = _make_stub_worker(initial_steps=0, candidate_steps=None, max_batch_size=4)
        worker.speculative_num_steps = 0
        worker.speculative_num_draft_tokens = 8
        worker.draft_token_num = 8
        worker.max_draft_token_num = 8
        worker._init_preallocated_tensors()

        drafts = np.arange(8, dtype=np.int64)
        mask = np.eye(8, dtype=np.bool_).flatten()
        worker.ngram_corpus.batch_get.return_value = (drafts, mask)

        req = Req("static-r0", "", array("q", [1, 2, 3]), SamplingParams())
        req.output_ids = array("q", [4])
        req.inflight_steps = 1
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([4], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([4], dtype=torch.int64),
            seq_lens_sum=4,
            req_pool_indices=torch.tensor([0], dtype=torch.int64),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros((8, 32), dtype=torch.int32)
            ),
            spec_info=None,
            input_ids=None,
            out_cache_loc=None,
        )

        with (
            patch.object(nw, "reconstruct_indices_from_tree_mask_func") as mock_recon,
            patch.object(
                nw,
                "assign_extend_cache_locs_func",
                return_value=torch.arange(8, dtype=torch.int64),
            ) as mock_assign,
            patch.object(nw, "prepare_mamba_track_for_verify"),
        ):
            worker._prepare_for_speculative_decoding(batch)

        worker.ngram_corpus.synchronize.assert_called_once()
        worker.ngram_corpus.batch_get.assert_called_once()
        self.assertEqual(
            worker.ngram_corpus.batch_get.call_args.kwargs["draft_token_num"], 8
        )
        mock_recon.assert_called_once()
        self.assertEqual(mock_assign.call_args.kwargs["draft_token_num"], 8)
        self.assertEqual(batch.spec_info.draft_token_num, 8)

    def test_zero_step_full_mask_reuses_and_grows_buffer(self):
        worker = self._make_zero_step_worker()
        req = Req("r-mask", "", array("q", [1, 2, 3]), SamplingParams())
        req.output_ids = array("q", [4])
        req.inflight_steps = 1

        def _run_step(seq_len: int):
            batch = SimpleNamespace(
                reqs=[req],
                forward_mode=ForwardMode.DECODE,
                seq_lens=torch.tensor([seq_len], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int64),
                seq_lens_sum=seq_len,
                req_pool_indices=torch.tensor([0], dtype=torch.int64),
                req_to_token_pool=SimpleNamespace(
                    req_to_token=torch.zeros((8, 64), dtype=torch.int32)
                ),
                spec_info=None,
                input_ids=None,
                out_cache_loc=None,
            )
            with (
                patch.object(nw, "_is_cpu", False),
                patch.object(nw, "USE_FULL_MASK", True),
                patch.object(
                    nw,
                    "assign_extend_cache_locs_func",
                    return_value=torch.tensor([10], dtype=torch.int64),
                ),
                patch.object(nw, "prepare_mamba_track_for_verify"),
            ):
                worker._prepare_for_speculative_decoding(batch)
            return batch.spec_info.custom_mask

        m1 = _run_step(16)
        self.assertEqual(m1.shape, (17,))
        self.assertTrue(bool(m1.all()))
        ptr1 = m1.data_ptr()

        # Smaller or equal needed length reuses the exact same backing storage.
        m2 = _run_step(12)
        self.assertEqual(m2.shape, (13,))
        self.assertTrue(bool(m2.all()))
        self.assertEqual(m2.data_ptr(), ptr1)

        # Exceeding capacity grows the reusable buffer cleanly and stays all-True.
        m3 = _run_step(40)
        self.assertEqual(m3.shape, (41,))
        self.assertTrue(bool(m3.all()))
        self.assertGreaterEqual(worker._zero_step_full_mask.numel(), 41)
        ptr3 = m3.data_ptr()

        m4 = _run_step(41)
        self.assertEqual(m4.shape, (42,))
        self.assertTrue(bool(m4.all()))
        # Grown capacity was max(41, 17*2)=41 -> grows again cleanly for 42.
        self.assertGreaterEqual(worker._zero_step_full_mask.numel(), 42)
        m5 = _run_step(30)
        self.assertEqual(m5.data_ptr(), m4.data_ptr())
        self.assertNotEqual(ptr3, 0)


class TestNgramRelayAndVerifyInputStride(CustomTestCase):
    def test_verify_input_merge_and_filter_across_mismatched_strides(self):
        v_wide = NgramVerifyInput(
            draft_token_num=4,
            accept_tokens_stride=4,
            new_seq_lens=torch.tensor([10, 20], dtype=torch.int64),
            accept_tokens=torch.tensor(
                [1, 2, 3, 4, 5, 6, 0, 0], dtype=torch.int32
            ),
            accept_lens=torch.tensor([4, 2], dtype=torch.int32),
        )
        v_narrow = NgramVerifyInput(
            draft_token_num=1,
            accept_tokens_stride=1,
            new_seq_lens=torch.tensor([30], dtype=torch.int64),
            accept_tokens=torch.tensor([7], dtype=torch.int32),
            accept_lens=torch.tensor([1], dtype=torch.int32),
        )

        v_wide.merge_batch(v_narrow)
        self.assertEqual(v_wide.accept_tokens_stride, 4)
        self.assertEqual(
            v_wide.accept_tokens.reshape(3, 4).tolist(),
            [[1, 2, 3, 4], [5, 6, 0, 0], [7, 0, 0, 0]],
        )
        self.assertEqual(v_wide.accept_lens.tolist(), [4, 2, 1])

        # Filter keeping row 0 (stride 4) and row 2 (originally stride 1).
        v_wide.filter_batch(torch.tensor([0, 2], dtype=torch.int64))
        self.assertEqual(
            v_wide.accept_tokens.reshape(2, 4).tolist(),
            [[1, 2, 3, 4], [7, 0, 0, 0]],
        )
        self.assertEqual(v_wide.accept_lens.tolist(), [4, 1])

    def test_future_map_ngram_relay_handles_variable_tier_widths(self):
        from sglang.srt.managers import overlap_utils

        pool = SimpleNamespace(
            req_to_token=torch.zeros((8, 16), dtype=torch.int32),
            req_generation=torch.zeros((8,), dtype=torch.int64),
        )
        with (
            get_context().override_server_args(
                speculative_algorithm="NGRAM",
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
                speculative_adaptive=True,
            ),
            patch.object(overlap_utils, "_is_cuda", False),
            patch.object(overlap_utils, "_is_npu", False),
        ):
            fmap = FutureMap(
                device=torch.device("cpu"),
                spec_algo=SpeculativeAlgorithm.NGRAM,
                req_to_token_pool=pool,
                needs_cpu_seq_lens=True,
            )

            # Stash tier d=4 for req slot 1 -> allocates buffer at max width 8!
            inp4 = NgramVerifyInput(
                draft_token_num=4,
                accept_tokens_stride=4,
                new_seq_lens=torch.tensor([5], dtype=torch.int64),
                accept_tokens=torch.tensor([11, 12, 13, 0], dtype=torch.int32),
                accept_lens=torch.tensor([3], dtype=torch.int32),
            )
            fmap.stash(torch.tensor([1], dtype=torch.int64), RelayPayload.from_ngram(inp4))
            self.assertEqual(fmap.accept_tokens_buf.shape, (8, 8))

            # Stash tier d=8 for req slot 2 (full width).
            inp8 = NgramVerifyInput(
                draft_token_num=8,
                accept_tokens_stride=8,
                new_seq_lens=torch.tensor([9], dtype=torch.int64),
                accept_tokens=torch.tensor(
                    [21, 22, 23, 24, 25, 26, 27, 28], dtype=torch.int32
                ),
                accept_lens=torch.tensor([6], dtype=torch.int32),
            )
            fmap.stash(torch.tensor([2], dtype=torch.int64), RelayPayload.from_ngram(inp8))

            # Stash tier d=1 (steps == 0) for req slot 3.
            inp1 = NgramVerifyInput(
                draft_token_num=1,
                accept_tokens_stride=1,
                new_seq_lens=torch.tensor([4], dtype=torch.int64),
                accept_tokens=torch.tensor([31], dtype=torch.int32),
                accept_lens=torch.tensor([1], dtype=torch.int32),
            )
            fmap.stash(torch.tensor([3], dtype=torch.int64), RelayPayload.from_ngram(inp1))

            # Resolve all three together into one mixed-history batch!
            draft_input = NgramVerifyInput(
                draft_token_num=4,
                future_indices=torch.tensor([1, 2, 3], dtype=torch.int64),
                new_seq_lens=torch.tensor([5, 9, 4], dtype=torch.int64),
            )
            batch = SimpleNamespace(spec_info=draft_input)
            fmap._resolve_spec_extras(batch)

            self.assertEqual(draft_input.accept_tokens_stride, 8)
            rows = draft_input.accept_tokens.reshape(3, 8).tolist()
            lens = draft_input.accept_lens.tolist()
            self.assertEqual(lens, [3, 6, 1])
            self.assertEqual(rows[0][: lens[0]], [11, 12, 13])
            self.assertEqual(rows[1][: lens[1]], [21, 22, 23, 24, 25, 26])
            self.assertEqual(rows[2][: lens[2]], [31])


class TestSingleTokenVerifyDecodeFastPath(CustomTestCase):
    """Verify steps == 0 (draft_token_num == 1) routes TARGET_VERIFY through decode kernels."""

    def test_triton_single_token_verify_uses_decode_metadata_and_kernel(self):
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.layers.radix_attention import AttentionType

        backend = object.__new__(TritonAttnBackend)
        backend.runs_decode = True
        backend.is_draft_runner = False
        backend.is_encoder_decoder = False
        backend.target_verify_num_tokens_per_req = 1
        backend.dcp_size = 1
        backend.num_head = 4
        backend.max_kv_splits = 8
        backend.v_head_dim = 64
        backend.extra_v_head_dims = ()
        backend.max_kv_len = 64
        backend.lean_total_programs = 1
        backend.lean_block_m = 16
        backend.lean_v_head_dim = 64
        backend.device = "cpu"
        backend.dllm_attention = None
        backend.kv_indptr = torch.zeros((9,), dtype=torch.int32)
        backend.cuda_graph_attn_logits = torch.zeros((8, 4, 8, 64), dtype=torch.float32)
        backend.cuda_graph_extra_attn_logits = {}
        backend.cuda_graph_attn_lse = torch.zeros((8, 4, 8), dtype=torch.float32)
        backend.cuda_graph_num_kv_splits = torch.full((8,), 8, dtype=torch.int32)
        backend.cuda_graph_kv_indices = torch.zeros((8 * 64,), dtype=torch.int64)
        backend.cuda_graph_lean_Mp = torch.zeros((1, 16), dtype=torch.float32)
        backend.cuda_graph_lean_Lp = torch.zeros((1, 16), dtype=torch.float32)
        backend.cuda_graph_lean_Op = torch.zeros((1, 16, 64), dtype=torch.float32)
        backend.cuda_graph_lean_locks = torch.zeros((1,), dtype=torch.int32)
        backend.cuda_graph_uneven_batch = torch.zeros((1,), dtype=torch.int32)

        spec1 = NgramVerifyInput(
            draft_token_num=1, new_seq_lens=torch.tensor([10, 20], dtype=torch.int64)
        )
        spec4 = NgramVerifyInput(
            draft_token_num=4, new_seq_lens=torch.tensor([10, 20], dtype=torch.int64)
        )
        self.assertTrue(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, spec1)
        )
        self.assertFalse(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, spec4)
        )
        self.assertFalse(backend._is_single_token_verify(ForwardMode.EXTEND, spec1))
        # DFLASH_VERIFY and ragged_verify_layout must NOT use single-token decode shortcut.
        dflash1 = SimpleNamespace(
            spec_input_type=SpecInputType.DFLASH_VERIFY, num_tokens_per_req=1
        )
        ragged1 = SimpleNamespace(
            spec_input_type=SpecInputType.EAGLE_VERIFY,
            num_tokens_per_req=1,
            ragged_verify_layout=SimpleNamespace(),
        )
        self.assertFalse(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, dflash1)
        )
        self.assertFalse(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, ragged1)
        )

        # 1) Eager init_forward_metadata builds decode metadata over seq_lens + 1.
        recorded_fill = []
        recorded_splits = []
        backend._fill_kv_indptr_and_indices = Mock(
            side_effect=lambda plan, bs, seq_lens, req_idx, kv_indices: (
                recorded_fill.append((bs, seq_lens.tolist(), kv_indices.numel()))
                or torch.tensor([0, 11, 32], dtype=torch.int32)
            )
        )
        backend._window_rails = Mock(return_value={})
        backend._set_window_write_ids = Mock()
        backend.get_num_kv_splits = Mock(
            side_effect=lambda out, lens, uneven: recorded_splits.append(lens.tolist())
        )

        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=torch.tensor([10, 20], dtype=torch.int64),
            seq_lens_sum=30,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
            iteration_ids=None,
            spec_info=spec1,
            bidir_blocks=None,
            out_cache_loc=torch.tensor([5, 6], dtype=torch.int64),
        )
        backend.init_forward_metadata(fb)
        self.assertEqual(recorded_fill, [(2, [11, 21], 32)])
        self.assertEqual(recorded_splits, [[11, 21]])
        self.assertEqual(fb.seq_lens.tolist(), [10, 20])
        self.assertIsNotNone(backend.forward_metadata.num_kv_splits)
        self.assertIsNone(backend.forward_metadata.qo_indptr)
        self.assertIsNone(backend.forward_metadata.custom_mask)

        # Eager with seq_lens_sum=None over-allocates bs * max_kv_len safely.
        recorded_fill.clear()
        fb_no_sum = SimpleNamespace(**{**fb.__dict__, "seq_lens_sum": None})
        backend.init_forward_metadata(fb_no_sum)
        self.assertEqual(recorded_fill, [(2, [11, 21], 2 * 64)])
        self.assertEqual(fb_no_sum.seq_lens.tolist(), [10, 20])

        # 2) CUDA-graph metadata capture + replay uses decode buffers over seq_lens + 1.
        recorded_cg = []
        backend._update_decode_kv_buffers = Mock(
            side_effect=lambda plan, bs, seq_lens, req_idx: (
                recorded_cg.append((bs, seq_lens.tolist()))
                or (backend.kv_indptr[: bs + 1], seq_lens)
            )
        )
        backend._update_target_verify_buffers = Mock()
        backend._graph_window_rails = Mock(return_value={})

        backend._apply_cuda_graph_metadata(
            plan=None,
            bs=2,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
            seq_lens=torch.tensor([10, 20], dtype=torch.int64),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec1,
        )
        self.assertEqual(recorded_cg, [(2, [11, 21])])
        backend._update_target_verify_buffers.assert_not_called()

        cg_meta = backend._build_cuda_graph_forward_metadata(
            bs=2,
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec1,
            out_cache_locs={},
        )
        self.assertIs(cg_meta.attn_logits, backend.cuda_graph_attn_logits)
        self.assertIs(cg_meta.num_kv_splits, backend.cuda_graph_num_kv_splits)
        self.assertIsNone(cg_meta.qo_indptr)
        self.assertIsNone(cg_meta.custom_mask)

        # 3) forward_extend delegates directly to forward_decode at d == 1 (never falls through).
        backend.forward_metadata = cg_meta
        sentinel = torch.full((2, 64), 3.0)
        backend.forward_decode = Mock(return_value=sentinel)
        layer = SimpleNamespace(
            is_cross_attention=False, attn_type=AttentionType.DECODER
        )
        q = torch.zeros((2, 64))
        k = torch.zeros((2, 64))
        v = torch.zeros((2, 64))
        out = backend.forward_extend(q, k, v, layer, fb, save_kv_cache=True)
        self.assertIs(out, sentinel)
        backend.forward_decode.assert_called_once()
        self.assertTrue(backend.forward_decode.call_args.kwargs["save_kv_cache"])

        # KV-sharing layers (k=None, v=None, save_kv_cache=True) pass save_kv_cache=False.
        backend.forward_decode.reset_mock()
        out_shared = backend.forward_extend(q, None, None, layer, fb, save_kv_cache=True)
        self.assertIs(out_shared, sentinel)
        self.assertFalse(backend.forward_decode.call_args.kwargs["save_kv_cache"])
        with self.assertRaises(ValueError):
            backend.forward_extend(q, k, None, layer, fb, save_kv_cache=True)

        # DECODER_BIDIRECTIONAL delegates cleanly; ENCODER_ONLY/cross-attn fail fast.
        backend.forward_decode.reset_mock()
        bidir_layer = SimpleNamespace(
            is_cross_attention=False, attn_type=AttentionType.DECODER_BIDIRECTIONAL
        )
        out_bidir = backend.forward_extend(q, k, v, bidir_layer, fb, save_kv_cache=True)
        self.assertIs(out_bidir, sentinel)
        backend.forward_decode.assert_called_once()

        enc_layer = SimpleNamespace(
            is_cross_attention=False, attn_type=AttentionType.ENCODER_ONLY
        )
        with self.assertRaises(AssertionError):
            backend.forward_extend(q, k, v, enc_layer, fb, save_kv_cache=True)

        # Preallocated _attn_output receives copy (with and without return_lse).
        attn_out_buf = torch.zeros((2, 64))
        fb_out = SimpleNamespace(**{**fb.__dict__, "_attn_output": attn_out_buf})
        out_copied = backend.forward_extend(q, k, v, layer, fb_out, save_kv_cache=True)
        self.assertIs(out_copied, attn_out_buf)
        self.assertTrue(torch.equal(attn_out_buf, sentinel))

        lse_sentinel = torch.ones((2, 4))
        backend.forward_decode.return_value = (sentinel, lse_sentinel)
        attn_out_buf.zero_()
        out_lse, lse_ret = backend.forward_extend(
            q, k, v, layer, fb_out, save_kv_cache=True, return_lse=True
        )
        self.assertIs(out_lse, attn_out_buf)
        self.assertIs(lse_ret, lse_sentinel)
        self.assertTrue(torch.equal(attn_out_buf, sentinel))

    def test_flashinfer_single_token_verify_uses_decode_wrappers_and_fast_plan(self):
        from sglang.srt.layers.attention import flashinfer_backend as fi

        backend = object.__new__(fi.FlashInferAttnBackend)
        backend.is_draft_runner = False
        backend.is_encoder_decoder = False
        backend.decode_uses_dequant_workspace = False
        backend.num_draft_tokens = 1
        backend.use_sliding_window_kv_pool = False
        backend.disable_cuda_graph_kv_split = False
        backend.decode_split_tile_size = None
        backend.prefill_backend = "fa2"
        backend.dispatch_reason = None
        backend.decode_wrappers = [SimpleNamespace(name="eager_decode_wrapper")]
        backend.decode_cuda_graph_metadata = {}
        backend.prefill_cuda_graph_metadata = {}
        backend.indices_updater_decode = SimpleNamespace(update=Mock())
        backend.indices_updater_prefill = SimpleNamespace(update=Mock())

        cg_wrapper = SimpleNamespace(name="cg_decode_wrapper", begin_forward=Mock())
        backend._create_decode_wrappers = Mock(return_value=[cg_wrapper])

        spec1 = NgramVerifyInput(
            draft_token_num=1, new_seq_lens=torch.tensor([10, 20], dtype=torch.int64)
        )
        spec4 = NgramVerifyInput(
            draft_token_num=4, new_seq_lens=torch.tensor([10, 20], dtype=torch.int64)
        )
        self.assertTrue(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, spec1)
        )
        self.assertFalse(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, spec4)
        )
        dflash1 = SimpleNamespace(
            spec_input_type=SpecInputType.DFLASH_VERIFY, num_tokens_per_req=1
        )
        ragged1 = SimpleNamespace(
            spec_input_type=SpecInputType.EAGLE_VERIFY,
            num_tokens_per_req=1,
            ragged_verify_layout=SimpleNamespace(),
        )
        self.assertFalse(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, dflash1)
        )
        self.assertFalse(
            backend._is_single_token_verify(ForwardMode.TARGET_VERIFY, ragged1)
        )

        # 1) Eager init_forward_metadata plans decode_wrappers over seq_lens + 1.
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=torch.tensor([10, 20], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([10, 20], dtype=torch.int64),
            seq_lens_sum=30,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
            positions=torch.tensor([10, 20], dtype=torch.int64),
            encoder_lens=None,
            iteration_ids=None,
            spec_info=spec1,
            ragged_verify_layout=None,
            out_cache_loc=torch.tensor([5, 6], dtype=torch.int64),
        )
        backend.init_forward_metadata(fb)
        self.assertIsInstance(backend.forward_metadata, fi.DecodeMetadata)
        backend.indices_updater_prefill.update.assert_not_called()
        args, kwargs = backend.indices_updater_decode.update.call_args
        self.assertEqual(args[0].tolist(), [11, 21])
        self.assertEqual(args[1].tolist(), [11, 21])
        self.assertEqual(args[2], 32)
        self.assertIsNone(kwargs["spec_info"])
        self.assertIs(kwargs["decode_wrappers"], backend.decode_wrappers)
        # ForwardBatch seq_lens / seq_lens_cpu must remain unmutated.
        self.assertEqual(fb.seq_lens.tolist(), [10, 20])
        self.assertEqual(fb.seq_lens_cpu.tolist(), [10, 20])

        # Eager with seq_lens_cpu=None and seq_lens_sum=None falls back cleanly.
        backend.indices_updater_decode.update.reset_mock()
        fb_gpu_only = SimpleNamespace(
            **{**fb.__dict__, "seq_lens_cpu": None, "seq_lens_sum": None}
        )
        backend.init_forward_metadata(fb_gpu_only)
        args, kwargs = backend.indices_updater_decode.update.call_args
        self.assertEqual(args[0].tolist(), [11, 21])
        self.assertIsNone(args[1])
        self.assertEqual(args[2], 32)
        self.assertEqual(fb_gpu_only.seq_lens.tolist(), [10, 20])

        # 2) CUDA-graph capture creates decode wrappers & installs fast_decode_plan.
        fake_fast_plan = Mock()
        backend.indices_updater_decode.update.reset_mock()
        with patch.object(fi, "fast_decode_plan", fake_fast_plan, create=True):
            backend.init_forward_metadata_out_graph(fb, in_capture=True)
        self.assertIn(2, backend.decode_cuda_graph_metadata)
        self.assertIsInstance(backend.forward_metadata, fi.DecodeMetadata)
        self.assertIs(cg_wrapper.begin_forward.func, fake_fast_plan)
        args, kwargs = backend.indices_updater_decode.update.call_args
        self.assertEqual(args[0].tolist(), [11, 21])
        self.assertEqual(args[1].tolist(), [11, 21])
        self.assertEqual(args[2], 32)
        self.assertIsNone(kwargs["spec_info"])
        self.assertEqual(kwargs["decode_wrappers"], [cg_wrapper])

        # 2b) CUDA-graph replay reuses decode_cuda_graph_metadata[bs] over seq_lens + 1.
        backend.indices_updater_decode.update.reset_mock()
        backend.init_forward_metadata_out_graph(fb, in_capture=False)
        args, kwargs = backend.indices_updater_decode.update.call_args
        self.assertEqual(args[0].tolist(), [11, 21])
        self.assertEqual(args[1].tolist(), [11, 21])
        self.assertEqual(args[2], 32)
        self.assertIsNone(kwargs["spec_info"])
        self.assertEqual(kwargs["decode_wrappers"], [cg_wrapper])
        self.assertEqual(fb.seq_lens.tolist(), [10, 20])
        self.assertEqual(fb.seq_lens_cpu.tolist(), [10, 20])

        # 2c) CUDA-graph replay with seq_lens_cpu=None and seq_lens_sum=None.
        backend.indices_updater_decode.update.reset_mock()
        backend.init_forward_metadata_out_graph(fb_gpu_only, in_capture=False)
        args, kwargs = backend.indices_updater_decode.update.call_args
        self.assertEqual(args[0].tolist(), [11, 21])
        self.assertIsNone(args[1])
        self.assertIsNone(args[2])
        self.assertIsNone(kwargs["spec_info"])
        self.assertEqual(fb_gpu_only.seq_lens.tolist(), [10, 20])

        # 3) forward_extend delegates to forward_decode when DecodeMetadata is active.
        sentinel = torch.zeros((2, 64))
        backend.forward_decode = Mock(return_value=sentinel)
        out = backend.forward_extend(
            torch.zeros((2, 64)),
            torch.zeros((2, 64)),
            torch.zeros((2, 64)),
            SimpleNamespace(),
            fb,
            save_kv_cache=True,
        )
        self.assertIs(out, sentinel)
        backend.forward_decode.assert_called_once()


if __name__ == "__main__":
    unittest.main()
