"""Unit tests for NGRAM adaptive speculative decoding worker and relay state."""

import contextlib
import json
import tempfile
import unittest
from array import array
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


def _t(vals, dtype=torch.int64):
    return torch.tensor(vals, dtype=dtype)


def _make_stub_worker(
    *,
    initial_steps: int = 3,
    candidate_steps: list[int] | None = None,
    max_batch_size: int = 4,
    has_decode_graph: bool = True,
):
    target_runner = SimpleNamespace(
        device="cuda",
        init_new_workspace=False,
        attn_backend=SimpleNamespace(name="init_backend"),
        decode_cuda_graph_runner=SimpleNamespace(name="init_runner")
        if has_decode_graph
        else None,
        runner_ids=SimpleNamespace(bind_and_verify_backends=Mock()),
        _get_attention_backend=Mock(
            side_effect=lambda **kw: SimpleNamespace(
                steps=get_spec().speculative_num_steps,
                draft_tokens=get_spec().speculative_num_draft_tokens,
                init_new_workspace=kw.get("init_new_workspace"),
            )
        ),
    )
    mock_corpus = MagicMock(draft_token_num=initial_steps + 1)
    with (
        get_context().override_server_args(
            device="cpu",
            speculative_algorithm="NGRAM",
            speculative_num_steps=initial_steps,
            speculative_num_draft_tokens=initial_steps + 1,
            speculative_ngram_max_trie_depth=8,
            speculative_adaptive=False,
            speculative_ngram_external_corpus_path=None,
        ) as server_args,
        patch.object(nw, "NgramCorpus", return_value=mock_corpus),
    ):
        worker = nw.NGRAMWorker(
            server_args=server_args,
            gpu_id=0,
            nccl_port=0,
            target_worker=SimpleNamespace(model_runner=target_runner),
        )
    worker.max_batch_size = max_batch_size
    worker.max_draft_token_num = (
        max(candidate_steps) + 1 if candidate_steps else initial_steps + 1
    )
    worker._has_target_decode_graph = has_decode_graph
    return worker


def _make_req(rid: str, prompt: list[int], outputs: list[int], inflight: int = 1):
    req = Req(rid, "", array("q", prompt), SamplingParams())
    req.output_ids = array("q", outputs)
    req.inflight_steps = inflight
    return req


def _make_decode_batch(reqs, seq_lens: list[int], spec_info=None):
    t = _t(seq_lens)
    return SimpleNamespace(
        reqs=reqs,
        forward_mode=ForwardMode.DECODE,
        seq_lens=t,
        seq_lens_cpu=t.clone(),
        seq_lens_sum=sum(seq_lens),
        req_pool_indices=torch.arange(len(reqs), dtype=torch.int64),
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.zeros((8, 32), dtype=torch.int32)
        ),
        spec_info=spec_info,
        input_ids=None,
        out_cache_loc=None,
    )


class TestNgramAdaptivePreallocatedBuffers(CustomTestCase):
    def test_flat_buffers_yield_contiguous_views_sharing_storage_across_tiers(self):
        worker = _make_stub_worker(candidate_steps=[0, 1, 3, 7])
        worker.adaptive_controller = SimpleNamespace(candidate_steps=[0, 1, 3, 7])
        worker._init_preallocated_tensors()
        self.assertEqual(worker.max_draft_token_num, 8)

        reqs = [_make_req(f"r{i}", [1, 2, 3], [4 + i]) for i in range(2)]
        for d in (1, 4, 8):
            worker.draft_token_num = worker.speculative_num_draft_tokens = d
            worker.speculative_num_steps = d - 1
            worker.ngram_corpus.batch_get.return_value = (
                np.arange(2 * d, dtype=np.int64),
                np.tile(np.eye(d, dtype=np.bool_), (2, 1, 1)).flatten(),
            )
            batch = _make_decode_batch(reqs, [4, 5])
            with (
                patch.object(nw, "_is_cpu", True),
                patch.object(nw, "reconstruct_indices_from_tree_mask_func"),
                patch.object(
                    nw,
                    "assign_extend_cache_locs_func",
                    return_value=torch.arange(2 * d, dtype=torch.int64),
                ),
                patch.object(nw, "prepare_mamba_track_for_verify"),
            ):
                worker._prepare_for_speculative_decoding(batch)

            s = batch.spec_info
            self.assertEqual(s.draft_token.shape, (2 * d,))
            self.assertEqual(s.positions.shape, (2 * d,))
            self.assertEqual(s.retrieve_index.shape, (2, d))
            pairs = [
                (s.draft_token, worker.draft_tokens),
                (s.positions, worker.positions),
                (s.custom_mask, worker.tree_mask),
            ]
            if d > 1:
                pairs += [
                    (s.retrieve_index, worker.retrieve_indexes),
                    (s.retrieve_next_token, worker.retrieve_next_token),
                    (s.retrieve_next_sibling, worker.retrieve_next_sibling),
                ]
            for view, backing in pairs:
                self.assertTrue(view.is_contiguous())
                self.assertEqual(view.data_ptr(), backing.data_ptr())


class TestNgramAdaptiveRuntimeState(CustomTestCase):
    def _attach_controller(self, worker, cfg_data: dict, initial_steps: int = 3):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(cfg_data, f)
            f.flush()
            worker.adaptive_controller = AdaptiveController(
                worker,
                AdaptiveSpeculativeParams(initial_steps=initial_steps, cfg_path=f.name),
            )
        worker._init_preallocated_tensors()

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
        captured = []

        def _fake_runner(
            _r, *, attn_backend, speculative_num_steps, speculative_num_draft_tokens
        ):
            r = SimpleNamespace(
                attn_backend=attn_backend,
                steps=speculative_num_steps,
                draft_tokens=speculative_num_draft_tokens,
                captured_bs=list(get_exec().graph.cuda_graph_config.decode.bs),
            )
            captured.append(r)
            return r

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
            patch.object(nw, "DecodeCudaGraphRunner", side_effect=_fake_runner),
            patch.object(nw, "log_info_on_rank0"),
        ):
            yield captured, cg_cfg

    def test_init_cuda_graphs_prunes_bs_per_tier_and_swaps_atomically(self):
        worker = _make_stub_worker(candidate_steps=[0, 1, 3, 7])
        self._attach_controller(
            worker,
            {
                "1": {"candidate_steps": [1, 3, 7]},
                "8": {"candidate_steps": [0, 1]},
                "32": {"candidate_steps": [0]},
            },
        )
        with self._mock_runtime(cuda_graph_bs=[1, 2, 4, 8]) as (captured, orig_cg):
            worker.init_cuda_graphs()
            states = worker.adaptive_controller._states
            self.assertEqual(sorted(states.keys()), [0, 1, 3, 7])
            self.assertEqual(
                {g.steps: g.captured_bs for g in captured},
                {0: [8], 1: [1, 2, 4, 8], 7: [1, 2, 4]},
            )
            self.assertEqual(
                get_exec().graph.cuda_graph_config.decode.bs, orig_cg.decode.bs
            )
            self.assertEqual(get_spec().speculative_num_steps, 3)
            self.assertEqual(get_spec().speculative_num_draft_tokens, 4)
            self.assertEqual(
                worker.model_runner.runner_ids.bind_and_verify_backends.call_count, 3
            )

            # Batch routing: bs=32 -> slot 32 -> steps=0, draft=1.
            worker.activate_step_by_batch(32)
            self.assertEqual(worker.speculative_num_steps, 0)
            self.assertEqual(worker.draft_token_num, 1)
            worker.ngram_corpus.set_draft_token_num.assert_called_with(1)
            self.assertIs(
                worker.model_runner.attn_backend, states[0].target_attn_backend
            )
            self.assertIs(
                worker.model_runner.decode_cuda_graph_runner,
                states[0].target_graph_runner,
            )
            self.assertEqual(get_spec().speculative_num_steps, 0)
            self.assertEqual(get_spec().speculative_num_draft_tokens, 1)

            worker.apply_runtime_state(states[7])
            self.assertEqual(
                (worker.speculative_num_steps, worker.draft_token_num), (7, 8)
            )
            worker.ngram_corpus.set_draft_token_num.assert_called_with(8)

    def test_empty_pruned_bs_and_disabled_graph_skip_capture(self):
        worker = _make_stub_worker(candidate_steps=[0, 3])
        self._attach_controller(
            worker, {"1": {"candidate_steps": [3]}, "64": {"candidate_steps": [0]}}
        )
        with self._mock_runtime(cuda_graph_bs=[1, 2, 4, 8]) as (captured, orig_cg):
            worker.init_cuda_graphs()
            self.assertEqual(captured, [])
            self.assertIsNone(worker.adaptive_controller._states[0].target_graph_runner)
            dec = get_exec().graph.cuda_graph_config.decode
            self.assertEqual(
                (dec.backend, dec.bs), (orig_cg.decode.backend, orig_cg.decode.bs)
            )

        worker_no_cg = _make_stub_worker(candidate_steps=[0, 3], has_decode_graph=False)
        with self._mock_runtime(cuda_graph_bs=[], disable_graph=True) as (captured, _):
            state = worker_no_cg.build_adaptive_runtime_state(0, 1, cuda_graph_bs=None)
            self.assertIsNone(state.target_graph_runner)
            self.assertIsNotNone(state.target_attn_backend)
            self.assertEqual(captured, [])

    def test_failed_build_restores_all_state_and_overrides(self):
        worker = _make_stub_worker(candidate_steps=[0, 3])
        with self._mock_runtime(cuda_graph_bs=[1, 2, 4]) as (_, orig_cg):
            with patch.object(
                nw, "DecodeCudaGraphRunner", side_effect=RuntimeError("capture boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "capture boom"):
                    worker.build_adaptive_runtime_state(0, 1, cuda_graph_bs=[1, 2])
            self.assertEqual(
                (worker.speculative_num_steps, worker.draft_token_num), (3, 4)
            )
            self.assertEqual(get_spec().speculative_num_steps, 3)
            self.assertEqual(get_spec().speculative_num_draft_tokens, 4)
            self.assertEqual(
                get_exec().graph.cuda_graph_config.decode.bs, orig_cg.decode.bs
            )
            self.assertFalse(worker.model_runner.init_new_workspace)


class TestNgramZeroStepBypass(CustomTestCase):
    def test_zero_step_skips_corpus_lookup_and_warms_corpus_across_stride_change(self):
        worker = _make_stub_worker(initial_steps=0, candidate_steps=[0, 3, 7])
        worker.adaptive_controller = SimpleNamespace(candidate_steps=[0, 3, 7])
        worker._init_preallocated_tensors()

        req0 = _make_req("r0", [10, 11, 12], [13], inflight=2)
        req1 = _make_req("r1", [20, 21], [22], inflight=1)
        prev_spec = NgramVerifyInput(
            draft_token_num=4,
            accept_tokens_stride=4,
            new_seq_lens=_t([4, 3]),
            accept_tokens=_t([14, 15, 16, 0, 99, 0, 0, 0], torch.int32),
            accept_lens=_t([3, 1], torch.int32),
        )
        batch = _make_decode_batch([req0, req1], [7, 3], spec_info=prev_spec)

        with (
            patch.object(nw, "_is_cpu", False),
            patch.object(nw, "USE_FULL_MASK", True),
            patch.object(
                nw, "assign_extend_cache_locs_func", return_value=_t([100, 200])
            ) as mock_assign,
            patch.object(nw, "prepare_mamba_track_for_verify"),
        ):
            worker._prepare_for_speculative_decoding(batch)

        worker.ngram_corpus.synchronize.assert_not_called()
        worker.ngram_corpus.batch_get.assert_not_called()
        s = batch.spec_info
        self.assertEqual(batch.forward_mode, ForwardMode.TARGET_VERIFY)
        self.assertEqual(batch.input_ids.tolist(), [16, 22])
        self.assertEqual(s.draft_token_num, 1)
        self.assertEqual(s.positions.tolist(), [7, 3])
        self.assertEqual(s.custom_mask.shape, (12,))
        self.assertTrue(bool(s.custom_mask.all()))
        self.assertEqual(s.retrieve_index.tolist(), [[0], [1]])
        self.assertEqual(s.retrieve_next_token.tolist(), [[-1], [-1]])
        self.assertEqual(s.retrieve_next_sibling.tolist(), [[-1], [-1]])
        self.assertEqual(mock_assign.call_args.kwargs["draft_token_num"], 1)

        mask, req_drafts = worker.staged_tree_parts
        next_tok, next_sib = nw._derive_tree_links(mask, 2, 1)
        self.assertEqual(
            (next_tok.tolist(), next_sib.tolist()), ([[-1], [-1]], [[-1], [-1]])
        )
        self.assertEqual(req_drafts.tolist(), [16, 22])

        worker._update_ngram_corpus(batch)
        worker.ngram_corpus.batch_put.assert_called_once_with(
            [[10, 11, 12, 13, 14, 15, 16], [20, 21, 22]]
        )

    def test_static_ngram_with_zero_steps_does_not_bypass(self):
        worker = _make_stub_worker(initial_steps=0)
        worker.speculative_num_draft_tokens = worker.draft_token_num = 8
        worker.max_draft_token_num = 8
        worker._init_preallocated_tensors()
        worker.ngram_corpus.batch_get.return_value = (
            np.arange(8, dtype=np.int64),
            np.eye(8, dtype=np.bool_).flatten(),
        )
        batch = _make_decode_batch([_make_req("s0", [1, 2, 3], [4])], [4])

        with (
            patch.object(nw, "reconstruct_indices_from_tree_mask_func") as mock_recon,
            patch.object(
                nw, "assign_extend_cache_locs_func", return_value=_t(list(range(8)))
            ) as mock_assign,
            patch.object(nw, "prepare_mamba_track_for_verify"),
        ):
            worker._prepare_for_speculative_decoding(batch)

        worker.ngram_corpus.synchronize.assert_called_once()
        worker.ngram_corpus.batch_get.assert_called_once()
        self.assertEqual(worker.ngram_corpus.batch_get.call_args.kwargs, {})
        mock_recon.assert_called_once()
        self.assertEqual(mock_assign.call_args.kwargs["draft_token_num"], 8)
        self.assertEqual(batch.spec_info.draft_token_num, 8)


class TestNgramRelayAndVerifyInputStride(CustomTestCase):
    def test_verify_input_merge_and_filter_across_mismatched_strides(self):
        v_wide = NgramVerifyInput(
            draft_token_num=4,
            accept_tokens_stride=4,
            new_seq_lens=_t([10, 20]),
            accept_tokens=_t([1, 2, 3, 4, 5, 6, 0, 0], torch.int32),
            accept_lens=_t([4, 2], torch.int32),
        )
        v_narrow = NgramVerifyInput(
            draft_token_num=1,
            accept_tokens_stride=1,
            new_seq_lens=_t([30]),
            accept_tokens=_t([7], torch.int32),
            accept_lens=_t([1], torch.int32),
        )
        v_wide.merge_batch(v_narrow)
        self.assertEqual(v_wide.accept_tokens_stride, 4)
        self.assertEqual(
            v_wide.accept_tokens.reshape(3, 4).tolist(),
            [[1, 2, 3, 4], [5, 6, 0, 0], [7, 0, 0, 0]],
        )
        v_wide.filter_batch(_t([0, 2]))
        self.assertEqual(
            v_wide.accept_tokens.reshape(2, 4).tolist(), [[1, 2, 3, 4], [7, 0, 0, 0]]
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
            for slot, width, tokens, accept_len in (
                (1, 4, [11, 12, 13, 0], 3),
                (2, 8, [21, 22, 23, 24, 25, 26, 27, 28], 6),
                (3, 1, [31], 1),
            ):
                inp = NgramVerifyInput(
                    draft_token_num=width,
                    accept_tokens_stride=width,
                    new_seq_lens=_t([5]),
                    accept_tokens=_t(tokens, torch.int32),
                    accept_lens=_t([accept_len], torch.int32),
                )
                fmap.stash(_t([slot]), RelayPayload.from_ngram(inp))
            self.assertEqual(fmap.accept_tokens_buf.shape, (8, 8))

            draft_in = NgramVerifyInput(
                draft_token_num=4,
                future_indices=_t([1, 2, 3]),
                new_seq_lens=_t([5, 9, 4]),
            )
            fmap._resolve_spec_extras(SimpleNamespace(spec_info=draft_in))
            self.assertEqual(draft_in.accept_tokens_stride, 8)
            rows = draft_in.accept_tokens.reshape(3, 8).tolist()
            self.assertEqual(draft_in.accept_lens.tolist(), [3, 6, 1])
            self.assertEqual(
                [rows[0][:3], rows[1][:6], rows[2][:1]],
                [[11, 12, 13], [21, 22, 23, 24, 25, 26], [31]],
            )


def _make_triton_backend(max_bs: int = 8, max_kv_len: int = 64):
    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

    num_head, num_kv_head, head_dim = 4, 2, 64
    hf_cfg = SimpleNamespace(
        architectures=["TinyForCausalLM"],
        hidden_size=num_head * head_dim,
        num_attention_heads=num_head,
        num_key_value_heads=num_kv_head,
        head_dim=head_dim,
    )
    hf_cfg.get_text_config = lambda: hf_cfg
    model_runner = SimpleNamespace(
        device="cpu",
        gpu_id=0,
        page_size=1,
        sliding_window_size=None,
        is_draft_worker=False,
        kv_cache_dtype=torch.float16,
        spec_algorithm=SpeculativeAlgorithm.NGRAM,
        model_config=SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            hf_config=hf_cfg,
            head_dim=head_dim,
            v_head_dim=head_dim,
            swa_v_head_dim=head_dim,
            is_encoder_decoder=False,
            linear_attn_registry_result=None,
            get_max_num_attention_heads=lambda: num_head,
            get_num_kv_heads=lambda tp_size, dcp_size=1: num_kv_head // tp_size,
        ),
        req_to_token_pool=SimpleNamespace(
            size=max_bs,
            row_width=max_kv_len,
            req_to_token=torch.zeros((max_bs, max_kv_len), dtype=torch.int32),
        ),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(sub_pool=lambda _n: None),
            start_layer=0,
            get_value_buffer=lambda _i: torch.zeros((1, num_kv_head, head_dim)),
        ),
        token_to_kv_pool_allocator=None,
        runner_ids=SimpleNamespace(
            is_translating=False,
            window_sub_pools=(),
            window_storage=IdSpaceKind.FULL.value,
        ),
        decode_num_tokens_per_req=lambda: 1,
    )
    with get_context().override_server_args(
        device="cpu",
        speculative_algorithm="NGRAM",
        speculative_num_steps=0,
        speculative_num_draft_tokens=1,
        speculative_eagle_topk=1,
        triton_attention_num_kv_splits=8,
        triton_attention_split_tile_size=None,
        enable_deterministic_inference=False,
        chunked_prefill_size=-1,
        disable_cuda_graph=True,
    ):
        backend = TritonAttnBackend(model_runner)
        backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_bs)
    return backend


class TestSingleTokenVerifyDecodeFastPath(CustomTestCase):
    def test_triton_single_token_verify_uses_decode_metadata_and_kernel(self):
        backend = _make_triton_backend()
        self.assertFalse(backend.use_verify_splitkv)

        spec1 = NgramVerifyInput(draft_token_num=1, new_seq_lens=_t([10, 20]))
        spec4 = NgramVerifyInput(draft_token_num=4, new_seq_lens=_t([10, 20]))
        fn = backend._is_single_token_verify
        self.assertTrue(fn(ForwardMode.TARGET_VERIFY, spec1))
        self.assertFalse(fn(ForwardMode.TARGET_VERIFY, spec4))
        self.assertFalse(fn(ForwardMode.EXTEND, spec1))
        for bad in (
            SimpleNamespace(
                spec_input_type=SpecInputType.DFLASH_VERIFY, num_tokens_per_req=1
            ),
            SimpleNamespace(
                spec_input_type=SpecInputType.EAGLE_VERIFY,
                num_tokens_per_req=1,
                ragged_verify_layout=SimpleNamespace(),
            ),
        ):
            self.assertFalse(fn(ForwardMode.TARGET_VERIFY, bad))

        # Eager init_forward_metadata builds decode metadata over seq_lens + 1.
        fills, splits = [], []
        backend._fill_kv_indptr_and_indices = Mock(
            side_effect=lambda _p, bs, sl, _r, kvi: (
                fills.append((bs, sl.tolist(), kvi.numel()))
                or _t([0, 11, 32], torch.int32)
            )
        )
        backend._window_rails = Mock(return_value={})
        backend._set_window_write_ids = Mock()
        backend.get_num_kv_splits = Mock(
            side_effect=lambda _o, lens, _u: splits.append(lens.tolist())
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=_t([10, 20]),
            seq_lens_sum=30,
            req_pool_indices=_t([1, 2]),
            iteration_ids=None,
            spec_info=spec1,
            bidir_blocks=None,
            out_cache_loc=_t([5, 6]),
        )
        backend.init_forward_metadata(fb)
        m = backend.forward_metadata
        self.assertEqual((fills, splits), ([(2, [11, 21], 32)], [[11, 21]]))
        self.assertEqual(fb.seq_lens.tolist(), [10, 20])
        self.assertIsNotNone(m.num_kv_splits)
        self.assertIsNone(m.qo_indptr)
        self.assertIsNone(m.custom_mask)

        fills.clear()
        backend.init_forward_metadata(
            SimpleNamespace(**{**fb.__dict__, "seq_lens_sum": None})
        )
        self.assertEqual(fills, [(2, [11, 21], 2 * 64)])

        # CUDA-graph capture + replay uses decode buffers over seq_lens + 1.
        cg_calls = []
        backend._update_decode_kv_buffers = Mock(
            side_effect=lambda _p, bs, sl, _r: (
                cg_calls.append((bs, sl.tolist())) or (backend.kv_indptr[: bs + 1], sl)
            )
        )
        backend._update_target_verify_buffers = Mock()
        backend._graph_window_rails = Mock(return_value={})
        backend._apply_cuda_graph_metadata(
            plan=None,
            bs=2,
            req_pool_indices=_t([1, 2]),
            seq_lens=_t([10, 20]),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec1,
        )
        self.assertEqual(cg_calls, [(2, [11, 21])])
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

        # forward_extend delegates directly to forward_decode at d == 1.
        backend.forward_metadata = cg_meta
        sentinel = torch.full((2, 64), 3.0)
        backend.forward_decode = Mock(return_value=sentinel)
        q, k, v, layer = (
            torch.zeros((2, 64)),
            torch.zeros((2, 64)),
            torch.zeros((2, 64)),
            SimpleNamespace(),
        )
        self.assertIs(
            backend.forward_extend(q, k, v, layer, fb, save_kv_cache=True), sentinel
        )
        self.assertTrue(backend.forward_decode.call_args.kwargs["save_kv_cache"])
        backend.forward_decode.reset_mock()
        self.assertIs(
            backend.forward_extend(q, None, None, layer, fb, save_kv_cache=True),
            sentinel,
        )
        self.assertFalse(backend.forward_decode.call_args.kwargs["save_kv_cache"])


if __name__ == "__main__":
    unittest.main()
