"""CUDA graph-pool borrowing allocator and lifetime regression tests."""

import contextlib
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import InputLogprobProcessor
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative import dflash_utils, dflash_worker_v2, eagle_utils
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=16, stage="base-b", runner_config="1-gpu-small")


class TestGraphPoolBorrow(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.state = pool.GraphPoolBorrowState()
        # ExitStack rather than enterContext, which is 3.11+.
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(pool.get_resources().override(graph_pool_borrow=self.state))
        # The DFLASH pre-warm reads the PD role, the DP layout and the PP width.
        self.disagg = SimpleNamespace(disaggregation_mode="null")
        stack.enter_context(
            patch.object(dflash_worker_v2, "get_disagg", return_value=self.disagg)
        )
        stack.enter_context(
            get_parallel().override(
                attn_dp_enabled=False, pp_size=1, pp_max_micro_batch_size=None
            )
        )

    def tearDown(self):
        if torch.cuda.is_available():
            pool._teardown_borrow_pool()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def test_mixed_segment_runs_exclude_live_blocks(self):
        """A mixed segment's free runs are borrowable, but a returned run must
        never overlap the live block — overlap would silently corrupt
        graph-owned data instead of raising an OOM."""
        snapshot = [
            {
                "allocated_size": 4096,
                "total_size": 3 * 4096,
                "blocks": [
                    {"state": "inactive", "address": 0x1000, "size": 4096},
                    {"state": "active_allocated", "address": 0x2000, "size": 4096},
                    {"state": "inactive", "address": 0x3000, "size": 4096},
                ],
            }
        ]
        with patch.object(pool.torch.cuda, "memory_snapshot", return_value=snapshot):
            runs = pool.find_free_graph_pool_runs((0, 1))
        self.assertEqual(sorted(runs), [(0x1000, 4096), (0x3000, 4096)])

    def test_free_run_snapshot_lifetime_follows_borrow_state(self):
        runs = [{"blocks": [{"state": "inactive", "address": 0x1000, "size": 8192}]}]
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "is_cuda", return_value=True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=(1, 2)),
            patch.object(
                pool.torch.cuda, "memory_snapshot", side_effect=[runs, [], runs]
            ) as snapshot,
        ):
            self.assertEqual(pool.graph_pool_borrow_largest_run(), 8192)
            self.assertEqual(pool.graph_pool_borrow_largest_run(), 8192)
            snapshot.assert_called_once_with((1, 2), include_traces=False)
            pool._teardown_borrow_pool()
            self.assertEqual(pool.graph_pool_borrow_largest_run(), 0)
            self.assertEqual(snapshot.call_count, 2)
            with pool.get_resources().override(graph_pool_borrow=None):
                self.assertEqual(pool.graph_pool_borrow_largest_run(), 8192)
            self.assertEqual(pool.graph_pool_borrow_largest_run(), 0)
            self.assertEqual(snapshot.call_count, 3)

    def test_borrow_capacity_includes_rounding_and_small_pool_reserve(self):
        for payload, largest_run, expected in (
            (-1, 64 << 20, False),
            (0, 64 << 20, False),
            (1, 0, False),
            (1, 32 << 20, False),
            (1, 34 << 20, True),
            (2 << 20, 34 << 20, True),
            ((2 << 20) + 1, 34 << 20, False),
            ((2 << 20) + 1, 36 << 20, True),
        ):
            with (
                self.subTest(payload=payload, largest_run=largest_run),
                patch.object(
                    pool, "graph_pool_borrow_largest_run", return_value=largest_run
                ),
            ):
                self.assertEqual(pool.graph_pool_borrow_can_fit(payload), expected)

    def test_graph_replay_fails_during_active_pool_borrow(self):
        graph = Mock()
        backend = object.__new__(FullCudaGraphBackend)
        backend._graphs = {"shape": graph}
        backend._outputs = {"shape": None}
        snapshot = [
            {
                "allocated_size": 0,
                "blocks": [{"state": "inactive", "address": 4096, "size": 4096}],
            }
        ]

        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=(1, 2)),
            patch.object(self.state, "stub", MagicMock(cursor_bytes=0, freed_bytes=0)),
            patch.object(self.state, "mem_pool", None),
            patch.object(pool.torch.cuda, "MemPool"),
            patch.object(pool.torch.cuda, "use_mem_pool"),
            patch.object(pool.torch.cuda, "current_stream"),
            patch.object(pool.torch.cuda, "memory_snapshot", return_value=snapshot),
            pool.borrow_graph_pool(user="test"),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "graph pool already has live user"
            ):
                backend.replay("shape", None)

        graph.replay.assert_not_called()

    def test_high_cursor_keeps_reusable_cached_segments(self):
        stub = MagicMock(cursor_bytes=600, freed_bytes=0)
        mem_pool = MagicMock()
        stream = object()

        with (
            patch.object(pool, "graph_pool_borrow_enabled", return_value=True),
            patch.object(self.state, "stub", stub),
            patch.object(self.state, "mem_pool", mem_pool),
            patch.object(self.state, "stream", stream),
            patch.object(self.state, "extents_total", 1000),
            patch.object(pool, "_teardown_borrow_pool") as teardown,
            patch.object(pool.torch, "empty"),
            patch.object(pool.torch.cuda, "use_mem_pool"),
            patch.object(pool.torch.cuda, "current_stream", return_value=stream),
        ):
            with pool.borrow_graph_pool(user="test"):
                pass

        teardown.assert_not_called()

    def test_external_graph_storage_can_disable_borrowing(self):
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "is_cuda", return_value=True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=(1, 2)),
        ):
            self.assertTrue(pool.graph_pool_borrow_enabled())
            pool.disable_graph_pool_borrow("graph storage is externally managed")
            self.assertFalse(pool.graph_pool_borrow_enabled())

    def test_setting_static_runs_retires_previous_borrow_pool(self):
        runs = [(0x1000, 4096), (0x2000, 8192)]

        def reset_static_runs():
            self.state.static_runs = None

        with patch.object(
            pool, "_teardown_borrow_pool", side_effect=reset_static_runs
        ) as teardown:
            pool.set_graph_pool_borrow_runs(runs)

        teardown.assert_called_once_with()
        self.assertEqual(self.state.static_runs, [(0x2000, 8192), (0x1000, 4096)])

    def test_eagle_non_greedy_probabilities_do_not_borrow_graph_pool(self):
        def fake_sampling(**kwargs):
            kwargs["predicts"].fill_(3)
            kwargs["accept_index"].fill_(0)
            kwargs["accept_token_num"].fill_(1)

        verify_input = SimpleNamespace(
            draft_token_num=2,
            draft_token=torch.tensor([1, 2], dtype=torch.int32),
            max_tree_depth=2,
            tree_topk=1,
            retrieve_index=torch.zeros((1, 2), dtype=torch.int32),
            retrieve_next_token=torch.zeros((1, 2), dtype=torch.int32),
            retrieve_next_sibling=torch.zeros((1, 2), dtype=torch.int32),
            draft_probs=None,
        )
        sampling_info = SimpleNamespace(
            step_penalties=None,
            logit_bias=None,
            is_all_greedy=False,
            temperatures=torch.ones((1, 1)),
            need_top_k_sampling=False,
            need_top_p_sampling=False,
            need_min_p_sampling=False,
            sampling_seed=None,
        )
        batch = SimpleNamespace(
            device="cpu",
            seq_lens=torch.tensor([4], dtype=torch.int32),
            sampling_info=sampling_info,
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        logits_output = SimpleNamespace(
            next_token_logits=torch.randn((2, 8)),
            next_token_logits_vocab_shard=None,
        )
        spec_config = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        tp_group = SimpleNamespace(world_size=1)

        with (
            patch.object(pool, "borrow_graph_pool") as borrow_graph_pool,
            patch.object(eagle_utils, "get_spec", return_value=spec_config),
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=False,
            ),
            get_parallel().override(tp_group=tp_group),
            patch.object(
                eagle_utils,
                "tree_speculative_sampling_target_only",
                side_effect=fake_sampling,
            ),
        ):
            predict, accept_lens, accept_index = eagle_utils.eagle_sample(
                verify_input, batch, logits_output
            )

        borrow_graph_pool.assert_not_called()
        self.assertTrue(torch.equal(predict, torch.full_like(predict, 3)))
        self.assertTrue(torch.equal(accept_lens, torch.full_like(accept_lens, 2)))
        self.assertTrue(torch.equal(accept_index, torch.zeros_like(accept_index)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_borrowed_allocations_land_on_free_graph_pool_runs(self):
        """Borrowed blocks span free runs, recycle, and add no reservation."""
        handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        x = torch.zeros(8, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=handle, stream=stream),
        ):
            # Two capture-only transients become disjoint free graph-pool runs.
            transient_a = torch.empty(48 << 20, dtype=torch.uint8, device="cuda")
            transient_b = torch.empty(24 << 20, dtype=torch.uint8, device="cuda")
            y = x + 1
            del transient_a, transient_b
        torch.cuda.synchronize()

        device_id = torch.cuda.current_device()
        borrow_stream = torch.cuda.Stream()
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=handle),
            torch.cuda.stream(borrow_stream),
        ):
            lhs = torch.ones((32, 16), dtype=torch.bfloat16, device="cuda")
            copied_product = torch.empty((32, 32), dtype=torch.float32, device="cuda")
            pool.prewarm_graph_pool_borrow()
            reserved_before = torch.cuda.memory_reserved(device_id)
            runs = pool.find_free_graph_pool_runs(handle)
            self.assertGreaterEqual(len(runs), 2)
            largest_run_bytes = runs[0][1]

            def on_a_run(tensor):
                start = tensor.data_ptr()
                end = start + tensor.nbytes
                return any(
                    address <= start and end <= address + nbytes
                    for address, nbytes in runs
                )

            with pool.borrow_graph_pool(user="test"):
                # Together these exceed the largest run, forcing first-fit to
                # use more than one captured extent.
                a = torch.empty(40 << 20, dtype=torch.uint8, device="cuda")
                b = torch.empty(20 << 20, dtype=torch.uint8, device="cuda")
                self.assertGreater(a.nbytes + b.nbytes, largest_run_bytes)
                self.assertTrue(on_a_run(a) and on_a_run(b))
                self.assertTrue(
                    a.data_ptr() + a.nbytes <= b.data_ptr()
                    or b.data_ptr() + b.nbytes <= a.data_ptr()
                )

                recycled_address = a.data_ptr()
                del a
                c = torch.empty(40 << 20, dtype=torch.uint8, device="cuda")
                self.assertEqual(c.data_ptr(), recycled_address)
                del b, c

            self.assertEqual(self.state.stream, torch.cuda.current_stream())
            with (
                torch.cuda.stream(stream),
                self.assertRaisesRegex(
                    RuntimeError, "stream that created the borrow pool"
                ),
            ):
                with pool.borrow_graph_pool(user="wrong stream"):
                    self.fail("cross-stream borrowing must fail before allocating")
            self.assertIsNone(self.state.active_user)
            with pool.borrow_graph_pool(user="same stream"):
                reused = torch.empty(40 << 20, dtype=torch.uint8, device="cuda")
                self.assertEqual(reused.data_ptr(), recycled_address)
                del reused

                # The first GEMM on this stream must not cache its workspace
                # in borrowed storage, which replay would overwrite.
                product = torch.mm(lhs, lhs.T, out_dtype=torch.float32)
                self.assertTrue(on_a_run(product))
                copied_product.copy_(product)
                del product

            # Captures retire the persistent borrow pool. Its storage aliases
            # existing graph-pool runs, so the reserved footprint is unchanged.
            pool._teardown_borrow_pool()
            self.assertIsNone(self.state.stream)
            with torch.cuda.stream(stream), pool.borrow_graph_pool(user="new pool"):
                self.assertEqual(self.state.stream, stream)
                reused = torch.empty(40 << 20, dtype=torch.uint8, device="cuda")
                self.assertTrue(on_a_run(reused))
                del reused
            pool._teardown_borrow_pool()
            with pool.graph_pool_replay_scope():
                graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(y, torch.ones_like(y)))
            self.assertTrue(
                torch.equal(copied_product, torch.full_like(copied_product, 16))
            )

        self.assertEqual(torch.cuda.memory_reserved(device_id), reserved_before)
        del graph, y

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_input_logprobs_survive_replay_with_growing_chunks(self):
        handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        seed = torch.zeros(8, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=handle, stream=stream),
        ):
            transient = torch.empty(200 << 20, dtype=torch.uint8, device="cuda")
            transient.fill_(7)
            keep = seed + 1
            del transient
        torch.cuda.synchronize()

        processor = InputLogprobProcessor(vocab_size=4096)
        processor.enable_fast_input_logprobs = False
        processor.enable_logprobs_chunk = True
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=handle),
        ):
            # Chunk sizes grow without a teardown in between, so each borrow
            # must still fit after the previous iterations' carves.
            for rows, chunk_size in (
                (6, 4),
                (1500, 1500),
                (2000, 2000),
                (2500, 2500),
                (2600, 2600),
            ):
                with self.subTest(rows=rows, chunk_size=chunk_size):
                    logits = torch.randn(rows, 4096, device="cuda")
                    token_ids = torch.randint(0, 4096, (rows,), device="cuda")
                    split = rows // 2
                    # Exercise tied top-k scores in both sequences explicitly.
                    for row in (0, split):
                        logits[row, :4] = logits[row].max() + 1
                    sample_indices = [split - 1, rows - 1]
                    metadata = SimpleNamespace(
                        sample_indices_cpu=sample_indices,
                        input_logprob_indices_cpu=list(range(rows)),
                        extend_return_top_logprob=True,
                        extend_token_ids_logprob=True,
                        top_logprobs_nums=[2, 3],
                        input_candidate_selectors=None,
                        extend_logprob_pruned_lens_cpu=[split, rows - split],
                        extend_input_logprob_token_ids_gpu=token_ids,
                        token_ids_logprobs=[[0, 7], [4]],
                    )
                    processor.logprobs_chunk_size = chunk_size
                    get_logits = Mock(side_effect=lambda states, *_args, **_kw: states)
                    result, sampled = processor.forward(
                        pruned_states=logits,
                        sample_indices=torch.tensor(sample_indices, device="cuda"),
                        input_logprob_indices=torch.arange(rows, device="cuda"),
                        token_to_seq_idx=[0] * split + [1] * (rows - split),
                        lm_head=None,
                        get_logits_fn=get_logits,
                        logits_metadata=metadata,
                    )
                    self.assertIsNotNone(result.input_copy_done)
                    self.assertTrue(result.token_logprobs.is_pinned())
                    self.assertEqual(
                        [call.args[0].shape[0] for call in get_logits.call_args_list],
                        [min(chunk_size, rows - i) for i in range(0, rows, chunk_size)],
                    )
                    output = LogitsProcessorOutput(next_token_logits=sampled)
                    result.write_input_to(output)
                    with pool.graph_pool_replay_scope():
                        graph.replay()
                    SchedulerBatchResultProcessor.move_logprobs_to_cpu(
                        None,
                        batch=SimpleNamespace(return_logprob=True),
                        logits_output=output,
                    )
                    expected = torch.log_softmax(logits, dim=-1)
                    self.assertEqual(
                        output.input_token_logprobs,
                        tuple(
                            expected[
                                torch.arange(rows, device="cuda"), token_ids
                            ].tolist()
                        ),
                    )
                    self.assertTrue(torch.equal(sampled, logits[sample_indices]))
                    for i, (lo, hi) in enumerate(((0, split), (split, rows))):
                        values = (
                            expected[lo:hi].topk(metadata.top_logprobs_nums[i]).values
                        )
                        self.assertEqual(
                            output.input_top_logprobs_val[i], values.tolist()
                        )
                        # topk(max_k)[:k] and topk(k) may choose different tied
                        # tokens. Check that the returned IDs select the right
                        # scores and never repeat a token within one row.
                        actual_indices = output.input_top_logprobs_idx[i]
                        indices = torch.tensor(actual_indices, device=expected.device)
                        self.assertEqual(
                            expected[lo:hi].gather(1, indices).tolist(), values.tolist()
                        )
                        self.assertTrue(
                            all(len(set(row)) == len(row) for row in actual_indices)
                        )
                        self.assertEqual(
                            output.input_token_ids_logprobs_val[i],
                            expected[lo:hi, metadata.token_ids_logprobs[i]].tolist(),
                        )
                    self.assertIsNone(output.input_logprobs_copy_done)
            pool._teardown_borrow_pool()
        del graph, keep

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_borrow_preserves_planned_chunks(self):
        """Graph capacity controls borrowing without changing LM-head shapes."""
        rows, vocab = 8192, 4096
        states = torch.randint(-2, 3, (rows, 64), device="cuda").to(torch.bfloat16)
        weight = torch.randint(-2, 3, (vocab, 64), device="cuda").to(torch.bfloat16)
        logits = torch.mm(states, weight.T).float()
        expected = torch.log_softmax(logits, dim=-1)
        token_ids = torch.randint(0, vocab, (rows,), device="cuda")
        metadata = SimpleNamespace(
            sample_indices_cpu=[rows - 1],
            input_logprob_indices_cpu=list(range(rows)),
            extend_return_top_logprob=False,
            extend_token_ids_logprob=False,
            top_logprobs_nums=None,
            input_candidate_selectors=None,
            extend_logprob_pruned_lens_cpu=[rows],
            extend_input_logprob_token_ids_gpu=token_ids,
            token_ids_logprobs=None,
        )
        processor = InputLogprobProcessor(vocab_size=vocab)
        processor.enable_fast_input_logprobs = False
        processor.enable_logprobs_chunk = True
        processor.logprobs_chunk_size = rows

        def run_with_pool_run_of(nbytes, disabled, lm_head=None):
            handle = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            seed = torch.zeros(8, device="cuda")
            stream = torch.cuda.Stream()
            with (
                torch.cuda.stream(stream),
                torch.cuda.graph(graph, pool=handle, stream=stream),
            ):
                transient = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
                keep = seed + 1
                del transient
            torch.cuda.synchronize()
            allocations_borrowed = []
            chunk_rows = []
            runs = pool.find_free_graph_pool_runs(handle)

            def get_logits(chunk, *_args, **_kwargs):
                chunk_rows.append(chunk.shape[0])
                projected = torch.mm(chunk, weight.T)
                converted = projected.float()
                allocations_borrowed.extend(
                    any(
                        lo <= tensor.data_ptr()
                        and tensor.data_ptr() + tensor.nbytes <= lo + size
                        for lo, size in runs
                    )
                    for tensor in (projected, converted)
                )
                return converted

            with (
                envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
                patch.object(pool, "get_global_graph_memory_pool", return_value=handle),
                patch.object(
                    self.state, "disabled_reason", "test fallback" if disabled else None
                ),
                patch.object(
                    torch.cuda,
                    "mem_get_info",
                    side_effect=AssertionError(
                        "Chunk sizing must not query heap headroom"
                    ),
                ),
            ):
                # Precarve outside the measurement so the peak covers the forward.
                with pool.borrow_graph_pool(user="warmup"):
                    pass
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_stats()["allocated_bytes.all.current"]
                result, sampled = processor.forward(
                    pruned_states=states,
                    sample_indices=torch.tensor([rows - 1], device="cuda"),
                    input_logprob_indices=torch.arange(rows, device="cuda"),
                    token_to_seq_idx=[0] * rows,
                    lm_head=lm_head,
                    get_logits_fn=get_logits,
                    logits_metadata=metadata,
                )
                torch.cuda.synchronize()
                peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"] - base
                with pool.graph_pool_replay_scope():
                    graph.replay()
                pool._teardown_borrow_pool()
            del graph, keep
            return result, sampled, peak, allocations_borrowed, chunk_rows

        expected_token_logprobs = expected[
            torch.arange(rows, device="cuda"), token_ids
        ].cpu()

        for chunk_size, nbytes, disabled, borrowing in (
            (rows, 512 << 20, False, True),
            (rows, 96 << 20, False, False),
            (rows, 16 << 20, False, False),
            (rows, 512 << 20, True, False),
            (32, 66 << 20, False, True),
            (32, 66 << 20, True, False),
        ):
            with self.subTest(chunk_size=chunk_size, nbytes=nbytes, disabled=disabled):
                processor.logprobs_chunk_size = chunk_size
                result, sampled, peak, borrowed, chunk_rows = run_with_pool_run_of(
                    nbytes, disabled
                )
                self.assertEqual(
                    chunk_rows,
                    [min(chunk_size, rows - i) for i in range(0, rows, chunk_size)],
                )
                self.assertTrue(all(value == borrowing for value in borrowed))
                if borrowing:
                    self.assertLessEqual(
                        peak, 2 * max(chunk_rows) * vocab * 4 + (2 << 20)
                    )
                    self.assertIsNotNone(result.input_copy_done)
                    result.input_copy_done.synchronize()
                    self.assertTrue(result.token_logprobs.is_pinned())
                else:
                    self.assertIsNone(result.input_copy_done)
                    self.assertTrue(result.token_logprobs.is_cuda)
                self.assertTrue(
                    torch.equal(result.token_logprobs.cpu(), expected_token_logprobs)
                )
                self.assertTrue(torch.equal(sampled, logits[-1:]))

        # LoRA has already prepared adapter metadata for each configured pass.
        processor.logprobs_chunk_size = rows // 2
        lm_head = Mock(spec=["set_lm_head_pass", "reset_lm_head_pass"])
        _, _, _, _, chunk_rows = run_with_pool_run_of(96 << 20, False, lm_head)
        self.assertEqual(chunk_rows, [rows // 2, rows // 2])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_borrow_recovers_from_arena_fragmentation(self):
        handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        seed = torch.zeros(8, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=handle, stream=stream),
        ):
            transient = torch.empty(200 << 20, dtype=torch.uint8, device="cuda")
            keep = seed + 1
            del transient
        torch.cuda.synchronize()

        address, run_bytes = pool.find_free_graph_pool_runs(handle)[0]
        self.assertEqual(run_bytes, 200 << 20)
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=handle),
        ):
            # Unseeded 24/32/40 MiB segments strand 192 MiB before the 42 MiB request.
            for rows in (1500, 2000, 2500, 2600):
                with self.subTest(rows=rows), pool.borrow_graph_pool(user="test"):
                    first = torch.empty(
                        (rows, 4096), dtype=torch.float32, device="cuda"
                    )
                    second = torch.empty(
                        (rows, 4096), dtype=torch.float32, device="cuda"
                    )
                    self.assertTrue(
                        all(
                            address <= tensor.data_ptr()
                            and tensor.data_ptr() + tensor.nbytes <= address + run_bytes
                            for tensor in (first, second)
                        )
                    )
                    del first, second
            pool._teardown_borrow_pool()
        del graph, keep

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_replay_raises_when_borrowed_tensor_is_still_referenced(self):
        """Reject borrowed tensors that replay would silently overwrite."""
        handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        seed = torch.zeros(8, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=handle, stream=stream),
        ):
            transient = torch.empty(48 << 20, dtype=torch.uint8, device="cuda")
            keep = seed + 1
            del transient
        torch.cuda.synchronize()

        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=handle),
        ):
            with pool.borrow_graph_pool(user="leaky"):
                leaked = torch.empty(1 << 20, device="cuda")
            with self.assertRaisesRegex(
                RuntimeError,
                f"graph replay: {leaked.nbytes} bytes",
            ):
                with pool.graph_pool_replay_scope():
                    pass

            # A fresh borrow re-arms the replay check after releasing the leak.
            del leaked
            with pool.borrow_graph_pool(user="clean"):
                released = torch.empty(1 << 20, device="cuda")
            del released
            with pool.graph_pool_replay_scope():
                pass
            pool._teardown_borrow_pool()
        del graph, keep

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_static_borrow_runs_serve_without_a_pool_snapshot(self):
        """Fixed extents serve borrows without consulting the shared pool."""
        handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        x = torch.zeros(8, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=handle, stream=stream),
        ):
            transient = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
            y = x + 1
            del transient
        torch.cuda.synchronize()

        runs = pool.find_free_graph_pool_runs(handle)
        self.assertTrue(runs)
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=None),
        ):
            pool.set_graph_pool_borrow_runs(runs)
            self.assertTrue(pool.graph_pool_borrow_enabled())
            with pool.borrow_graph_pool(user="test"):
                borrowed = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
                self.assertTrue(
                    any(
                        address <= borrowed.data_ptr() < address + nbytes
                        for address, nbytes in runs
                    )
                )
                del borrowed
            pool._teardown_borrow_pool()

        del graph, y

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_oversized_borrow_raises_oom_then_regular_allocation_succeeds(self):
        handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        x = torch.zeros(8, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=handle, stream=stream),
        ):
            transient = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
            y = x + 1
            del transient
        torch.cuda.synchronize()

        runs = pool.find_free_graph_pool_runs(handle)
        address, run_bytes = next(run for run in runs if run[1] >= 16 << 20)
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=None),
        ):
            pool.set_graph_pool_borrow_runs([(address, 8 << 20)])
            with self.assertRaises(torch.OutOfMemoryError):
                with pool.borrow_graph_pool(user="undersized-test"):
                    torch.empty(16 << 20, dtype=torch.uint8, device="cuda")

            pool.disable_graph_pool_borrow("undersized test pool")
            regular = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
            self.assertEqual(regular.nbytes, 16 << 20)
            del regular

        self.assertGreaterEqual(run_bytes, 16 << 20)
        del graph, y

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cross_stream_borrow_frees_resolve_before_pointer_reuse(self):
        """Deferred record_stream frees must not collide on the next borrow."""
        handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        x = torch.zeros(8, device="cuda")
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=handle, stream=stream),
        ):
            transient = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
            y = x + 1
            del transient
        torch.cuda.synchronize()

        side = torch.cuda.Stream()
        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=handle),
        ):
            for _ in range(3):
                with pool.borrow_graph_pool(user="test"):
                    borrowed = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
                    # Stream-keyed segments allow side-stream copies, not allocations.
                    sink = torch.empty_like(borrowed)
                    with torch.cuda.stream(side):
                        sink.copy_(borrowed)
                    borrowed.record_stream(side)
                    del borrowed, sink
            # Regression: this used to fail with "Trying to free a pointer not
            # allocated here" after a deferred free was re-issued too early.
            torch.cuda.empty_cache()
            pool._teardown_borrow_pool()

        del graph, y

    def test_dflash_verify_output_buffers_predate_the_borrow_scope(self):
        """The chain verify buffers outlive the step, so creating them inside
        the borrow scope would let the next replay overwrite the accept
        length instead of raising."""
        events = []

        @contextmanager
        def recording_borrow(user):
            events.append(f"borrow:{user}")
            yield
            events.append("release")

        real_buffers = dflash_utils._get_or_create_chain_verify_buffers

        def recording_buffers(**kwargs):
            events.append("buffers")
            return real_buffers(**kwargs)

        def fake_sampling(**kwargs):
            kwargs["predicts"].fill_(3)
            kwargs["accept_index"].fill_(0)
            kwargs["accept_token_num"].fill_(1)

        sampling_info = SimpleNamespace(
            temperatures=torch.ones((1, 1)),
            top_ks=torch.ones(1, dtype=torch.int32),
            top_ps=torch.ones(1),
            need_top_k_sampling=False,
            need_top_p_sampling=False,
            need_min_p_sampling=False,
        )
        with (
            patch.object(dflash_utils, "borrow_graph_pool", recording_borrow),
            patch.object(
                dflash_utils,
                "_get_or_create_chain_verify_buffers",
                recording_buffers,
            ),
            patch.object(dflash_utils, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", True),
            patch.object(
                dflash_utils,
                "tree_speculative_sampling_target_only",
                fake_sampling,
            ),
        ):
            correct_len, bonus = (
                dflash_utils.compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=torch.zeros((1, 2), dtype=torch.int64),
                    next_token_logits=torch.randn((2, 8)),
                    sampling_info=sampling_info,
                    threshold_single=1.0,
                    threshold_acc=1.0,
                )
            )

        self.assertEqual(
            events, ["buffers", "borrow:DFLASH verify probabilities", "release"]
        )
        self.assertTrue(torch.equal(correct_len, torch.ones_like(correct_len)))
        self.assertTrue(torch.equal(bonus, torch.full_like(bonus, 3)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_falls_back_when_the_rehearsal_exhausts_the_pool(self):
        """A rehearsal too large for the pool must retire borrowing and
        re-measure, rather than crash startup or leave KV sizing without the
        headroom it now has to reserve."""
        worker = object.__new__(DFlashWorkerV2)
        worker.block_size = 4
        worker.device = "cuda"
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                max_running_requests=2,
                max_decode_logits_rows=lambda: 8,
                sampling_prewarm_result=None,
            ),
            model_config=SimpleNamespace(vocab_size=32),
        )
        worker.model_runner = worker._target_worker.model_runner

        calls = []

        def rehearse(**kwargs):
            calls.append(pool.graph_pool_borrow_enabled())
            if len(calls) == 2:
                raise torch.OutOfMemoryError("rehearsal too large")
            return torch.zeros(2), torch.zeros(2)

        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=(1, 2)),
            patch.object(
                dflash_worker_v2,
                "compute_dflash_sampling_correct_drafts_and_bonus",
                rehearse,
            ),
        ):
            self.assertTrue(pool.graph_pool_borrow_enabled())
            result = worker.prewarm_sampling()
            self.assertFalse(pool.graph_pool_borrow_enabled())

        # Warm pass outside the pool, borrowed pass that OOMs, retry after the
        # fallback retires borrowing.
        self.assertEqual(calls, [False, True, False])
        # 2 rows x 4 draft tokens x 32 vocab x 4 bytes.
        self.assertEqual(result.sampling_input_bytes, 2 * 4 * 32 * 4)
        self.assertGreaterEqual(
            result.sampling_headroom_bytes, result.sampling_input_bytes
        )
        self.assertIs(worker.model_runner.sampling_prewarm_result, result)

    def _dflash_prewarm_worker(self, **runner_fields):
        # Decode graphs up to the fixture's batch of 2, padded: every batch replays.
        runner_fields.setdefault(
            "decode_cuda_graph_runner",
            SimpleNamespace(disable_padding=False, capture_bs=[2]),
        )
        worker = object.__new__(DFlashWorkerV2)
        worker.block_size = 4
        worker.device = "cuda"
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                max_running_requests=2,
                max_decode_logits_rows=lambda: 8,
                sampling_prewarm_result=None,
                mem_fraction_static=0.93,
                **runner_fields,
            ),
            model_config=SimpleNamespace(vocab_size=32),
        )
        worker.model_runner = worker._target_worker.model_runner
        return worker

    def _rehearse_logits(self, worker):
        """Run the pre-warm; return the logits each pass got, with their sum
        at the time, and the result."""
        seen = []

        def rehearse(*, next_token_logits, **kwargs):
            seen.append((next_token_logits, float(next_token_logits.abs().sum())))
            return torch.zeros(2), torch.zeros(2)

        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False),
            patch.object(
                dflash_worker_v2,
                "compute_dflash_sampling_correct_drafts_and_bonus",
                rehearse,
            ),
        ):
            result = worker.prewarm_sampling()
        return seen, result

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_rehearses_on_the_shared_logits_buffer(self):
        """Serving writes verify logits into the graph runners' persistent
        buffer, so the rehearsal must use it too: a fresh matrix would make
        startup demand one full-vocab temporary more than serving ever needs."""
        shared = GraphSharedOutput(device=torch.device("cuda"), max_rows=8)
        buffer = shared.get_logits_buffer(32, rows=8)
        buffer.fill_(7.0)
        worker = self._dflash_prewarm_worker(graph_shared_output=shared)

        seen, result = self._rehearse_logits(worker)

        self.assertEqual(len(seen), 2)
        for logits, total in seen:
            self.assertEqual(logits.data_ptr(), buffer.data_ptr())
            self.assertEqual(tuple(logits.shape), (2 * 4, 32))
            # Zeroed before the sampler saw it: capture leftovers never leak in.
            self.assertEqual(total, 0.0)
        # The logits are already resident: nothing extra for KV sizing to hold back.
        self.assertEqual(result.sampling_input_bytes, 0)
        self.assertIs(worker.model_runner.sampling_prewarm_result, result)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_keeps_a_fresh_matrix_for_a_deferred_tp_gather(self):
        """A deferred TP gather samples from a newly gathered matrix, not the
        buffer, so the rehearsal must allocate one and reserve its bytes."""
        shared = GraphSharedOutput(device=torch.device("cuda"), max_rows=8)
        buffer = shared.get_logits_buffer(32, rows=8)
        worker = self._dflash_prewarm_worker(graph_shared_output=shared)
        # What capture recorded: a target-verify forward returned a vocab shard.
        worker._target_logits_processor = SimpleNamespace(verify_gather_deferred=True)

        seen, result = self._rehearse_logits(worker)

        self.assertEqual(len(seen), 2)
        for logits, _ in seen:
            self.assertNotEqual(logits.data_ptr(), buffer.data_ptr())
        # 2 rows x 4 draft tokens x 32 vocab x 4 bytes.
        self.assertEqual(result.sampling_input_bytes, 2 * 4 * 32 * 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_uses_the_buffer_when_capture_gathered_in_full(self):
        """TP with a softcap and a BF16 LM-head output gathers in full and writes
        the shared buffer (the fused softcap gather needs FP32 logits): a fresh
        matrix would demand one more than serving does, so the buffer is used."""
        shared = GraphSharedOutput(device=torch.device("cuda"), max_rows=8)
        buffer = shared.get_logits_buffer(32, rows=8)
        worker = self._dflash_prewarm_worker(graph_shared_output=shared)
        worker._target_logits_processor = SimpleNamespace(
            defer_verify_gather=True,
            do_tensor_parallel_all_gather=True,
            use_attn_tp_group=False,
            do_tensor_parallel_all_gather_dp_attn=False,
            final_logit_softcapping=30.0,
            defer_plain_gather=False,
            verify_gather_deferred=False,
        )

        seen, result = self._rehearse_logits(worker)

        for logits, _ in seen:
            self.assertEqual(logits.data_ptr(), buffer.data_ptr())
        self.assertEqual(result.sampling_input_bytes, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_reserves_the_compact_round_s_strided_matrix(self):
        """A shortened compact round scatters the verify logits into a new
        (rows, vocab) matrix after replay, so the rehearsal keeps one."""
        shared = GraphSharedOutput(device=torch.device("cuda"), max_rows=8)
        buffer = shared.get_logits_buffer(32, rows=8)
        worker = self._dflash_prewarm_worker(graph_shared_output=shared)

        with patch.object(
            dflash_worker_v2,
            "read_ragged_verify_mode",
            return_value=dflash_worker_v2.RaggedVerifyMode.COMPACT,
        ):
            seen, result = self._rehearse_logits(worker)

        for logits, _ in seen:
            self.assertNotEqual(logits.data_ptr(), buffer.data_ptr())
        self.assertEqual(result.sampling_input_bytes, 2 * 4 * 32 * 4)

    def _on_buffer(self, seen, buffer):
        return [logits.data_ptr() == buffer.data_ptr() for logits, _ in seen]

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_rehearses_a_batch_that_verifies_eagerly(self):
        """Without graph padding, a batch size that was not captured verifies
        eagerly and makes its own logits matrix: that round is rehearsed for
        real, on a matrix of its own, beside the graph batch on the buffer."""
        cases = [
            # (decode graph runner, eager batch rehearsed)
            (SimpleNamespace(disable_padding=True, capture_bs=[1, 2]), 0),
            (SimpleNamespace(disable_padding=True, capture_bs=[1]), 2),
            (SimpleNamespace(disable_padding=True, capture_bs=[2]), 1),
            # Padded: only batches past the largest graph.
            (SimpleNamespace(disable_padding=False, capture_bs=[1]), 2),
            (SimpleNamespace(disable_padding=False, capture_bs=[2]), 0),
            # No decode graph captured: every batch verifies eagerly.
            (None, 2),
        ]
        for runner, eager_bs in cases:
            with self.subTest(runner=runner):
                shared = GraphSharedOutput(device=torch.device("cuda"), max_rows=8)
                buffer = shared.get_logits_buffer(32, rows=8)
                worker = self._dflash_prewarm_worker(
                    graph_shared_output=shared, decode_cuda_graph_runner=runner
                )

                seen, result = self._rehearse_logits(worker)

                # The warm-up is on the buffer at the graph batch; then one
                # measured pass per round.
                shapes = [tuple(logits.shape) for logits, _ in seen]
                if eager_bs == 0:
                    self.assertEqual(self._on_buffer(seen, buffer), [True, True])
                elif eager_bs == 2:  # the full batch itself runs eagerly
                    self.assertEqual(self._on_buffer(seen, buffer), [True, False])
                    self.assertEqual(shapes, [(8, 32)] * 2)
                else:
                    self.assertEqual(self._on_buffer(seen, buffer), [True, True, False])
                    self.assertEqual(shapes[2], (eager_bs * 4, 32))
                # eager batch x 4 draft tokens x 32 vocab x 4 bytes.
                self.assertEqual(result.sampling_input_bytes, eager_bs * 4 * 32 * 4)
                self.assertGreaterEqual(
                    result.sampling_headroom_bytes, result.sampling_input_bytes
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_fails_at_startup_when_the_eager_batch_does_not_fit(self):
        """The eager round is allocated for real, so with the KV cache already
        sized one that does not fit is a start-up error naming its shape, not
        an OOM under traffic."""
        shared = GraphSharedOutput(device=torch.device("cuda"), max_rows=8)
        shared.get_logits_buffer(32, rows=8)
        worker = self._dflash_prewarm_worker(
            graph_shared_output=shared,
            decode_cuda_graph_runner=SimpleNamespace(
                disable_padding=True, capture_bs=[2]
            ),
        )
        calls = []

        def rehearse(**kwargs):
            calls.append(None)
            if len(calls) == 3:  # the eager round's pass
                raise torch.OutOfMemoryError("CUDA out of memory")
            return torch.zeros(2), torch.zeros(2)

        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False),
            patch.object(
                dflash_worker_v2,
                "compute_dflash_sampling_correct_drafts_and_bonus",
                rehearse,
            ),
        ):
            with self.assertRaisesRegex(
                torch.OutOfMemoryError,
                r"1x4x32 verify probabilities of a round that makes a logits "
                r"matrix of its own",
            ):
                worker.prewarm_sampling()
        self.assertEqual(len(calls), 3)
        self.assertIsNone(worker.model_runner.sampling_prewarm_result)

    def _past_the_graph_worker(self, **runner_fields):
        """Decode graphs up to 2 requests (8 logits rows), 4 running slots."""
        shared = GraphSharedOutput(device=torch.device("cuda"), max_rows=8)
        buffer = shared.get_logits_buffer(32, rows=8)
        worker = self._dflash_prewarm_worker(
            graph_shared_output=shared, **runner_fields
        )
        worker.model_runner.max_running_requests = 4
        worker.model_runner.max_decode_logits_rows = lambda: 8
        return worker, buffer

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_rehearses_a_batch_past_the_largest_graph(self):
        """With more running slots than the largest decode graph, a batch up to
        the running limit still verifies, eagerly, on a matrix of its own. It
        is measured with the configured borrowing; the unborrowed warm-up stays
        at the graph batch, so startup does not demand from the regular
        allocator what the graph pool lends in serving."""
        worker, buffer = self._past_the_graph_worker()
        borrowing = []

        def rehearse(*, next_token_logits, **kwargs):
            borrowing.append(
                (tuple(next_token_logits.shape), pool.graph_pool_borrow_enabled())
            )
            return torch.zeros(2), torch.zeros(2)

        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
            patch.object(pool, "get_global_graph_memory_pool", return_value=(1, 2)),
            patch.object(
                dflash_worker_v2,
                "compute_dflash_sampling_correct_drafts_and_bonus",
                rehearse,
            ),
        ):
            result = worker.prewarm_sampling()

        # Warm-up: 2 requests, unborrowed. The 4-request round: borrowing.
        self.assertEqual(borrowing, [((8, 32), False), ((16, 32), True)])
        # 4 requests x 4 draft tokens x 32 vocab x 4 bytes.
        self.assertEqual(result.sampling_input_bytes, 4 * 4 * 32 * 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_rehearses_the_running_limit_under_dp_attention(self):
        """The running limit is per DP worker already, and a rank's batch past
        the largest graph verifies eagerly like any other: same rehearsal."""
        worker, _ = self._past_the_graph_worker()

        with get_parallel().override(attn_dp_enabled=True):
            seen, result = self._rehearse_logits(worker)

        self.assertEqual(
            [tuple(logits.shape) for logits, _ in seen], [(8, 32), (16, 32)]
        )
        self.assertEqual(result.sampling_input_bytes, 4 * 4 * 32 * 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_stops_at_the_scheduler_s_admission_cap(self):
        """Admission stops at the micro-batch (the running limit split over the
        PP stages unless set, and applied without pipeline parallelism too), so
        a batch past the largest graph that the cap rules out is not rehearsed."""
        cases = [
            # (pp_size, pp_max_micro_batch_size, eager batch rehearsed)
            (1, None, 4),  # the running limit itself
            (1, 2, 0),  # capped at the graph batch without any pipeline
            (1, 3, 3),
            (2, None, 0),  # 4 running slots over 2 stages: batches of 2
            (2, 3, 3),
        ]
        for pp_size, micro_batch, eager_bs in cases:
            with self.subTest(pp_size=pp_size, micro_batch=micro_batch):
                worker, buffer = self._past_the_graph_worker()

                with get_parallel().override(
                    pp_size=pp_size, pp_max_micro_batch_size=micro_batch
                ):
                    seen, result = self._rehearse_logits(worker)

                self.assertEqual(self._on_buffer(seen, buffer), [True, eager_bs == 0])
                self.assertEqual(result.sampling_input_bytes, eager_bs * 4 * 32 * 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_ignores_the_admission_cap_on_a_decode_server(self):
        """A PD decode server admits prebuilt batches up to the running limit
        (_get_new_prebuilt_batch), not the micro-batch: a cap that would stop
        the rehearsal at the graph batch does not apply there."""
        self.disagg.disaggregation_mode = "decode"
        worker, buffer = self._past_the_graph_worker()

        with get_parallel().override(pp_size=1, pp_max_micro_batch_size=2):
            seen, result = self._rehearse_logits(worker)

        self.assertEqual(self._on_buffer(seen, buffer), [True, False])
        self.assertEqual(tuple(seen[1][0].shape), (16, 32))
        self.assertEqual(result.sampling_input_bytes, 4 * 4 * 32 * 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_stops_at_what_the_kv_pool_holds(self):
        """Each request of a verify round holds its decode reserve in the KV
        pool, and the scheduler retracts the rest first: a batch the sized pool
        cannot hold is not rehearsed. Before the pool is sized (post-capture
        sizing) there is no such bound yet."""
        cases = [
            # (KV tokens, post-capture sizing pending, eager batch rehearsed)
            (16, False, 0),  # 16 tokens / 8 reserved a request: batches of 2
            (24, False, 3),
            (1 << 20, False, 4),
            (16, True, 4),
        ]
        for kv_tokens, post_capture, eager_bs in cases:
            with self.subTest(kv_tokens=kv_tokens, post_capture=post_capture):
                worker, buffer = self._past_the_graph_worker(
                    max_total_num_tokens=kv_tokens,
                    token_to_kv_pool=SimpleNamespace(post_capture_active=post_capture),
                )

                with patch.object(
                    dflash_worker_v2, "get_alloc_reserve_per_decode", return_value=8
                ):
                    seen, result = self._rehearse_logits(worker)

                self.assertEqual(self._on_buffer(seen, buffer), [True, eager_bs == 0])
                self.assertEqual(result.sampling_input_bytes, eager_bs * 4 * 32 * 4)

    def test_dflash_prewarm_skips_the_verify_rehearsal_on_a_prefill_server(self):
        """A PD prefill server serves no verify round and captures no
        target-verify graph: rehearsing one would demand a logits matrix at
        startup for a round that never runs."""
        self.disagg.disaggregation_mode = "prefill"
        plain = object()  # what the runner's own pre-warm returns
        worker = self._dflash_prewarm_worker(
            graph_shared_output=object(),
            decode_cuda_graph_runner=None,
            prewarm_sampling=lambda: plain,
        )

        def rehearse(**kwargs):
            raise AssertionError("verify sampling rehearsed on a prefill server")

        with (
            patch.object(dflash_worker_v2, "is_cuda", return_value=True),
            patch.object(
                dflash_worker_v2,
                "is_dflash_sampling_verify_available",
                return_value=True,
            ),
            patch.object(
                dflash_worker_v2,
                "compute_dflash_sampling_correct_drafts_and_bonus",
                rehearse,
            ),
        ):
            self.assertIs(worker.prewarm_sampling(), plain)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_oom_names_the_fix(self):
        """A rehearsal OOM with nothing left to fall back to must say what it
        needed and what to change, not surface raw."""
        cases = [
            # (borrowing, failing call): the warm-up and the measured pass
            # without borrowing, and the retry after the borrowing fallback.
            (False, 1),
            (False, 2),
            (True, 3),
        ]
        for borrowing, failing_call in cases:
            with self.subTest(borrowing=borrowing, failing_call=failing_call):
                self.state.disabled_reason = None
                worker = self._dflash_prewarm_worker()
                original = torch.OutOfMemoryError("CUDA out of memory")
                calls = []

                def rehearse(**kwargs):
                    calls.append(None)
                    if len(calls) == failing_call or (borrowing and len(calls) == 2):
                        raise original
                    return torch.zeros(2), torch.zeros(2)

                with (
                    envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(borrowing),
                    patch.object(
                        pool, "get_global_graph_memory_pool", return_value=(1, 2)
                    ),
                    patch.object(
                        dflash_worker_v2,
                        "compute_dflash_sampling_correct_drafts_and_bonus",
                        rehearse,
                    ),
                ):
                    with self.assertRaisesRegex(
                        torch.OutOfMemoryError,
                        r"2x4x32.*GiB was free.*cached by PyTorch.*"
                        r"--mem-fraction-static=0\.93.*--max-running-requests.*"
                        r"SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=1",
                    ) as raised:
                        worker.prewarm_sampling()
                self.assertIs(raised.exception.__cause__, original)
                self.assertEqual(len(calls), failing_call)
                self.assertIsNone(worker.model_runner.sampling_prewarm_result)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dflash_prewarm_oom_under_post_capture_sizing_says_so(self):
        """With post-capture sizing the KV cache is not allocated yet, so the
        message must not blame it or suggest the flag that is already on."""
        worker = self._dflash_prewarm_worker(
            token_to_kv_pool=SimpleNamespace(post_capture_active=True)
        )

        def rehearse(**kwargs):
            raise torch.OutOfMemoryError("CUDA out of memory")

        with (
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False),
            patch.object(
                dflash_worker_v2,
                "compute_dflash_sampling_correct_drafts_and_bonus",
                rehearse,
            ),
        ):
            with self.assertRaisesRegex(
                torch.OutOfMemoryError, r"Post-capture KV sizing is on"
            ) as raised:
                worker.prewarm_sampling()
        self.assertNotIn("SGLANG_ENABLE_POST_CAPTURE_KV_SIZING", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
