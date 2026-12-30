"""Exercise the canary on attention's own physical rows, including graph refills."""

import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    ForwardChecks,
    VerifyOrWriteContext,
    launch_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.verify_ref import (
    launch_canary_verify_kernel_torch_reference,
)
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.kv_canary.runner.kernel_launcher import invoke_plan
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.kv_canary._canary_helpers import (
    FakeViolationLog,
    make_canary_buf,
    stamp_clean_chain,
    write_slot_fields,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def ids(data):
    return torch.tensor(data, device="cuda", dtype=torch.int64)


def workspace(prefix, *, query=1):
    n = len(prefix)
    work = ForwardWorkspace.allocate(
        num_bands=1,
        verify_capacity=64,
        write_req_capacity=n,
        write_entry_capacity=n * query,
        device=torch.device("cuda"),
    )
    work.req_pool_indices.copy_(ids(list(range(1, n + 1))))
    work.prefix_lens.copy_(ids(prefix))
    work.extend_seq_lens.fill_(query)
    return work


def bind(work, rows, writes, window=0):
    checks = work.checks(0, rows, first_slot=4)
    invoke_plan(
        plan_input=PlanInput(
            req_pool_indices=work.req_pool_indices,
            prefix_lens=work.prefix_lens,
            extend_seq_lens=work.extend_seq_lens,
            input_ids=work.saved_inputs[0],
            positions=work.saved_inputs[1],
            out_cache_loc=writes,
        ),
        verify_plan=checks,
        write_plan=work.write_plans[0],
        write_rows=work.write_rows[0],
        num_label_rows=32,
        table_shape=(8, 32),
        swa_window_size=window,
    )
    return checks


class TestAttentionRows(CustomTestCase):
    def test_bad_metadata_suppresses_writes_and_reports_a_distinct_status(self):
        work = workspace([1, 1])
        rows = PhysicalRows.packed(ids([4, 5]), ids([0, 1, 2]))
        writes = ids([6, 7])
        for req, prefix, extend in (
            (-1, 1, 1),
            (8, 1, 1),
            (1, -1, 1),
            (1, 33, 1),
            (1, 1, -1),
            (1, 1, 3),
            (1, 1, 2),
        ):
            with self.subTest(req=req, prefix=prefix, extend=extend):
                work.req_pool_indices[0] = req
                work.prefix_lens[0] = prefix
                work.extend_seq_lens[0] = extend
                checks = bind(work, rows, writes)
                self.assertEqual(checks.enable.item(), -1)
                self.assertEqual(checks.verify_num_valid.item(), 0)
                self.assertEqual(work.write_plans[0].write_offsets.tolist(), [0, 0, 0])
        # Padding ignores stale lengths. A clean launch must reset the status.
        work.req_pool_indices[0] = 0
        work.prefix_lens[0] = -1
        work.extend_seq_lens[0] = 99
        self.assertEqual(bind(work, rows, writes).enable.item(), 1)
        self.assertEqual(work.write_plans[0].write_offsets.tolist(), [0, 0, 1])

    def test_seeds_and_stores_follow_actual_ids_on_replay(self):
        work = workspace([4, 2])
        packed, ptr, writes = ids([4, 5, 6, 7, 10, 11]), ids([0, 4, 6]), ids([8, 12])
        rows = PhysicalRows.packed(packed, ptr)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            bind(work, rows, writes)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            bind(work, rows, writes)
        for data, boundaries, dst, seeds, stored in [
            ([4, 5, 6, 7, 10, 11], [0, 4, 6], [8, 12], [7, 11], [8, 12]),
            ([8, 9, 10, 11, 4, 5], [0, 4, 6], [12, 6], [11, 5], [12, 6]),
            ([4, 5, 6, 3, 10, 32], [0, 4, 6], [1, 32], [-2, -2], [-2, -2]),
            ([4, 5, 6, 7, 10, 11], [0, 3, 7], [8, 12], [-2, -2], [8, 12]),
            ([4, 5, 6, 7, 10, 11], [-1, 4, 6], [8, 12], [-2, 11], [8, 12]),
        ]:
            packed.copy_(ids(data))
            ptr.copy_(ids(boundaries))
            writes.copy_(ids(dst))
            graph.replay()
            self.assertEqual(
                work.write_plans[0].write_seed_slot_indices.tolist(), seeds
            )
            self.assertEqual(work.write_rows[0].tolist(), stored)

    def test_flashinfer_window_replay_uses_live_packed_length(self):
        from sglang.srt.layers.attention.flashinfer_backend import (
            DecodeMetadata,
            FlashInferAttnBackend,
            PrefillMetadata,
            WrapperDispatch,
        )

        packed, ptr = ids([4] * 10).int(), ids([0, 0]).int()
        wrapper = NS(_paged_kv_indices_buf=packed, _paged_kv_indptr_buf=ptr)
        wrappers = [wrapper, None]
        for meta, query, tail in [
            (DecodeMetadata(wrappers), 1, 1),
            (PrefillMetadata(wrappers, False, False), 2, 2),
            (PrefillMetadata(wrappers, True, False), 2, 0),
        ]:
            with self.subTest(mode=type(meta).__name__, tail=tail):
                work = workspace([1], query=query)
                writes = meta.swa_out_cache_loc = ids([20, 21])[:query]
                rows = FlashInferAttnBackend.physical_rows(
                    NS(
                        forward_metadata=meta,
                        dispatch_reason=WrapperDispatch.SLIDING_WINDOW,
                    ),
                    None,
                    sub_pool="swa",
                )
                ptr[1] = 1 + tail
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    bind(work, rows, writes, 3)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    plan = bind(work, rows, writes, 3)
                work.prefix_lens.fill_(7)
                for retained in (3, 4, 2):
                    # Positions 4..6 are required. Extra leading keys are fine,
                    # but the current queries cannot replace a missing key.
                    ptr[1] = retained + tail
                    packed[:retained] = ids([9, 10, 11, 12])[-retained:]
                    packed[retained : retained + tail] = writes[:tail]
                    graph.replay()
                    seed = work.write_plans[0].write_seed_slot_indices.item()
                    self.assertEqual(seed, 12 if retained >= 3 else -2)
                    if retained >= 3:
                        self.assertEqual(
                            plan.row_layout[0, 2:4].tolist(), [retained - 3, 4]
                        )

    def test_selected_content_and_logical_positions(self):
        # The first four tokens are on page 1. The next four are on page 3.
        slots = [4, 5, 6, 7, 12, 13, 14, 15]
        tokens = list(range(201, 209))
        work = workspace([8])
        for rows, window, count in [
            (PhysicalRows.table(ids([[1, 3]]).int(), 4), 0, 8),
            (PhysicalRows.table(ids([[1, 3]]), 4, ids([16])), 5, 5),
            (
                PhysicalRows.packed(
                    ids([13, 14, 15]),
                    ids([0, 3]),
                    origin="prefix_end",
                    stores=ids([16]),
                ),
                3,
                3,
            ),
            (
                PhysicalRows.packed(
                    ids([4, 13, 14, 15, 16]),
                    ids([0, 5]),
                    sink_tokens=1,
                    suffix_tokens=3,
                ),
                0,
                4,
            ),
            (
                PhysicalRows.packed(
                    ids([13, 14, 15, 16]), ids([0, 4]), suffix_tokens=3
                ),
                0,
                3,
            ),
        ]:
            plan = bind(work, rows, ids([16]), window)
            plan = replace(
                plan, verify_expected_tokens=ids(tokens), history_offsets=ids([0, 8])
            )
            for launch in [
                launch_canary_verify_kernel,
                launch_canary_verify_kernel_torch_reference,
            ]:
                buf = make_canary_buf(num_slots=32, device=rows.ids.device)
                stamp_clean_chain(
                    cuda_buf=buf,
                    ref_buf=buf.clone(),
                    slot_indices=slots,
                    tokens=tokens,
                    positions=list(range(8)),
                )
                log = FakeViolationLog.allocate(device=rows.ids.device)
                context = VerifyOrWriteContext(
                    canary_buf=buf,
                    kernel_kind=CanaryLaunchTag.HEAD_FULL,
                    violation_ring=log.ring,
                    violation_write_index=log.write_index,
                    slot_run_counter=log.slot_run_counter,
                    kernel_run_counter=log.kernel_run_counter,
                    enable_chain_position_assert=log.enable_chain_position_assert,
                    real_kv_sources=(),
                    real_kv_hash_mode=consts.RealKvHashMode.NONE,
                )
                launch(context=context, plan=plan, check_verify_expected_token=True)
                self.assertEqual(log.write_index.item(), 0)
                self.assertEqual(log.slot_run_counter.item(), count)
                # Lose the prev hash of a selected token after the gap.
                buf.view(torch.int64)[14, consts.CANARY_FIELD_PREV_HASH].bitwise_xor_(1)
                launch(context=context, plan=plan, check_verify_expected_token=True)
                self.assertGreater(log.write_index.item(), 0)
                failures = log.ring[: log.write_index.item()]
                self.assertIn(6, failures[:, consts.VIOLATION_FIELD_POSITION].tolist())
                self.assertIn(
                    int(consts.FailReason.VERIFY_CHAIN_HASH_MISMATCH),
                    failures[:, consts.VIOLATION_FIELD_FAIL_REASON_BITS].tolist(),
                )

    def test_padded_page_table_and_partial_final_page(self):
        work = workspace([5, 7, 0])
        blocks = ids([[2, 3, 99], [1, 5, 99]])[:, :2].int()
        work.req_pool_indices[2] = 0
        plan = bind(work, PhysicalRows.table(blocks, 4), ids([13, 23]))
        self.assertEqual(plan.verify_slot_indices.data_ptr(), blocks.data_ptr())
        self.assertEqual(plan.offsets.tolist(), [0, 5, 12, 12])
        self.assertEqual(
            work.write_plans[0].write_seed_slot_indices.tolist(), [12, 22, -1]
        )
        blocks[0, 1] = 0
        blocks[1, 1] = 2**31 - 1
        bind(work, PhysicalRows.table(blocks, 4), ids([13, 23]))
        self.assertEqual(
            work.write_plans[0].write_seed_slot_indices.tolist(), [-2, -2, -1]
        )

    def test_native_storage_at_the_last_reader(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend

        full = ids([[1, 2]])
        blocks = ids([[3, 2]])
        packed = ids([14, 15, 8, 9, 10, 0, 0, 0])
        ptr = ids([0, 5])
        stores = ids([11])
        wrapper = NS(_paged_kv_indices_buf=packed, _paged_kv_indptr_buf=ptr)
        rail = NS(
            kv_indices=packed, kv_indptr=ptr, kv_offsets=ids([2]), out_cache_loc=stores
        )
        meta = NS(
            page_table=full,
            swa_page_table=blocks,
            swa_out_cache_loc=stores,
            prefill_wrappers=[wrapper, None],
            use_ragged=True,
            windows={"swa": rail},
        )
        from sglang.srt.layers.attention.flashinfer_backend import WrapperDispatch

        backend = NS(
            forward_metadata=meta,
            page_size=4,
            runner_ids=NS(window_storage="swa"),
            dispatch_reason=WrapperDispatch.SLIDING_WINDOW,
        )
        work = workspace([7])
        writes = ids([5])
        for cls in (
            FlashInferAttnBackend,
            TritonAttnBackend,
            FlashAttentionBackend,
            TRTLLMHAAttnBackend,
        ):
            with self.subTest(backend=cls.__name__):
                rows = cls.physical_rows(backend, None, sub_pool="swa")
                if cls in (FlashInferAttnBackend, TritonAttnBackend):
                    self.assertEqual(rows.indptr.data_ptr(), ptr.data_ptr())
                    expected = packed
                else:
                    expected = blocks
                    self.assertEqual(
                        cls.physical_rows(backend, None).ids.data_ptr(),
                        full.data_ptr(),
                    )
                self.assertEqual(rows.ids.data_ptr(), expected.data_ptr())
                self.assertEqual(rows.stores.data_ptr(), stores.data_ptr())
                result = bind(work, rows, writes, 5)
                self.assertEqual(work.write_plans[0].write_seed_slot_indices.item(), 10)
                self.assertEqual(work.write_rows[0].item(), 11)
                self.assertEqual(result.rows.ids.data_ptr(), expected.data_ptr())
                stores[0] = 6
                self.assertEqual(work.write_rows[0].item(), 11)
                bind(work, rows, writes, 5)
                self.assertEqual(work.write_rows[0].item(), 6)
                stores[0] = 11
                with self.assertRaisesRegex(ValueError, "window write slice"):
                    bind(work, replace(rows, stores=None), writes, 5)

        # Without prepared SWA IDs, FlashAttention must not fall back to FULL.
        meta.swa_page_table = None
        self.assertIsNone(
            FlashAttentionBackend.physical_rows(backend, None, sub_pool="swa")
        )
        backend.forward_metadata = None
        self.assertIsNone(
            FlashAttentionBackend.physical_rows(backend, None, sub_pool="swa")
        )

    def test_draft_clipping_graph_refills_beyond_the_capture_length(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.triton_backend import (
            TritonMultiStepDraftBackend,
        )

        table = torch.arange(32, dtype=torch.int32, device="cuda").view(2, 16)
        req = torch.tensor([1], dtype=torch.int32, device="cuda")
        source = SimpleNamespace(
            ids=table, row_ids=req, row_stride=16, entry_page_size=1, v2p=None
        )
        step = SimpleNamespace()
        backend = SimpleNamespace(
            cuda_graph_kv_indices=torch.zeros(
                (2, 16), device="cuda", dtype=torch.int64
            ),
            cuda_graph_window_kv_indices=None,
            topk=1,
            speculative_num_steps=2,
            page_size=1,
            draft_window_size=3,
            draft_sink_size=1,
            runner_ids=SimpleNamespace(read_source=lambda *a, **kw: source),
            attn_backends=[step],
            window_rail=False,
            kv_indptr=torch.zeros((2, 2), device="cuda", dtype=torch.int32),
        )
        batch = SimpleNamespace(
            batch_size=1,
            seq_lens_sum=1,
            iteration_ids=None,
            req_pool_indices=req,
            seq_lens=req.clone(),
            positions=req.clone(),
            spec_info=SimpleNamespace(),
        )
        captured = []

        def capture(i, fb):
            captured.append(
                PhysicalRows.packed(
                    fb.spec_info.kv_indices,
                    fb.spec_info.kv_indptr,
                    sink_tokens=1,
                    suffix_tokens=3,
                )
            )

        TritonMultiStepDraftBackend.common_template(backend, batch, None, capture)
        # The native kernel uses positions for cumulative offsets and
        # seq_lens for the selected token IDs. Refresh both graph inputs.
        batch.seq_lens.fill_(9)
        batch.positions.fill_(9)
        batch.seq_lens_sum = 9
        TritonMultiStepDraftBackend.common_template(backend, batch, None, None)
        projection = captured[0]
        self.assertEqual(projection.indptr.tolist(), [0, 5])
        self.assertEqual(projection.ids[:5].tolist(), [16, 22, 23, 24, 25])
        self.assertEqual(
            projection.ids.data_ptr(), backend.cuda_graph_kv_indices[0].data_ptr()
        )
        work = workspace([9])
        checks = bind(work, projection, ids([25]))
        self.assertEqual(checks.offsets.tolist(), [0, 4])
        self.assertEqual(work.write_plans[0].write_seed_slot_indices.item(), 24)
        # A later step includes the previous draft write in the cached suffix.
        work.prefix_lens.fill_(10)
        checks = bind(work, replace(projection, suffix_tokens=4), ids([26]))
        self.assertEqual(checks.offsets.tolist(), [0, 5])
        self.assertEqual(work.write_plans[0].write_seed_slot_indices.item(), 25)

    def test_verify_ref_filters_invalid_slots_and_clamps_history_bounds(self):
        """Reference verify matches CUDA on out-of-range slots/predecessors with
        real KV sources and on out-of-bounds compact history slices."""
        from sglang.kernels.ops.kv_canary.verify import RealKvSource, VerifyPlan

        num_slots = 8
        buf = make_canary_buf(num_slots=num_slots, device="cpu")
        kv = torch.zeros((num_slots, 16), dtype=torch.uint8)
        source = RealKvSource(
            tensor=kv, page_size=1, token_stride_bytes=16, read_bytes_per_segment=16
        )
        # 6 entries: valid padding 0 (with bad prev, still skipped!), negative slot,
        # out-of-range slot, negative prev, out-of-range prev, and clean slot 2.
        from sglang.test.kernels.kv_canary._canary_helpers import to_signed_int64

        write_slot_fields(
            canary_buf=buf,
            slot_idx=2,
            token=42,
            position=0,
            prev_hash=to_signed_int64(consts.canary_chain_initial_hash()),
            real_kv_hash=0,
        )
        plan = VerifyPlan(
            verify_slot_indices=torch.tensor(
                [0, -3, num_slots, 2, 2, 2], dtype=torch.int64
            ),
            verify_expected_tokens=torch.tensor([1, 2, 3, 4, 5, 42], dtype=torch.int64),
            verify_expected_positions=torch.tensor(
                [0, 1, 2, 3, 4, 0], dtype=torch.int64
            ),
            verify_prev_slot_indices=torch.tensor(
                [-99, -1, -1, -3, num_slots, -1], dtype=torch.int64
            ),
            verify_num_valid=torch.tensor([6], dtype=torch.int32),
            enable=torch.tensor([1], dtype=torch.int32),
        )
        for mode in (consts.RealKvHashMode.NONE, consts.RealKvHashMode.ALL):
            for check_fp in (False, True):
                log = FakeViolationLog.allocate(capacity=8, device="cpu")
                ctx = VerifyOrWriteContext(
                    canary_buf=buf,
                    kernel_kind=CanaryLaunchTag.TAIL_FULL,
                    violation_ring=log.ring,
                    violation_write_index=log.write_index,
                    slot_run_counter=log.slot_run_counter,
                    kernel_run_counter=log.kernel_run_counter,
                    enable_chain_position_assert=log.enable_chain_position_assert,
                    real_kv_sources=(source,),
                    real_kv_hash_mode=mode,
                )
                launch_canary_verify_kernel_torch_reference(
                    context=ctx,
                    plan=plan,
                    check_verify_expected_token=True,
                    check_fingerprint=check_fp,
                )
                rows = log.ring[: int(log.write_index.item())]
                reasons = rows[:, consts.VIOLATION_FIELD_FAIL_REASON_BITS]
                missing = reasons == int(consts.FailReason.VERIFY_ROW_UNBOUND)
                self.assertEqual(
                    rows[missing, consts.VIOLATION_FIELD_SLOT_IDX].tolist(),
                    [-3, num_slots, 2, 2],
                )
                # Both readable rows with a missing predecessor also have
                # independent position and token errors.
                invalid = (
                    consts.FailReason.VERIFY_POSITION_MISMATCH
                    | consts.FailReason.VERIFY_TOKEN_MISMATCH
                )
                self.assertEqual(
                    int(((reasons & int(invalid)) == int(invalid)).sum()), 2
                )
                self.assertEqual(int(log.slot_run_counter.item()), 6)

        # Compact history bounds: negative start or end past history must not raise.
        checks = ForwardChecks(
            verify_expected_tokens=torch.tensor([42], dtype=torch.int64),
            verify_num_valid=torch.tensor([1], dtype=torch.int32),
            enable=torch.tensor([1], dtype=torch.int32),
            offsets=torch.tensor([0, 1], dtype=torch.int64),
            history_offsets=torch.tensor([0, 99], dtype=torch.int64),
            token_shift=0,
            reference_limit=4,
            row_layout=torch.tensor([[0, 1, 0, 0, 0]], dtype=torch.int64),
            first=1,
            rows=PhysicalRows.packed(
                torch.tensor([2], dtype=torch.int64),
                torch.tensor([0, 1], dtype=torch.int64),
            ),
        )
        log = FakeViolationLog.allocate(capacity=4, device="cpu")
        launch_canary_verify_kernel_torch_reference(
            context=VerifyOrWriteContext(
                canary_buf=buf,
                kernel_kind=CanaryLaunchTag.HEAD_FULL,
                violation_ring=log.ring,
                violation_write_index=log.write_index,
                slot_run_counter=log.slot_run_counter,
                kernel_run_counter=log.kernel_run_counter,
                enable_chain_position_assert=log.enable_chain_position_assert,
                real_kv_sources=(),
                real_kv_hash_mode=consts.RealKvHashMode.NONE,
            ),
            plan=checks,
            check_verify_expected_token=True,
            check_fingerprint=False,
        )
        self.assertEqual(int(log.write_index.item()), 0)


if __name__ == "__main__":
    unittest.main()
