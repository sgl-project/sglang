"""Inkling checkpoint writes use live physical slots, including graph replay."""

import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.linear.inkling_sconv_backend import (
    InklingShortConvAttnBackend,
    InklingShortConvHybridAttnBackend,
)
from sglang.srt.mem_cache.kv.alloc.band import Band
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec, StateView
from sglang.srt.mem_cache.kv.requests import RequestTable
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models.inkling_common.sconv import ShortConvolution
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import arena_of

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


@contextmanager
def _capture(graph):
    """Capture ``graph`` as serving does (`freeze_gc`): no garbage collection runs."""
    # TODO(ch-wan): an unidentified reference cycle the unified allocator leaves
    # has a finalizer that touches CUDA; a GC run during capture invalidates it.
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc

    with freeze_gc(enable_cudagraph_gc=False), torch.cuda.graph(graph):
        yield


_BACKEND = "sglang.srt.layers.attention.linear.inkling_sconv_backend"


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestInklingCheckpointIndices(CustomTestCase):
    def make_backend(
        self,
        *,
        lazy=True,
        static=False,
        slot_count=6,
        draft_token_num=None,
        fused=False,
    ):
        mamba = MambaSubPoolSpec(
            name="mamba",
            layer_num=2,
            grow_direction="up",
            conv_state_shapes=((3, 64),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(0,),
            temporal_dtype=torch.float32,
        )
        full = MHASubPoolSpec(
            name="full",
            layer_num=1,
            head_num=1,
            head_dim=8,
            store_dtype=torch.bfloat16,
            grow_direction="down",
        )
        shared = arena_of(
            total_bytes=64 * mamba.entry_bytes(),
            sub_pool_specs=[mamba, full],
            device="cuda",
            enable_memory_saver=False,
        )
        shared.raw.zero_()
        pool = StateView(
            arena=shared,
            spec=shared.spec("mamba"),
            mamba_layer_ids=[0, 1],
        )
        allocator = Band(
            arena=shared,
            sub_pool_name="mamba",
            device="cuda",
            is_id_owner=True,
            lazy_compaction=lazy,
        )
        slots = allocator.alloc(slot_count)
        self.assertIsNotNone(slots)
        req_type = HybridReqToTokenPool if static else RequestTable
        req_pool = req_type.__new__(req_type)
        req_pool.size = 4
        req_pool.req_index_to_mamba_index_mapping = slots[1:2].to(torch.int32).repeat(4)
        backend = InklingShortConvAttnBackend.__new__(InklingShortConvAttnBackend)
        backend.req_to_token_pool = req_pool
        backend.state_pool = pool
        backend.device = "cuda"
        backend.conv_state_len = 3
        backend._cache_indices_buf = None
        backend._state_ids = (
            IdSpace(key=("mamba", None))
            if static
            else allocator.ids.slot_space((allocator.sub_pool_name, None))
        )
        backend._slot_gather_recordable = fused or static
        config = SimpleNamespace(
            decode=SimpleNamespace(bs=[1, 2, 4], max_bs=4),
            prefill=SimpleNamespace(bs=[8]),
        )
        with (
            patch(
                _BACKEND + ".get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(cuda_graph_config=config)
                ),
            ),
            patch(
                _BACKEND + ".get_spec",
                return_value=SimpleNamespace(
                    speculative_num_draft_tokens=draft_token_num
                ),
            ),
        ):
            backend._alloc_graph_buffers()
        return backend, allocator, pool, slots

    def batch(self, ids, mode=ForwardMode.EXTEND, mask=None):
        n = len(ids)
        return SimpleNamespace(
            forward_mode=mode,
            batch_size=n,
            req_pool_indices=torch.arange(n, device="cuda"),
            mamba_track_indices=ids,
            mamba_track_mask=torch.ones(n, dtype=torch.bool, device="cuda")
            if mask is None
            else mask,
        )

    def scatter(self, backend, batch, cache):
        hidden = (
            torch.arange(3 * 64, device="cuda", dtype=torch.float32)
            .reshape(3, 64)
            .to(torch.bfloat16)
        )
        rows = torch.arange(3, device="cuda").repeat(batch.batch_size, 1)
        ShortConvolution._prepare_extend_sconv_cache(
            SimpleNamespace(_conv_state=lambda _: backend.sconv_metadata),
            batch,
            cache,
            hidden,
            rows,
        )
        return hidden

    def test_prefill_checkpoint_after_real_compaction(self):
        for lazy in (True,):
            with self.subTest(lazy=lazy):
                backend, allocator, pool, slots = self.make_backend(lazy=lazy)
                virtual = slots[-1:].clone()
                allocator.free(slots[:1].clone())
                if lazy:
                    allocator._flush(urgent=True)
                physical = backend._translate_mamba_indices(virtual)
                self.assertFalse(torch.equal(virtual, physical.to(virtual.dtype)))
                ids = torch.cat([virtual, virtual.new_tensor([-1])])
                original = ids.clone()
                batch = self.batch(ids, mask=torch.tensor([True, False], device="cuda"))
                backend._prepare_slot_indices(batch)
                cache = pool.mamba_cache.conv[0][0]
                before = cache.clone()
                expected = self.scatter(backend, batch, cache)
                torch.testing.assert_close(cache[physical[0]], expected, rtol=0, atol=0)
                before[physical[0]] = expected
                torch.testing.assert_close(cache, before, rtol=0, atol=0)
                torch.testing.assert_close(ids, original, rtol=0, atol=0)
                self.assertEqual(
                    backend.sconv_metadata.track_cache_indices.dtype, torch.int64
                )

    def test_replay_refreshes_captured_destination_after_compaction(self):
        backend, allocator, pool, slots = self.make_backend(lazy=True)
        virtual = slots[-1:].clone()
        batch = self.batch(virtual, mode=ForwardMode.DECODE)
        backend.init_forward_metadata_out_graph(batch)
        pointer = backend.sconv_metadata.track_cache_indices.data_ptr()
        cache = pool.mamba_cache.conv[0][0]
        self.scatter(backend, batch, cache)  # compile before capture
        graph = torch.cuda.CUDAGraph()
        with _capture(graph):
            self.scatter(backend, batch, cache)
        allocator.free(slots[:1].clone())
        allocator._flush(urgent=True)
        physical = backend._translate_mamba_indices(virtual)
        cache.zero_()
        fresh = self.batch(virtual, mode=ForwardMode.DECODE)
        backend.init_forward_metadata_out_graph(fresh)
        self.assertEqual(backend.sconv_metadata.track_cache_indices.data_ptr(), pointer)
        graph.replay()
        expected = (
            torch.arange(3 * 64, device="cuda", dtype=torch.float32)
            .reshape(3, 64)
            .to(torch.bfloat16)
        )
        torch.testing.assert_close(cache[physical[0]], expected, rtol=0, atol=0)
        self.assertEqual(
            torch.count_nonzero(cache).item(), torch.count_nonzero(expected).item()
        )
        torch.testing.assert_close(virtual, slots[-1:], rtol=0, atol=0)

    def test_decode_tracks_the_physical_checkpoint(self):
        backend, allocator, pool, slots = self.make_backend()
        allocator.free(slots[:1].clone())
        batch = self.batch(slots[-1:].clone(), mode=ForwardMode.DECODE)
        backend._prepare_slot_indices(batch)
        cache = pool.mamba_cache.conv[0][0]
        conv = SimpleNamespace(
            activation=None,
            _conv_state=lambda _: backend.sconv_metadata,
            use_residual=True,
            _weight_2d=lambda: torch.ones(64, 4, dtype=torch.bfloat16, device="cuda"),
        )
        ShortConvolution._apply_decode_sconv_kernel(
            conv,
            torch.ones(1, 64, dtype=torch.bfloat16, device="cuda"),
            cache,
            backend._cache_indices,
            {"cache_mask": torch.ones(1, 1, 1, dtype=torch.bool, device="cuda")},
            batch,
        )
        physical = backend._translate_mamba_indices(slots[-1:])
        torch.testing.assert_close(
            cache[physical[0]], cache[backend._cache_indices[0]], rtol=0, atol=0
        )
        self.assertGreater(torch.count_nonzero(cache[physical[0]]).item(), 0)

    def test_static_identity_path_and_disabled_tracking(self):
        backend, _, _, slots = self.make_backend(static=True)
        ids = slots[-1:].clone()
        batch = self.batch(ids)
        backend._prepare_slot_indices(batch)
        self.assertIs(batch.mamba_track_indices, ids)
        batch.mamba_track_indices = None
        backend._prepare_slot_indices(batch)
        self.assertIsNone(batch.mamba_track_indices)
        backend._slot_gather_recordable = False
        backend._prepare_slot_indices(batch)
        self.assertIsNone(batch.mamba_track_indices)

    def test_graph_hooks_translate_once_for_each_mode(self):
        backend, allocator, _, slots = self.make_backend()
        allocator.free(slots[:1].clone())
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            with self.subTest(mode=mode):
                ids = slots[-1:].clone()
                batch = self.batch(ids, mode=mode)
                with (
                    patch.object(backend, "_refresh_sconv_metadata"),
                    patch.object(
                        backend,
                        "_translate_mamba_indices",
                        wraps=backend._translate_mamba_indices,
                    ) as translate,
                ):
                    backend.init_forward_metadata_out_graph(batch)
                    calls = translate.call_count
                    self.assertEqual(calls, 2)  # active and checkpoint slots
                    backend.init_forward_metadata_in_graph(batch)
                    self.assertEqual(translate.call_count, calls)
                torch.testing.assert_close(
                    backend.sconv_metadata.track_cache_indices,
                    backend._translate_mamba_indices(ids).to(torch.int64),
                )
                torch.testing.assert_close(ids, slots[-1:])

    def test_distinct_strided_destinations_keep_static_storage(self):
        backend, allocator, pool, slots = self.make_backend()
        allocator.free(slots[:1].clone())
        selected = slots[2:].flip(0)
        storage = torch.stack(
            [selected, slots[1:2].expand_as(selected)], dim=1
        ).flatten()
        original = storage.clone()
        ids = storage[::2]
        self.assertFalse(ids.is_contiguous())
        batch = self.batch(ids)
        backend._prepare_slot_indices(batch)
        pointer = backend.sconv_metadata.track_cache_indices.data_ptr()
        physical = backend._translate_mamba_indices(selected).to(torch.int64)
        torch.testing.assert_close(
            backend.sconv_metadata.track_cache_indices, physical, rtol=0, atol=0
        )
        cache = pool.mamba_cache.conv[0][0]
        expected = cache.clone()
        hidden = torch.arange(12 * 64, device="cuda").reshape(12, 64).to(torch.bfloat16)
        rows = torch.arange(12, device="cuda").reshape(4, 3)
        ShortConvolution._prepare_extend_sconv_cache(
            SimpleNamespace(_conv_state=lambda _: backend.sconv_metadata),
            batch,
            cache,
            hidden,
            rows,
        )
        expected[physical] = hidden.reshape(4, 3, 64)
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
        smaller = self.batch(ids[:2])
        backend._prepare_slot_indices(smaller)
        self.assertEqual(backend.sconv_metadata.track_cache_indices.data_ptr(), pointer)
        torch.testing.assert_close(storage, original, rtol=0, atol=0)

    def test_decode_graph_refreshes_distinct_destinations_and_masks_padding(self):
        backend, allocator, pool, slots = self.make_backend(lazy=True, slot_count=12)
        req_pool = backend.req_to_token_pool
        req_pool.req_index_to_mamba_index_mapping = torch.cat(
            [slots.new_zeros(1), slots[1:5]]
        ).to(torch.int32)
        ids = slots[-4:].clone()
        track_mask = torch.ones(4, dtype=torch.bool, device="cuda")
        batch = self.batch(ids, mode=ForwardMode.DECODE, mask=track_mask)
        batch.req_pool_indices = torch.arange(1, 5, device="cuda")
        backend.init_forward_metadata_out_graph(batch)
        pointer = backend.sconv_metadata.track_cache_indices.data_ptr()
        cache = pool.mamba_cache.conv[0][0]
        hidden = torch.zeros(4, 64, dtype=torch.bfloat16, device="cuda")
        weight = torch.ones(64, 4, dtype=torch.bfloat16, device="cuda")
        conv = SimpleNamespace(
            activation=None,
            use_residual=True,
            _weight_2d=lambda: weight,
            _conv_state=lambda _: backend.sconv_metadata,
        )

        def decode():
            backend.init_forward_metadata_in_graph(batch)
            ShortConvolution._apply_decode_sconv_kernel(
                conv,
                hidden,
                cache,
                backend._cache_indices,
                backend.sconv_metadata.precomputed,
                batch,
            )

        decode()
        graph = torch.cuda.CUDAGraph()
        with _capture(graph):
            decode()
        for step, live in enumerate((3, 1, 4)):
            with self.subTest(live=live):
                if step < 2:
                    hole = slots[:1] if step == 0 else slots[5:6]
                    allocator.free(hole.clone())
                    allocator._flush(urgent=True)
                ids.copy_(slots[-4:].roll(step + 1))
                ids[live:].zero_()
                original = ids.clone()
                track_mask.zero_()
                track_mask[:live] = True
                if live > 1:
                    track_mask[1] = False
                fresh = self.batch(ids, mode=ForwardMode.DECODE, mask=track_mask)
                fresh.req_pool_indices = torch.arange(1, 5, device="cuda")
                fresh.req_pool_indices[live:] = 0
                backend.init_forward_metadata_out_graph(fresh)
                self.assertEqual(
                    backend.sconv_metadata.track_cache_indices.data_ptr(), pointer
                )
                physical = backend._translate_mamba_indices(ids).to(torch.int64)
                active = backend._cache_indices.clone().to(torch.int64)
                cache.fill_(-7)
                cache[0].zero_()
                hidden.copy_(torch.arange(4, device="cuda")[:, None] + step + 1)
                hidden[live:].zero_()
                expected = cache.clone()
                for row in range(live):
                    window = torch.cat([cache[active[row], 1:], hidden[row : row + 1]])
                    expected[active[row]] = window
                    if row != 1:
                        expected[physical[row]] = window
                graph.replay()
                torch.testing.assert_close(cache, expected, rtol=0, atol=0)
                torch.testing.assert_close(ids, original, rtol=0, atol=0)

    def test_oversized_checkpoint_batch_fails_without_reallocating(self):
        backend, _, _, slots = self.make_backend()
        pointer = backend._graph_track_indices.data_ptr()
        batch = self.batch(slots[-1:].repeat(5))
        with self.assertRaisesRegex(
            AssertionError, "checkpoint-index buffer too small"
        ):
            backend._prepare_slot_indices(batch)
        self.assertEqual(backend._graph_track_indices.data_ptr(), pointer)

    def test_verify_commit_writes_the_forward_slots_after_row_reuse(self):
        """A commit after the verify's shared reads writes the slots the forward
        resolved, not those of the request that reused its row."""
        for recordable in (False, True):
            for tracking in (False, True):
                with self.subTest(recordable=recordable, tracking=tracking):
                    self._check_commit_after_row_reuse(recordable, tracking)

    def _check_commit_after_row_reuse(self, recordable, tracking):
        backend, allocator, _, slots = self.make_backend(fused=recordable, slot_count=8)
        allocator.free(slots[:1].clone())
        allocator._flush(urgent=True)
        pool = backend.req_to_token_pool
        ids = slots[-1:].clone() if tracking else None
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            req_pool_indices=torch.tensor([0], device="cuda"),
            mamba_track_indices=ids,
            mamba_track_mask=None,
        )
        # The verify forward resolves its slots during metadata preparation.
        backend._prepare_slot_indices(batch)
        working = backend._translate_mamba_indices(slots[1:2]).to(torch.int32)
        track = None if ids is None else backend._translate_mamba_indices(ids)
        # Its request finishes; row 0 goes to a new request with another slot,
        # and the freed checkpoint slot's id is unbound.
        allocator.free(torch.cat([slots[1:2], slots[-1:]]).clone())
        pool.req_index_to_mamba_index_mapping[0] = slots[3]
        live = backend._translate_mamba_indices(
            pool.get_mamba_indices(batch.req_pool_indices)
        )
        self.assertFalse(torch.equal(live.to(torch.int32), working))
        if ids is not None:
            self.assertFalse(torch.equal(backend._translate_mamba_indices(ids), track))
        steps = torch.tensor([0], device="cuda")
        with (
            patch.object(
                backend.state_pool,
                "get_speculative_mamba2_params_all_layers",
                return_value=object(),
            ),
            patch(_BACKEND + ".scatter_mamba_states_after_mtp_verify") as scatter,
        ):
            backend.commit_conv_state_after_mtp_verify(
                last_correct_step_indices=steps,
                mamba_track_indices=ids,
                mamba_steps_to_track=steps if tracking else None,
            )
        torch.testing.assert_close(
            scatter.call_args.args[1].to(torch.int32), working, rtol=0, atol=0
        )
        if tracking:
            torch.testing.assert_close(
                scatter.call_args.args[3].to(track.dtype), track, rtol=0, atol=0
            )
            torch.testing.assert_close(ids, slots[-1:], rtol=0, atol=0)
        else:
            self.assertIsNone(scatter.call_args.args[3])
            self.assertIsNone(scatter.call_args.args[4])

    def test_explicit_none_tracking_still_refreshes_active_slots(self):
        backend, allocator, _, slots = self.make_backend()
        allocator.free(slots[:1].clone())
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            req_pool_indices=torch.tensor([0], device="cuda"),
            mamba_track_indices=None,
        )
        backend.init_forward_metadata_out_graph(batch)
        self.assertIsNone(backend.sconv_metadata.track_cache_indices)
        torch.testing.assert_close(
            backend._cache_indices,
            backend._translate_mamba_indices(slots[1:2]).to(torch.int32),
        )

    def test_missing_tracking_field_rejects_incomplete_metadata_view(self):
        for static in (False, True):
            with self.subTest(static=static):
                backend, _, _, slots = self.make_backend(static=static)
                batch = self.batch(slots[-1:].clone())
                backend._prepare_slot_indices(batch)
                del batch.mamba_track_indices
                with self.assertRaisesRegex(AttributeError, "mamba_track_indices"):
                    backend._prepare_slot_indices(batch)

    def test_multilayer_staging_provides_checkpoint_ids_or_none(self):
        from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
            MultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
        )

        _, backend, _, pool, slots, buffers = self._make_draft_checkpoint_runner(
            multilayer=True, static=True, tracking=True
        )
        wrapper = InklingShortConvHybridAttnBackend.__new__(
            InklingShortConvHybridAttnBackend
        )
        wrapper.short_conv_backend = backend
        wrapper.full_attn_backend = Mock(supports_draft_extend_metadata_staging=True)
        composite = MultiLayerEagleMultiStepDraftExtendCudaGraphRunner.__new__(
            MultiLayerEagleMultiStepDraftExtendCudaGraphRunner
        )
        composite.buffers = buffers
        composite.captured_req_width = 4
        composite.draft_extend_attn_backend_list = [wrapper]
        composite._out_cache_loc_virtual = None
        composite._iteration_ids = None
        composite._iteration_cols = None
        for step, tracking in enumerate((True, False, True)):
            with self.subTest(tracking=tracking, step=step):
                ids = slots[-4:].roll(step).clone()
                original = ids.clone()
                buffers.mamba_track_indices = ids if tracking else None
                composite._stage_metadata(bs=3, raw_bs=2)
                torch.testing.assert_close(
                    backend._cache_indices,
                    torch.cat([slots[1:3], slots.new_zeros(1)]).to(torch.int32),
                )
                if tracking:
                    torch.testing.assert_close(
                        backend.sconv_metadata.track_cache_indices, ids[:3]
                    )
                    self.assertEqual(
                        backend.sconv_metadata.track_cache_indices.data_ptr(),
                        ids.data_ptr(),
                    )
                    batch = self.batch(
                        ids[:3], mask=torch.tensor([True, True, False], device="cuda")
                    )
                    cache = pool.mamba_cache.conv[0][0]
                    expected = cache.clone()
                    hidden = self.scatter(backend, batch, cache)
                    expected[ids[:2].long()] = hidden
                    torch.testing.assert_close(cache, expected, rtol=0, atol=0)
                    torch.testing.assert_close(ids, original, rtol=0, atol=0)
                else:
                    self.assertIsNone(backend.sconv_metadata.track_cache_indices)

    def test_draft_eager_preplan_and_repeated_steps_preserve_virtual_source(self):
        from sglang.srt.speculative import eagle_worker_common as common
        from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

        for static in (False, True):
            for graph_available in (False, True):
                with self.subTest(static=static, graph_available=graph_available):
                    steps = []
                    for step in range(2):
                        backend, allocator, pool, slots = self.make_backend(
                            static=static, slot_count=12, draft_token_num=4
                        )
                        backend.mamba_cache_chunk_size = 4
                        backend.req_to_token_pool.req_index_to_mamba_index_mapping.fill_(
                            slots[3]
                        )
                        if not static:
                            allocator.free(slots[step : step + 1].clone())
                            allocator.flush_for_allocation()
                        wrapper = InklingShortConvHybridAttnBackend.__new__(
                            InklingShortConvHybridAttnBackend
                        )
                        wrapper.full_attn_backend = Mock()
                        wrapper.full_attn_backend.resolve.return_value = (
                            SimpleNamespace(use_sliding_window_kv_pool=True)
                        )
                        wrapper.short_conv_backend = backend
                        wrapper.attn_backend_list = [wrapper.full_attn_backend, backend]
                        steps.append((wrapper, backend, pool))
                    ids = slots[-1:].clone()
                    original = ids.clone()
                    batch = self.batch(ids, mode=ForwardMode.DRAFT_EXTEND_V2)
                    batch.seq_lens = torch.tensor([2], device="cuda")
                    batch.extend_seq_lens = torch.tensor([4], device="cuda")
                    batch.extend_prefix_lens = None
                    batch.extend_num_tokens = 4
                    batch.input_ids = torch.zeros(4, dtype=torch.int64, device="cuda")
                    batch.spec_info = EagleDraftExtendInput(
                        num_accept_tokens=torch.tensor([3], device="cuda")
                    )
                    batch.mark_forward_metadata_ready = Mock()
                    schedule_batch = SimpleNamespace(
                        seq_lens=batch.seq_lens,
                        seq_lens_cpu=None,
                        forward_mode=batch.forward_mode,
                        model_config=SimpleNamespace(vocab_size=32),
                    )
                    runner = SimpleNamespace(
                        spec_algorithm=SimpleNamespace(is_standalone=lambda: False),
                        attn_backend=steps[0][0],
                        model_config=SimpleNamespace(model_is_mrope=False),
                    )
                    graph_runner = (
                        SimpleNamespace(can_run_graph=lambda _: False)
                        if graph_available
                        else None
                    )
                    with (
                        patch.object(
                            common.ForwardBatch, "init_new", return_value=batch
                        ),
                        patch.object(common, "maybe_detect_oob"),
                        patch.object(common, "is_npu", return_value=False),
                    ):
                        planned = common.prepare_for_draft_extend(
                            batch.spec_info,
                            schedule_batch,
                            batch.input_ids,
                            4,
                            runner,
                            graph_runner,
                            return_hidden_states_before_norm=False,
                        )
                    self.assertIs(planned, batch)
                    batch.mark_forward_metadata_ready.assert_called_once_with(
                        replan_equivalent=True
                    )
                    destinations = []
                    # Inspect the real pre-plan, then repeat step 0 and enter step 1.
                    for index in (0, 0, 1):
                        wrapper, backend, pool = steps[index]
                        if destinations:
                            wrapper.init_forward_metadata(batch)
                        self.assertIs(batch.mamba_track_indices, ids)
                        torch.testing.assert_close(ids, original, rtol=0, atol=0)
                        physical = backend._translate_mamba_indices(ids).long()
                        torch.testing.assert_close(
                            backend.sconv_metadata.track_cache_indices,
                            physical,
                            rtol=0,
                            atol=0,
                        )
                        destinations.append(physical.clone())
                        cache = pool.mamba_cache.conv[0][0]
                        cache.fill_(-7)
                        hidden = torch.arange(4, device="cuda")[:, None].expand(4, 64)
                        hidden = hidden.to(torch.bfloat16)
                        active = backend._cache_indices.long()
                        joined = torch.cat([cache[active[0]], hidden])
                        expected = cache.clone()
                        expected[physical[0]] = joined[1:4]
                        expected[active[0]] = joined[3:6]
                        with patch(
                            "sglang.srt.models.inkling_common.sconv.get_exec",
                            return_value=SimpleNamespace(
                                mamba=SimpleNamespace(
                                    enable_mamba_extra_buffer=True,
                                    mamba_track_interval=4,
                                )
                            ),
                        ):
                            ShortConvolution._update_sconv_cache_for_draft_extend(
                                SimpleNamespace(
                                    _conv_state=lambda _: backend.sconv_metadata
                                ),
                                batch,
                                cache,
                                backend._cache_indices,
                                hidden,
                            )
                        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
                    if not static:
                        self.assertFalse(torch.equal(destinations[0], destinations[-1]))

    def test_eager_draft_extend_indexes_padded_tokens(self):
        from sglang.srt.speculative import eagle_worker_common as common
        from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

        backend, _, _, slots = self.make_backend(static=True, draft_token_num=4)
        full = Mock(use_sliding_window_kv_pool=False)
        full.resolve.return_value = full
        full.get_cuda_graph_seq_len_fill_value.return_value = 1
        wrapper = InklingShortConvHybridAttnBackend(full, backend, [0])
        batch = common.ForwardBatch(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            batch_size=1,
            input_ids=torch.arange(4, device="cuda"),
            positions=torch.arange(2, 6, device="cuda"),
            req_pool_indices=torch.tensor([1], device="cuda"),
            seq_lens=torch.tensor([6], device="cuda"),
            seq_lens_sum=6,
            out_cache_loc=torch.arange(1, 5, device="cuda"),
            extend_num_tokens=4,
            extend_seq_lens=torch.tensor([4], device="cuda"),
            extend_prefix_lens=torch.tensor([2], device="cuda"),
            mamba_track_indices=slots[-1:],
            spec_info=EagleDraftExtendInput(num_tokens_per_req=4),
        )
        common.init_draft_extend_metadata(batch, wrapper)
        self.assertFalse(batch.needs_forward_metadata_init())

        batch.batch_size = 2
        batch._pad_inputs_to_size(SimpleNamespace(attn_backend=wrapper), 8, 2)
        self.assertTrue(batch.needs_forward_metadata_init())
        wrapper.init_forward_metadata(batch)
        metadata = backend.sconv_metadata
        self.assertEqual(metadata.precomputed["si"].tolist(), [0] * 4 + [1] * 4)
        self.assertEqual(metadata.cache_indices.numel(), 2)
        self.assertEqual(metadata.track_cache_indices.numel(), 2)

    def test_static_draft_staging_keeps_checkpoint_metadata(self):
        from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

        backend, _, _, slots = self.make_backend(static=True, draft_token_num=4)
        wrapper = InklingShortConvHybridAttnBackend.__new__(
            InklingShortConvHybridAttnBackend
        )
        wrapper.short_conv_backend = backend
        wrapper.full_attn_backend = Mock(supports_draft_extend_metadata_staging=True)
        batch = self.batch(slots[-1:].clone(), mode=ForwardMode.DRAFT_EXTEND_V2)
        batch.seq_lens = torch.tensor([6], device="cuda")
        batch.extend_seq_lens = torch.tensor([4], device="cuda")
        batch.extend_prefix_lens = None
        batch.extend_num_tokens = 4
        batch.spec_info = EagleDraftExtendInput(
            num_accept_tokens=torch.tensor([3], device="cuda")
        )
        wrapper.init_forward_metadata_out_graph(batch, in_capture=True)
        wrapper.init_forward_metadata_in_graph(batch)
        self.assertIs(
            backend.sconv_metadata.track_cache_indices, batch.mamba_track_indices
        )

    def test_prefill_capture_reinitializes_inert_checkpoint_metadata(self):
        backend, _, pool, _ = self.make_backend()
        backend.mamba_cache_chunk_size = 4
        batch = self.batch(torch.zeros(1, dtype=torch.int64, device="cuda"))
        batch.mamba_track_indices = None
        batch.mamba_track_mask = None
        batch.seq_lens = torch.tensor([4], device="cuda")
        batch.extend_seq_lens = torch.tensor([4], device="cuda")
        batch.extend_prefix_lens = None
        batch.extend_num_tokens = 4
        batch.spec_info = None
        cache = pool.mamba_cache.conv[0][0]
        expected = cache.clone()
        for _ in range(2):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
            torch.testing.assert_close(
                backend.sconv_metadata.track_cache_indices,
                torch.zeros(1, dtype=torch.int64, device="cuda"),
            )
            self.scatter(backend, batch, cache)
            torch.testing.assert_close(cache, expected, rtol=0, atol=0)

    def test_draft_runners_capture_and_replay_checkpoint_destinations(self):
        for multilayer in (False, True):
            for static in (False, True):
                for tracking in (False, True):
                    with self.subTest(
                        multilayer=multilayer, static=static, tracking=tracking
                    ):
                        self._check_draft_checkpoint_replay(
                            multilayer, static, tracking
                        )

    def _allocate_production_draft_buffers(self, multilayer, tracking):
        from sglang.srt.speculative import eagle_draft_extend_cuda_graph_runner as eagle
        from sglang.srt.speculative import (
            multi_layer_eagle_draft_extend_cuda_graph_runner as multi,
        )
        from sglang.srt.speculative.eagle_megakernel import STOCK_EAGLE_DRAFT_RUNTIME

        model_runner = SimpleNamespace(
            device="cuda",
            tp_size=1,
            model=SimpleNamespace(),
            model_config=SimpleNamespace(
                dtype=torch.bfloat16, vocab_size=8, hf_config=SimpleNamespace()
            ),
            graph_shared_output=SimpleNamespace(
                get_logits_buffer=lambda vocab, rows: torch.zeros(
                    rows, vocab, device="cuda"
                )
            ),
        )
        worker = SimpleNamespace(
            draft_runner=model_runner,
            speculative_algorithm=SimpleNamespace(is_standalone=lambda: False),
            topk=1,
            hot_token_id=None,
            seed_dsa_topk_from_draft_extend=False,
            dsa_seed_topk_width=None,
            mtp_model_runner=lambda step: model_runner,
            draft_runtime=STOCK_EAGLE_DRAFT_RUNTIME,
            use_rejection_sampling=False,
            vocab_shard_draft=False,
        )
        runtime = SimpleNamespace(
            mamba=SimpleNamespace(enable_mamba_extra_buffer=tracking),
            graph=SimpleNamespace(
                disable_cuda_graph_padding=False, enable_profile_cuda_graph=False
            ),
        )
        if multilayer:
            composite = (
                multi.MultiLayerEagleMultiStepDraftExtendCudaGraphRunner.__new__(
                    multi.MultiLayerEagleMultiStepDraftExtendCudaGraphRunner
                )
            )
            composite.runners = [SimpleNamespace(model_runner=model_runner)]
            composite.eagle_worker = worker
            composite.max_bs = 4
            composite.captured_req_width = 4
            composite.seq_len_fill_value = 4
            composite.device = "cuda"
            composite.prune_draft_extend_logits = False
            composite.rotates_in_graph = False
            composite.require_gathered_buffer = False
            with (
                patch.object(multi, "get_exec", return_value=runtime),
                patch.object(
                    multi, "get_draft_input_from_target_hidden_dim", return_value=64
                ),
            ):
                return composite._allocate_buffers()

        worker.draft_extend_attn_backend = SimpleNamespace(
            init_cuda_graph_state=lambda *args: None,
            get_cuda_graph_seq_len_fill_value=lambda: 4,
        )
        # Only model/distributed capture scaffolding is replaced. __init__ and
        # its real input-buffer allocation run before the kernel replay test.
        with ExitStack() as stack:
            replacements = {
                "get_exec": runtime,
                "get_parallel": SimpleNamespace(pp_size=1),
                "deployment_attn_dp_size": 1,
                "get_flags": SimpleNamespace(
                    capture=SimpleNamespace(enable_torch_compile=False)
                ),
                "get_spec": SimpleNamespace(speculative_num_steps=1),
                "get_batch_sizes_to_capture": ([4], []),
                "resolve_num_tokens_per_req": 4,
                "get_draft_input_from_target_hidden_dim": 64,
                "require_gathered_buffer": False,
                "require_mlp_tp_gather": False,
                "require_mlp_sync": False,
                "require_attn_tp_gather": False,
                "resolve_decode_backend": Mock(cache_loc_dtype=torch.int64),
            }
            for name, result in replacements.items():
                stack.enter_context(patch.object(eagle, name, return_value=result))
            stack.enter_context(patch.object(eagle, "model_capture_mode", nullcontext))
            stack.enter_context(patch.object(eagle, "DeepEPCudaGraphRunnerAdapter"))
            stack.enter_context(
                patch.object(eagle.EagleDraftExtendInputBuffers, "share_buffers")
            )
            stack.enter_context(
                patch.object(eagle.EAGLEDraftExtendCudaGraphRunner, "capture")
            )
            stack.enter_context(
                patch.object(
                    eagle.EAGLEDraftExtendCudaGraphRunner,
                    "captures_top1",
                    return_value=False,
                )
            )
            return eagle.EAGLEDraftExtendCudaGraphRunner(worker).buffers

    def _make_draft_checkpoint_runner(self, multilayer, static, tracking, fused=False):
        from sglang.srt.speculative import eagle_draft_extend_cuda_graph_runner as eagle
        from sglang.srt.speculative import (
            multi_layer_eagle_draft_extend_cuda_graph_runner as multi,
        )
        from sglang.srt.speculative.eagle_megakernel import STOCK_EAGLE_DRAFT_RUNTIME

        backend, allocator, pool, slots = self.make_backend(
            lazy=True, static=static, slot_count=12, draft_token_num=4, fused=fused
        )
        backend.mamba_cache_chunk_size = 4
        req_pool = backend.req_to_token_pool
        req_pool.req_index_to_mamba_index_mapping = torch.cat(
            [slots.new_zeros(1), slots[1:5]]
        ).to(torch.int32)
        buffers = self._allocate_production_draft_buffers(multilayer, tracking)
        buffers.req_pool_indices.copy_(torch.arange(1, 5, device="cuda"))
        buffers.seq_lens.fill_(6)
        buffers.seq_lens_cpu.fill_(6)
        buffers.num_accept_tokens.fill_(3)
        if tracking:
            self.assertIsNotNone(buffers.mamba_track_indices)
            self.assertEqual(buffers.mamba_track_indices.shape, (4,))
            self.assertEqual(buffers.mamba_track_indices.dtype, torch.int64)
            self.assertEqual(buffers.mamba_track_indices.device.type, "cuda")
            torch.testing.assert_close(
                buffers.mamba_track_indices,
                torch.zeros(4, dtype=torch.int64, device="cuda"),
            )
            buffers.mamba_track_indices.copy_(slots[-4:])
        else:
            self.assertIsNone(buffers.mamba_track_indices)
        cls = (
            multi.MultiLayerEagleDraftExtendCudaGraphRunner
            if multilayer
            else eagle.EAGLEDraftExtendCudaGraphRunner
        )
        runner = cls.__new__(cls)
        runner.draft_runtime = STOCK_EAGLE_DRAFT_RUNTIME
        runner.specialized_batches = frozenset()
        runner.buffers = buffers
        runner.captured_req_width = 4
        runner.forward_mode = ForwardMode.DRAFT_EXTEND_V2
        runner.capture_hidden_mode = CaptureHiddenMode.LAST
        runner.extend_seq_lens_cpu = [4] * 4
        runner.require_mlp_tp_gather = False
        runner.require_attn_tp_gather = False
        runner.require_gathered_buffer = False
        runner.capture_bs = [4]
        runner.seq_len_fill_value = 4
        runner.num_front_tokens = 0
        runner.prune_draft_extend_logits = False
        runner.metadata_captured_in_graph = False
        runner.step = 0
        runner.deepep_adapter = Mock()
        runner.device_module = torch.cuda
        runner.attn_backend = SimpleNamespace(
            supports_draft_extend_metadata_staging=False
        )
        runner.draft_extend_attn_backend = backend
        runner.eagle_worker = SimpleNamespace(
            draft_extend_attn_backend_list=[backend],
            _draft_step_capture_mode=lambda step, mode: mode,
        )
        runner.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(model_is_mrope=False),
            spec_algorithm=SimpleNamespace(is_standalone=lambda: False),
            device_timer=None,
            canary_manager=None,
            capture_tail_hooks=[],
            # The KV side is not under test: a static pool's runner_ids binds
            # the captured batch to its own write ids.
            runner_ids=RunnerIds(
                req_to_token=torch.zeros((1, 8), dtype=torch.int32, device="cuda"),
                token_to_kv_pool_allocator=None,
                token_to_kv_pool=SimpleNamespace(
                    id_spaces=lambda: {
                        IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))
                    }
                ),
                page_size=1,
                device="cuda",
            ),
        )
        return runner, backend, allocator, pool, slots, buffers

    def test_unified_fused_draft_checkpoint_replay(self):
        for multilayer, staging in ((False, False), (True, False), (True, True)):
            for tracking in (False, True):
                with self.subTest(
                    multilayer=multilayer, staging=staging, tracking=tracking
                ):
                    self._check_draft_checkpoint_replay(
                        multilayer, False, tracking, staging=staging, fused=True
                    )

    def test_unified_captured_slots_follow_compaction_and_verify_commit(self):
        backend, allocator, _, slots = self.make_backend(
            lazy=True, slot_count=12, fused=True
        )
        pool = backend.req_to_token_pool
        pool.req_index_to_mamba_index_mapping = torch.cat(
            [slots.new_zeros(1), slots[1:5]]
        ).to(torch.int32)
        ids = torch.cat([slots[-2:], slots.new_tensor([-1, 0])])
        original = ids.clone()
        batch = self.batch(ids, mode=ForwardMode.TARGET_VERIFY)
        batch.req_pool_indices.copy_(torch.tensor([1, 2, 3, 0], device="cuda"))
        # The request buffer may have padding; its dummy slot must stay at zero.
        # A negative checkpoint sentinel must also survive translation.
        with patch.object(backend, "_refresh_sconv_metadata"):
            backend.init_forward_metadata_in_graph(batch)
            graph = torch.cuda.CUDAGraph()
            with _capture(graph):
                backend.init_forward_metadata_in_graph(batch)
        pointer = backend._cache_indices_buf.data_ptr()
        track_pointer = backend._graph_track_indices.data_ptr()
        table_pointer = backend._state_ids.read_v2p.data_ptr()
        before = backend._cache_indices.clone()
        # Free live physical holes and move both active and checkpoint states.
        for hole in (slots[:1], slots[5:6]):
            allocator.free(hole.clone())
            allocator._flush(urgent=True)
            batch.req_pool_indices[:3].copy_(batch.req_pool_indices[:3].roll(1))
            ids[:2].copy_(ids[:2].flip(0))
            with patch.object(backend, "_prepare_slot_indices") as eager_prep:
                backend.init_forward_metadata_out_graph(batch)
                eager_prep.assert_not_called()
            graph.replay()
            active = backend._translate_mamba_indices(
                pool.get_mamba_indices(batch.req_pool_indices)
            )
            torch.testing.assert_close(backend._cache_indices, active, rtol=0, atol=0)
            torch.testing.assert_close(
                backend.sconv_metadata.track_cache_indices,
                backend._translate_mamba_indices(ids).long(),
                rtol=0,
                atol=0,
            )
            self.assertEqual(backend._cache_indices[-1].item(), 0)
            self.assertEqual(backend.sconv_metadata.track_cache_indices[-2].item(), -1)
            self.assertEqual(backend._cache_indices_buf.data_ptr(), pointer)
            self.assertEqual(backend._graph_track_indices.data_ptr(), track_pointer)
            self.assertEqual(backend._state_ids.read_v2p.data_ptr(), table_pointer)
            with (
                patch.object(
                    backend.state_pool, "get_speculative_mamba2_params_all_layers"
                ),
                patch(_BACKEND + ".scatter_mamba_states_after_mtp_verify") as scatter,
            ):
                backend.commit_conv_state_after_mtp_verify(
                    last_correct_step_indices=batch.req_pool_indices[:3],
                    mamba_track_indices=ids[:3],
                    mamba_steps_to_track=batch.req_pool_indices[:3],
                )
                torch.testing.assert_close(scatter.call_args.args[1], active[:3])
                torch.testing.assert_close(
                    scatter.call_args.args[3],
                    backend._translate_mamba_indices(ids[:3]).long(),
                )
        self.assertFalse(torch.equal(before, backend._cache_indices))
        torch.testing.assert_close(ids, original, rtol=0, atol=0)

    def test_static_staged_runner_checkpoint_replay(self):
        for tracking in (False, True):
            with self.subTest(tracking=tracking):
                self._check_draft_checkpoint_replay(True, True, tracking, staging=True)

    def _check_draft_checkpoint_replay(
        self, multilayer, static, tracking, staging=False, fused=False
    ):
        from sglang.srt.speculative import eagle_draft_extend_cuda_graph_runner as eagle
        from sglang.srt.speculative import (
            multi_layer_eagle_draft_extend_cuda_graph_runner as multi,
        )
        from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

        runner, backend, allocator, pool, slots, buffers = (
            self._make_draft_checkpoint_runner(
                multilayer, static, tracking, fused=fused
            )
        )
        hook_backend = backend
        if staging:
            wrapper = InklingShortConvHybridAttnBackend.__new__(
                InklingShortConvHybridAttnBackend
            )
            wrapper.short_conv_backend = backend
            wrapper.full_attn_backend = Mock(
                supports_draft_extend_metadata_staging=True
            )
            wrapper.full_attn_backend.draft_extend_metadata_captured_in_graph.return_value = False
            hook_backend = wrapper
            runner.attn_backend = wrapper
            runner.draft_extend_attn_backend = wrapper
            runner.eagle_worker.draft_extend_attn_backend_list = [wrapper]
        cache = pool.mamba_cache.conv[0][0]
        captured = []
        graph = torch.cuda.CUDAGraph()
        output = SimpleNamespace(
            next_token_logits=buffers.next_token_logits_buffer,
            hidden_states=buffers.hidden_states,
        )

        def model_forward(input_ids, positions, batch):
            if not captured:
                captured.append(batch)
            ShortConvolution._update_sconv_cache_for_draft_extend(
                SimpleNamespace(_conv_state=lambda _: backend.sconv_metadata),
                batch,
                cache,
                backend._cache_indices,
                buffers.hidden_states,
            )
            return output

        def capture_graph(key, run_once, **kwargs):
            run_once()
            with _capture(graph):
                run_once()

        runner.model_runner.model = SimpleNamespace(forward=model_forward)
        runner.backend = SimpleNamespace(capture_one=capture_graph)
        runner._replay_graph = lambda *args: (graph.replay(), output)[1]
        sconv_module = "sglang.srt.models.inkling_common.sconv"
        with (
            patch(
                sconv_module + ".get_exec",
                return_value=SimpleNamespace(
                    mamba=SimpleNamespace(
                        mamba_track_interval=4, enable_mamba_extra_buffer=True
                    )
                ),
            ),
            patch.object(eagle, "maybe_flashinfer_autotune_speculative_draft"),
            patch.object(eagle, "set_dp_buffer_len"),
            patch.object(eagle, "set_is_extend_in_batch"),
            # Stock capture; test_eagle_draft_extend_cuda_graph_runner covers top-1.
            patch.object(
                eagle.EAGLEDraftExtendCudaGraphRunner,
                "captures_top1",
                return_value=False,
            ),
        ):
            if multilayer:
                batch = runner.get_forward_batch(4)
                hook_backend.init_forward_metadata_out_graph(batch, in_capture=True)

                def run_once():
                    hook_backend.init_forward_metadata_in_graph(batch)
                    return model_forward(batch.input_ids, batch.positions, batch)

                capture_graph(None, run_once)
            else:
                runner.capture_one_shape(4, None)
            pointer = (
                backend.sconv_metadata.track_cache_indices.data_ptr()
                if tracking
                else None
            )
            self.assertIsNone(backend.sconv_metadata.track_conv_indices)
            for live in (4, 2, 1, 3, 4):
                if live == 2 and not static:
                    allocator.free(slots[:1].clone())
                    allocator._flush(urgent=True)
                ids = slots[-live:].flip(0).clone()
                spec = EagleDraftExtendInput(
                    hidden_states=buffers.hidden_states[: live * 4],
                    num_correct_drafts=torch.ones(
                        live, dtype=torch.int32, device="cuda"
                    ),
                    num_accept_tokens=torch.full(
                        (live,), 3, dtype=torch.int32, device="cuda"
                    ),
                )
                fresh = SimpleNamespace(
                    batch_size=live,
                    input_ids=buffers.input_ids[: live * 4],
                    positions=buffers.positions[: live * 4],
                    out_cache_loc=buffers.out_cache_loc[: live * 4],
                    out_cache_loc_virtual=None,
                    iteration_ids=None,
                    iteration_cols=None,
                    req_pool_indices=torch.arange(1, live + 1, device="cuda"),
                    seq_lens=torch.full((live,), 6, dtype=torch.int64, device="cuda"),
                    seq_lens_sum=6 * live,
                    seq_lens_cpu=None,
                    extend_seq_lens=torch.full(
                        (live,), 4, dtype=torch.int32, device="cuda"
                    ),
                    extend_seq_lens_cpu=None,
                    mamba_track_indices=ids if tracking and live != 3 else None,
                    spec_info=spec,
                )
                cache.fill_(-7)
                cache[0].zero_()
                buffers.hidden_states.copy_(
                    torch.arange(16, device="cuda")[:, None] + 1
                )
                original = ids.clone()
                active = backend._translate_mamba_indices(slots[1 : live + 1]).long()
                physical = backend._translate_mamba_indices(ids).long()
                expected = cache.clone()
                for row in range(live):
                    joined = torch.cat(
                        [
                            cache[active[row]],
                            buffers.hidden_states[row * 4 : (row + 1) * 4],
                        ]
                    )
                    if tracking and live != 3:
                        expected[physical[row]] = joined[1:4]
                    expected[active[row]] = joined[3:6]
                if multilayer:
                    composite = multi.MultiLayerEagleMultiStepDraftExtendCudaGraphRunner.__new__(
                        multi.MultiLayerEagleMultiStepDraftExtendCudaGraphRunner
                    )
                    composite.buffers = buffers
                    composite.captured_req_width = 4
                    composite.require_mlp_tp_gather = False
                    composite.require_gathered_buffer = False
                    composite.capture_bs = [4]
                    composite.num_front_tokens = 0
                    composite.seq_len_fill_value = 4
                    composite.runners = [runner]
                    composite.draft_extend_attn_backend_list = [hook_backend]
                    if not staging:
                        composite._stage_metadata = Mock()
                    composite.prepare(fresh)
                    runner.replay(
                        4,
                        composite.seq_lens_sum,
                        composite._replay_spec_info,
                        None,
                        out_cache_loc_virtual=composite._out_cache_loc_virtual,
                        iteration_ids=composite._iteration_ids,
                        iteration_cols=composite._iteration_cols,
                    )
                else:
                    runner.execute(fresh, torch.arange(live, device="cuda") * 4 + 1)
                torch.testing.assert_close(cache[1:], expected[1:], rtol=0, atol=0)
                torch.testing.assert_close(ids, original, rtol=0, atol=0)
                if tracking:
                    expected_ids = torch.zeros_like(buffers.mamba_track_indices)
                    if live != 3:
                        expected_ids[:live] = original
                    torch.testing.assert_close(
                        buffers.mamba_track_indices, expected_ids, rtol=0, atol=0
                    )
                    self.assertEqual(
                        backend.sconv_metadata.track_cache_indices.data_ptr(), pointer
                    )
                else:
                    self.assertIsNone(captured[0].mamba_track_indices)

    def test_verify_commits_read_the_writers_request_unit_rows(self):
        """Under request-unit verify scratch, the conv-window writer saves each
        request's windows at its unit, and both the generic commit and a direct
        DFlash/DSpark commit read them back from the forward's own slots and units.
        Rows, units, batch positions and slots all differ; a padded request writes
        the sink row 0. On graph replay the recorded prep refills the units."""
        for direct in (False, True):
            for graph in (False, True):
                with self.subTest(direct=direct, graph=graph):
                    self._check_request_unit_verify_commit(direct, graph)

    def _check_request_unit_verify_commit(self, direct, graph):
        from sglang.kernels.ops.mamba.inkling_sconv_triton import (
            save_intermediate_conv_windows,
        )
        from sglang.srt.speculative import spec_utils

        backend, _, pool, slots = self.make_backend(fused=True, slot_count=8)
        req_pool = backend.req_to_token_pool
        req_pool.req_index_to_mamba_index_mapping = torch.cat(
            [slots.new_zeros(1), slots[4:7]]
        ).to(torch.int32)
        # Request rows 1, 2, 3 hold units 2, 3, 1; row 0 names the padding sink, unit 0.
        table = torch.tensor([0, 2, 3, 1], dtype=torch.int32, device="cuda")
        backend._request_ids = SimpleNamespace(ids=lambda rows: table[rows])
        hybrid = InklingShortConvHybridAttnBackend.__new__(
            InklingShortConvHybridAttnBackend
        )
        hybrid.short_conv_backend = hybrid.linear_attn_backend = backend
        steps, n = 3, 3
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=n,
            req_pool_indices=torch.tensor([2, 3, 0], device="cuda"),
            mamba_track_indices=None,
            mamba_track_mask=None,
        )
        conv = pool.mamba_cache.conv[0]  # [layers, slots, W - 1, D]
        conv.copy_(torch.randn_like(conv, dtype=torch.float32))
        window = torch.zeros(
            conv.shape[0], 4, steps, *conv.shape[2:], dtype=conv.dtype, device="cuda"
        )
        hidden = torch.randn(n, steps, conv.shape[-1], device="cuda").to(conv.dtype)

        def verify():
            backend.init_forward_metadata_in_graph(batch)
            rows = backend.sconv_metadata.verify_scratch_rows
            for layer in range(conv.shape[0]):
                save_intermediate_conv_windows(
                    conv[layer], hidden, backend._cache_indices, window[layer],
                    n, steps, out_rows=rows,
                )  # fmt: skip

        params = SimpleNamespace(
            temporal=torch.empty(0, device="cuda"),
            intermediate_ssm=None,
            conv=[conv],
            intermediate_conv_window=[window],
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    InklingShortConvAttnBackend,
                    "_holds_verify_scratch",
                    return_value=True,
                )
            )
            stack.enter_context(
                patch.object(type(pool), "verify_scratch_by_request_unit", True)
            )
            stack.enter_context(
                patch.object(
                    pool,
                    "get_speculative_mamba2_params_all_layers",
                    return_value=params,
                    create=True,
                )
            )
            stack.enter_context(patch.object(backend, "_refresh_extend_metadata"))
            verify()
            if graph:
                captured = torch.cuda.CUDAGraph()
                with _capture(captured):
                    verify()
                # The replay's requests: other rows, units and slots.
                batch.req_pool_indices.copy_(torch.tensor([3, 1, 0], device="cuda"))
                window.zero_()
                captured.replay()
            else:
                batch.req_pool_indices = torch.tensor([3, 1, 0], device="cuda")
                verify()
            rows = batch.req_pool_indices
            state_slots = hybrid.forward_state_slots(n, None)
            self.assertEqual(state_slots.request_units.tolist(), [1, 2, -1])
            self.assertEqual(
                backend.sconv_metadata.verify_scratch_rows.tolist(), [1, 2, 0]
            )
            working = backend._translate_mamba_indices(
                req_pool.get_mamba_indices(rows)
            ).to(torch.int64)
            torch.testing.assert_close(state_slots.working.long(), working)
            # The windows each request saved, at its batch position.
            compact = torch.zeros(
                conv.shape[0], n, steps, *conv.shape[2:], dtype=conv.dtype,
                device="cuda",
            )  # fmt: skip
            for layer in range(conv.shape[0]):
                save_intermediate_conv_windows(
                    conv[layer], hidden, working.to(torch.int32), compact[layer],
                    n, steps,
                )  # fmt: skip
            last = torch.tensor([2, 0, -1], device="cuda")
            if direct:
                hybrid.update_mamba_state_after_mtp_verify(
                    last_correct_step_indices=last,
                    mamba_track_indices=None,
                    mamba_steps_to_track=None,
                    model=None,
                    req_pool_indices=rows,
                    state_slots=hybrid.forward_state_slots(n, None),
                )
            else:
                stack.enter_context(
                    patch.object(spec_utils, "mambaish_config", return_value=True)
                )
                worker = SimpleNamespace(
                    model_runner=SimpleNamespace(
                        model_config=None,
                        model=torch.nn.Module(),
                        attn_backend=hybrid,
                        token_to_kv_pool=SimpleNamespace(
                            layer_router=SimpleNamespace(part_view=lambda _: pool)
                        ),
                        runner_ids=SimpleNamespace(
                            request_ids=lambda: backend._request_ids
                        ),
                    )
                )
                spec_utils.commit_mamba_states_after_verify(
                    worker,
                    batch,
                    last + 1,
                    torch.zeros(n, steps, dtype=torch.int64, device="cuda"),
                    steps,
                    prepared_step_indices=(last, None),
                )
        for layer in range(conv.shape[0]):
            for seq in range(2):
                torch.testing.assert_close(
                    conv[layer, working[seq]],
                    compact[layer, seq, last[seq]],
                    rtol=0,
                    atol=0,
                )


if __name__ == "__main__":
    unittest.main()
