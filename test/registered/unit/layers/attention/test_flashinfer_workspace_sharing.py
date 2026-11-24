"""CPU unit tests for FlashInfer (0.7.2+) workspace sharing & pinned staging rings:
- Immediate per-wrapper `reset_workspace_buffer()` strictly before first `plan()` & capture
- Rebinding `_pin_memory_int_workspace_buffer` strictly AFTER `reset_workspace_buffer()`
- Single `torch.cuda.empty_cache()` after wrapper setup & strictly before CUDA Graph capture
- Strictly separate `slot_key`s for BOTH GPU int workspaces AND `ring_size=3` CPU pinned rings
  across target_verify, draft_extend, target_decode, full_cg_prefill, eager wrappers, and
  draft_step_{0..S-2}, shared across all captured bs buckets and mutually exclusive adaptive states
- Never rotating GPU `_int_workspace_buffer` pointers at replay time
- `ring_size=3` zero-stall overlap + wraparound event.synchronize() against in-flight H2D DMA
- Graceful opt-out when MetadataGlueGraph is enabled, `requires_eager_metadata` integration
  with `MetadataGlueGraph(strict=True)`, CPU-only bypass, and graceful capture-time fallback
- Preservation of `partial.func` identity for `fast_decode_plan` & `fast_prefill_plan`
"""

import gc
import unittest
import weakref
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.attention import flashinfer_backend as fb_mod
from sglang.srt.layers.attention.flashinfer_backend import (
    _PINNED_STAGING_RING_SIZE,
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterPrefill,
    _get_shared_int_workspace_and_ring,
    _PinnedStagingRing,
    _plan_with_pinned_staging_fence,
    fast_prefill_plan,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Tiny stand-in workspace bytes for fast CPU tests (real production constant is 8 MiB)
_TEST_WS_BYTES = 1024


class _FakeFlashInfer072Wrapper:
    """Faithful stand-in for FlashInfer 0.7.2 Batch{Decode,Prefill}*Wrapper:
    - __init__ allocates private GPU int workspace + private pinned CPU buffer
    - reset_workspace_buffer(float_ws, int_ws) replaces device buffers AND
      unconditionally allocates a brand-new private pinned CPU buffer (matching
      flashinfer/decode.py:1537 and flashinfer/prefill.py:2248, 4257).
    """

    live_temp_device_refs: list[weakref.ref] = []
    live_reset_pinned_refs: list[weakref.ref] = []
    events_log: list[tuple[str, int]] = []

    def __init__(
        self,
        float_workspace_buffer,
        kv_layout="NHD",
        *,
        use_cuda_graph=False,
        **kwargs,
    ):
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self.is_cuda_graph_enabled = use_cuda_graph
        self._backend = kwargs.get("backend", "fa2")
        self._custom_mask_buf = kwargs.get("custom_mask_buf", None)
        self._paged_kv_indices_buf = kwargs.get(
            "paged_kv_indices_buffer", kwargs.get("paged_kv_indices_buf", None)
        )
        self._int_workspace_buffer = torch.empty(
            (_TEST_WS_BYTES,), dtype=torch.uint8, device=self.device
        )
        self._pin_memory_int_workspace_buffer = torch.empty(
            (_TEST_WS_BYTES,), dtype=torch.uint8, device="cpu"
        )
        self.init_temp_ref = weakref.ref(self._int_workspace_buffer)
        self.reset_calls = 0
        self.plan_calls = 0
        self.planned_payloads = []
        self.seen_int_ws_ptrs = []
        self.seen_pinned_ptrs = []
        self.__class__.live_temp_device_refs.append(self.init_temp_ref)
        self.__class__.events_log.append(("init", id(self)))

    def reset_workspace_buffer(self, float_workspace_buffer, int_workspace_buffer):
        self.reset_calls += 1
        self._float_workspace_buffer = float_workspace_buffer
        self._int_workspace_buffer = int_workspace_buffer
        # FlashInfer 0.7.2 unconditionally allocates a new private pinned buffer!
        fresh_pinned = torch.empty(
            int_workspace_buffer.shape,
            dtype=int_workspace_buffer.dtype,
            device="cpu",
        )
        self._pin_memory_int_workspace_buffer = fresh_pinned
        self.reset_pinned_ref = weakref.ref(fresh_pinned)
        self.__class__.live_reset_pinned_refs.append(self.reset_pinned_ref)
        self.__class__.events_log.append(("reset", id(self)))

    def begin_forward(self, *args, **kwargs):
        self.plan_calls += 1
        self.seen_int_ws_ptrs.append(self._int_workspace_buffer.data_ptr())
        self.seen_pinned_ptrs.append(self._pin_memory_int_workspace_buffer.data_ptr())
        self.__class__.events_log.append(("plan", id(self)))
        # Write marker into pinned buffer and copy into device int workspace
        tag = kwargs.pop("_test_payload", self.plan_calls) & 0xFF
        self._pin_memory_int_workspace_buffer[0] = tag
        self._int_workspace_buffer[0] = self._pin_memory_int_workspace_buffer[0]
        self.planned_payloads.append(tag)
        return tag


class _SimAsyncStream:
    """Faithful FIFO CUDA stream simulator tracking in-flight async H2D DMAs
    and reusable CUDA Events by monotonic stream sequence number."""

    def __init__(self):
        self.enqueued_seq: int = 0
        self.completed_seq: int = 0
        self.queue: list[tuple[int, int]] = []  # (seq, pinned_ptr)

    def enqueue_h2d(self, pinned_ptr: int) -> int:
        self.enqueued_seq += 1
        self.queue.append((self.enqueued_seq, pinned_ptr))
        return self.enqueued_seq

    def advance_to(self, seq: int) -> None:
        if seq > self.completed_seq:
            self.completed_seq = seq
            self.queue = [(s, p) for s, p in self.queue if s > self.completed_seq]

    def is_pinned_in_flight(self, pinned_ptr: int) -> bool:
        return any(
            ptr == pinned_ptr and seq > self.completed_seq for seq, ptr in self.queue
        )


class _SimCudaEvent:
    def __init__(self, stream: _SimAsyncStream | None = None):
        self._stream = stream
        self._seq: int = 0
        self.recorded_streams = []
        self.sync_calls = 0

    def record(self, stream: _SimAsyncStream):
        self._stream = stream
        self._seq = stream.enqueued_seq
        self.recorded_streams.append(stream)

    def query(self) -> bool:
        if self._stream is None:
            return True
        return self._stream.completed_seq >= self._seq

    def synchronize(self):
        self.sync_calls += 1
        if self._stream is not None:
            self._stream.advance_to(self._seq)


def _make_minimal_backend(
    *,
    num_wrappers: int = 1,
    init_new_workspace: bool = False,
    draft_step_idx: int | None = None,
    float_ws: torch.Tensor | None = None,
) -> FlashInferAttnBackend:
    b = object.__new__(FlashInferAttnBackend)
    b.num_wrappers = num_wrappers
    b.decode_backend = "fa2"
    b.prefill_backend = "fa2"
    b.decode_use_tensor_cores = True
    b.skip_prefill = False
    b.max_context_len = 16
    b.workspace_buffer = (
        float_ws
        if float_ws is not None
        else torch.empty((_TEST_WS_BYTES,), dtype=torch.uint8, device="cpu")
    )
    b._draft_step_idx = draft_step_idx
    b._int_workspace_domain = b._resolve_int_workspace_domain(init_new_workspace)
    b._uses_shared_int_workspace = False
    b._emptied_cache_before_capture = False
    b.kv_indptr = [torch.zeros((65,), dtype=torch.int32) for _ in range(num_wrappers)]
    b.kv_last_page_len = torch.ones((65,), dtype=torch.int32)
    b.cuda_graph_kv_indices = [
        torch.zeros((128,), dtype=torch.int32) for _ in range(num_wrappers)
    ]
    b.cuda_graph_custom_mask = torch.zeros((128,), dtype=torch.uint8)
    b.cuda_graph_qk_indptr = [
        torch.zeros((65,), dtype=torch.int32) for _ in range(num_wrappers)
    ]
    b.cuda_graph_qo_indptr = [
        torch.zeros((65,), dtype=torch.int32) for _ in range(num_wrappers)
    ]
    b.decode_cuda_graph_metadata = {}
    b.prefill_cuda_graph_metadata = {}
    b.draft_extend_cuda_graph_metadata = {}
    b.full_cg_prefill_wrappers = None
    b.indices_updater_prefill = SimpleNamespace(
        num_qo_heads=4, num_kv_heads=2, head_dim=64
    )
    return b


class TestFlashInferWorkspaceSharing(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        _FakeFlashInfer072Wrapper.live_temp_device_refs.clear()
        _FakeFlashInfer072Wrapper.live_reset_pinned_refs.clear()
        _FakeFlashInfer072Wrapper.events_log.clear()

    def test_immediate_per_wrapper_reset_rebind_and_separate_slot_keys(self):
        """Every wrapper must reset immediately on construction, rebind pinned
        staging AFTER reset_workspace_buffer, reclaim temporary buffers, share
        GPU int + 3-slot pinned ring across all bs & adaptive states, and keep
        target_verify / draft_extend / target_decode / draft_step_{i} strictly
        separate."""
        with (
            patch.object(fb_mod, "_FLASHINFER_INT_WORKSPACE_BYTES", _TEST_WS_BYTES),
            patch.object(
                fb_mod,
                "BatchDecodeWithPagedKVCacheWrapper",
                _FakeFlashInfer072Wrapper,
                create=True,
            ),
            patch.object(
                fb_mod,
                "BatchPrefillWithPagedKVCacheWrapper",
                _FakeFlashInfer072Wrapper,
                create=True,
            ),
            patch.object(
                fb_mod,
                "BatchPrefillWithRaggedKVCacheWrapper",
                _FakeFlashInfer072Wrapper,
                create=True,
            ),
        ):
            target_state_a = _make_minimal_backend()
            target_state_b = _make_minimal_backend(
                float_ws=target_state_a.workspace_buffer
            )
            extend_state_a = _make_minimal_backend(
                float_ws=target_state_a.workspace_buffer
            )
            extend_state_b = _make_minimal_backend(
                float_ws=target_state_a.workspace_buffer
            )
            draft_step0_a = _make_minimal_backend(
                draft_step_idx=0, float_ws=target_state_a.workspace_buffer
            )
            draft_step1_a = _make_minimal_backend(
                draft_step_idx=1, float_ws=target_state_a.workspace_buffer
            )
            draft_step0_b = _make_minimal_backend(
                draft_step_idx=0, float_ws=target_state_a.workspace_buffer
            )

            spec_with_mask = SimpleNamespace(
                custom_mask=torch.ones(4, dtype=torch.bool)
            )
            for bs in (1, 8, 64):
                target_state_a._prepare_cuda_graph_metadata(
                    bs, bs, ForwardMode.DECODE, None
                )
                target_state_a._prepare_cuda_graph_metadata(
                    bs, bs * 2, ForwardMode.TARGET_VERIFY, spec_with_mask
                )
                target_state_b._prepare_cuda_graph_metadata(
                    bs, bs * 4, ForwardMode.TARGET_VERIFY, spec_with_mask
                )
                extend_state_a._prepare_cuda_graph_metadata(
                    bs, bs * 2, ForwardMode.DRAFT_EXTEND_V2, None
                )
                extend_state_b._prepare_cuda_graph_metadata(
                    bs, bs * 4, ForwardMode.DRAFT_EXTEND_V2, None
                )
                draft_step0_a._prepare_cuda_graph_metadata(
                    bs, bs, ForwardMode.DECODE, None
                )
                draft_step1_a._prepare_cuda_graph_metadata(
                    bs, bs, ForwardMode.DECODE, None
                )
                draft_step0_b._prepare_cuda_graph_metadata(
                    bs, bs, ForwardMode.DECODE, None
                )

        # 1. Immediate per-wrapper invariant: every ("init", wid) is IMMEDIATELY
        # followed by ("reset", wid) — never deferred after a batch loop!
        log = _FakeFlashInfer072Wrapper.events_log
        self.assertGreater(len(log), 0)
        self.assertEqual(len(log) % 2, 0)
        for idx in range(0, len(log), 2):
            self.assertEqual(log[idx][0], "init")
            self.assertEqual(log[idx + 1], ("reset", log[idx][1]))

        # 2. All temporary __init__ GPU int buffers AND reset_workspace_buffer
        # private pinned buffers were dropped & reclaimed!
        gc.collect()
        self.assertTrue(
            all(
                ref() is None for ref in _FakeFlashInfer072Wrapper.live_temp_device_refs
            ),
            "Temporary __init__ GPU int workspaces leaked!",
        )
        self.assertTrue(
            all(
                ref() is None
                for ref in _FakeFlashInfer072Wrapper.live_reset_pinned_refs
            ),
            "Temporary reset_workspace_buffer() private pinned buffers leaked!",
        )

        # 3. Same slot_key shares GPU int workspace & 3-slot pinned ring across
        # all bs (1, 8, 64) AND mutually exclusive adaptive states (state_a vs state_b)
        tv_1a = target_state_a.prefill_cuda_graph_metadata[1][0]
        tv_64a = target_state_a.prefill_cuda_graph_metadata[64][0]
        tv_64b = target_state_b.prefill_cuda_graph_metadata[64][0]
        self.assertEqual(
            tv_1a._int_workspace_buffer.data_ptr(),
            tv_64a._int_workspace_buffer.data_ptr(),
        )
        self.assertEqual(
            tv_1a._int_workspace_buffer.data_ptr(),
            tv_64b._int_workspace_buffer.data_ptr(),
        )
        self.assertIs(
            tv_1a._sglang_pinned_staging_ring, tv_64b._sglang_pinned_staging_ring
        )
        self.assertEqual(tv_1a._sglang_pinned_staging_ring.ring_size, 3)

        de_1a = extend_state_a.draft_extend_cuda_graph_metadata[1][0]
        de_64b = extend_state_b.draft_extend_cuda_graph_metadata[64][0]
        self.assertEqual(
            de_1a._int_workspace_buffer.data_ptr(),
            de_64b._int_workspace_buffer.data_ptr(),
        )
        self.assertIs(
            de_1a._sglang_pinned_staging_ring, de_64b._sglang_pinned_staging_ring
        )

        td_1 = target_state_a.decode_cuda_graph_metadata[1][0]
        ds0_a = draft_step0_a.decode_cuda_graph_metadata[1][0]
        ds0_b = draft_step0_b.decode_cuda_graph_metadata[64][0]
        ds1_a = draft_step1_a.decode_cuda_graph_metadata[1][0]
        self.assertEqual(
            ds0_a._int_workspace_buffer.data_ptr(),
            ds0_b._int_workspace_buffer.data_ptr(),
        )
        self.assertIs(
            ds0_a._sglang_pinned_staging_ring, ds0_b._sglang_pinned_staging_ring
        )

        # 4. Strictly separate GPU int buffers AND CPU pinned rings across distinct slot_keys
        distinct_wrappers = [tv_1a, de_1a, td_1, ds0_a, ds1_a]
        gpu_ptrs = [w._int_workspace_buffer.data_ptr() for w in distinct_wrappers]
        ring_ids = [id(w._sglang_pinned_staging_ring) for w in distinct_wrappers]
        self.assertEqual(
            len(set(gpu_ptrs)),
            len(distinct_wrappers),
            "target_verify/draft_extend/target_decode/draft_step_0/draft_step_1 must NEVER alias GPU int workspaces!",
        )
        self.assertEqual(
            len(set(ring_ids)),
            len(distinct_wrappers),
            "target_verify/draft_extend/target_decode/draft_step_0/draft_step_1 must NEVER alias pinned staging rings!",
        )

    def test_single_empty_cache_strictly_before_capture(self):
        """`init_forward_metadata_out_graph(..., in_capture=True)` must call
        `torch.cuda.empty_cache()` exactly once per backend right after wrapper
        setup and before capture begins, never repeating on every bucket."""
        backend = _make_minimal_backend()
        backend.indices_updater_prefill = SimpleNamespace(update=lambda *a, **kw: None)
        backend.use_sliding_window_kv_pool = False
        backend.dispatch_reason = None
        backend.flashinfer_kv_cache_dtype = torch.bfloat16

        with (
            patch.object(fb_mod, "_FLASHINFER_INT_WORKSPACE_BYTES", _TEST_WS_BYTES),
            patch.object(
                fb_mod,
                "BatchPrefillWithPagedKVCacheWrapper",
                _FakeFlashInfer072Wrapper,
                create=True,
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.empty_cache") as mock_empty_cache,
        ):
            for bs in (64, 32, 16, 1):
                fb = SimpleNamespace(
                    batch_size=bs,
                    req_pool_indices=torch.zeros(bs, dtype=torch.int64),
                    seq_lens=torch.ones(bs, dtype=torch.int32),
                    seq_lens_cpu=torch.ones(bs, dtype=torch.int32),
                    seq_lens_sum=bs,
                    encoder_lens=None,
                    forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                    spec_info=None,
                    positions=torch.zeros(bs * 2, dtype=torch.int64),
                    kv_loc_plan=None,
                    iteration_ids=None,
                    ragged_verify_layout=None,
                    out_cache_loc=None,
                )
                backend.init_forward_metadata_out_graph(fb, in_capture=True)

        self.assertEqual(mock_empty_cache.call_count, 1)

    def test_multistep_draft_isolates_steps_and_negative_control_detects_clobber(self):
        """Planning steps 0..2 upfront before graph replay must preserve every
        step's distinct device int payload; aliasing steps 0 & 1 fails."""
        with (
            patch.object(fb_mod, "_FLASHINFER_INT_WORKSPACE_BYTES", _TEST_WS_BYTES),
            patch.object(
                fb_mod,
                "BatchDecodeWithPagedKVCacheWrapper",
                _FakeFlashInfer072Wrapper,
                create=True,
            ),
        ):
            steps = [_make_minimal_backend(draft_step_idx=i) for i in range(3)]
            wrappers = [b._create_decode_wrappers(bs=4, num_tokens=4)[0] for b in steps]

        # Plan all 3 steps upfront before any step replays
        for step_idx, w in enumerate(wrappers):
            _plan_with_pinned_staging_fence(
                w, w.begin_forward, _test_payload=10 + step_idx
            )
        # Replay reads every step's GPU int workspace in sequence
        observed = [int(w._int_workspace_buffer[0].item()) for w in wrappers]
        self.assertEqual(observed, [10, 11, 12])

        # Negative control: deliberately aliasing step 1 onto step 0's GPU int workspace clobbers step 0!
        wrappers[1]._int_workspace_buffer = wrappers[0]._int_workspace_buffer
        for step_idx, w in enumerate(wrappers):
            _plan_with_pinned_staging_fence(
                w, w.begin_forward, _test_payload=20 + step_idx
            )
        clobbered = [int(w._int_workspace_buffer[0].item()) for w in wrappers]
        self.assertNotEqual(clobbered, [20, 21, 22])
        self.assertEqual(clobbered[0], 21)

    def test_ring_size_3_zero_stall_overlap_and_wraparound_fence_and_fixed_gpu_ptr(
        self,
    ):
        """With ring_size=3 under simulated async H2D DMAs:
        - Plans 1, 2, 3 rotate slots 0 -> 1 -> 2 with ZERO host stalls and ZERO DMA races
        - Plan 4 wraps to slot 0 while slot 0's DMA is still in-flight -> calls
          event.synchronize() strictly BEFORE CPU overwrites buffers[0]
        - GPU `_int_workspace_buffer.data_ptr()` NEVER changes across all replays!"""
        with patch.object(fb_mod, "_FLASHINFER_INT_WORKSPACE_BYTES", _TEST_WS_BYTES):
            gpu_ws, ring = _get_shared_int_workspace_and_ring(
                device=torch.device("cpu"),
                domain="shared",
                slot_key="target_verify",
                wrapper_idx=0,
                num_bytes=_TEST_WS_BYTES,
            )
            self.assertEqual(ring.ring_size, _PINNED_STAGING_RING_SIZE)
            self.assertEqual(ring.ring_size, 3)

            w_bs4 = _FakeFlashInfer072Wrapper(
                torch.empty((_TEST_WS_BYTES,), dtype=torch.uint8)
            )
            w_bs4.reset_workspace_buffer(w_bs4._float_workspace_buffer, gpu_ws)
            w_bs4._pin_memory_int_workspace_buffer = ring.current_buffer()
            w_bs4._sglang_pinned_staging_ring = ring

            w_bs16 = _FakeFlashInfer072Wrapper(
                torch.empty((_TEST_WS_BYTES,), dtype=torch.uint8)
            )
            w_bs16.reset_workspace_buffer(w_bs16._float_workspace_buffer, gpu_ws)
            w_bs16._pin_memory_int_workspace_buffer = ring.current_buffer()
            w_bs16._sglang_pinned_staging_ring = ring

        stream = _SimAsyncStream()
        created_events: list[_SimCudaEvent] = []
        race_violations: list[int] = []

        def fake_event_ctor():
            ev = _SimCudaEvent(stream)
            created_events.append(ev)
            return ev

        def checked_plan(wrapper, tag: int):
            pinned_ptr = wrapper._pin_memory_int_workspace_buffer.data_ptr()
            # CRITICAL ASSERTION: pinned staging buffer MUST NOT still have an in-flight H2D DMA!
            if stream.is_pinned_in_flight(pinned_ptr):
                race_violations.append(tag)
            wrapper.begin_forward(_test_payload=tag)
            # Model native FlashInfer enqueuing async H2D reading this pinned buffer
            stream.enqueue_h2d(pinned_ptr)

        captured_gpu_ptr = w_bs4._int_workspace_buffer.data_ptr()

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_stream", return_value=stream),
            patch("torch.cuda.Event", side_effect=fake_event_ctor),
        ):
            # 3 consecutive plans (same-bs and cross-bs) -> slots 0, 1, 2 with 0 stalls!
            _plan_with_pinned_staging_fence(w_bs4, checked_plan, w_bs4, 1)
            _plan_with_pinned_staging_fence(w_bs4, checked_plan, w_bs4, 2)
            _plan_with_pinned_staging_fence(w_bs16, checked_plan, w_bs16, 3)

            self.assertEqual(ring.sync_count, 0)
            self.assertEqual(race_violations, [])
            self.assertEqual(len(created_events), 3)
            # Distinct pinned buffers used across all 3 overlapping calls
            used_ptrs_3 = [
                w_bs4.seen_pinned_ptrs[0],
                w_bs4.seen_pinned_ptrs[1],
                w_bs16.seen_pinned_ptrs[0],
            ]
            self.assertEqual(len(set(used_ptrs_3)), 3)

            # 4th..7th plans exercise TWO full ring wraparounds, verifying slot event
            # reuse (still only 3 CUDA Events allocated!) and zero staging DMA races.
            _plan_with_pinned_staging_fence(
                w_bs4, checked_plan, w_bs4, 4
            )  # wraps slot 0 -> sync #1
            self.assertEqual(ring.sync_count, 1)
            self.assertEqual(w_bs4.seen_pinned_ptrs[2], ring.buffers[0].data_ptr())
            # Slot 0's reused event was re-recorded at seq=4 and is still in flight
            self.assertIs(ring.events[0], created_events[0])
            self.assertFalse(ring.events[0].query())

            _plan_with_pinned_staging_fence(
                w_bs16, checked_plan, w_bs16, 5
            )  # wraps slot 1 -> sync #2
            _plan_with_pinned_staging_fence(
                w_bs4, checked_plan, w_bs4, 6
            )  # wraps slot 2 -> sync #3
            _plan_with_pinned_staging_fence(
                w_bs4, checked_plan, w_bs4, 7
            )  # 2nd wrap slot 0 -> sync #4
            self.assertEqual(ring.sync_count, 4)
            self.assertEqual(len(created_events), 3)
            self.assertEqual(race_violations, [])
            self.assertEqual(w_bs4.seen_pinned_ptrs[-1], ring.buffers[0].data_ptr())

        # GPU _int_workspace_buffer pointer NEVER rotated!
        self.assertTrue(all(ptr == captured_gpu_ptr for ptr in w_bs4.seen_int_ws_ptrs))
        self.assertTrue(all(ptr == captured_gpu_ptr for ptr in w_bs16.seen_int_ws_ptrs))

    def test_bypass_during_cpu_only_and_graceful_metadata_glue_opt_out(self):
        """Verify all fail-safe capture paths without raising hard RuntimeErrors:
        1. Bypass ring rotation and CUDA events when `not torch.cuda.is_available()`.
        2. Gracefully opt out of shared workspaces with a one-time warning when
           `SGLANG_ENABLE_METADATA_GLUE_GRAPH` is active.
        3. Expose `requires_eager_metadata = True` when shared workspaces are active
           so `MetadataGlueGraph(strict=True).run()` cleanly skips glue capture.
        4. Gracefully detach from the ring with a one-time warning (no RuntimeError)
           if `_plan_with_pinned_staging_fence` is entered under stream capture."""
        from sglang.srt.model_executor.runner.metadata_glue_graph import (
            MetadataGlueGraph,
        )

        ring = _PinnedStagingRing(
            ring_size=3, num_bytes=_TEST_WS_BYTES, pin_memory=False
        )
        w = _FakeFlashInfer072Wrapper(torch.empty((_TEST_WS_BYTES,), dtype=torch.uint8))
        w._pin_memory_int_workspace_buffer = ring.buffers[0]
        w._sglang_pinned_staging_ring = ring

        # 1. Real CPU-only host (torch.cuda.is_available() == False)
        self.assertFalse(torch.cuda.is_available())
        with patch(
            "torch.cuda.Event",
            side_effect=AssertionError("CUDA Event must not be created on CPU"),
        ):
            _plan_with_pinned_staging_fence(w, w.begin_forward, _test_payload=7)
        self.assertEqual(ring.cursor, 0)
        self.assertEqual(ring.events, [None, None, None])

        # 2. Startup opt-out when SGLANG_ENABLE_METADATA_GLUE_GRAPH is enabled
        backend_opt_out = _make_minimal_backend()
        w_opt = _FakeFlashInfer072Wrapper(backend_opt_out.workspace_buffer)
        orig_int_ptr = w_opt._int_workspace_buffer.data_ptr()
        fb_mod._WARNED_GLUE_OPT_OUT = False
        with (
            patch.object(
                fb_mod.envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH, "get", return_value=True
            ),
            patch.object(fb_mod.logger, "warning") as mock_warn,
        ):
            backend_opt_out._bind_wrapper_workspace(
                w_opt,
                float_workspace_buffer=backend_opt_out.workspace_buffer,
                slot_key="target_decode",
                wrapper_idx=0,
            )
            backend_opt_out._bind_wrapper_workspace(
                w_opt,
                float_workspace_buffer=backend_opt_out.workspace_buffer,
                slot_key="target_decode",
                wrapper_idx=0,
            )
        # Standard per-wrapper allocation kept untouched; warning emitted once
        self.assertEqual(w_opt._int_workspace_buffer.data_ptr(), orig_int_ptr)
        self.assertFalse(hasattr(w_opt, "_sglang_pinned_staging_ring"))
        self.assertFalse(backend_opt_out.requires_eager_metadata)
        self.assertEqual(mock_warn.call_count, 1)

        # 3. Active shared workspace -> requires_eager_metadata=True disables even strict MetadataGlueGraph
        backend_shared = _make_minimal_backend()
        w_shared = _FakeFlashInfer072Wrapper(backend_shared.workspace_buffer)
        backend_shared._bind_wrapper_workspace(
            w_shared,
            float_workspace_buffer=backend_shared.workspace_buffer,
            slot_key="target_decode",
            wrapper_idx=0,
        )
        self.assertTrue(backend_shared.requires_eager_metadata)
        backend_shared.attn_backend_list = None
        backend_shared.forward_metadata = object()
        eager_calls = []
        backend_shared.init_forward_metadata_out_graph = lambda _fb: eager_calls.append(
            1
        )

        glue = MetadataGlueGraph(device="cpu", strict=True)
        with patch(
            "torch.cuda.graph",
            side_effect=AssertionError(
                "strict MetadataGlueGraph must not enter capture"
            ),
        ):
            glue.run(backend_shared, object(), key=("bs", 4))
        self.assertTrue(glue.disabled)
        self.assertFalse(glue.is_captured(("bs", 4)))
        self.assertEqual(len(eager_calls), 1)

        # 4. Unexpected runtime stream capture -> graceful ring detachment + one-time warning (no RuntimeError)
        fb_mod._WARNED_CAPTURE_FALLBACK = False
        ring_cap = _PinnedStagingRing(
            ring_size=3, num_bytes=_TEST_WS_BYTES, pin_memory=False
        )
        w_cap = _FakeFlashInfer072Wrapper(
            torch.empty((_TEST_WS_BYTES,), dtype=torch.uint8)
        )
        w_cap._pin_memory_int_workspace_buffer = ring_cap.buffers[0]
        w_cap._sglang_pinned_staging_ring = ring_cap
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch(
                "torch.cuda.Event",
                side_effect=AssertionError(
                    "CUDA Event must not be created during stream capture"
                ),
            ),
            patch.object(fb_mod.logger, "warning") as mock_cap_warn,
        ):
            _plan_with_pinned_staging_fence(w_cap, w_cap.begin_forward, _test_payload=9)
        self.assertEqual(mock_cap_warn.call_count, 1)
        self.assertIsNone(w_cap._sglang_pinned_staging_ring)
        # Bound staging slot was popped from ring so other eager wrappers cannot overwrite it
        self.assertEqual(ring_cap.ring_size, 2)
        self.assertEqual(len(ring_cap.buffers), 2)
        self.assertNotIn(
            w_cap._pin_memory_int_workspace_buffer.data_ptr(),
            [b.data_ptr() for b in ring_cap.buffers],
        )
        self.assertEqual(len(w_cap.seen_pinned_ptrs), 1)

    def test_planner_call_sites_preserve_fast_plan_partial_identity(self):
        """Wrapping call sites in FlashInferIndicesUpdater{Decode,Prefill} must
        preserve `wrapper.begin_forward.func is fast_prefill_plan` and
        `wrapper.begin_forward.func == fast_decode_plan`."""
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferIndicesUpdaterDecode,
        )

        # 1. Prefill fast_prefill_plan detection
        w = _FakeFlashInfer072Wrapper(
            torch.empty((_TEST_WS_BYTES,), dtype=torch.uint8), use_cuda_graph=True
        )
        w.begin_forward = partial(fast_prefill_plan, w)
        self.assertTrue(hasattr(w.begin_forward, "func"))
        self.assertIs(w.begin_forward.func, fast_prefill_plan)

        seen_prefill = {}

        def fake_fast_prefill(self_w, *args, **kwargs):
            seen_prefill["called"] = True
            seen_prefill["qo_indptr_host"] = kwargs["qo_indptr_host"]
            seen_prefill["kv_lens_host"] = kwargs["kv_lens_host"]

        w.begin_forward = partial(fake_fast_prefill, w)
        updater = object.__new__(FlashInferIndicesUpdaterPrefill)
        updater.num_qo_heads = 4
        updater.num_kv_heads = 2
        updater.head_dim = 64
        updater.data_type = torch.bfloat16
        updater.q_data_type = torch.bfloat16
        updater.kv_last_page_len = torch.ones((4,), dtype=torch.int32)
        updater._swa_kv_pool = None
        updater.attn_backend = SimpleNamespace(
            runner_ids=SimpleNamespace(
                reads_are_translated=False,
                pack_read_stream=lambda *a, **kw: None,
            ),
            dq_paged_kernel_lens=None,
        )

        from sglang.srt.speculative.spec_info import SpecInput, SpecInputType

        class _DummySpec(SpecInput):
            def __init__(self):
                self.spec_input_type = SpecInputType.EAGLE_DRAFT_EXTEND
                self.num_tokens_per_req = 2

            def generate_attn_arg_prefill(self, **_kw):
                return (
                    torch.zeros(6, dtype=torch.int32),
                    torch.tensor([0, 3, 6], dtype=torch.int32),
                    torch.tensor([0, 2, 4], dtype=torch.int32),
                    None,
                )

        with patch.object(fb_mod, "fast_prefill_plan", fake_fast_prefill):
            updater.call_begin_forward(
                wrapper_ragged=None,
                wrapper_paged=w,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
                paged_kernel_lens=torch.tensor([3, 3], dtype=torch.int32),
                paged_kernel_lens_sum=6,
                seq_lens=torch.tensor([3, 3], dtype=torch.int32),
                prefix_lens=None,
                kv_start_idx=None,
                kv_indptr=torch.zeros(3, dtype=torch.int32),
                qo_indptr=torch.zeros(3, dtype=torch.int32),
                use_ragged=False,
                spec_info=_DummySpec(),
                seq_lens_cpu=torch.tensor([3, 3], dtype=torch.int32),
                plan=None,
            )

        self.assertTrue(seen_prefill.get("called"))
        self.assertEqual(seen_prefill["qo_indptr_host"].tolist(), [0, 2, 4])
        self.assertEqual(seen_prefill["kv_lens_host"].tolist(), [3, 3])

        # 2. Decode fast_decode_plan detection
        w_dec = _FakeFlashInfer072Wrapper(
            torch.empty((_TEST_WS_BYTES,), dtype=torch.uint8), use_cuda_graph=True
        )
        seen_decode = {}

        def fake_fast_decode(self_w, *args, **kwargs):
            seen_decode["called"] = True
            seen_decode["global_override_indptr_cpu"] = kwargs[
                "global_override_indptr_cpu"
            ]

        w_dec.begin_forward = partial(fake_fast_decode, w_dec)
        self.assertTrue(hasattr(w_dec.begin_forward, "func"))
        self.assertEqual(w_dec.begin_forward.func, fake_fast_decode)
        dec_updater = object.__new__(FlashInferIndicesUpdaterDecode)
        dec_updater.num_qo_heads = 4
        dec_updater.num_kv_heads = 2
        dec_updater.head_dim = 64
        dec_updater.data_type = torch.bfloat16
        dec_updater.q_data_type = torch.bfloat16
        dec_updater.kv_last_page_len = torch.ones((4,), dtype=torch.int32)
        dec_updater._swa_kv_pool = None
        dec_updater.attn_backend = SimpleNamespace(
            runner_ids=SimpleNamespace(
                reads_are_translated=False,
                pack_read_stream=lambda *a, **kw: None,
            ),
            dq_paged_kernel_lens=None,
            model_runner=SimpleNamespace(is_hybrid_swa=False),
            decode_wrappers=[w_dec],
        )

        w_dec._paged_kv_indices_buf = torch.zeros(16, dtype=torch.int32)
        with patch.object(fb_mod, "fast_decode_plan", fake_fast_decode, create=True):
            dec_updater.call_begin_forward(
                wrapper=w_dec,
                paged_kernel_lens=torch.tensor([4, 6], dtype=torch.int32),
                paged_kernel_lens_sum=10,
                kv_indptr=torch.zeros(3, dtype=torch.int32),
                kv_start_idx=None,
                spec_info=None,
                seq_lens_cpu=torch.tensor([4, 6], dtype=torch.int32),
                use_sliding_window_kv_pool=False,
                plan=None,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            )

        self.assertTrue(seen_decode.get("called"))
        self.assertEqual(seen_decode["global_override_indptr_cpu"].tolist(), [0, 4, 10])


if __name__ == "__main__":
    unittest.main()
