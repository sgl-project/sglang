"""CPU contracts for retained role resources and no-recompute admission."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.mode import DisaggregationMode as Mode
from sglang.srt.disaggregation.role_switch.local import (
    role_switch_admission as admission,
)
from sglang.srt.disaggregation.role_switch.local import (
    role_switch_resources as resources,
)
from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillOutcome,
)
from sglang.srt.mem_cache.kv.alloc.demand import PrefillWrite
from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class ResourceAndAdmissionTests(CustomTestCase):
    def test_eagle_extra_window_cannot_borrow_the_last_swa_page(self):
        """A whole input fitting without verify headroom must be refused with EAGLE."""
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        for speculative in (False, True):
            with self.subTest(speculative=speculative):
                allocator = SimpleNamespace(
                    page_size=256,
                    state=None,
                    size_full=65536,
                    size_swa=16896,
                    has_window_pool=True,
                    available_size=lambda: 65536,
                    full_available_size=lambda: 65536,
                    swa_available_size=lambda: 16896,
                    sliding_window_size=128,
                    req_ring=None,
                )
                cache = SimpleNamespace(
                    sliding_window_size=128,
                    supports_mamba=lambda: False,
                    evictable_size=lambda: 0,
                    full_evictable_size=lambda: 0,
                    swa_evictable_size=lambda: 0,
                    window_evictable_size=lambda name: 0,
                )
                s = SimpleNamespace(
                    _pd_prefill_quiesced=False,
                    token_to_kv_pool_allocator=allocator,
                    spec_algorithm=SpeculativeAlgorithm.EAGLE
                    if speculative
                    else SpeculativeAlgorithm.NONE,
                    spec_worker=SimpleNamespace(
                        speculative_num_steps=1, topk=1, speculative_num_draft_tokens=2
                    ),
                    _abort_unavailable=Mock(),
                )
                budget = SWAPrefillBudget(allocator, cache)
                adder = SimpleNamespace(
                    memory_budget=budget,
                    per_req_token_overhead=256,
                    ceil_paged_tokens=budget.ceil_paged_tokens,
                    can_run_list=[],
                )
                req = SimpleNamespace(
                    full_untruncated_fill_ids=[1] * 16384,
                    prefix_len=0,
                    sampling_params=SimpleNamespace(max_new_tokens=256),
                    output_ids=[],
                )
                original = Mock(
                    return_value=PrefillOutcome(
                        admitted=True, scan_verdict=AddReqResult.CONTINUE
                    )
                )
                with get_context().override_server_args():
                    result = admission.admit_whole_prefill(original, s, adder, req)
                self.assertEqual(
                    result.scan_verdict,
                    AddReqResult.OTHER if speculative else AddReqResult.CONTINUE,
                )
                self.assertEqual(result.admitted, not speculative)
                self.assertEqual(s._abort_unavailable.call_count, int(speculative))
                self.assertEqual(original.call_count, int(not speculative))

    def test_cleanup_socket_failure_does_not_mask_primary_startup_exception(self):
        from sglang.srt.disaggregation.role_switch.local import engine

        socket = Mock()
        socket.close.side_effect = RuntimeError("socket teardown failed")
        context = Mock()
        s = SimpleNamespace(_pd_snapshot_socket=socket, _pd_snapshot_context=context)
        with (
            get_context().override_server_args(),
            patch.object(
                engine,
                "handle_pd_role_switch",
                side_effect=RuntimeError("primary startup failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "primary startup failure"),
        ):
            resources.prepare_startup(s)
        context.term.assert_called_once()
        self.assertTrue(s._pd_resource_cleanup_failed)

    def test_successful_startup_publishes_first_frame_without_input_pass(self):
        from sglang.srt.disaggregation.role_switch.local import (
            engine,
            role_switch_control,
        )

        s = SimpleNamespace(
            tp_worker=SimpleNamespace(get_decode_cuda_graph_bs=lambda: [1, 2])
        )
        with (
            get_context().override_server_args(),
            patch.object(
                engine,
                "handle_pd_role_switch",
                return_value=SimpleNamespace(success=True),
            ),
            patch.object(role_switch_control, "publish_local_snapshot") as publish,
        ):
            resources.prepare_startup(s)
            publish.assert_called_once_with(s, force=True)
            self.assertEqual(s._pd_role_epoch, 0)

    def test_transport_init_rejects_wrong_private_state(self):
        s = SimpleNamespace()
        token = resources._building_role.set(s)
        try:
            with self.assertRaisesRegex(RuntimeError, "private state contract"):
                resources.transport_init(
                    lambda obj, **kw: setattr(obj, "_engine", None),
                    SimpleNamespace(),
                    engine=object(),
                )
        finally:
            resources._building_role.reset(token)

    def test_cleanup_retains_registry_during_teardown_then_allows_new_engine(self):
        engine = Mock()
        engine.batch_deregister.return_value = 0
        shared = resources.SharedRegistrationEngine(engine)
        shared.batch_register([1], [10])
        s = SimpleNamespace(_pd_registration_engine=shared)

        def teardown():
            self.assertIn("prefill", s._pd_role_resources)
            shared.batch_deregister([1])

        s._pd_role_resources = {
            "prefill": {
                "disagg_prefill_bootstrap_queue": SimpleNamespace(
                    kv_manager=SimpleNamespace(teardown=teardown)
                )
            }
        }
        resources.cleanup_resources(s)
        self.assertIsNone(s._pd_registration_engine)
        token = resources._building_role.set(s)
        try:
            from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport

            transport = MooncakeTransport.__new__(MooncakeTransport)
            resources.transport_init(
                MooncakeTransport.__init__, transport, engine=Mock()
            )
            self.assertIs(transport._engine, s._pd_registration_engine)
        finally:
            resources._building_role.reset(token)

    def test_native_partial_register_failure_requires_exit_even_after_cleanup(self):
        live = {}

        def partial(ptrs, lengths):
            live[ptrs[0]] = lengths[0]
            raise RuntimeError("native partial registration")

        native = Mock(batch_register=partial)
        shared = resources.SharedRegistrationEngine(native)
        s = SimpleNamespace(_pd_registration_engine=shared)
        with self.assertRaisesRegex(RuntimeError, "native partial"):
            shared.batch_register([1, 2], [10, 20])
        self.assertEqual(live, {1: 10})
        self.assertFalse(shared.regions)
        resources.cleanup_resources(s)
        self.assertIs(s._pd_registration_engine, shared)
        token = resources._building_role.set(s)
        try:
            with self.assertRaisesRegex(RuntimeError, "process exit required"):
                resources.transport_init(Mock(), SimpleNamespace(), engine=native)
        finally:
            resources._building_role.reset(token)

    def test_mixed_prefix_and_carry_reservations_are_per_pass_not_persistent(self):
        from sglang.srt.disaggregation.role_switch.local import (
            role_switch_pending as pending,
        )

        allocator = SimpleNamespace(
            page_size=256,
            state=None,
            size_full=50000,
            size_swa=50000,
            has_window_pool=True,
            available_size=lambda: 50000,
            full_available_size=lambda: 50000,
            swa_available_size=lambda: 50000,
            sliding_window_size=128,
            req_ring=None,
        )
        cache = SimpleNamespace(
            sliding_window_size=128,
            supports_mamba=lambda: False,
            evictable_size=lambda: 0,
            full_evictable_size=lambda: 0,
            swa_evictable_size=lambda: 0,
            window_evictable_size=lambda name: 0,
        )
        s = SimpleNamespace(
            _pd_prefill_quiesced=False,
            token_to_kv_pool_allocator=allocator,
            disaggregation_mode=Mode.PREFILL,
            page_size=256,
            disagg_carry_queue=[
                SimpleNamespace(
                    origin_input_ids=[1] * 512,
                    sampling_params=SimpleNamespace(max_new_tokens=128),
                )
            ],
        )
        with (
            get_context().override_server_args(),
            patch.object(pending, "dsv4_role_switch_enabled", return_value=True),
        ):
            for _ in range(2):
                budget = SWAPrefillBudget(allocator, cache)
                self.assertEqual(budget.total_offset, 0)
                adder = SimpleNamespace(
                    memory_budget=budget,
                    per_req_token_overhead=256,
                    ceil_paged_tokens=budget.ceil_paged_tokens,
                    can_run_list=[],
                    kv_awaiting_transfer=False,
                )
                pending.reserve_carry_decode(s, adder)
                expected = 256  # one owner's page-rounded remaining carry growth
                for prefix in (512, 0):
                    req = SimpleNamespace(
                        full_untruncated_fill_ids=[1] * 4096,
                        prefix_len=prefix,
                        sampling_params=SimpleNamespace(max_new_tokens=128),
                        output_ids=[],
                    )

                    def first_chunk(adder, req):
                        adder.can_run_list.append(req)
                        budget.reserve(
                            budget.price(
                                PrefillWrite(extend_input_len=512, max_new_tokens=128)
                            )
                        )
                        return PrefillOutcome(
                            admitted=True, scan_verdict=AddReqResult.CONTINUE
                        )

                    admission.admit_whole_prefill(first_chunk, s, adder, req)
                    expected += budget.ceil_paged_tokens(4096 - prefix + 128) + 256
                    self.assertEqual(
                        (budget.total_offset, budget.current_offset, budget.swa_offset),
                        (expected,) * 3,
                    )
                # A rejected/unadmitted request adds no whole-input reservation.
                rejected = SimpleNamespace(**req.__dict__)
                admission.admit_whole_prefill(
                    lambda *args: PrefillOutcome(
                        admitted=False, scan_verdict=AddReqResult.OTHER
                    ),
                    s,
                    adder,
                    rejected,
                )
                self.assertEqual(
                    (budget.total_offset, budget.current_offset, budget.swa_offset),
                    (expected,) * 3,
                )

    def test_cleanup_is_scoped_idempotent_and_continues_after_manager_failure(self):
        from sglang.srt.disaggregation.common.conn import CommonKVReceiver
        from sglang.srt.disaggregation.role_switch.local import scheduler_hooks

        bad = Mock()
        bad.teardown.side_effect = RuntimeError("shutdown fault")
        good = Mock()
        receiver = object()
        other = SimpleNamespace()
        s = SimpleNamespace(
            _pd_role_resources={
                "prefill": {
                    "disagg_prefill_bootstrap_queue": SimpleNamespace(kv_manager=bad)
                },
                "decode": {
                    "disagg_decode_prealloc_queue": SimpleNamespace(kv_manager=good)
                },
            },
            _pd_snapshot_socket=Mock(),
            _pd_snapshot_context=Mock(),
        )
        socket, context = s._pd_snapshot_socket, s._pd_snapshot_context
        with (
            patch.dict(
                scheduler_hooks._receivers,
                {1: (receiver, s), 2: (object(), other)},
                clear=True,
            ),
            patch.object(CommonKVReceiver, "close_all_sockets") as global_close,
        ):
            resources.cleanup_resources(s)
            resources.cleanup_resources(s)
            self.assertEqual(set(scheduler_hooks._receivers), {2})
            global_close.assert_not_called()
        bad.teardown.assert_called_once()
        good.teardown.assert_called_once()
        socket.close.assert_called_once_with(linger=0)
        context.term.assert_called_once()

    def test_partial_initializer_and_failed_startup_keep_cleanup_ownership(self):
        from sglang.srt.disaggregation.role_switch.local import engine

        manager = Mock()
        s = SimpleNamespace(disaggregation_mode=Mode.PREFILL)

        def partial(s):
            s.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=manager)
            raise RuntimeError("partial build")

        with self.assertRaisesRegex(RuntimeError, "partial build"):
            resources.initialize_role(partial, s)
        with (
            get_context().override_server_args(),
            patch.object(
                engine,
                "handle_pd_role_switch",
                return_value=SimpleNamespace(success=False, message="startup fault"),
            ),
            self.assertRaisesRegex(RuntimeError, "startup fault"),
        ):
            resources.prepare_startup(s)
        manager.teardown.assert_called_once()
        self.assertFalse(s._pd_role_resources)

    def test_registration_validates_entire_batch_before_changing_leases(self):
        engine = Mock()
        engine.batch_deregister.return_value = 0
        shared = resources.SharedRegistrationEngine(engine)
        shared.batch_register([1, 2], [10, 20])
        before = dict(shared.regions)
        for ptrs, lengths in (([1, 3], [11, 30]), ([3, 3], [30, 30]), ([3], [])):
            with self.assertRaises(RuntimeError):
                shared.batch_register(ptrs, lengths)
            self.assertEqual(shared.regions, before)
        for ptrs in ([1, 1], [1, 99]):
            with self.assertRaisesRegex(RuntimeError, "underflow"):
                shared.batch_deregister(ptrs)
            self.assertEqual(shared.regions, before)
        engine.batch_deregister.assert_not_called()
        engine.batch_deregister.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "deregistration failed"):
            shared.batch_deregister([1])
        self.assertEqual(shared.regions, before)

    def test_failed_transport_register_cannot_release_another_roles_lease(self):
        from sglang.srt.disaggregation.mooncake.transport import (
            MooncakeTransport,
            Registration,
        )

        engine = Mock()
        shared = resources.SharedRegistrationEngine(engine)
        p, d = MooncakeTransport(engine=shared), MooncakeTransport(engine=shared)
        a = Registration(key="a", ptr=1, length=10, device=0)
        b = Registration(key="b", ptr=2, length=20, device=0)
        original = MooncakeTransport.register_all
        resources.transport_register(original, p, [a])
        engine.batch_register.side_effect = RuntimeError("register fault")
        with self.assertRaisesRegex(RuntimeError, "register fault"):
            resources.transport_register(original, d, [a, b])
        self.assertFalse(d._registrations)
        d.close()
        self.assertEqual(shared.regions, {1: (10, 1)})
        engine.batch_register.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "changed device"):
            resources.transport_register(
                original, d, [Registration(key="a", ptr=1, length=10, device=1)]
            )
        with self.assertRaisesRegex(RuntimeError, "process exit required"):
            resources.transport_register(original, d, [a])
        engine.batch_deregister.return_value = 0
        d.close()
        d.close()
        self.assertEqual(shared.regions, {1: (10, 1)})
        p.close()
        p.close()
        self.assertFalse(shared.regions)

    def test_failed_transport_close_preserves_ledger_for_explicit_retry(self):
        from sglang.srt.disaggregation.mooncake.transport import (
            MooncakeTransport,
            Registration,
        )

        engine = Mock()
        shared = resources.SharedRegistrationEngine(engine)
        transport = MooncakeTransport(engine=shared)
        transport.register_all([Registration(key="a", ptr=1, length=10, device=0)])
        engine.batch_deregister.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "deregistration failed"):
            resources.transport_deregister(
                MooncakeTransport.deregister, transport, ["a"]
            )
        self.assertEqual(transport._registrations, {"a": (1, 10)})
        self.assertEqual(shared.regions, {1: (10, 1)})
        engine.batch_deregister.return_value = 0
        resources.transport_deregister(MooncakeTransport.deregister, transport, ["a"])
        transport.close()
        self.assertFalse(transport._registrations)
        self.assertFalse(shared.regions)

    def test_impossible_output_budget_is_rejected_instead_of_waiting_forever(self):
        with get_context().override_server_args():
            rejected = []
            req = SimpleNamespace(
                full_untruncated_fill_ids=[1] * 1024,
                prefix_len=0,
                sampling_params=SimpleNamespace(max_new_tokens=512),
                output_ids=[],
            )
            scheduler = SimpleNamespace(
                _pd_prefill_quiesced=False,
                token_to_kv_pool_allocator=SimpleNamespace(
                    size_full=1280, size_swa=1280, has_window_pool=True
                ),
                _abort_unavailable=lambda req, message: rejected.append((req, message)),
            )
            adder = SimpleNamespace(
                per_req_token_overhead=256,
                ceil_paged_tokens=lambda n: (n + 255) // 256 * 256,
                memory_budget=object(),
            )
            result = admission.admit_whole_prefill(
                lambda *a: self.fail("impossible request was admitted"),
                scheduler,
                adder,
                req,
            )
            self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
            self.assertFalse(result.admitted)
            self.assertEqual(len(rejected), 1)
            self.assertIs(rejected[0][0], req)
            self.assertIn("fixed local role KV capacity", rejected[0][1])

    def test_shutdown_releases_both_retained_managers_before_original_cleanup(self):
        events = []
        p = SimpleNamespace(teardown=lambda: events.append("prefill"))
        d = SimpleNamespace(teardown=lambda: events.append("decode"))
        s = SimpleNamespace(
            _pd_role_resources={
                "prefill": {
                    "disagg_prefill_bootstrap_queue": SimpleNamespace(kv_manager=p)
                },
                "decode": {
                    "disagg_decode_prealloc_queue": SimpleNamespace(kv_manager=d)
                },
            }
        )
        resources.release_resources(lambda s: events.append("core"), s)
        self.assertEqual(events, ["prefill", "decode", "core"])
        self.assertFalse(s._pd_role_resources)

    def test_roles_reuse_metadata_and_manager_identity_after_round_trip(self):
        s = SimpleNamespace(
            disaggregation_mode=Mode.PREFILL,
            request_lists=lambda: {},
            disable_radix_cache=True,
        )
        created = []

        def build(s):
            created.append(s.disaggregation_mode)
            s.disagg_prefill_bootstrap_queue = object()
            s.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(8)
            s.disagg_metadata_buffers = object()

        resources.initialize_role(build, s)
        p = s.disagg_metadata_buffers
        resources.detach_role(lambda s: self.fail("manager torn down"), s)
        s.disaggregation_mode = Mode.DECODE
        resources.initialize_role(build, s)
        d = s.disagg_metadata_buffers
        resources.detach_role(lambda s: self.fail("manager torn down"), s)
        s.disaggregation_mode = Mode.PREFILL
        resources.initialize_role(build, s)
        self.assertIs(s.disagg_metadata_buffers, p)
        s.disaggregation_mode = Mode.DECODE
        resources.initialize_role(build, s)
        self.assertIs(s.disagg_metadata_buffers, d)
        self.assertEqual(created, [Mode.PREFILL, Mode.DECODE])
        s.req_to_metadata_buffer_idx_allocator.alloc()
        with self.assertRaisesRegex(RuntimeError, "live PD metadata"):
            resources.detach_role(lambda s: None, s)

    def test_partial_input_cannot_overcommit_full_or_window_pool(self):
        with get_context().override_server_args():
            for full, window in ((12000, 40000), (40000, 12000), (40000, 40000)):
                with self.subTest(full=full, window=window):
                    allocator = SimpleNamespace(
                        page_size=256,
                        state=None,
                        has_window_pool=True,
                        available_size=lambda: full,
                        full_available_size=lambda: full,
                        swa_available_size=lambda: window,
                        sliding_window_size=128,
                        req_ring=None,
                    )
                    cache = SimpleNamespace(
                        sliding_window_size=128,
                        supports_mamba=lambda: False,
                        evictable_size=lambda: 0,
                        full_evictable_size=lambda: 0,
                        swa_evictable_size=lambda: 0,
                        window_evictable_size=lambda name: 0,
                    )
                    budget = SWAPrefillBudget(allocator, cache)
                    adder = SimpleNamespace(
                        memory_budget=budget,
                        per_req_token_overhead=256,
                        ceil_paged_tokens=budget.ceil_paged_tokens,
                        can_run_list=[],
                    )
                    s = SimpleNamespace(
                        _pd_prefill_quiesced=False, token_to_kv_pool_allocator=allocator
                    )
                    req = SimpleNamespace(
                        full_untruncated_fill_ids=[1] * 16384,
                        prefix_len=0,
                        sampling_params=SimpleNamespace(max_new_tokens=128),
                        output_ids=[],
                    )

                    def start(adder, req):
                        adder.can_run_list.append(req)
                        budget.reserve(
                            budget.price(
                                PrefillWrite(extend_input_len=8192, max_new_tokens=128)
                            )
                        )
                        return PrefillOutcome(
                            admitted=True, scan_verdict=AddReqResult.CONTINUE
                        )

                    result = admission.admit_whole_prefill(start, s, adder, req)
                    if min(full, window) < 16384:
                        self.assertEqual(result.scan_verdict, AddReqResult.NO_TOKEN)
                        self.assertFalse(result.admitted)
                        self.assertFalse(adder.can_run_list)
                    else:
                        self.assertIn(req, adder.can_run_list)
                        self.assertGreaterEqual(budget.total_offset, 16896)
                        self.assertGreaterEqual(budget.current_offset, 16896)
                        self.assertGreaterEqual(budget.swa_offset, 16896)

    def test_continuation_does_not_lend_its_future_rows_to_waiting_work(self):
        adder = SimpleNamespace(_pd_continuation_pass=True)
        result = admission.admit_whole_prefill(
            lambda *a: self.fail("new work consumed a continuation reservation"),
            SimpleNamespace(_pd_prefill_quiesced=False),
            adder,
            object(),
        )
        self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
        self.assertFalse(result.admitted)

    def test_transports_share_registration_until_last_role_releases(self):
        from sglang.srt.disaggregation.mooncake.buffers import (
            BufferKind,
            MooncakeBufferKey,
        )
        from sglang.srt.disaggregation.mooncake.transport import (
            MooncakeTransport,
            Registration,
        )

        class Engine:
            def __init__(self):
                self.live = {}
                self.registers = []

            def batch_register(self, ptrs, lengths):
                for p, n in zip(ptrs, lengths):
                    if p in self.live:
                        raise RuntimeError("duplicate registration")
                    self.live[p] = n
                    self.registers.append(p)

            def batch_deregister(self, ptrs):
                for p in ptrs:
                    del self.live[p]

        engine = Engine()
        shared = resources.SharedRegistrationEngine(engine)
        p, d = MooncakeTransport(engine=shared), MooncakeTransport(engine=shared)
        key = MooncakeBufferKey(BufferKind.KV, 0)
        for transport in (p, d):
            transport.register_all(
                [Registration(key=key, ptr=1024, length=4096, device=0)]
            )
        self.assertEqual(engine.registers, [1024])
        self.assertEqual(shared.regions[1024], (4096, 2))
        p.close()
        self.assertEqual(engine.live, {1024: 4096})
        d.close()
        self.assertFalse(engine.live)
        self.assertFalse(shared.regions)

    def test_startup_requires_retained_decode_graph_and_restores_epoch(self):
        from sglang.srt.disaggregation.role_switch.local import engine

        with get_context().override_server_args():
            for capture in ([], [1, 2, 4]):
                s = SimpleNamespace(
                    tp_worker=SimpleNamespace(get_decode_cuda_graph_bs=lambda: capture)
                )
                transitions = []

                def flip(scheduler, req):
                    transitions.append(req.new_role)
                    scheduler._pd_role_epoch = len(transitions)
                    scheduler._event_loop_should_restart = True
                    return SimpleNamespace(success=True)

                with patch.object(engine, "handle_pd_role_switch", side_effect=flip):
                    if capture:
                        resources.prepare_startup(s)
                        self.assertEqual(s._pd_role_epoch, 0)
                        self.assertFalse(s._event_loop_should_restart)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "did not capture"):
                            resources.prepare_startup(s)
                self.assertEqual(transitions, ["decode", "prefill"])

    def test_queue_exhaustion_requires_every_rank_and_respects_dwell(self):
        import time
        from dataclasses import replace

        from sglang.srt.disaggregation.role_switch.local.role_switch_controller import (
            RoleSwitchController,
            RoleSwitchControllerConfig,
        )
        from sglang.srt.disaggregation.role_switch.local.role_switch_policy import (
            create_policy,
        )

        cfg = RoleSwitchControllerConfig(2)
        controller = RoleSwitchController(SimpleNamespace(), cfg)
        controller.role = "prefill"
        controller.entered_at = time.monotonic() - 10
        for rank in controller.expected_ranks:
            controller.snapshots[rank] = dict(
                rank=rank,
                epoch=controller.epoch,
                role="prefill",
                published_at=time.monotonic(),
                safe_to_switch=True,
                ready_carry_count=1,
                oldest_ready_age_s=0,
                prefill_capacity_blocked=False,
                unhealthy=False,
                queues=dict(waiting=0, chunked=0, bootstrap=0, room_waiters=0),
            )
        policy = create_policy("prefill_first")
        self.assertEqual(
            policy.choose_target(controller.cached_status(), cfg), "decode"
        )
        for name in ("waiting", "chunked", "bootstrap", "room_waiters"):
            queue = controller.snapshots[controller.expected_ranks[-1]]["queues"]
            queue[name] = 1
            self.assertIsNone(policy.choose_target(controller.cached_status(), cfg))
            queue[name] = 0
        self.assertIsNone(
            policy.choose_target(
                controller.cached_status(), replace(cfg, min_role_dwell_s=100)
            )
        )


if __name__ == "__main__":
    unittest.main()
