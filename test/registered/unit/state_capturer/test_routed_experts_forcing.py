"""Routed-experts forcing with fake capture tables, and its forced top-k."""

import contextlib
import errno
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.layers.moe.topk import (
    TopK,
    TopKConfig,
    biased_topk_impl,
    fused_topk_softmax_torch_raw_logits,
    fused_topk_torch_native,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.state_capturer.routed_experts_forcing import (
    REFUSED_DISABLED,
    REFUSED_NO_RETURN_ROUTED_EXPERTS,
    REFUSED_ROUTES_MISSING,
    RoutedExpertsForcing,
    _forced_routing_weights,
    admit_forcing_request,
    apply_forced_routing,
    forcing_forward,
    gate_mirror_problem,
    set_global_routed_experts_forcing,
)
from sglang.srt.state_capturer.routed_experts_store import (
    FileRows,
    RouteLayout,
    RouteSegment,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Layer 0 is dense: its capture column stays 0 and is never held.
LAYOUT = RouteLayout(moe_layer_ids=(1, 2), top_k=2, num_logical_experts=8)
GATE = TopKConfig(top_k=2, renormalize=True, scoring_func="softmax")
# The gate itself, run eagerly: its torch.compile wrapper needs a C++ compiler.
_biased_topk = biased_topk_impl.eager


class _Engine:
    """Capture tables and one softmax top-2 gate per MoE layer, whose logits depend
    on the weight version and the position. Every computed position writes its
    routes at a fresh KV slot, as the capturer does; slots are never reused."""

    def __init__(self, directory=None):
        self.host = torch.zeros((512, 3, 2), dtype=torch.int32)
        self.req_to_token = torch.zeros((8, 64), dtype=torch.int64)
        self.forcing = RoutedExpertsForcing(
            layout=LAYOUT,
            max_tokens=10_000,
            host_table=self.host,
            pin_memory=False,
            directory=directory,
        )
        self.version = 0
        self._next_slot = 0
        self._next_pool_idx = 0

    def gate(self, positions, layer, version=None):
        version = self.version if version is None else version
        generator = torch.Generator().manual_seed(version * 1000 + layer)
        logits = torch.randn((64, 8), generator=generator)[positions]
        weights, ids = torch.softmax(logits, dim=-1).topk(2)
        return ids.int(), weights / weights.sum(-1, keepdim=True), logits

    def request(self, key, tokens, *, force_len, return_routed_experts=True):
        req = Req(
            f"rid-{self._next_pool_idx}",
            "",
            array("q", tokens),
            SamplingParams(),
            return_routed_experts=return_routed_experts,
            routed_experts_start_len=force_len,
        )
        return req, admit_forcing_request(req, key=key)

    def extend(self, req, start, stop):
        """A scheduled extend: positions [start, stop), forced where held."""
        batch = self.forcing.build_batch(
            reqs=[req], prefix_lens=[start], extend_lens=[stop - start]
        )
        slots = self._alloc(req, start, stop)
        with (
            contextlib.nullcontext()
            if batch is None
            else forcing_forward(batch, device="cpu")
        ):
            for layer in LAYOUT.moe_layer_ids:
                ids, weights, logits = self.gate(torch.arange(start, stop), layer)
                if (forced := get_forward().routed_experts_forced) is not None:
                    ids, weights = forced.force_routing(
                        topk_ids=ids,
                        topk_weights=weights,
                        router_logits=logits,
                        layer_id=layer,
                        topk_config=GATE,
                        packed=False,
                    )
                self.host[slots, layer] = ids
        return batch

    def decode(self, req, steps):
        """Decode steps, which compute only new positions and are never forced."""
        for _ in range(steps):
            position = len(req.origin_input_ids) + len(req.output_ids) - 1
            slots = self._alloc(req, position, position + 1)
            for layer in LAYOUT.moe_layer_ids:
                self.host[slots, layer] = self.gate(torch.tensor([position]), layer)[0]
            req.output_ids.append(100 + position)

    def retract(self, req):
        self.forcing.snapshot_on_retract(req, req_to_token=self.req_to_token)
        req.kv.req_pool_idx = None
        req.kv.kv_committed_len = 0

    def collect(self, req):
        """Collect rows [force_len, n - 1) as the result processor does."""
        n = len(req.origin_input_ids) + len(req.output_ids)
        slots = self.req_to_token[
            req.kv.req_pool_idx, req.routed_experts_start_len : n - 1
        ]
        req.routed_experts = self.host[slots]

    def finish(self, req):
        self.collect(req)
        self.forcing.commit_on_finish(req)

    def rows(self, req, start, stop):
        slots = self.req_to_token[req.kv.req_pool_idx, start:stop]
        return LAYOUT.narrow(self.host[slots].numpy())

    def gate_rows(self, start, stop, version):
        positions = torch.arange(start, stop)
        return np.stack(
            [self.gate(positions, layer, version)[0].numpy() for layer in (1, 2)], 1
        )

    def _alloc(self, req, start, stop):
        if req.kv.req_pool_idx is None:
            req.kv.req_pool_idx = self._next_pool_idx
            self._next_pool_idx += 1
        slots = torch.arange(self._next_slot, self._next_slot + stop - start)
        self._next_slot += stop - start
        self.req_to_token[req.kv.req_pool_idx, start:stop] = slots
        req.kv.kv_committed_len = stop
        return slots


def _disk_full():
    return patch(
        "sglang.srt.state_capturer.routed_experts_store.open",
        side_effect=OSError(errno.ENOSPC, "full"),
    )


def _same_sets(a, b):
    return np.array_equal(np.sort(a, axis=-1), np.sort(b, axis=-1))


class TestRoutedExpertsForcing(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.engine = _Engine()
        set_global_routed_experts_forcing(self.engine.forcing)

    def test_session_walk_through(self):
        """Turn 1 is retracted mid-decode and re-prefills under new weights; turn 2
        re-prefills under newer ones. Every recomputed held row keeps its experts."""
        engine = self.engine
        prompt = list(range(10, 16))
        turn1, refusal = engine.request("s", prompt, force_len=0)
        self.assertIsNone(refusal)
        self.assertEqual(turn1.extra_key, "routed_experts_session:s")
        self.assertIsNone(engine.extend(turn1, 0, 6))  # nothing held yet
        turn1.output_ids.append(99)
        engine.decode(turn1, 3)
        before = engine.rows(turn1, 0, 9)

        engine.retract(turn1)  # 6 prompt + 4 output tokens: rows [0, 9) were kept
        self.assertEqual(turn1.routed_experts_forcing_state.held.end, 9)
        engine.version = 1
        batch = engine.extend(turn1, 0, 10)
        self.assertEqual(int(batch.mask.sum()), 9)
        self.assertTrue(_same_sets(engine.rows(turn1, 0, 9), before))
        self.assertFalse(_same_sets(engine.gate_rows(0, 9, version=1), before))
        turn1.output_ids.append(98)
        engine.decode(turn1, 2)
        engine.finish(turn1)
        committed = engine.rows(turn1, 0, 12)
        self.assertEqual(
            turn1.routed_experts_forcing_state.meta_info(),
            {
                "held_tokens": 0,
                "forced_tokens": 9,
                "unforced_tokens": 0,
                "retract_snapshots": 1,
            },
        )

        tokens = prompt + list(turn1.output_ids) + [7, 8, 9]
        turn2, refusal = engine.request("s", tokens, force_len=12)
        self.assertIsNone(refusal)
        engine.version = 2
        self.assertEqual(int(engine.extend(turn2, 0, 16).mask.sum()), 12)
        self.assertTrue(_same_sets(engine.rows(turn2, 0, 12), committed))
        self.assertFalse(_same_sets(engine.gate_rows(0, 12, version=2), committed))
        self.assertEqual(
            turn2.routed_experts_forcing_state.meta_info(),
            {
                "held_tokens": 12,
                "forced_tokens": 12,
                "unforced_tokens": 0,
                "retract_snapshots": 0,
            },
        )

    def test_directory_holds_retract_snapshots_and_commits(self):
        """With a directory, a retract's snapshot and the committed turn are
        forced from files."""
        with tempfile.TemporaryDirectory() as directory:
            engine = _Engine(directory=directory)
            set_global_routed_experts_forcing(engine.forcing)
            prompt = list(range(10, 16))
            turn1, _ = engine.request("s", prompt, force_len=0)
            engine.extend(turn1, 0, 6)
            turn1.output_ids.append(99)
            engine.decode(turn1, 3)
            before = engine.rows(turn1, 0, 9)

            engine.retract(turn1)
            (snapshot,) = turn1.routed_experts_forcing_state.held.segments
            self.assertIsInstance(snapshot.routes, FileRows)
            engine.version = 1
            self.assertEqual(int(engine.extend(turn1, 0, 10).mask.sum()), 9)
            self.assertTrue(_same_sets(engine.rows(turn1, 0, 9), before))
            engine.finish(turn1)
            committed = engine.rows(turn1, 0, 9)

            tokens = prompt + list(turn1.output_ids) + [7, 8]
            turn2, refusal = engine.request("s", tokens, force_len=9)
            self.assertIsNone(refusal)
            for segment in turn2.routed_experts_forcing_state.held.segments:
                self.assertIsInstance(segment.routes, FileRows)
            engine.version = 2
            self.assertEqual(int(engine.extend(turn2, 0, 12).mask.sum()), 9)
            self.assertTrue(_same_sets(engine.rows(turn2, 0, 9), committed))

    def test_radix_namespace_composes_with_an_existing_extra_key(self):
        req = Req(
            "r",
            "",
            array("q", [1, 2]),
            SamplingParams(),
            extra_key="ns",
            lora_id="lora",
        )
        req.return_routed_experts = True
        self.assertIsNone(admit_forcing_request(req, key="s"))
        self.assertEqual(req.extra_key, "nslora|routed_experts_session:s")

    def test_refused_requests_never_run(self):
        """Any turn whose held rows fall short of its force length is refused
        before it computes anything, and says why in its meta_info."""
        engine = self.engine
        prompt = list(range(20, 32))
        turn1, _ = engine.request("s", prompt, force_len=0)
        engine.extend(turn1, 0, 12)
        turn1.output_ids.append(5)
        engine.finish(turn1)

        tokens = prompt + [5, 6]
        cases = [
            ("other", tokens, {}, REFUSED_ROUTES_MISSING, "held=0 requested=12"),
            (
                "s",
                prompt[:3] + [0] * 9 + [5, 6],
                {},
                REFUSED_ROUTES_MISSING,
                "held=3 requested=12",
            ),
            (
                "s",
                tokens,
                {"return_routed_experts": False},
                REFUSED_NO_RETURN_ROUTED_EXPERTS,
                "set return_routed_experts",
            ),
        ]
        for key, token_ids, kwargs, code, detail in cases:
            req, refusal = engine.request(key, token_ids, force_len=12, **kwargs)
            # The reason code is the message up to its first ":".
            self.assertEqual(refusal, f"{code}: {detail}")
            self.assertIsNone(req.extra_key)
            self.assertEqual(
                req.routed_experts_forcing_state.meta_info()["refused"], code
            )
        self.assertEqual(engine.forcing.refused_requests, 3)

        set_global_routed_experts_forcing(None)
        req, refusal = engine.request("s", prompt, force_len=0)
        self.assertEqual(
            refusal,
            f"{REFUSED_DISABLED}: start the server with --enable-routed-experts-forcing",
        )
        self.assertIsNone(req.routed_experts_forcing_state)

    def test_retract_snapshot_excludes_in_flight_rows(self):
        """Under overlap scheduling a retract can land while the request's last
        forward is in flight, before the capture writes its rows: those rows must
        be recomputed, never read."""
        engine = self.engine
        req, _ = engine.request("s", list(range(8)), force_len=0)
        engine.extend(req, 0, 8)
        # The prefill's rows are not written yet: an expert id that cannot exist.
        engine.host[engine.req_to_token[req.kv.req_pool_idx, :8]] = 200
        engine.retract(req)
        state = req.routed_experts_forcing_state
        self.assertEqual((state.held.end, state.retract_snapshots), (0, 0))

        engine.extend(req, 0, 8)
        req.output_ids.append(5)
        engine.decode(req, 2)  # positions 8 and 9; 3 tokens kept
        in_flight = engine._alloc(req, 10, 11)
        engine.host[in_flight] = 200
        engine.retract(req)
        self.assertEqual(state.held.end, 10)

    def _file_session(self, directory):
        engine = _Engine(directory=directory)
        set_global_routed_experts_forcing(engine.forcing)
        tokens = list(range(8))
        first, _ = engine.request("s", tokens, force_len=0)
        engine.extend(first, 0, 8)
        first.output_ids.append(8)
        engine.finish(first)
        req, refusal = engine.request("s", tokens, force_len=4)
        self.assertIsNone(refusal)
        return engine, req

    def test_file_failure_aborts_turn_and_invalidates_session(self):
        """A short prefix read or failed write on one TP rank must abort
        the commit on its peers before they replace or evict any session."""
        for failure in ("short_read", "disk_full", "peer"):
            group = SimpleNamespace(world_size=2, cpu_group=object())
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as directory,
                get_parallel().override(
                    tp_size=2, attn_tp_size=2, moe_tp_size=2, tp_group=group
                ),
                patch("torch.distributed.all_reduce") as reduce,
            ):
                engine, req = self._file_session(directory)
                engine.extend(req, 0, 8)
                req.output_ids.append(9)
                if failure == "short_read":
                    rows = req.routed_experts_forcing_state.held.segments[0].routes
                    os.truncate(rows.base.path, 1)
                elif failure == "peer":
                    reduce.side_effect = lambda flag, **kw: flag.fill_(2)
                with (
                    _disk_full() if failure == "disk_full" else contextlib.nullcontext()
                ):
                    engine.finish(req)
                self.assertIsInstance(req.finished_reason, FINISH_ABORT)
                self.assertEqual(
                    req.finished_reason.message,
                    f"{REFUSED_ROUTES_MISSING}: storage failed",
                )
                self.assertEqual(
                    req.routed_experts_forcing_state.meta_info()["refused"],
                    REFUSED_ROUTES_MISSING,
                )
                self.assertEqual(engine.forcing.dropped_commits, 1)
                _, refusal = engine.request("s", list(range(8)), force_len=4)
                self.assertEqual(
                    refusal, f"{REFUSED_ROUTES_MISSING}: held=0 requested=4"
                )

    def test_invalid_capture_joins_peer_vote(self):
        group = SimpleNamespace(world_size=2, cpu_group=object())
        for fault in ("missing", "short", "id", "layers", "peer", "retract"):
            with (
                self.subTest(fault=fault),
                tempfile.TemporaryDirectory() as directory,
                get_parallel().override(
                    tp_size=2, attn_tp_size=2, moe_tp_size=2, tp_group=group
                ),
                patch("torch.distributed.all_reduce") as reduce,
            ):
                engine, req = self._file_session(directory)
                engine.extend(req, 0, 8)
                req.output_ids.append(9)
                reduce.reset_mock()
                if fault == "retract":
                    engine.host.fill_(LAYOUT.num_logical_experts)
                    self.assertFalse(
                        engine.forcing.snapshot_on_retract(
                            req, req_to_token=engine.req_to_token
                        )
                    )
                    self.assertIsInstance(req.discard_output_reason, FINISH_ABORT)
                    self.assertIsInstance(req.to_finish, FINISH_ABORT)
                    self.assertEqual(
                        req.to_finish.message,
                        f"{REFUSED_ROUTES_MISSING}: capture failed on retract",
                    )
                    self.assertEqual(
                        req.routed_experts_forcing_state.retract_snapshots, 0
                    )
                else:
                    engine.collect(req)
                    if fault == "missing":
                        req.routed_experts = None
                    elif fault == "short":
                        req.routed_experts = req.routed_experts[:-1]
                    elif fault == "layers":
                        req.routed_experts = req.routed_experts[:, :1]
                    elif fault == "peer":
                        reduce.side_effect = lambda flag, **kw: flag.fill_(1)
                    else:
                        req.routed_experts.fill_(LAYOUT.num_logical_experts)
                    engine.forcing.commit_on_finish(req)
                    self.assertIsNone(req.finished_reason)
                    self.assertEqual(engine.forcing.dropped_commits, 1)
                    _, refusal = engine.request("s", list(range(8)), force_len=4)
                    self.assertEqual(
                        refusal, f"{REFUSED_ROUTES_MISSING}: held=0 requested=4"
                    )
                reduce.assert_called_once()
                if fault != "peer":
                    self.assertEqual(reduce.call_args.args[0].tolist(), [1])
                self.assertIs(reduce.call_args.kwargs["group"], group.cpu_group)

    def test_failed_batch_read_discards_only_the_affected_request(self):
        """A damaged prefix on this rank or a TP peer must discard only the
        affected request and keep sibling sessions' forced routes intact."""
        group = SimpleNamespace(world_size=2, cpu_group=object())
        for fault in ("local", "peer"):
            with (
                self.subTest(fault=fault),
                tempfile.TemporaryDirectory() as directory,
                get_parallel().override(
                    tp_size=2, attn_tp_size=2, moe_tp_size=2, tp_group=group
                ),
                patch("torch.distributed.all_reduce") as reduce,
            ):
                engine, req = self._file_session(directory)
                other_first, _ = engine.request("other", list(range(8)), force_len=0)
                engine.extend(other_first, 0, 8)
                other_first.output_ids.append(8)
                engine.finish(other_first)
                other, refusal = engine.request("other", list(range(8)), force_len=4)
                self.assertIsNone(refusal)
                reduce.reset_mock()
                if fault == "local":
                    rows = req.routed_experts_forcing_state.held.segments[0].routes
                    os.truncate(rows.base.path, 1)
                else:
                    reduce.side_effect = lambda flags, **kw: flags.__setitem__(1, 1)
                batch = engine.forcing.build_batch(
                    reqs=[other, req], prefix_lens=[0, 0], extend_lens=[8, 8]
                )
                reduce.assert_called_once()
                self.assertIs(reduce.call_args.kwargs["group"], group.cpu_group)
                self.assertTrue(batch.mask[:4].all())
                self.assertFalse(batch.mask[4:8].any())
                self.assertFalse(batch.mask[8:].any())
                self.assertTrue((batch.routes[8:] == 0).all())
                self.assertIsInstance(req.discard_output_reason, FINISH_ABORT)
                self.assertEqual(
                    req.discard_output_reason.message,
                    f"{REFUSED_ROUTES_MISSING}: storage failed",
                )
                self.assertTrue(req.skip_radix_cache_insert)
                self.assertIsNone(other.discard_output_reason)

    def test_failed_retract_write_discards_output(self):
        """A retracted request whose snapshot write fails must abort instead of
        re-entering the waiting queue for re-prefill."""
        from sglang.srt.managers.schedule_batch import retract_all
        from sglang.srt.managers.scheduler_components.request_retirer import (
            RequestRetirer,
        )
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
        from sglang.srt.mem_cache.kv.decl import MHAGeometry, kv_layer_decls
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage
        from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        setup_allocator_context()
        geometry = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        plan = plan_kv_storage(
            kv_layer_decls(full_layer_ids=(0,), full_geometry=geometry), page_size=1
        )
        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=64,
                window_tokens=0,
                state_slots=0,
                max_running_requests=4,
                context_len=64,
                req_to_token_row_width=64,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cpu",
                start_layer=0,
                end_layer=1,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=4,
                lazy_compaction=True,
            ),
        )
        tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=storage.requests,
                token_to_kv_pool_allocator=storage.allocator,
                page_size=1,
                tree_slots=storage.tree_slots(),
                tree_core_backend="python",
            )
        )
        aborted = []
        retirer = RequestRetirer(
            tree_cache=tree_cache,
            beam_coordinator=SimpleNamespace(retire_group=lambda _req: None),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=SimpleNamespace(release=lambda _req: None),
            send_abort_output=lambda abort_req, r: aborted.append((abort_req, r)),
            stream_output=lambda *_a, **_kw: None,
        )

        with tempfile.TemporaryDirectory() as directory:
            engine, req = self._file_session(directory)
            engine.req_to_token = storage.requests.req_to_token
            other, _ = engine.request("other", list(range(8)), force_len=0)

            for r, generated in ((other, False), (req, True)):
                (row,) = storage.requests.alloc([r])
                r.kv.req_pool_idx = row
                slots = storage.allocator.alloc(8)
                storage.requests.req_to_token[row, :8] = slots
                r.kv.set_row_len(8)
                r.kv.kv_allocated_len = 8
                r.kv.kv_committed_len = 8
                for layer in LAYOUT.moe_layer_ids:
                    engine.host[slots, layer] = engine.gate(torch.arange(8), layer)[0]
                if generated:
                    r.output_ids.extend([9, 10])

            with _disk_full():
                reqs_to_abort = retract_all(reqs=[other, req], request_retirer=retirer)
            requeued = []
            for r in (other, req):
                if r in reqs_to_abort:
                    retirer.abort_retracted(r, reason=r.to_finish)
                else:
                    requeued.append(r)

            self.assertEqual(reqs_to_abort, [req])
            self.assertEqual(requeued, [other])
            self.assertEqual([a.rid for a, _ in aborted], [req.rid])
            self.assertEqual(
                aborted[0][0].finished_reason["message"],
                f"{REFUSED_ROUTES_MISSING}: storage failed",
            )
            self.assertIsInstance(req.discard_output_reason, FINISH_ABORT)
            self.assertTrue(req.skip_radix_cache_insert)
            self.assertEqual(req.routed_experts_forcing_state.retract_snapshots, 0)
            self.assertFalse(req.kv.holds_kv)
            self.assertFalse(other.kv.holds_kv)

    def test_failed_commit_refuses_next_turn(self):
        """A commit that comes after another attempt of its turn committed, or
        whose collected routes do not fit its tokens, drops the session's rows
        instead of raising in the scheduler: the next turn is refused."""
        prompt = list(range(30, 36))
        tokens = prompt + [1, 2, 3]
        for spoil in ("stale", "short", "missing"):
            with self.subTest(spoil):
                engine = _Engine()
                set_global_routed_experts_forcing(engine.forcing)
                turn1, _ = engine.request("s", prompt, force_len=0)
                engine.extend(turn1, 0, 6)
                turn1.output_ids.append(1)
                engine.finish(turn1)
                attempts = [engine.request("s", tokens, force_len=6)[0] for _ in "ab"]
                for req in attempts:
                    engine.extend(req, 0, 9)
                    req.output_ids.append(4)
                if spoil == "stale":
                    engine.finish(attempts[1])
                engine.collect(attempts[0])
                if spoil == "short":
                    attempts[0].routed_experts = attempts[0].routed_experts[:-1]
                elif spoil == "missing":
                    attempts[0].routed_experts = None
                engine.forcing.commit_on_finish(attempts[0])
                self.assertIsNone(attempts[0].finished_reason)
                self.assertEqual(engine.forcing.dropped_commits, 1)
                _, refusal = engine.request("s", tokens + [4], force_len=9)
                self.assertEqual(
                    refusal, f"{REFUSED_ROUTES_MISSING}: held=0 requested=9"
                )

    def test_unchanged_set_keeps_the_gate_order_and_weights(self):
        """A held row whose experts the gate picks again in another order moves no
        bit, so forcing composes with captures that sort each row."""
        forcing = self.engine.forcing
        positions = torch.arange(4)
        ids, weights, logits = self.engine.gate(positions, layer=1)
        req, _ = self.engine.request("s", [1, 2, 3, 4, 5], force_len=0)
        held = ids.flip(-1).numpy().astype(np.uint8)
        state = req.routed_experts_forcing_state
        state.held = state.held.extended(
            RouteSegment(start=0, routes=np.stack([held, held], 1))
        )
        batch = forcing.build_batch(reqs=[req], prefix_lens=[0], extend_lens=[4])
        with forcing_forward(batch, device="cpu"):
            forced = get_forward().routed_experts_forced
            for layer in LAYOUT.moe_layer_ids:
                out_ids, out_weights = forced.force_routing(
                    topk_ids=ids,
                    topk_weights=weights,
                    router_logits=logits,
                    layer_id=layer,
                    topk_config=GATE,
                    packed=False,
                )
                self.assertTrue(torch.equal(out_ids, ids))
                self.assertTrue(torch.equal(out_weights, weights))

    def test_unforced_layer_raises(self):
        req, _ = self.engine.request("s", [1, 2, 3], force_len=0)
        state = req.routed_experts_forcing_state
        state.held = state.held.extended(
            RouteSegment(start=0, routes=np.zeros((2, 2, 2), dtype=np.uint8))
        )
        batch = self.engine.forcing.build_batch(
            reqs=[req], prefix_lens=[0], extend_lens=[3]
        )
        ids, weights, logits = self.engine.gate(torch.arange(3), layer=1)
        with self.assertRaisesRegex(RuntimeError, r"MoE layers \[2\]"):
            with forcing_forward(batch, device="cpu"):
                get_forward().routed_experts_forced.force_routing(
                    topk_ids=ids,
                    topk_weights=weights,
                    router_logits=logits,
                    layer_id=1,
                    topk_config=GATE,
                    packed=False,
                )


class TestCreate(CustomTestCase):
    def test_refuses_gates_it_cannot_force(self):
        """Forcing starts only for gates whose weights it reproduces, and its
        layout keeps the captured TopK layers of the loaded model."""
        capturer = SimpleNamespace(
            topk_size=2, host_cache=SimpleNamespace(buffer=torch.zeros((8, 4, 2)))
        )
        expert_location = SimpleNamespace(num_logical_experts=16)

        def create(*gate_kwargs):
            model = torch.nn.ModuleList(
                TopK(top_k=2, layer_id=layer_id, **kwargs)
                for layer_id, kwargs in zip((1, 3), gate_kwargs)
            )
            return RoutedExpertsForcing.create(
                model=model, capturer=capturer, expert_location=expert_location
            )

        with published_topology():
            self.assertEqual(
                create({}, {}).layout,
                RouteLayout(moe_layer_ids=(1, 3), top_k=2, num_logical_experts=16),
            )
            bias = {"correction_bias": torch.zeros(16)}
            with self.assertRaisesRegex(ValueError, "softmax gates with a correction"):
                create({}, bias)
            # sqrtsoftplus through log1p produces the same weights.
            log1p = {**bias, "scoring_func": "sqrtsoftplus", "sqrtsoftplus_log1p": True}
            self.assertEqual(create(log1p, log1p).layout.moe_layer_ids, (1, 3))

    def test_holds_rows_in_the_forcing_dir(self):
        capturer = SimpleNamespace(
            topk_size=2, host_cache=SimpleNamespace(buffer=torch.zeros((8, 4, 2)))
        )
        with tempfile.TemporaryDirectory() as directory:
            with published_topology(routed_experts_forcing_dir=directory):
                forcing = RoutedExpertsForcing.create(
                    model=torch.nn.ModuleList([TopK(top_k=2, layer_id=1)]),
                    capturer=capturer,
                    expert_location=SimpleNamespace(num_logical_experts=16),
                )
            rows = np.zeros((1, 1, 2), dtype=np.uint8)
            self.assertIsInstance(forcing.store.keep(rows), FileRows)


class TestForcedRouting(CustomTestCase):
    def test_forced_weights_are_the_gates_own_for_its_choice(self):
        """For each gate config that gate_mirror_problem accepts, the forced
        weights equal the gate's own weights for the same expert set."""
        torch.manual_seed(0)
        logits = torch.randn(16, 64)
        hidden = torch.empty(16, 1)
        bias = torch.randn(64)
        gates = [
            # (scoring_func, renormalize, routed scaling on output, gate output)
            (
                "softmax",
                True,
                None,
                fused_topk_torch_native(
                    hidden_states=hidden, gating_output=logits, topk=8, renormalize=True
                ),
            ),
            # flashinfer_trtllm_routed's softmax over the chosen raw logits.
            (
                "softmax",
                True,
                None,
                fused_topk_softmax_torch_raw_logits(
                    hidden_states=hidden, gating_output=logits, topk=8, renormalize=True
                ),
            ),
            (
                "sigmoid",
                False,
                None,
                fused_topk_torch_native(
                    hidden_states=hidden,
                    gating_output=logits,
                    topk=8,
                    renormalize=False,
                    scoring_func="sigmoid",
                ),
            ),
            # A fused shared expert in the last column, which forcing leaves alone.
            (
                "sigmoid",
                True,
                2.5,
                _biased_topk(
                    hidden_states=hidden,
                    gating_output=logits,
                    correction_bias=bias,
                    topk=9,
                    renormalize=True,
                    num_fused_shared_experts=1,
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=True,
                ),
            ),
            *(
                (
                    "sqrtsoftplus",
                    renormalize,
                    None,
                    _biased_topk(
                        hidden_states=hidden,
                        gating_output=logits,
                        correction_bias=bias,
                        topk=8,
                        renormalize=renormalize,
                        scoring_func="sqrtsoftplus",
                    ),
                )
                for renormalize in (True, False)
            ),
        ]
        for scoring_func, renormalize, scaling, (weights, ids) in gates:
            with self.subTest(scoring_func=scoring_func, renormalize=renormalize):
                got = _forced_routing_weights(
                    logits,
                    ids[:, :8],
                    scoring_func=scoring_func,
                    renormalize=renormalize,
                    routed_scaling_factor=scaling,
                    apply_routed_scaling_factor_on_output=scaling is not None,
                )
                torch.testing.assert_close(got, weights[:, :8])

    def test_apply_touches_only_masked_rows_whose_expert_set_changed(self):
        torch.manual_seed(1)
        logits = torch.randn(6, 32)
        weights, ids = fused_topk_torch_native(
            hidden_states=logits, gating_output=logits, topk=4, renormalize=True
        )
        ids = ids.int()
        # A fused shared-expert column after the routed ones.
        topk_ids = torch.cat([ids, torch.full((6, 1), 32, dtype=torch.int32)], dim=1)
        topk_weights = torch.cat([weights, torch.full((6, 1), 0.4)], dim=1)

        forced = ids.clone()
        forced[1] = torch.tensor([0, 1, 2, 3])  # changed and masked
        forced[2] = forced[2].flip(0)  # same set, other order: untouched
        forced[4] = torch.tensor([5, 6, 7, 8])  # changed but not masked
        mask = torch.tensor([True, True, True, False, False, True])
        new_ids, new_weights = apply_forced_routing(
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            router_logits=logits,
            forced_ids=forced,
            mask=mask,
            scoring_func="softmax",
            renormalize=True,
            routed_scaling_factor=None,
            apply_routed_scaling_factor_on_output=False,
        )
        for row in (0, 2, 3, 4, 5):
            self.assertTrue(torch.equal(new_ids[row], topk_ids[row]))
            self.assertTrue(torch.equal(new_weights[row], topk_weights[row]))
        self.assertEqual(new_ids[1, :4].tolist(), [0, 1, 2, 3])
        probs = logits.softmax(-1)[1, :4]
        torch.testing.assert_close(new_weights[1, :4], probs / probs.sum())
        self.assertTrue(torch.equal(new_ids[:, 4], topk_ids[:, 4]))
        self.assertTrue(torch.equal(new_weights[:, 4], topk_weights[:, 4]))
        self.assertEqual(topk_ids[1, :4].tolist(), ids[1].tolist(), "inputs unchanged")

        with self.assertRaisesRegex(ValueError, "forcing rows"):
            apply_forced_routing(
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                router_logits=logits,
                forced_ids=forced,
                mask=mask[:5],
                scoring_func="softmax",
                renormalize=True,
                routed_scaling_factor=None,
                apply_routed_scaling_factor_on_output=False,
            )

    def test_gate_mirror_problem_refuses_unmirrored_weights(self):
        def problem(**overrides):
            gate = dict(
                scoring_func="sigmoid",
                has_correction_bias=True,
                has_custom_routing=False,
                renormalize=True,
                apply_routed_scaling_factor_on_output=True,
                num_fused_shared_experts=1,
            )
            return gate_mirror_problem(**{**gate, **overrides})

        self.assertIsNone(problem())
        self.assertIsNone(
            problem(
                scoring_func="softmax",
                has_correction_bias=False,
                apply_routed_scaling_factor_on_output=False,
            )
        )
        self.assertIsNone(
            problem(
                renormalize=False,
                apply_routed_scaling_factor_on_output=False,
                num_fused_shared_experts=0,
            )
        )
        refused = (
            dict(has_custom_routing=True),
            dict(scoring_func="tanh"),
            dict(scoring_func="softmax", apply_routed_scaling_factor_on_output=False),
            dict(scoring_func="softmax", has_correction_bias=False),
            dict(
                scoring_func="softmax",
                has_correction_bias=False,
                apply_routed_scaling_factor_on_output=False,
                renormalize=False,
            ),
            dict(renormalize=False, num_fused_shared_experts=0),
            dict(renormalize=False, apply_routed_scaling_factor_on_output=False),
        )
        for overrides in refused:
            with self.subTest(**overrides):
                self.assertIsNotNone(problem(**overrides))


if __name__ == "__main__":
    unittest.main()
