"""PD peers carry each window sub-pool of a unified pool as a state entry of its
own; peers pair entries by position and refuse mismatched entries up front,
failing only the requests routed to the refused peer."""

import asyncio
import dataclasses
import json
import threading
import unittest
from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.utils import (
    IncompatiblePrefillError,
    align_window_tails,
    check_stage_state_wires,
    check_state_wire,
    setup_state_kv_args,
    state_indices_per_entry,
    state_wire,
)
from sglang.srt.kv_canary.pd_labels import with_draft_labels
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    Region,
    WindowLayers,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.static_kv_storage import LabelStateEntry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_MHA = MHAGeometry(head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16)
_WINDOWS = (16, 8, 4)


def _storage(windows):
    setup_allocator_context()
    decls = kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=_MHA,
        windows=[
            WindowLayers(layer_ids=(i + 1,), geometry=_MHA, window=w)
            for i, w in enumerate(windows)
        ],
    )
    plan = plan_kv_storage(decls, page_size=4)
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=128,
            window_tokens=64,
            state_slots=0,
            max_running_requests=3,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    ctx = UnifiedBuildContext(
        device="cpu",
        start_layer=0,
        end_layer=len(windows) + 1,
        enable_memory_saver=False,
        need_sort=False,
        max_num_reqs=3,
        lazy_compaction=True,
    )
    return build_kv_storage(plan, sized, ctx)


def _registered(windows):
    storage = _storage(windows)
    kv_args = KVArgs()
    setup_state_kv_args(kv_args, storage)
    return storage, kv_args


class TestUnifiedWindowWire(CustomTestCase):
    def test_each_window_entry_carries_its_own_pages(self):
        _, kv_args = _registered(_WINDOWS)
        swa = Mock(return_value="type payload")
        indices = state_indices_per_entry(
            kv_args,
            kv_args.state_types,
            {StateType.SWA: swa},
            lambda sub_pool: f"pages of {sub_pool}",
        )
        self.assertEqual(
            indices, [f"pages of {sub_pool}" for sub_pool in kv_args.state_sub_pools]
        )
        swa.assert_not_called()

        # A static pool's entries name no sub-pool: its type's payload.
        static = SimpleNamespace(
            state_types=[StateType.SWA, StateType.MAMBA], state_sub_pools=[None, None]
        )
        self.assertEqual(
            state_indices_per_entry(
                static, static.state_types, {StateType.SWA: swa}, lambda _: "unused"
            ),
            ["type payload", None],
        )

    def test_peers_with_other_entries_are_refused(self):
        _, prefill = _registered(_WINDOWS)
        # Peers list the same entries whatever order the model declares its
        # windows in.
        _, decode = _registered(_WINDOWS[::-1])
        self.assertEqual(state_wire(prefill), state_wire(decode))
        check_state_wire(state_wire(prefill), state_wire(decode))
        # A peer that does not report its entries is not checked.
        check_state_wire(None, state_wire(decode))
        _, one_window = _registered(_WINDOWS[:1])
        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            check_state_wire(state_wire(prefill), state_wire(one_window))


def _wire(tails, *, sub_pools=True):
    return [
        ["swa", name if sub_pools else None] + ([tail] if sub_pools else [])
        for name, tail in tails.items()
    ]


class _Request:
    def __init__(self, data=None, query=None):
        self._data = data
        self.query = query or {}

    async def json(self):
        return self._data


def _register(
    server,
    *,
    pp_rank,
    pp_size,
    wire,
    tp_rank=0,
    tp_size=1,
    page_size=4,
    kv_cache_dtype="auto",
):
    return asyncio.run(
        server._handle_route_put(
            _Request(
                {
                    "attn_tp_size": tp_size,
                    "attn_tp_rank": tp_rank,
                    "attn_cp_size": 1,
                    "attn_cp_rank": 0,
                    "attn_dp_size": 1,
                    "attn_dp_rank": 0,
                    "pp_size": pp_size,
                    "pp_rank": pp_rank,
                    "system_dp_size": 1,
                    "system_dp_rank": 0,
                    "rank_ip": "127.0.0.1",
                    "rank_port": 1000 + pp_rank * tp_size + tp_rank,
                    "page_size": page_size,
                    "kv_cache_dtype": kv_cache_dtype,
                    "state_wire": wire,
                }
            )
        )
    )


def _route_answer(server) -> dict:
    """What the bootstrap server answers a decode asking for the prefill's info."""
    query = dict.fromkeys(
        ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"),
        "-1",
    )
    response = asyncio.run(server._handle_route_get(_Request(query=query)))
    return json.loads(response.text)


def _served_info(server):
    return PrefillServerInfo(**_route_answer(server))


def _prefill_server(wire, *, tp_size=2, **registration):
    """A bootstrap server on which a prefill on attention TP ``tp_size``
    registered ``wire`` and ``registration``'s fields."""
    server = CommonKVBootstrapServer("127.0.0.1", 0)
    for tp_rank in range(tp_size):
        _register(
            server,
            pp_rank=0,
            pp_size=1,
            wire=wire,
            tp_rank=tp_rank,
            tp_size=tp_size,
            **registration,
        )
    return server


def _answering(servers):
    """`requests.get` answering a decode's bootstrap from each address's server
    (or its answer); an address mapped to None gives no answer."""

    def get(url, timeout):
        address = url.split("//", 1)[1].split("/", 1)[0]
        server = servers[address]
        if server is None:
            raise ConnectionError(f"{address} refused the connection")
        answer = server if isinstance(server, dict) else _route_answer(server)
        return Mock(status_code=200, json=Mock(return_value=answer))

    return patch("sglang.srt.disaggregation.common.conn.requests.get", side_effect=get)


class _PurgeAtPublication:
    """A decode manager's `connection_lock` that runs the heartbeat's purge of
    ``address`` (`_handle_node_failure`) once, at the next section held under
    it: just before the section when ``before``, else just after it."""

    def __init__(self, manager, address, *, before):
        self._lock = threading.Lock()
        self._purge = lambda: manager._handle_node_failure(address)
        self._before = before
        self._armed = True

    def _fire(self):
        if self._armed:
            self._armed = False
            self._purge()

    def __enter__(self):
        if self._before:
            self._fire()
        self._lock.acquire()

    def __exit__(self, *exc_info):
        self._lock.release()
        if not self._before:
            self._fire()


def _probes(get, address):
    """How many times ``get``, the patched `requests.get` of `_answering`, was
    asked for ``address``'s bootstrap answer."""
    return sum(f"//{address}/" in call.args[0] for call in get.call_args_list)


def _decode_manager(kv_args):
    """Rank 0 of a decode on attention TP 2, as its bootstrap reads it."""
    kv_args.page_size, kv_args.engine_rank = 4, 0
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.prefill_info_table = {}
    manager.kv_args = kv_args
    manager.transfer_backend = "mooncake"
    manager.kv_cache_dtype_str = "auto"
    manager.kv_layout = manager.dsv41_spec_layout = manager.spec_kv_layout = None
    manager.attn_tp_size, manager.attn_cp_size, manager.pp_size = 2, 1, 1
    manager.dcp_size = 1
    manager.attn_cp_rank = manager.pp_rank = 0
    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
    # The rooms of its requests' receivers, and the heartbeat's purge of a
    # lost prefill's (`_handle_node_failure`).
    manager.request_status = {}
    manager.failure_lock = threading.Lock()
    manager.failure_records = {}
    manager.connection_lock = threading.Lock()
    manager.connection_pool = {}
    manager.heartbeat_failures = {}
    manager.addr_to_rooms_tracker = defaultdict(set)
    manager.prefill_response_tracker = {}
    manager.required_prefill_response_num_table = {}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._staging_outstanding = {}
    return manager


def _decode_queue(manager):
    """The bootstrap queue of a one-rank decode over ``manager``, on its own
    retry settings."""
    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
    queue.kv_manager = manager
    queue._ensure_last_attempt_time = {}
    queue.tp_rank, queue.pp_size, queue.gloo_group = 0, 1, None
    queue.scheduler = SimpleNamespace(
        metrics_reporter=SimpleNamespace(enable_metrics=False)
    )
    return queue


def _waiting(manager, addresses, *, first_room=0):
    """A request to each address, waiting in the bootstrap queue for its
    prefill's parallel info, with the receiver the queue gives it."""
    return {
        address: [
            DecodeRequest(
                req=SimpleNamespace(
                    rid=address,
                    bootstrap_room=first_room + room,
                    return_logprob=False,
                    finish_outside_step=Mock(),
                ),
                kv_receiver=CommonKVReceiver(
                    manager, address, bootstrap_room=first_room + room
                ),
                awaiting_prefill_dp_rank=True,
            )
        ]
        for room, address in enumerate(addresses)
    }


def _aborts(queue, waiting):
    """The queue's next handshake poll over ``waiting``: the message each
    request's client is aborted with, by address, or None for a request that
    still waits."""
    decode_reqs = [decode_req for reqs in waiting.values() for decode_req in reqs]
    queue.queue = SimpleNamespace(items=lambda: decode_reqs)
    with patch(
        "sglang.srt.disaggregation.decode.poll_and_all_reduce",
        lambda pollers, group: [poller.poll() for poller in pollers],
    ):
        queue._update_handshake_waiters()
    aborts = {}
    for address, (decode_req,) in waiting.items():
        finished = decode_req.req.finish_outside_step.call_args
        aborts[address] = finished and finished.args[0].message
    return aborts


@contextmanager
def _refused(test, reason):
    """The block raises exactly `IncompatiblePrefillError`, matching ``reason``:
    the decode queue fails only that prefill's requests, and any other
    exception, a plain RuntimeError included, stops the decode's scheduler."""
    with test.assertRaisesRegex(IncompatiblePrefillError, reason) as caught:
        yield
    test.assertIs(type(caught.exception), IncompatiblePrefillError)


class TestStateEntryAgreement(CustomTestCase):
    def test_a_prefill_keeping_more_of_a_window_pairs(self):
        decode = _wire({"window_16": 16, "window_8": 8})
        check_state_wire(_wire({"window_16": 16, "window_8": 13}), decode)
        with self.assertRaisesRegex(RuntimeError, "shorter window tail"):
            check_state_wire(decode, _wire({"window_16": 16, "window_8": 13}))

    def test_unified_and_separate_pools_do_not_pair(self):
        unified = _wire({"window_16": 16})
        separate = _wire({"swa": None}, sub_pools=False)
        for prefill, decode in ((unified, separate), (separate, unified)):
            with self.assertRaisesRegex(RuntimeError, "mixed pool kinds"):
                check_state_wire(prefill, decode)

    def test_a_draft_ring_on_one_side_names_the_ring(self):
        storage = _wire({"window_16": 16})
        with_ring = storage + [["draft_ring", None], ["request_row", None]]
        for prefill, decode, role in (
            (with_ring, storage, "prefill"),
            (storage, with_ring, "decode"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                f"only the {role} server registers a DFLASH draft KV ring.*"
                f"SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0 on the {role} server",
            ):
                check_state_wire(prefill, decode)
        # Any other difference keeps the generic message.
        with self.assertRaisesRegex(RuntimeError, "Both servers must hold"):
            check_state_wire(with_ring, _wire({"window_8": 8}))

    def test_prefill_sends_the_tail_its_decode_keeps(self):
        """Window lists end at the request's last page on both sides: a longer
        source keeps its newest pages, for a named sub-pool, a static pool's
        window and its block scales alike; other entries are left alone."""
        kv_args = SimpleNamespace(
            state_types=[
                StateType.SWA,
                StateType.SWA,
                StateType.SWA,
                StateType.BLOCK_SCALE_SWA,
                StateType.DSA,
            ],
            state_sub_pools=["window_16", "window_8", None, None, None],
        )
        aligned = align_window_tails(
            kv_args,
            [[1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12], [20, 21, 22], [30, 31]],
            [[0, 0, 0, 0], [0, 0, 0], [0, 0], [0, 0], [0]],
        )
        self.assertEqual(
            aligned, [[1, 2, 3, 4], [7, 8, 9], [11, 12], [21, 22], [30, 31]]
        )

    def test_a_shorter_window_source_is_refused(self):
        """A prefill that retains a shorter window cannot supply the decode's
        oldest window pages: refused, for a static pool as for a sub-pool."""
        for sub_pool in ("window_8", None):
            for state_type in (StateType.SWA, StateType.BLOCK_SCALE_SWA):
                with self.subTest(sub_pool=sub_pool, state_type=state_type):
                    kv_args = SimpleNamespace(
                        state_types=[state_type], state_sub_pools=[sub_pool]
                    )
                    with self.assertRaisesRegex(
                        RuntimeError, "sends 2 pages .* decode server needs 3"
                    ):
                        align_window_tails(kv_args, [[1, 2]], [[0, 0, 0]])

    def test_window_labels_are_cut_as_the_window_kv_they_label(self):
        """A window's canary labels pair with the pages the window KV entry
        they label keeps, on a named sub-pool and a static pool alike; the
        full band's labels, at the KV suffix pages, are never cut."""
        kv_args = SimpleNamespace(
            state_types=[
                StateType.SWA,
                StateType.KV_CANARY_SWA,
                StateType.SWA,
                StateType.KV_CANARY_SWA,
                StateType.KV_CANARY,
            ],
            state_sub_pools=["window_8", "window_8", None, None, None],
        )
        # Pages a, b, c of each window entry, and a label per page.
        aligned = align_window_tails(
            kv_args,
            [[1, 2, 3], [101, 102, 103], [1, 2, 3], [101, 102, 103], [7, 8, 9]],
            [[0, 0]] * 5,
        )
        self.assertEqual(aligned, [[2, 3], [102, 103], [2, 3], [102, 103], [7, 8, 9]])

    def test_bootstrap_compares_each_pipeline_stage(self):
        stage_wires = [
            _wire({"window_16": 16, "window_8": 8}),
            _wire({"window_16": 16}),
        ]
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        for pp_rank, wire in enumerate(stage_wires):
            self.assertEqual(
                _register(server, pp_rank=pp_rank, pp_size=2, wire=wire).status, 200
            )
        info = _served_info(server)
        self.assertIsNone(info.state_wire)
        self.assertEqual(info.state_wires, stage_wires)

        def decode(pp_rank, wire, pp_size=2):
            return SimpleNamespace(
                pp_size=pp_size,
                pp_rank=pp_rank,
                kv_args=SimpleNamespace(
                    state_types=["swa"] * len(wire),
                    state_sub_pools=[entry[1] for entry in wire],
                    state_wire_keys=[entry[1] for entry in wire],
                    state_window_tails=[entry[2] for entry in wire],
                ),
            )

        for pp_rank, wire in enumerate(stage_wires):
            CommonKVManager._check_prefill_state_entries(decode(pp_rank, wire), info)
        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            CommonKVManager._check_prefill_state_entries(
                decode(1, stage_wires[0]), info
            )

    def test_a_one_stage_decode_compares_every_prefill_stage(self):
        """BUG REGRESSION. A one-stage decode must compare every stage of a
        prefill whose stages register different entries, refusing misordered ones."""
        decode_wire = [["mamba", "mamba"]] + _wire({"window_32": 32, "window_4": 4})
        stage_wires = [
            [["mamba", "mamba"]] + _wire({"window_4": 4, "window_32": 32}),
            decode_wire,
        ]
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        for pp_rank, wire in enumerate(stage_wires):
            self.assertEqual(
                _register(server, pp_rank=pp_rank, pp_size=2, wire=wire).status, 200
            )
        info = _served_info(server)
        self.assertIsNone(info.state_wire)

        def decode(wire):
            return SimpleNamespace(
                pp_size=1,
                pp_rank=0,
                kv_args=SimpleNamespace(
                    state_types=[entry[0] for entry in wire],
                    state_sub_pools=[entry[1] for entry in wire],
                    state_wire_keys=[entry[1] for entry in wire],
                    state_window_tails=[
                        entry[2] if len(entry) > 2 else None for entry in wire
                    ],
                ),
            )

        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            CommonKVManager._check_prefill_state_entries(decode(decode_wire), info)
        # Stages that differ but each pair with the decode pass: one keeps
        # more of a window than the decode does.
        longer = [["mamba", "mamba"]] + _wire({"window_32": 32, "window_4": 8})
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        for pp_rank, wire in enumerate([decode_wire, longer]):
            _register(server, pp_rank=pp_rank, pp_size=2, wire=wire)
        info = _served_info(server)
        self.assertEqual(info.state_wires, [decode_wire, longer])
        CommonKVManager._check_prefill_state_entries(decode(decode_wire), info)

    def test_a_stage_without_trailing_state_pairs_with_a_one_stage_decode(self):
        """BUG REGRESSION. A prefill stage registering only a leading subset of
        the decode's entries (its own layers' state) must still pair."""
        decode_wire = [["swa", None], ["c128_state", None]]
        stage_wires = [[["swa", None]], decode_wire]
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        for pp_rank, wire in enumerate(stage_wires):
            self.assertEqual(
                _register(server, pp_rank=pp_rank, pp_size=2, wire=wire).status, 200
            )
        info = _served_info(server)
        self.assertEqual(info.state_wires, stage_wires)

        def decode(wire):
            return SimpleNamespace(
                pp_size=1,
                pp_rank=0,
                kv_args=SimpleNamespace(
                    state_types=[entry[0] for entry in wire],
                    state_wire_keys=[None] * len(wire),
                    state_window_tails=[None] * len(wire),
                ),
            )

        CommonKVManager._check_prefill_state_entries(decode(decode_wire), info)
        # Leading entries only: a stage's entry out of position is refused,
        # and so are stages that together miss a decode entry.
        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            check_stage_state_wires([[["c128_state", None]], decode_wire], decode_wire)
        with self.assertRaisesRegex(RuntimeError, "no stage registers"):
            check_stage_state_wires([[["swa", None]]] * 2, decode_wire)
        # A stage not registered yet leaves the coverage to be judged later.
        check_stage_state_wires([[["swa", None]], None], decode_wire)

    def test_canary_labels_pair_only_with_the_same_format(self):
        """A peer writing or checking labels another way would report every row
        it receives; one without labels, or with another label format or
        fingerprint recipe, is refused as a canary mismatch, from either side."""
        labels = [["kv_canary", "fmt.partial"], ["kv_canary_swa", "fmt.partial"]]
        ours = [["swa", None], *labels]
        check_state_wire(ours, ours)
        other_recipe = [["swa", None]] + [[t, "fmt.all"] for t, _ in labels]
        for theirs in ([["swa", None]], other_recipe):
            for prefill, decode in ((theirs, ours), (ours, theirs)):
                with self.subTest(prefill=prefill, decode=decode):
                    with _refused(self, "KV canary labels"):
                        check_state_wire(prefill, decode)

    def test_canary_labels_need_a_prefill_that_registers_them(self):
        """A dense prefill without labels registers no state entries and sends
        no state wire, which the entry check accepts; a decode checking labels
        refuses it, and a prefill on another PP size, whose labels cover other
        layers. Across attention TP sizes a decode rank takes one prefill rank's
        labels, so only labels every rank writes alike pair: identity only, or
        a fingerprint of MLA latent rows, which every rank holds whole."""
        partial = "kv_canary.v2.partial.k"
        identity = "kv_canary.v2.none"

        def decode(state_types, *, key=partial, mla=False):
            return SimpleNamespace(
                attn_tp_size=1,
                pp_size=1,
                pp_rank=0,
                is_mla_backend=mla,
                is_hybrid_mla_backend=False,
                kv_args=SimpleNamespace(
                    state_types=state_types,
                    state_wire_keys=[key] * len(state_types),
                    state_window_tails=[None] * len(state_types),
                ),
            )

        stateless = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=4,
            kv_cache_dtype="auto",
            follow_bootstrap_room=True,
        )
        with_labels = dataclasses.replace(
            stateless, state_wire=[["kv_canary", partial]]
        )
        other_tp = dataclasses.replace(with_labels, attn_tp_size=2)
        check = CommonKVManager._check_prefill_canary_labels
        with _refused(self, "registers no canary labels"):
            check(decode(["kv_canary"]), stateless)
        with _refused(self, "same PP size"):
            check(decode(["kv_canary"]), dataclasses.replace(with_labels, pp_size=2))
        with _refused(self, "--kv-canary-real-data none"):
            check(decode(["kv_canary"]), other_tp)
        check(
            decode(["kv_canary"], key=identity),
            dataclasses.replace(other_tp, state_wire=[["kv_canary", identity]]),
        )
        check(decode(["kv_canary"], mla=True), other_tp)
        check(decode(["kv_canary"]), with_labels)
        check(decode([]), stateless)

    def test_canary_labels_need_the_stage_a_decode_rank_pairs_with(self):
        """Stages that register different entries send one wire per stage, and
        the entry check passes a stage that registered none. The stage a decode
        rank receives from must hold the decode's own label entries: one with
        no labels, or with labels of another format, is refused."""
        decode = SimpleNamespace(
            attn_tp_size=1,
            pp_size=2,
            pp_rank=1,
            is_mla_backend=False,
            is_hybrid_mla_backend=False,
            kv_args=SimpleNamespace(
                state_types=["swa", "kv_canary"],
                state_wire_keys=[None, "fmt.partial"],
                state_window_tails=[None, None],
            ),
        )
        info = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=2,
            page_size=4,
            kv_cache_dtype="auto",
            follow_bootstrap_room=True,
        )
        # Stage 0 registers one more entry, so the stages differ.
        stage0 = [["swa", None], ["kv_canary", "fmt.partial"], ["c128_state", None]]
        check = CommonKVManager._check_prefill_canary_labels
        for stage1, error in (
            (None, "registers no canary labels"),
            ([["swa", None]], "registers no canary labels"),
            ([["swa", None], ["kv_canary", "fmt.all"]], "registers canary labels"),
        ):
            with self.subTest(stage1=stage1):
                with _refused(self, error):
                    check(
                        decode, dataclasses.replace(info, state_wires=[stage0, stage1])
                    )
        with _refused(self, "registers no canary labels"):
            check(decode, dataclasses.replace(info, state_wires=[stage0]))
        check(
            decode,
            dataclasses.replace(
                info,
                state_wires=[stage0, [["swa", None], ["kv_canary", "fmt.partial"]]],
            ),
        )

    def test_a_draft_s_labels_pair_only_with_a_draft_s(self):
        """Under PD an EAGLE draft's label rows ride after the target's in the
        full band's component. A peer whose component holds the target's rows
        alone is refused, from either side; the merged key still names the
        fingerprint recipe, so identity-only labels pair across TP sizes."""

        def wire(key, *, draft):
            def entry(ptr):
                return LabelStateEntry(
                    state_type=StateType.KV_CANARY,
                    region=Region(ptrs=(ptr,), lens=(64,), item_lens=(32,)),
                    wire_key=key,
                )

            entries = (entry(1),)
            if draft:
                entries = with_draft_labels(entries, (entry(2),))
            return [[entry.state_type.value, entry.wire_key] for entry in entries]

        def decode(wire):
            return SimpleNamespace(
                attn_tp_size=1,
                pp_size=1,
                pp_rank=0,
                is_mla_backend=False,
                is_hybrid_mla_backend=False,
                kv_args=SimpleNamespace(
                    state_types=[state_type for state_type, _ in wire],
                    state_wire_keys=[key for _, key in wire],
                    state_window_tails=[None] * len(wire),
                ),
            )

        info = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=4,
            kv_cache_dtype="auto",
            follow_bootstrap_room=True,
        )
        check = CommonKVManager._check_prefill_canary_labels
        partial = "kv_canary.v2.partial.k"
        target_only = wire(partial, draft=False)
        with_draft = wire(partial, draft=True)
        check_state_wire(with_draft, with_draft)
        check(decode(with_draft), dataclasses.replace(info, state_wire=with_draft))
        for prefill, ours in ((target_only, with_draft), (with_draft, target_only)):
            with self.subTest(prefill=prefill, decode=ours):
                with _refused(self, "KV canary labels"):
                    check_state_wire(prefill, ours)
                with _refused(self, "registers canary labels"):
                    check(decode(ours), dataclasses.replace(info, state_wire=prefill))
        other_tp = dataclasses.replace(info, attn_tp_size=2)
        with _refused(self, "--kv-canary-real-data none"):
            check(
                decode(with_draft), dataclasses.replace(other_tp, state_wire=with_draft)
            )
        identity = wire("kv_canary.v2.none", draft=True)
        check(decode(identity), dataclasses.replace(other_tp, state_wire=identity))

    def test_ranks_of_one_stage_must_agree(self):
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        self.assertEqual(
            _register(
                server, pp_rank=0, pp_size=1, wire=_wire({"window_16": 16}), tp_size=2
            ).status,
            200,
        )
        response = _register(
            server,
            pp_rank=0,
            pp_size=1,
            wire=_wire({"window_16": 13}),
            tp_rank=1,
            tp_size=2,
        )
        self.assertEqual(response.status, 400)
        self.assertIn("one pipeline stage", response.text)

    def test_a_dense_prefill_answers_as_before_state_entries(self):
        """BUG REGRESSION. A prefill without state entries must answer only the
        fields a decode that predates state entries can read."""
        fields = {field.name for field in dataclasses.fields(PrefillServerInfo)}
        older = fields - {"state_wire", "state_wires"}
        for wire in ([], None):
            with self.subTest(wire=wire):
                server = CommonKVBootstrapServer("127.0.0.1", 0)
                self.assertEqual(
                    _register(server, pp_rank=0, pp_size=1, wire=wire).status, 200
                )
                response = asyncio.run(
                    server._handle_route_get(
                        _Request(
                            query={
                                "prefill_dp_rank": "-1",
                                "prefill_cp_rank": "-1",
                                "target_tp_rank": "-1",
                                "target_pp_rank": "-1",
                            }
                        )
                    )
                )
                self.assertLessEqual(set(json.loads(response.text)), older)


class TestIncompatiblePrefill(CustomTestCase):
    def test_an_incompatible_prefill_fails_only_its_own_requests(self):
        """BUG REGRESSION. A decode serving several prefills turns away, through
        its bootstrap queue and on the queue's own retry settings, one it cannot
        pair with: another transfer backend, page size or KV cache dtype, other
        window state entries, or an attention TP size that neither divides nor
        is divided by its own (3 against 2), whose ranks it could not map. The
        requests routed to it fail at its first answer, each aborted with its
        address and the reason, spending none of their attempts. In the same
        pass, the requests of the compatible prefills go on, on the same
        scheduler, and that of a prefill that gives no answer spends its first
        attempt and waits."""
        decode = _registered(_WINDOWS)[1]
        wire = state_wire(decode)
        servers = {
            "compatible:1": _prefill_server(wire),
            "backend:1": {
                **_route_answer(_prefill_server(wire)),
                "transfer_backend": "nixl",
            },
            "page_size:1": _prefill_server(wire, page_size=16),
            "kv_cache_dtype:1": _prefill_server(wire, kv_cache_dtype="fp8_e4m3"),
            "window:1": _prefill_server(wire[:-1]),
            "tp3:1": _prefill_server(wire, tp_size=3),
            "silent:1": None,
            "compatible:2": _prefill_server(wire),
        }
        reasons = {
            "backend:1": "Transfer backend mismatch",
            "page_size:1": "Page size mismatch",
            "kv_cache_dtype:1": "KV cache dtype mismatch",
            "window:1": "PD state entry mismatch",
            "tp3:1": "prefill attn_tp_size=3, decode attn_tp_size=2",
        }
        queue = _decode_queue(_decode_manager(decode))
        waiting = _waiting(queue.kv_manager, servers)
        with (
            _answering(servers),
            self.assertLogs("sglang.srt.disaggregation", "ERROR"),
        ):
            ready = queue._ensure_prefill_info(waiting)
            aborts = _aborts(queue, waiting)
        compatible = ["compatible:1", "compatible:2"]
        self.assertEqual(list(ready), compatible)
        self.assertEqual(list(queue.kv_manager.prefill_info_table), compatible)
        for address, abort in aborts.items():
            with self.subTest(address):
                if address in reasons:
                    self.assertIn(f"Prefill server {address} cannot pair", abort)
                    self.assertIn(reasons[address], abort)
                else:
                    self.assertIsNone(abort)
                self.assertEqual(
                    waiting[address][0].awaiting_prefill_dp_rank,
                    address not in reasons,
                )
                self.assertEqual(
                    waiting[address][0].prefill_info_attempts,
                    int(address == "silent:1"),
                )

    def test_a_canary_prefill_labelling_otherwise_fails_beside_a_healthy_one(self):
        """BUG REGRESSION. A decode checking KV canary labels turns away, through
        its bootstrap queue, a prefill whose labels it cannot check: one with
        another fingerprint recipe, and one that registers no labels. Their
        requests fail at the prefill's first answer, each with its address and
        the reason, and the prefill labelling alike, queued in the same pass,
        is ready. Raised as a plain RuntimeError, the canary's refusals left
        the queue and stopped the decode's scheduler."""
        servers = {
            "recipe:1": _prefill_server([["kv_canary", "fmt.all"]]),
            "unlabelled:1": _prefill_server(None),
            "healthy:1": _prefill_server([["kv_canary", "fmt.none"]]),
        }
        reasons = {
            "recipe:1": "KV canary labels",
            "unlabelled:1": "registers no canary labels",
        }
        decode = KVArgs()
        decode.state_types, decode.state_sub_pools = [StateType.KV_CANARY], [None]
        decode.state_wire_keys, decode.state_window_tails = ["fmt.none"], [None]
        queue = _decode_queue(_decode_manager(decode))
        waiting = _waiting(queue.kv_manager, servers)
        with (
            _answering(servers),
            self.assertLogs("sglang.srt.disaggregation", "ERROR"),
        ):
            ready = queue._ensure_prefill_info(waiting)
            aborts = _aborts(queue, waiting)
        self.assertEqual(list(ready), ["healthy:1"])
        self.assertEqual(list(queue.kv_manager.prefill_info_table), ["healthy:1"])
        for address, abort in aborts.items():
            with self.subTest(address):
                if address in reasons:
                    self.assertIn(f"Prefill server {address} cannot pair", abort)
                    self.assertIn(reasons[address], abort)
                else:
                    self.assertIsNone(abort)

    def test_a_refused_address_is_asked_once_per_interval_then_forgotten(self):
        """The decode keeps no refusal past its retry interval. On the queue's
        own settings and a simulated clock, a request to a prefill it cannot
        pair with fails at once. A burst of requests to that address within
        the interval draws no further probe and waits; once the interval has
        passed, it asks again and pairs with the compatible prefill that
        replaced the refused one there. No request spends an attempt on a
        refusal. Addresses refused once that never return leave no entry
        behind, in the queue or in the manager's room tracker."""
        decode = _registered(_WINDOWS)[1]
        wire = state_wire(decode)
        refusing = _route_answer(_prefill_server(wire, page_size=16))
        departed = [f"departed:{i}" for i in range(256)]
        servers = {"prefill:1": refusing, **dict.fromkeys(departed, refusing)}
        queue = _decode_queue(_decode_manager(decode))
        clock = Mock(return_value=100.0)
        with (
            _answering(servers) as get,
            patch("sglang.srt.disaggregation.decode.time", Mock(monotonic=clock)),
        ):
            refused = _waiting(queue.kv_manager, servers)
            with self.assertLogs("sglang.srt.disaggregation", "ERROR"):
                self.assertEqual(queue._ensure_prefill_info(refused), {})
                aborts = _aborts(queue, refused)
            for abort in aborts.values():
                self.assertIn("Page size mismatch", abort)
            self.assertEqual(dict(queue.kv_manager.addr_to_rooms_tracker), {})

            burst = _waiting(queue.kv_manager, ["prefill:1"], first_room=len(servers))
            for elapsed in (0.2, 0.5, 0.9):
                clock.return_value = 100.0 + elapsed
                self.assertEqual(queue._ensure_prefill_info(burst), {})
            self.assertEqual(_probes(get, "prefill:1"), 1)
            self.assertEqual(_aborts(queue, burst), {"prefill:1": None})

            servers["prefill:1"] = _prefill_server(wire)
            clock.return_value = 100.0 + queue._ensure_retry_interval
            self.assertEqual(queue._ensure_prefill_info(burst), burst)
            self.assertEqual(_probes(get, "prefill:1"), 2)
            self.assertEqual(_aborts(queue, burst), {"prefill:1": None})
        self.assertEqual(list(queue.kv_manager.prefill_info_table), ["prefill:1"])
        self.assertEqual(queue._ensure_last_attempt_time, {})
        self.assertEqual(
            {
                decode_req.prefill_info_attempts
                for reqs in (*refused.values(), *burst.values())
                for decode_req in reqs
            },
            {0},
        )
        burst_room = burst["prefill:1"][0].kv_receiver.bootstrap_room
        self.assertEqual(
            dict(queue.kv_manager.addr_to_rooms_tracker), {"prefill:1": {burst_room}}
        )

    def test_an_address_leaves_the_room_tracker_with_its_last_room(self):
        """The manager tracks the live rooms routed to each prefill address.
        Clearing one of two rooms at an address keeps the other, and clearing
        the last removes the address."""
        manager = _decode_manager(_registered(_WINDOWS)[1])
        tracker = manager.addr_to_rooms_tracker
        first, second = (
            CommonKVReceiver(manager, "prefill:1", bootstrap_room=room)
            for room in (1, 2)
        )
        self.assertEqual(dict(tracker), {"prefill:1": {1, 2}})
        first.clear()
        self.assertEqual(dict(tracker), {"prefill:1": {2}})
        second.clear()
        self.assertEqual(dict(tracker), {})

    def test_a_room_cleared_after_its_prefill_was_dropped_brings_none_back(self):
        """The heartbeat drops a lost prefill's address with its rooms. A room
        of that address cleared afterwards leaves the address absent, instead
        of bringing it back empty."""
        manager = _decode_manager(_registered(_WINDOWS)[1])
        lost = CommonKVReceiver(manager, "prefill:1", bootstrap_room=1)
        with self.assertLogs("sglang.srt.disaggregation.common.conn", "ERROR"):
            manager._handle_node_failure("prefill:1")
        self.assertEqual(dict(manager.addr_to_rooms_tracker), {})
        lost.clear()
        self.assertEqual(dict(manager.addr_to_rooms_tracker), {})

    def test_a_purge_at_a_rooms_publication_leaves_it_tracked_or_failed(self):
        """A receiver publishes its room to the heartbeat's purge as the last
        step of its construction, once the room has its bootstrap status. A
        purge of its prefill just before that leaves the live room tracked for
        the next purge, and one just after it fails the room with the reason:
        the room is never left live, untracked and without a recorded
        outcome."""
        for before in (True, False):
            with self.subTest(before=before):
                manager = _decode_manager(_registered(_WINDOWS)[1])
                manager.connection_lock = _PurgeAtPublication(
                    manager, "prefill:1", before=before
                )
                with self.assertLogs("sglang.srt.disaggregation.common.conn", "ERROR"):
                    receiver = CommonKVReceiver(manager, "prefill:1", bootstrap_room=1)
                tracked = dict(manager.addr_to_rooms_tracker) == {"prefill:1": {1}}
                if before:
                    self.assertTrue(tracked)
                    self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
                else:
                    self.assertFalse(tracked)
                    self.assertEqual(receiver.poll(), KVPoll.Failed)
                    self.assertIn(
                        "Lost connection with prefill instance",
                        manager.failure_records[1],
                    )

    def test_a_fault_in_the_decode_still_raises(self):
        """Only a prefill's incompatibility is a refusal: a fault of this decode
        still propagates out of the bootstrap queue."""
        queue = _decode_queue(_decode_manager(_registered(_WINDOWS)[1]))
        servers = {
            "compatible:1": _prefill_server(state_wire(queue.kv_manager.kv_args))
        }
        with (
            _answering(servers),
            patch.object(
                CommonKVManager, "_resolve_rank_mapping", side_effect=KeyError("fault")
            ),
            self.assertRaises(KeyError),
        ):
            queue._ensure_prefill_info(_waiting(queue.kv_manager, servers))


if __name__ == "__main__":
    unittest.main()
