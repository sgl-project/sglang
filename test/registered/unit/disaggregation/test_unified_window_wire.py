"""PD peers carry each window sub-pool of a unified pool as a state entry of its
own; peers pair entries by position and refuse mismatched entries up front,
failing only the requests routed to the refused peer."""

import asyncio
import dataclasses
import json
import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport
from sglang.srt.disaggregation.utils import (
    IncompatiblePrefillError,
    align_window_tails,
    check_layout_identity,
    check_stage_state_wires,
    check_state_wire,
    get_kv_transfer_buf_infos,
    setup_state_kv_args,
    state_indices_per_entry,
    state_wire,
)
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    FullLayerParts,
    IndexKeyGeometry,
    MHAGeometry,
    MLAGeometry,
    MLARowFormat,
    StateGeometry,
    StateLifetime,
    WindowLayers,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.page import PageEnvelopeHostLayout
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    DenseDraftRegion,
    FusedDraftPlacement,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_MHA = MHAGeometry(head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16)
_WINDOWS = (16, 8, 4)


def _build(
    decls,
    *,
    fused_draft=None,
    state_layers=(),
    full_tokens=128,
    layer_major=(),
    speculative_num_draft_tokens=None,
):
    setup_allocator_context()
    plan = plan_kv_storage(
        decls,
        page_size=4,
        fused_draft=fused_draft,
        layer_major=set(layer_major),
        speculative_num_draft_tokens=speculative_num_draft_tokens,
    )
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=full_tokens,
            window_tokens=64,
            state_slots=4 if state_layers else 0,
            max_running_requests=3,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    ctx = UnifiedBuildContext(
        device="cpu",
        start_layer=0,
        end_layer=max(d.layer_id for d in decls) + 1,
        enable_memory_saver=False,
        need_sort=False,
        max_num_reqs=3,
        lazy_compaction=True,
        state_cache_params=SimpleNamespace(layers=state_layers)
        if state_layers
        else None,
        # Its layer-major pages hold 32 B rows of 8 latent and 8 RoPE values,
        # which no writer encodes.
        layout_only=True,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
    )
    return build_kv_storage(plan, sized, ctx)


def _storage(windows, *, geometry=_MHA, **build):
    decls = kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=geometry,
        windows=[
            WindowLayers(layer_ids=(i + 1,), geometry=geometry, window=w)
            for i, w in enumerate(windows)
        ],
    )
    return _build(decls, **build)


def _layer_major_storage():
    """A sparse-attention trunk: layer-major FP8 latent pages with index keys,
    beside recurrent state."""
    decls = kv_layer_decls(
        full_layer_ids=(0, 2),
        full_geometry=MLAGeometry(
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            kv_cache_dtype=torch.float8_e4m3fn,
            row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=32),
        ),
        full_layer_parts=(
            FullLayerParts(
                layer_ids=(0, 2), geometry=IndexKeyGeometry(index_head_dim=128)
            ),
        ),
        state_layer_ids=(1,),
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        ),
    )
    return _build(decls, state_layers=(1,), layer_major=("full",))


def _speculative_state_storage(draft_tokens):
    """A trunk of full, window and recurrent-state layers, as a DFLASH target
    whose draft rides in its window plans it: with ``draft_tokens``, its state
    slots keep verify scratch and the speculative address granule; with none,
    packed slots, as servers before that granule lay them out whether or not
    they decode speculatively."""
    decls = kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=_MHA,
        windows=[WindowLayers(layer_ids=(1,), geometry=_MHA, window=16)],
        state_layer_ids=(2,),
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        ),
    )
    return _build(decls, state_layers=(2,), speculative_num_draft_tokens=draft_tokens)


def _kv_args(storage):
    kv_args = KVArgs()
    setup_state_kv_args(kv_args, storage)
    return kv_args


def _registered(windows, **options):
    storage = _storage(windows, **options)
    return storage, _kv_args(storage)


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
    layout_identity=None,
):
    payload = {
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
    if layout_identity is not None:
        payload["layout_identity"] = layout_identity
    return asyncio.run(server._handle_route_put(_Request(payload)))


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


def _legacy(server) -> dict:
    """``server``'s answer as a bootstrap server predating the layout identity
    and the session answers."""
    answer = _route_answer(server)
    for field in ("layout_identity", "session"):
        answer.pop(field, None)
    return answer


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
    # The rest of the heartbeat's state (`_probe_prefill`).
    manager.max_failures = 2
    manager.session_pool_lock = threading.Lock()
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
        kv_args = SimpleNamespace(
            state_types=[StateType.SWA, StateType.SWA, StateType.SWA],
            state_sub_pools=["window_16", "window_8", None],
        )
        aligned = align_window_tails(
            kv_args,
            [[1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12]],
            [[0, 0, 0, 0], [0, 0, 0], [0, 0]],
        )
        # A sub-pool window keeps its newest pages; a static pool's entry is unchanged.
        self.assertEqual(aligned, [[1, 2, 3, 4], [7, 8, 9], [10, 11, 12]])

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
        """BUG REGRESSION. A prefill without state entries or a layout
        identity must answer only the fields a decode that predates them can
        read."""
        fields = {field.name for field in dataclasses.fields(PrefillServerInfo)}
        older = fields - {"state_wire", "state_wires", "layout_identity"}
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


# K and V rows of 16 and 32 bytes, then of 32 and 16: entries of the same size.
_ASYM = MHAGeometry(
    head_num=1, head_dim=8, v_head_dim=16, kv_cache_dtype=torch.bfloat16
)
_SWAPPED = msgspec.structs.replace(_ASYM, head_dim=16, v_head_dim=8)


def _mismatch(prefill, decode) -> Optional[str]:
    """Why ``decode`` refuses ``prefill``'s layout identity, or None."""
    try:
        check_layout_identity(
            prefill=prefill.layout_identity,
            decode=decode.layout_identity,
            required=decode.requires_layout_identity,
        )
    except IncompatiblePrefillError as reason:
        return str(reason)
    return None


def _window_draft(version):
    """A dense draft riding in the 16-token window sub-pool, written by the
    draft checkpoint of version ``version``."""
    placement = FusedDraftPlacement.from_counts(
        counts={"window_16": [1]},
        regions={
            "window_16": DenseDraftRegion(
                lane_num=1, head_num=1, head_dim=8, store_dtype=torch.bfloat16
            )
        },
    )
    return msgspec.structs.replace(placement, source=version)


def _unified_prefill_server(geometry, *, states_identity=True):
    """A bootstrap server on which a unified prefill of ``geometry`` on
    attention TP 2 registered, stating its layout identity unless not
    ``states_identity``."""
    kv_args = _registered(_WINDOWS, geometry=geometry)[1]
    identity = kv_args.layout_identity if states_identity else None
    return _prefill_server(state_wire(kv_args), layout_identity=identity)


def _health(server):
    """The headers ``server``'s health check answers a heartbeat with."""
    return asyncio.run(server._handle_health_check(_Request())).headers


def _heartbeat(manager, address, headers):
    """One heartbeat to ``address``, answered with ``headers``."""
    reply = Mock(status_code=200, headers=headers)
    manager.session_pool = {address: Mock(get=Mock(return_value=reply))}
    manager._probe_prefill(address)


class TestLayoutIdentity(CustomTestCase):
    def test_a_decode_pairs_only_with_its_own_layout_identity(self):
        """A decode pairs with a prefill that lays its unified pages out as it
        does, whatever either arena's size, and refuses one whose rows sit
        elsewhere in pages of the same size, which no per-transfer length check
        tells apart, naming both identities."""
        decode_storage, decode = _registered(_WINDOWS, geometry=_ASYM)
        _, prefill = _registered(_WINDOWS, geometry=_ASYM, full_tokens=256)
        self.assertIsNone(_mismatch(prefill, decode))
        swapped_storage, swapped = _registered(_WINDOWS, geometry=_SWAPPED)
        self.assertEqual(
            get_kv_transfer_buf_infos(swapped_storage)[2],
            get_kv_transfer_buf_infos(decode_storage)[2],
        )
        self.assertEqual(swapped.state_item_lens, decode.state_item_lens)
        mismatch = _mismatch(swapped, decode)
        self.assertIn(swapped.layout_identity, mismatch)
        self.assertIn(decode.layout_identity, mismatch)

    def test_a_prefill_stating_none_pairs_unless_the_decode_needs_one(self):
        """A prefill that predates the identity states none. A decode whose
        pages such a prefill lays out alike, with or without a fused draft,
        pairs with it; one with layer-major pages turns it away."""
        draft = FusedDraftPlacement.from_counts(
            counts={"full": [1]},
            regions={
                "full": DenseDraftRegion(
                    lane_num=1, head_num=1, head_dim=8, store_dtype=torch.bfloat16
                )
            },
        )
        old_prefill = KVArgs()
        for decode in (
            _registered(_WINDOWS)[1],
            _registered(_WINDOWS, fused_draft=draft)[1],
        ):
            self.assertIsNotNone(decode.layout_identity)
            self.assertIsNone(_mismatch(old_prefill, decode))
        layer_major = _kv_args(_layer_major_storage())
        self.assertIn("states no layout identity", _mismatch(old_prefill, layer_major))

    def test_peers_loading_one_draft_from_two_places_pair(self):
        """A prefill and a decode may load one draft from different places,
        here a draft in a window sub-pool read from the hub's snapshot and
        from a local copy: their identities are equal and they pair, while L3
        files each one's pages under its own version of the weights."""
        prefill_storage, prefill = _registered(
            _WINDOWS, fused_draft=_window_draft("a" * 40)
        )
        decode_storage, decode = _registered(
            _WINDOWS, fused_draft=_window_draft("files-" + "c" * 24)
        )
        self.assertEqual(prefill.layout_identity, decode.layout_identity)
        self.assertIsNone(_mismatch(prefill, decode))
        self.assertNotEqual(
            prefill_storage.storage_format_tag(), decode_storage.storage_format_tag()
        )

    def test_the_ranks_of_a_prefill_state_one_layout_identity(self):
        """The bootstrap server keeps one layout identity per prefill: a rank
        that states another, or none beside one, is refused."""
        _, prefill = _registered(_WINDOWS, geometry=_ASYM)
        rank = dict(pp_rank=0, pp_size=1, wire=state_wire(prefill), tp_size=2)
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        ok = _register(server, **rank, layout_identity=prefill.layout_identity)
        self.assertEqual(ok.status, 200)
        for other in ("0" * 24, None):
            refused = _register(server, **rank, tp_rank=1, layout_identity=other)
            self.assertEqual(refused.status, 400)
            self.assertIn("Unified page layouts differ", refused.text)

    def test_a_prefill_replaced_at_its_address_is_checked_again(self):
        """A decode keeps its verdict on a prefill while the prefill's
        heartbeats answer from the bootstrap session that verdict was reached
        with, and asks no more. A replacement at the same address answers from
        another session, so its next request checks it again: one whose rows
        sit elsewhere in pages of the same size is turned away."""
        decode = _registered(_WINDOWS, geometry=_ASYM)[1]
        manager = _decode_manager(decode)
        first = _unified_prefill_server(_ASYM)
        with _answering({"prefill:1": first}):
            self.assertTrue(manager.try_ensure_parallel_info("prefill:1"))

        _heartbeat(manager, "prefill:1", _health(first))
        with _answering({}) as get:
            self.assertTrue(manager.try_ensure_parallel_info("prefill:1"))
        get.assert_not_called()

        replacement = _unified_prefill_server(_SWAPPED)
        _heartbeat(manager, "prefill:1", _health(replacement))
        with (
            _answering({"prefill:1": replacement}),
            self.assertRaisesRegex(IncompatiblePrefillError, decode.layout_identity),
        ):
            manager.try_ensure_parallel_info("prefill:1")

    def test_a_heartbeat_naming_another_session_drops_the_verdict(self):
        """A decode keeps its verdict on a prefill, static or unified, while the
        prefill's heartbeats name the bootstrap session its answer named. A
        heartbeat that starts naming a session (an upgrade from a server
        predating it), stops naming one, or names another comes from a
        replacement at the address, and drops the verdict."""
        static = _prefill_server(None)
        unified = _unified_prefill_server(_ASYM)
        upgraded = _unified_prefill_server(_ASYM)
        unified_decode = lambda: _registered(_WINDOWS, geometry=_ASYM)[1]
        cases = {
            "unchanged static": (KVArgs, static, _health(static), True),
            "unchanged unified": (unified_decode, unified, _health(unified), True),
            "legacy to new": (KVArgs, _legacy(static), _health(static), False),
            "new to legacy": (KVArgs, static, {}, False),
            "new to new": (unified_decode, unified, _health(upgraded), False),
        }
        for name, (decode, answered, heartbeat, kept) in cases.items():
            with self.subTest(name):
                manager = _decode_manager(decode())
                with _answering({"prefill:1": answered}):
                    self.assertTrue(manager.try_ensure_parallel_info("prefill:1"))
                _heartbeat(manager, "prefill:1", heartbeat)
                self.assertEqual("prefill:1" in manager.prefill_info_table, kept)


def _state_slot_bytes(kv_args) -> list:
    """The bytes a PD peer steps its recurrent state slots by."""
    return kv_args.state_item_lens[kv_args.state_types.index(StateType.MAMBA)]


def _mooncake_prefill(kv_args):
    """A Mooncake prefill manager holding ``kv_args``, at attention TP 1, as
    far as registering a decode needs one."""
    manager = object.__new__(MooncakeKVManager)
    # No metadata buffers or KV entries: these managers transfer nothing, and
    # a unified pool's KV envelope is checked on its own path.
    kv_args.aux_data_ptrs = []
    kv_args.kv_item_lens = []
    manager.kv_args = kv_args
    manager.is_mla_backend = False
    manager.is_hybrid_mla_backend = False
    manager.pp_size = 1
    manager.attn_tp_size = manager.state_tp_size = 1
    manager.session_lock = threading.Lock()
    manager.failed_sessions = set()
    manager.session_failures = defaultdict(int)
    manager.failed_session_probes = {}
    manager.state_layout_rejections = {}
    manager.state_strides_validated = set()
    manager.decode_kv_args_table = {}
    manager.transport = MooncakeTransport(engine=Mock())
    manager._peers = {}
    return manager


def _decode_registration(kv_args):
    """What a decode holding ``kv_args`` registers with a prefill at attention
    TP 1."""
    return SimpleNamespace(
        mooncake_session_id="decode",
        dst_attn_tp_size=1,
        dst_kv_ptrs=[],
        dst_kv_item_lens=[],
        dst_aux_ptrs=[],
        staging_base_ptr=0,
        dst_state_data_ptrs=kv_args.state_data_ptrs,
        dst_state_item_lens=kv_args.state_item_lens,
        dst_state_layer_ids=kv_args.state_layer_ids,
        requires_dcp_relayout=False,
        dst_draft_rows_dcp_collapsed=False,
    )


class TestSpeculativeStateSlots(CustomTestCase):
    """Upstream #57182 lays a speculative state's slots out on the address
    granule, which servers before it pack. Its PD state stride changes while
    the L3 host bytes do not, so a peer from before it must not pair with a
    server after it, in either rollout direction."""

    def setUp(self):
        self.new_storage = _speculative_state_storage(draft_tokens=4)
        self.new = _kv_args(self.new_storage)
        # Servers before the granule pack the slots whether they speculate or
        # not; this build lays them out as such a server does.
        self.old_storage = _speculative_state_storage(draft_tokens=None)
        self.old = _kv_args(self.old_storage)

    def test_the_pd_state_stride_changes_and_the_l3_bytes_do_not(self):
        """The wire entries and their order are alike, so the bootstrap's
        state wire tells the two apart no more than an absent identity does.
        Each 176 B state slot (a 48 B conv window, 128 B of temporal state)
        steps 8,192 B instead of 192 B, its temporal rows on the 4,096 B
        granule; the L3 namespace stays the host pools' own and the state's
        host copy the per-layer projection, whose rows do not depend on the
        slot pitch."""
        self.assertEqual(state_wire(self.new), state_wire(self.old))
        self.assertEqual(_state_slot_bytes(self.new), [8192])
        self.assertEqual(_state_slot_bytes(self.old), [192])
        self.assertNotEqual(self.new.layout_identity, self.old.layout_identity)
        for storage in (self.new_storage, self.old_storage):
            self.assertIsNone(storage.storage_format_tag())
            state = storage.plan.of_lifetime(StateLifetime).name
            self.assertNotIsInstance(storage.host_layout(state), PageEnvelopeHostLayout)

    def test_a_decode_turns_away_a_prefill_from_before_the_granule(self):
        """A new decode with granule slots needs its prefill to state a layout
        identity; a prefill from before the granule states none and is refused
        at bootstrap, per peer and with the reason, before any transfer. A
        decode packing its slots, and a token-major decode, still pair with
        it."""
        self.assertTrue(self.new.requires_layout_identity)
        old_prefill = _prefill_server(state_wire(self.old), tp_size=1)
        with (
            _answering({"prefill:1": _legacy(old_prefill)}),
            self.assertRaisesRegex(
                IncompatiblePrefillError, "states no layout identity"
            ) as refusal,
        ):
            _decode_manager(self.new).try_ensure_parallel_info("prefill:1")
        self.assertIs(type(refusal.exception), IncompatiblePrefillError)
        for decode in (self.old, _registered(_WINDOWS)[1]):
            with self.subTest(decode=decode.state_types):
                self.assertFalse(decode.requires_layout_identity)
                manager = _decode_manager(decode)
                answer = _legacy(_prefill_server(state_wire(decode), tp_size=1))
                with _answering({"prefill:1": answer}):
                    self.assertTrue(manager.try_ensure_parallel_info("prefill:1"))

    def test_a_prefill_turns_away_a_decode_from_before_the_granule(self):
        """The other direction: a decode from before the granule checks no
        identity, so a new prefill refuses it when it registers, before any
        transfer, for its packed state slots; the requests routed there then
        fail with the reason. A decode laying its slots out alike, and a
        token-major pair, register."""
        with get_context().override_server_args(
            enable_unified_memory=True,
            disaggregation_transfer_backend="mooncake",
            speculative_algorithm="DFLASH",
        ):
            manager = _mooncake_prefill(self.new)
            reason = manager._publish_peer_registration(
                "decode", _decode_registration(self.old)
            )
            self.assertIn("state slot mismatch", reason)
            self.assertIn("[8192]", reason)
            self.assertIn("[192]", reason)
            self.assertEqual(manager.state_layout_rejections, {"decode": reason})

            alike = _mooncake_prefill(self.new)
            self.assertIsNone(
                alike._publish_peer_registration(
                    "decode", _decode_registration(self.new)
                )
            )
            token_major = _registered(_WINDOWS)[1]
            pair = _mooncake_prefill(token_major)
            self.assertIsNone(
                pair._publish_peer_registration(
                    "decode", _decode_registration(token_major)
                )
            )

    def test_static_and_separate_mamba_layouts_keep_their_own_checks(self):
        """Off unified memory, or across attention TP sizes, a Mamba entry is
        resliced or checked by its send path, as before."""
        for unified, tp in ((False, 1), (True, 2)):
            with self.subTest(unified=unified, decode_tp=tp):
                with get_context().override_server_args(enable_unified_memory=unified):
                    manager = _mooncake_prefill(self.new)
                    info = _decode_registration(self.old)
                    info.dst_attn_tp_size = tp
                    _, reason = manager._validate_peer_state_layout(info)
                    self.assertIsNone(reason)


class TestIncompatiblePrefill(CustomTestCase):
    def test_an_incompatible_prefill_fails_only_its_own_requests(self):
        """BUG REGRESSION. A decode serving several prefills turns away, through
        its bootstrap queue and on the queue's own retry settings, one it cannot
        pair with: another transfer backend, page size or KV cache dtype, other
        window state entries, an attention TP size that neither divides nor is
        divided by its own (3 against 2), whose ranks it could not map, unified
        pages laid out otherwise, or no layout identity when this decode needs
        one. The requests routed to it fail at its first answer, each aborted
        with its address and the reason, spending none of their attempts. In
        the same pass, the requests of the compatible prefills go on, on the
        same scheduler, and that of a prefill that gives no answer spends its
        first attempt and waits."""
        decode = _registered(_WINDOWS, geometry=_ASYM)[1]
        decode.requires_layout_identity = True
        wire = state_wire(decode)
        identity = dict(layout_identity=decode.layout_identity)
        swapped = _registered(_WINDOWS, geometry=_SWAPPED)[1]
        servers = {
            "compatible:1": _prefill_server(wire, **identity),
            "backend:1": {
                **_route_answer(_prefill_server(wire, **identity)),
                "transfer_backend": "nixl",
            },
            "page_size:1": _prefill_server(wire, page_size=16, **identity),
            "kv_cache_dtype:1": _prefill_server(
                wire, kv_cache_dtype="fp8_e4m3", **identity
            ),
            "window:1": _prefill_server(wire[:-1], **identity),
            "tp3:1": _prefill_server(wire, tp_size=3, **identity),
            "swapped:1": _prefill_server(
                state_wire(swapped), layout_identity=swapped.layout_identity
            ),
            "old:1": _prefill_server(wire),
            "silent:1": None,
            "compatible:2": _prefill_server(wire, **identity),
        }
        reasons = {
            "backend:1": "Transfer backend mismatch",
            "page_size:1": "Page size mismatch",
            "kv_cache_dtype:1": "KV cache dtype mismatch",
            "window:1": "PD state entry mismatch",
            "tp3:1": "prefill attn_tp_size=3, decode attn_tp_size=2",
            "swapped:1": swapped.layout_identity,
            "old:1": "states no layout identity",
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
                if address == "swapped:1":
                    # The layout reason names both identities.
                    self.assertIn(decode.layout_identity, abort)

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
