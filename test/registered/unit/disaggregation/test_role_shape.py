"""Tests of srt/disaggregation/role_shape.py that need no engine: the arithmetic, the phases on one rank, and the
tokenizer's drive over the ranks, with the engine's modules stood in for (Stubbed); and, against the engine's own
runtime context, what a face's model execution configs are and what activating a face changes (Entries).
"""

import asyncio
import contextlib
import importlib.util
import os
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
from unittest import mock

try:
    from sglang.test.ci.ci_register import register_cpu_ci

    ENGINE = True
except (
    ImportError
):  # the engine's dependencies are not installed: only Entries needs them
    ENGINE = False

    def register_cpu_ci(*args, **kwargs):
        return None


register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SRC = Path(__file__).resolve().parents[4] / "python/sglang/srt/disaggregation"


def load(name):
    """One engine file by itself, so that the test runs without the engine's dependencies. What the file imports
    from the engine it imports when it is called, and the test stands in for that."""
    full = f"sglang.srt.disaggregation.{name}"
    spec = importlib.util.spec_from_file_location(full, SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules, {full: module}
    ):  # a dataclass looks its module up while the file runs
        spec.loader.exec_module(module)
    return module


@dataclass
class Out:  # managers/io_struct.py PdRoleSwitchReqOutput
    success: bool = False
    message: str = ""
    old_role: str = ""
    new_role: str = ""
    safe_to_restore: bool = False
    shape: str = ""
    steps: Optional[Dict[str, float]] = None
    rolled_back: bool = False


@dataclass
class Req:  # PdRoleSwitchReqInput
    new_role: str = ""
    prepare_only: bool = False
    phase: Optional[str] = None
    decode_cuda_graph_bs: Optional[list] = None
    decode_cuda_graph_memory_gb: Optional[float] = None
    target_shape: Optional[str] = None


class Parallel:
    def __init__(self):
        self.stamp = {}

    def override_permanently(self, **kw):
        self.stamp.update(kw)


PAR, FLAGS, LOG = (
    Parallel(),
    types.SimpleNamespace(moe=types.SimpleNamespace(a2a_backend=None)),
    [],
)


@dataclass
class Demand:  # mem_cache/kv/alloc/demand.py KVDemand
    full_tokens: int = 0
    window_tokens: Optional[dict] = None
    state_slots: int = 0
    request_rows: int = 0


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


RS = stub(
    "sglang.srt.disaggregation.role_switch",
    _reject_reason=lambda scheduler, role: None,
    teardown_disaggregation=lambda scheduler: LOG.append("teardown"),
)
MIGRATE = stub("sglang.srt.disaggregation.migrate", enabled=lambda: False)
HELD = "PD_HELD"  # scheduler_components/request_list.py ListKind.PD_HELD
# what role_shape imports from the engine when it is called; in place only while this module's tests run
_ENGINE = mock.patch.dict(
    sys.modules,
    {
        m.__name__: m
        for m in (
            stub("sglang.srt.managers.io_struct", PdRoleSwitchReqOutput=Out),
            stub(
                "sglang.srt.runtime_context",
                get_parallel=lambda: PAR,
                get_flags=lambda: FLAGS,
                get_context=lambda: types.SimpleNamespace(
                    override=lambda source, **kw: LOG.append((source, kw))
                ),
                replace_model_execution_configs=lambda table: LOG.append(
                    ("table", table)
                ),
                get_disagg=lambda: types.SimpleNamespace(
                    num_reserved_decode_tokens=512
                ),
                get_memory=lambda: types.SimpleNamespace(disable_radix_cache=False),
            ),
            stub("sglang.srt.layers.moe.utils", get_moe_a2a_backend=lambda: None),
            stub("sglang.srt.layers.dp_attention", require_mlp_sync=lambda: True),
            stub(
                "sglang.srt.configs.model_execution",
                ModelRole=types.SimpleNamespace(TARGET="target"),
                model_role_scope=contextlib.contextmanager(
                    lambda role: (yield LOG.append(("scope", role)))
                ),
            ),
            stub(
                "sglang.srt.managers.scheduler_components.request_list",
                ListKind=types.SimpleNamespace(PD_HELD=HELD),
            ),
            stub("sglang.srt.mem_cache.kv.alloc.demand", KVDemand=Demand),
            stub("sglang.srt.disaggregation", role_switch=RS, migrate=MIGRATE),
            RS,
            MIGRATE,
        )
    },
)
shape = load("role_shape")


class Stubbed(unittest.TestCase):
    """role_shape with the engine's modules stood in for. No rank here holds bytes, so no checksum is compared."""

    def setUp(self):
        _ENGINE.start()
        self.addCleanup(_ENGINE.stop)
        unchecked = mock.patch.dict(
            os.environ, {"SGLANG_PD_ROLE_SWITCH_WEIGHTS_UNCHECKED": "1"}
        )
        unchecked.start()
        self.addCleanup(unchecked.stop)
        del LOG[:]


class Store:
    """A weight pool that has every object and moves no byte. ``lost``: the faces whose objects it cannot give."""

    in_place = False

    def __init__(self):
        self.lost = set()

    def has(self, keys):
        return True

    def get(self, items):
        if any(f"/{role}-" in key for role in self.lost for key, _, _ in items):
            raise RuntimeError("the pool lost an object")


@contextlib.contextmanager
def failing(st, step):
    """While the block runs, one step fails on this rank: the pool cannot give the decode face's objects
    ("overwrite") or the face in force's ("rollback"), or the bytes do not have the checksum ("verify")."""
    if step == "verify":
        with mock.patch.object(st, "expected", lambda role: "another checksum"):
            yield
        return
    role = "decode" if step == "overwrite" else st.active
    st.store.lost.add(role)
    try:
        yield
    finally:
        st.store.lost.discard(role)


class Scheduler:
    def __init__(self, role="prefill"):
        self.disaggregation_mode = types.SimpleNamespace(value=role)
        self._pd_role_switch_unhealthy = self._pd_role_switch_in_progress = (
            self._event_loop_should_restart
        ) = False
        self.idle, self.held = True, []
        self._served_model_scope = contextlib.ExitStack()
        self._served_model_scope.callback(LOG.append, "scope left")
        self.gc_controller = types.SimpleNamespace(
            on_cache_reset=lambda: LOG.append("gc")
        )
        self.tp_worker = types.SimpleNamespace(
            ensure_decode_cuda_graphs=lambda bs: LOG.append("graphs")
        )
        # four request slots of sliding-window KV a rank, counted as the engine's SWA allocator counts them; no
        # ceiling of its own (allocator/base.py prealloc_ceiling_fits)
        self.asked = []
        self.token_to_kv_pool_allocator = types.SimpleNamespace(
            size_swa=1024,
            page_size=256,
            alloc_extend_swa_tail=None,
            window_pool_names=lambda: ("swa",),
            request_allocators={},
            prealloc_ceiling_fits=lambda demand: self.asked.append(demand),
        )

    def is_fully_idle(self):
        return self.idle

    def init_disaggregation(self):
        LOG.append("init")

    def request_lists(self):
        return {HELD: self.held}


def state(rank=0, home="prefill"):
    experts = types.SimpleNamespace(
        num_local_experts=1, intermediate_size_per_partition=1
    )
    layer = types.SimpleNamespace(mlp="home")
    faces = {
        role: shape.Face(
            role,
            {"moe_a2a_backend": role},
            {"moe_ep_size": 8 if role == "prefill" else 1, "moe_tp_size": 1},
            types.SimpleNamespace(value=role),
            [(layer, types.SimpleNamespace(experts=experts, name=role))],
            [1],
            entries={"target": f"{role} entry"},
        )
        for role in shape.ROLES
    }
    st = shape.State(
        faces,
        home,
        Store(),
        [types.SimpleNamespace(data_ptr=lambda: 4096)] * 2,
        rank,
        "v",
    )  # a layer and the spare slot
    shape._STATE["st"] = st
    return st, layer


class Arithmetic(unittest.TestCase):
    def test_widths_are_the_engines(self):
        # runtime_context.derive_spawn_ranks / derive_parallel_widths, written out
        for tp, dp, ep in ((8, 1, 8), (8, 1, 1), (8, 2, 2), (16, 2, 4)):
            for r in range(tp):
                w = shape.moe_widths(tp, dp, r, ep)
                self.assertEqual(w["moe_tp_size"], tp // ep // dp)
                self.assertEqual(w["moe_ep_rank"], r % (tp // dp) // (tp // dp // ep))
                self.assertEqual(w["moe_tp_rank"], r % (tp // dp // ep))
                self.assertEqual(tp, w["moe_ep_size"] * dp * w["moe_tp_size"])
        with self.assertRaises(ValueError):
            shape.moe_widths(8, 1, 0, 3)

    def test_layout_is_aligned_and_does_not_overlap(self):
        offsets, total = shape.layout([1, 4096, 4097, 10])
        self.assertEqual(offsets, [0, 4096, 8192, 16384])
        self.assertEqual(total, 20480)

    def test_one_shape_or_two(self):
        """The switch that turns this on does not say the roles differ: only two different shapes do."""
        env = os.environ
        two = '{"prefill": {"ep_size": 8, "moe_a2a_backend": "megamoe", "moe_dense_tp_size": 1}, "decode": {"ep_size": 1, "moe_a2a_backend": "none", "moe_dense_tp_size": null}}'
        one = '{"prefill": {"ep_size": 1, "moe_a2a_backend": "none", "moe_dense_tp_size": null}, "decode": {"ep_size": 1, "moe_a2a_backend": "none", "moe_dense_tp_size": null}}'
        keep = {
            k: env.get(k)
            for k in (
                "SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE",
                "SGLANG_PD_ROLE_SWITCH_SHAPES",
            )
        }
        try:
            env.pop("SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE", None)
            env["SGLANG_PD_ROLE_SWITCH_SHAPES"] = two
            self.assertFalse(shape.enabled() or shape.dual())
            env["SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE"] = "1"
            self.assertTrue(shape.enabled() and shape.dual())
            env["SGLANG_PD_ROLE_SWITCH_SHAPES"] = one
            self.assertTrue(shape.enabled() and not shape.dual())
            del env["SGLANG_PD_ROLE_SWITCH_SHAPES"]
            self.assertTrue(shape.enabled() and not shape.dual())
        finally:
            for k, v in keep.items():
                env.pop(k, None) if v is None else env.__setitem__(k, v)

    def test_shapes_name_every_leaf_of_both_roles(self):
        with self.assertRaises(ValueError):
            shape.shapes('{"prefill": {"ep_size": 8}, "decode": {}}')


class OneRank(Stubbed):
    def test_stage_then_commit_changes_role_and_face(self):
        st, layer = state()
        s = Scheduler()
        self.assertEqual(
            shape.handle(s, Req("decode", prepare_only=True)).message, "ready"
        )
        self.assertEqual(LOG, [])  # a prepare changes nothing
        r = shape.handle(s, Req("decode", phase="stage"))
        self.assertTrue(
            r.success and st.dirty and set(r.steps) == {"overwrite", "verify"}
        )
        self.assertEqual(
            (st.active, LOG), ("prefill", [])
        )  # the role is not touched by a stage
        r = shape.handle(s, Req("decode", phase="commit"))
        self.assertTrue(r.success and s._event_loop_should_restart and not st.dirty)
        self.assertEqual(
            (st.active, r.shape, layer.mlp.name), ("decode", "decode", "decode")
        )
        self.assertEqual(PAR.stamp["moe_ep_size"], 1)
        self.assertEqual(
            LOG[:2], ["teardown", "gc"]
        )  # the old role's structures go before the flip
        flip = [
            x
            for x in LOG
            if x == "scope left"
            or (isinstance(x, tuple) and x[0] in ("table", "scope"))
        ]
        self.assertEqual(
            flip,
            ["scope left", ("table", {"target": "decode entry"}), ("scope", "target")],
        )
        self.assertEqual(
            LOG[-1], "init"
        )  # no graph capture unless the caller gives its footprint
        st, _ = state()
        s = Scheduler()
        shape.handle(s, Req("decode", phase="stage"))
        shape.handle(s, Req("decode", phase="commit", decode_cuda_graph_memory_gb=1.0))
        self.assertEqual(LOG[-2:], ["init", "graphs"])
        self.assertEqual(set(r.steps), {"teardown", "flip", "rebuild"})

    def test_failed_stage_is_undone_by_abort(self):
        for step in ("overwrite", "verify"):
            st, layer = state()
            s = Scheduler()
            with failing(st, step):
                r = shape.handle(s, Req("decode", phase="stage"))
            self.assertTrue(not r.success and r.safe_to_restore and st.dirty, step)
            r = shape.handle(s, Req("decode", phase="abort"))
            self.assertTrue(
                r.success and r.rolled_back and not st.dirty and "rollback" in r.steps,
                step,
            )
            self.assertEqual(
                (st.active, layer.mlp, s._pd_role_switch_unhealthy),
                ("prefill", "home", False),
            )
            self.assertEqual(
                [x for x in LOG if x in ("teardown", "init")], []
            )  # the role's structures were never touched

    def test_a_stage_left_open_blocks_the_next_switch_until_it_is_aborted(self):
        st, _ = state()
        s = Scheduler()
        with failing(st, "overwrite"):
            shape.handle(s, Req("decode", phase="stage"))
        r = shape.handle(
            s, Req("decode", prepare_only=True)
        )  # the regions may hold part of the other shape
        self.assertTrue(not r.success and not r.safe_to_restore)
        shape.handle(s, Req("decode", phase="abort"))
        self.assertTrue(shape.handle(s, Req("decode", prepare_only=True)).success)

    def test_abort_on_a_rank_that_did_not_stage_does_nothing(self):
        st, _ = state()
        r = shape.handle(Scheduler(), Req("decode", phase="abort"))
        self.assertTrue(r.success and r.steps is None)

    def test_rollback_that_fails_leaves_the_rank_unhealthy(self):
        st, _ = state()
        s = Scheduler()
        with failing(st, "overwrite"):
            self.assertFalse(shape.handle(s, Req("decode", phase="stage")).success)
        with failing(st, "rollback"):
            r = shape.handle(s, Req("decode", phase="abort"))
        self.assertTrue(
            not r.success and not r.safe_to_restore and s._pd_role_switch_unhealthy
        )

    def test_refusals(self):
        st, _ = state()
        s = Scheduler()
        self.assertFalse(
            shape.handle(s, Req("decode", phase="commit")).success
        )  # no stage before it
        self.assertFalse(shape.handle(s, Req("decode")).success)  # no phase: not driven
        s.idle = False
        r = shape.handle(s, Req("decode", phase="stage"))
        self.assertTrue(
            not r.success
            and r.safe_to_restore
            and "not idle" in r.message
            and not st.dirty
        )
        self.assertEqual(
            shape.handle(s, Req("prefill", prepare_only=True)).message, shape.SAME
        )
        s.idle, s.held = True, [object()]  # idle, but a retract pause holds a request
        r = shape.handle(s, Req("decode", phase="stage"))
        self.assertTrue(
            not r.success
            and r.safe_to_restore
            and "retract pause" in r.message
            and not st.dirty
        )
        shape._STATE.clear()
        self.assertFalse(
            shape.handle(Scheduler(), Req("decode", prepare_only=True)).success
        )  # faces not built

    def test_the_draft_models_graph_is_captured_once_when_the_engine_first_becomes_a_decode_engine(
        self,
    ):
        st, _ = state()
        s = Scheduler()
        eager = object()  # as the engine leaves a draft that was told not to capture: its eager runner where the graph would be, and "captured"
        runner = types.SimpleNamespace(
            model=object(),
            eager_runner=eager,
            decode_cuda_graph_runner=eager,
            decode_cuda_graph_captured=True,
        )

        def capture():
            LOG.append(("draft graphs", s.draft_worker._decode_graph_allowed))
            runner.decode_cuda_graph_runner = object()

        s.draft_worker = types.SimpleNamespace(
            _decode_graph_allowed=False,
            init_cuda_graphs=capture,
            draft_model_runner=runner,
        )
        for phase in ("stage", "commit"):
            self.assertTrue(
                shape.handle(
                    s, Req("decode", phase=phase, decode_cuda_graph_memory_gb=1.0)
                ).success
            )
        self.assertEqual(
            LOG[-2:], ["graphs", ("draft graphs", True)]
        )  # after the target's, with the decode graph allowed
        for role in ("prefill", "decode"):
            for phase in ("stage", "commit"):
                self.assertTrue(
                    shape.handle(
                        s, Req(role, phase=phase, decode_cuda_graph_memory_gb=1.0)
                    ).success
                )
        self.assertEqual(
            sum(1 for x in LOG if x == ("draft graphs", True)), 1
        )  # a captured graph stays
        s2 = Scheduler()  # no speculative decoding: nothing to capture
        state()
        for phase in ("stage", "commit"):
            self.assertTrue(
                shape.handle(
                    s2, Req("decode", phase=phase, decode_cuda_graph_memory_gb=1.0)
                ).success
            )

    def test_an_engine_with_no_room_for_one_decode_request_is_not_made_a_decode_engine(
        self,
    ):
        st, _ = state()
        s = Scheduler()
        s.token_to_kv_pool_allocator.size_swa = 512  # two request slots: a decode request needs a page and 512 reserved tokens
        r = shape.handle(s, Req("decode", phase="stage"))
        self.assertTrue(
            not r.success
            and r.safe_to_restore
            and "768" in r.message
            and "512" in r.message
            and not st.dirty
        )
        s.token_to_kv_pool_allocator.size_swa = 768
        self.assertTrue(shape.handle(s, Req("decode", phase="stage")).success)
        # what the pool was asked: a request of one token as the decode side prices it, a page and the reservation
        self.assertEqual(s.asked[-1], Demand(256 + 512, {"swa": 256 + 512}, 0, 0))
        st2, _ = state(home="decode")  # toward prefill the room is not asked about
        s2 = Scheduler("decode")
        s2.token_to_kv_pool_allocator.size_swa = 0
        self.assertTrue(shape.handle(s2, Req("prefill", phase="stage")).success)
        self.assertEqual(s2.asked, [])

    def test_a_pool_with_a_ceiling_of_its_own_answers_for_the_decode_request(self):
        """The unified pool prices a demand against all it holds (prealloc_ceiling_fits is True or False there):
        its answer stands, whatever the windows' size says."""
        for fits, size_swa, room in ((False, 1 << 20, False), (True, 0, True)):
            st, _ = state()
            s = Scheduler()
            alloc = s.token_to_kv_pool_allocator
            alloc.size_swa, alloc.request_allocators, alloc.prealloc_ceiling_fits = (
                size_swa,
                {"row": object()},
                lambda demand: (s.asked.append(demand), fits)[1],
            )
            r = shape.handle(s, Req("decode", phase="stage"))
            self.assertEqual((r.success, st.dirty), (room, room))
            self.assertEqual(
                s.asked[-1], Demand(768, {"swa": 768}, 0, 1)
            )  # with the request row such a pool binds
            if not room:
                self.assertTrue(r.safe_to_restore and "768" in r.message)
        st, _ = state()
        s = Scheduler()
        s.token_to_kv_pool_allocator.window_pool_names = (
            lambda: ()
        )  # no sliding-window KV: nothing to ask
        s.token_to_kv_pool_allocator.size_swa = 0
        self.assertTrue(shape.handle(s, Req("decode", phase="stage")).success)
        self.assertEqual(s.asked, [])

    def test_a_prefill_engine_changes_shape_without_changing_role_and_role_without_changing_shape(
        self,
    ):
        st, layer = state()
        s = Scheduler()
        ask = lambda role, **kw: shape.handle(s, Req(role, **kw))
        # the same role, the other shape: the bytes are resharded, the role's own structures are not touched
        self.assertEqual(
            ask("prefill", prepare_only=True, target_shape="decode").message, "ready"
        )
        r = ask("prefill", phase="stage", target_shape="decode")
        self.assertTrue(
            r.success and st.dirty and set(r.steps) == {"overwrite", "verify"}
        )
        r = ask("prefill", phase="commit", target_shape="decode")
        self.assertTrue(r.success and not st.dirty)
        self.assertEqual(
            (st.active, r.shape, layer.mlp.name, PAR.stamp["moe_ep_size"]),
            ("decode", "decode", "decode", 1),
        )
        self.assertEqual([x for x in LOG if x in ("teardown", "init", "graphs")], [])
        self.assertEqual(
            ask("prefill", prepare_only=True, target_shape="decode").message, shape.SAME
        )  # there already
        # now the role, to the one whose shape it has: nothing is resharded, the commit is the whole switch
        r = ask("decode", phase="stage")
        self.assertTrue(r.success and st.dirty and r.steps == {})
        r = ask("decode", phase="commit", decode_cuda_graph_memory_gb=1.0)
        s.disaggregation_mode.value = "decode"  # what the engine's flip does
        self.assertTrue(r.success and not st.dirty and st.active == "decode")
        self.assertEqual(
            [x for x in LOG if x in ("teardown", "init", "graphs")],
            ["teardown", "init", "graphs"],
        )
        # a decode engine runs in its own shape only; a shape nobody built is refused
        r = ask("decode", prepare_only=True, target_shape="prefill")
        self.assertTrue(not r.success and r.safe_to_restore and "its own" in r.message)
        self.assertFalse(ask("prefill", prepare_only=True, target_shape="tp8").success)
        # back to a prefill engine in the shape it is in (no resharding), then to its own shape (resharding only)
        del LOG[:]
        self.assertEqual(ask("prefill", phase="stage", target_shape="decode").steps, {})
        self.assertTrue(ask("prefill", phase="commit", target_shape="decode").success)
        s.disaggregation_mode.value = "prefill"
        self.assertEqual(
            (st.active, [x for x in LOG if x in ("teardown", "init")]),
            ("decode", ["teardown", "init"]),
        )
        self.assertEqual(
            set(ask("prefill", phase="stage").steps), {"overwrite", "verify"}
        )
        self.assertTrue(ask("prefill", phase="commit").success)
        self.assertEqual(
            (st.active, layer.mlp.name, [x for x in LOG if x in ("teardown", "init")]),
            ("prefill", "prefill", ["teardown", "init"]),
        )
        # a stage that moved nothing is undone by an abort like any other
        self.assertTrue(
            ask("decode", phase="stage", target_shape=None).success
        )  # prefill -> decode reshards
        self.assertTrue(ask("decode", phase="abort").rolled_back and not st.dirty)

    def test_commit_failure_is_unhealthy_as_in_role_switch(self):
        st, _ = state()
        s = Scheduler()
        shape.handle(s, Req("decode", phase="stage"))
        with mock.patch.object(
            shape,
            "activate",
            side_effect=RuntimeError("the face could not be put in force"),
        ):
            r = shape.handle(s, Req("decode", phase="commit"))
        self.assertTrue(
            not r.success and not r.safe_to_restore and s._pd_role_switch_unhealthy
        )
        self.assertFalse(s._pd_role_switch_in_progress)


class AllRanks(Stubbed):
    """drive() over eight ranks, each a Scheduler with its own State."""

    def run_switch(self, lost=(), busy=None):
        """``lost``: the ranks whose pool cannot give the decode face's objects."""
        ranks = []
        for k in range(8):
            st, layer = state(k)
            st.store.lost.update(["decode"] if k in lost else [])
            s = Scheduler()
            s.idle = k != busy
            ranks.append((s, st, layer))
        sent, switched = [], []

        async def send(req):
            sent.append("prepare" if req.prepare_only else req.phase)
            out = []
            for s, st, _ in ranks:
                shape._STATE["st"] = st
                out.append(shape.handle(s, req))
            return out

        reply = asyncio.run(
            shape.drive(send, Req("decode"), lambda: switched.append(1))
        )
        return reply, sent, switched, ranks

    def test_all_ranks_switch(self):
        reply, sent, switched, ranks = self.run_switch()
        self.assertEqual(sent, ["prepare", "stage", "commit"])
        self.assertTrue(reply.success and switched == [1] and not reply.rolled_back)
        self.assertEqual(
            set(reply.steps), {"overwrite", "verify", "teardown", "flip", "rebuild"}
        )
        self.assertTrue(
            all(
                st.active == "decode" and layer.mlp.name == "decode"
                for _, st, layer in ranks
            )
        )

    def test_one_rank_failing_its_overwrite_rolls_every_rank_back(self):
        reply, sent, switched, ranks = self.run_switch(lost=[5])
        self.assertEqual(sent, ["prepare", "stage", "abort"])  # no rank commits
        self.assertTrue(
            not reply.success
            and reply.rolled_back
            and reply.safe_to_restore
            and switched == []
        )
        self.assertIn("rollback", reply.steps)
        self.assertTrue(
            all(
                st.active == "prefill"
                and not st.dirty
                and layer.mlp == "home"
                and not s._pd_role_switch_unhealthy
                for s, st, layer in ranks
            )
        )

    def test_a_busy_rank_stops_it_before_anything_is_overwritten(self):
        reply, sent, _, ranks = self.run_switch(busy=3)
        self.assertEqual(sent, ["prepare"])
        self.assertTrue(
            not reply.success and reply.safe_to_restore and "not idle" in reply.message
        )
        self.assertTrue(all(not st.dirty for _, st, _ in ranks))

    def test_in_place_ranks_reshard_together_or_not_at_all(self):
        """m2n: a rank that finds itself busy at the stage (it was idle at the prepare) must not leave the others
        waiting for it in the exchange: every rank asks all the others first (State.agree) and none starts."""
        ranks, moved = [], []
        for k in range(8):
            st, layer = state(k)
            st.store = types.SimpleNamespace(in_place=True, has=lambda keys: True)
            st.agree = lambda ok: False  # what the vote gives when rank 3 says no
            st.reshard = lambda role, tick=None, k=k: moved.append(k)
            s = Scheduler()
            ranks.append((s, st, layer))
        ranks[3][0].idle = False
        out = []
        for s, st, _ in ranks:
            shape._STATE["st"] = st
            out.append(shape.handle(s, Req("decode", phase="stage")))
        self.assertTrue(all(not r.success and r.safe_to_restore for r in out))
        self.assertIn("not idle", out[3].message)
        self.assertIn("another rank", out[0].message)
        self.assertTrue(moved == [] and all(not st.dirty for _, st, _ in ranks))
        for _, st, _ in ranks:  # and when every rank agrees, every rank moves
            st.agree = lambda ok: ok
        ranks[3][0].idle = True
        for s, st, _ in ranks:
            shape._STATE["st"] = st
            self.assertTrue(shape.handle(s, Req("decode", phase="stage")).success)
        self.assertEqual(moved, list(range(8)))

    def test_a_long_step_lets_the_caller_work_between_its_parts(self):
        """The scheduler's thread is in the stage for seconds; output of requests it handed to other engines must
        keep flowing, so the step hands `tick` to what moves the layers (m2n.shift calls it between them)."""
        st, _ = state()
        st.store, ticks = types.SimpleNamespace(in_place=True), []
        st.reshard = lambda role, tick: [tick() for _ in range(3)]
        st.overwrite("decode", tick=lambda: ticks.append(1))
        self.assertEqual(len(ticks), 3)

    def test_a_drive_cut_short_after_its_stage_does_not_leave_the_ranks_staged(self):
        """The tokenizer's drive is cancelled (or breaks) between stage and commit: the ranks hold the other shape's
        bytes under the role in force. The drive sends the abort before it gives up; and an abort can be asked for
        from outside afterwards."""
        ranks = [(Scheduler(), *state(k)) for k in range(8)]
        sent = []

        async def send(req):
            phase = "prepare" if req.prepare_only else req.phase
            sent.append(phase)
            if phase == "commit":
                raise asyncio.CancelledError()
            out = []
            for s, st, _ in ranks:
                shape._STATE["st"] = st
                out.append(shape.handle(s, req))
            return out

        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(shape.drive(send, Req("decode"), lambda: None))
        self.assertEqual(sent, ["prepare", "stage", "commit", "abort"])
        self.assertTrue(
            all(not st.dirty and st.active == "prefill" for _, st, _ in ranks)
        )
        for _, st, _ in ranks:  # staged and left so (say the abort above never arrived)
            st.dirty = True
        del sent[:]
        reply = asyncio.run(
            shape.drive(send, Req("decode", phase="abort"), lambda: None)
        )
        self.assertEqual(sent, ["abort"])
        self.assertTrue(
            reply.success
            and reply.rolled_back
            and all(not st.dirty for _, st, _ in ranks)
        )

    def test_a_failed_rollback_is_not_reported_as_safe(self):
        reply, sent, _, _ = self.run_switch(lost=range(8))
        self.assertTrue(reply.rolled_back)
        # every rank's overwrite fails and then one rank's rollback
        ranks = [(Scheduler(), state(k)[0]) for k in range(2)]
        ranks[0][1].store.lost, ranks[1][1].store.lost = (
            {"decode"},
            {"decode", "prefill"},
        )

        async def send(req):
            out = []
            for s, st in ranks:
                shape._STATE["st"] = st
                out.append(shape.handle(s, req))
            return out

        reply = asyncio.run(shape.drive(send, Req("decode"), lambda: None))
        self.assertTrue(
            not reply.success and not reply.rolled_back and not reply.safe_to_restore
        )
        self.assertIn("ROLLBACK FAILED", reply.message)


class Pool(Stubbed):
    """UmbpStore against a client that keeps what it is given (mori.umbp's names)."""

    def setUp(self):
        super().setUp()
        test = self

        class Client:
            def __init__(self, cfg):
                test.address, self.kept, self.calls, self.lose = (
                    cfg.standalone_process.address,
                    {},
                    [],
                    set(),
                )

            def register_memory(self, ptr, size):
                self.calls.append(("register", ptr, size))
                return True

            def put_from_ptr(self, key, ptr, size):
                self.calls.append(("put", key))
                self.kept.setdefault(
                    key, size
                )  # UMBP: the first writer wins, a second put is not stored
                return True

            def batch_exists(self, keys):
                return [k in self.kept for k in keys]

            def batch_get_into_ptr(self, keys, ptrs, sizes):
                return [
                    self.kept.get(k) == n and k not in self.lose
                    for k, n in zip(keys, sizes)
                ]  # a size that differs is a miss

        umbp = stub(
            "mori.umbp",
            UMBPClient=Client,
            UMBPConfig=lambda: types.SimpleNamespace(standalone_process=None),
            UMBPStandaloneProcessConfig=lambda: types.SimpleNamespace(address=None),
        )
        mori = mock.patch.dict(
            sys.modules, {"mori": stub("mori", __path__=[]), "mori.umbp": umbp}
        )
        mori.start()
        self.addCleanup(mori.stop)

    def test_keys_objects_and_failures(self):
        store = shape.make_store("umbp:unix:/tmp/w.sock")
        self.assertEqual(self.address, "unix:/tmp/w.sock")
        st, _ = state(rank=3)
        st.store, st.slots = (
            store,
            [
                types.SimpleNamespace(data_ptr=lambda p=p: p)
                for p in (4096, 8192, 12288)
            ],
        )  # two layers and the spare
        for f in st.faces.values():
            f.nbytes = [100, 200]
        items = st.items("decode")
        tag = st.faces["decode"].tag  # the shape and the hash of its layout
        self.assertTrue(tag.startswith("decode-") and len(tag) == len("decode-") + 12)
        self.assertEqual(
            items, [(f"w/v/{tag}/r3/L0", 4096, 100), (f"w/v/{tag}/r3/L1", 8192, 200)]
        )  # a layer of a rank is an object
        self.assertEqual(
            [ptr for _, ptr, _ in st.items("prefill")], [8192, 12288]
        )  # the prefill face's layer i is in slot i + 1
        st.faces["decode"].layout.update(b"another layout")
        self.assertNotEqual(
            st.items("decode")[0][0], items[0][0]
        )  # bytes laid out otherwise are other objects
        self.assertFalse(store.has([k for k, _, _ in items]))
        store.put(items)
        self.assertEqual(
            [c for c in store.client.calls if c[0] == "put"],
            [("put", k) for k, _, _ in items],
        )  # one object a call
        self.assertTrue(store.has([k for k, _, _ in items]))
        store.get(items)
        store.client.lose.add(items[1][0])
        with self.assertRaises(
            RuntimeError
        ):  # one object missing: the regions must not be served from
            store.get(items)
        with self.assertRaises(
            RuntimeError
        ):  # the other shape's objects are other keys
            store.get(st.items("prefill"))
        with self.assertRaises(ValueError):
            shape.make_store("file:/x")


TWO_SHAPES = {
    "SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE": "1",
    "SGLANG_PD_ROLE_SWITCH_SHAPES": '{"prefill": {"ep_size": 8, "moe_a2a_backend": "megamoe", "moe_dense_tp_size": 1}, '
    '"decode": {"ep_size": 1, "moe_a2a_backend": "none", "moe_dense_tp_size": null}}',
}


def rc_disagg():
    from sglang.srt.runtime_context import get_disagg

    return get_disagg()


@unittest.skipUnless(ENGINE, "needs the engine's dependencies")
class Entries(unittest.TestCase):
    """A face's model execution configs and what activating a face changes, against the engine's runtime context: an
    engine launched with megamoe, as the scheduler leaves it after init_model_execution_configs."""

    def launch(self, algorithm=None):
        from sglang.srt import runtime_context as rc
        from sglang.srt.configs.model_execution import (
            ModelExecutionConfig,
            ModelRole,
            build_moe_backends,
            model_role_scope,
        )
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.test.test_utils import enter_scope, published_topology

        enter_scope(
            self,
            published_topology(
                disaggregation_mode="prefill", enable_pd_role_switch=True
            ),
        )
        rc.get_context().override(
            "test", moe_a2a_backend="megamoe", speculative_algorithm=algorithm
        )
        initialize_moe_config()
        roles = [ModelRole.TARGET] + [ModelRole.DRAFT] * (algorithm is not None)
        rc.install_model_execution_configs(
            {
                role: ModelExecutionConfig(
                    moe_backends=build_moe_backends(role),
                    shared_experts=SharedExpertsConfig(),
                    quantization=role.value,
                )
                for role in roles
            }
        )
        scheduler = types.SimpleNamespace(_served_model_scope=contextlib.ExitStack())
        scheduler._served_model_scope.enter_context(model_role_scope(ModelRole.TARGET))
        self.addCleanup(lambda: scheduler._served_model_scope.close())
        return rc, ModelRole, scheduler

    def face(self, role, a2a, layer=None):
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        return shape.Face(
            role,
            {"moe_a2a_backend": a2a},
            {},
            MoeA2ABackend(a2a),
            [(layer, role)],
            entries=shape._entries(MoeA2ABackend(a2a)),
        )

    def test_the_home_faces_entries_are_the_installed_ones(self):
        rc, ModelRole, _ = self.launch("DSPARK")
        home = self.face("prefill", "megamoe")
        self.assertEqual(home.entries, dict(rc.get_model().execution_configs))

    def test_the_other_faces_entries_differ_in_the_moe_choices_only(self):
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        for algorithm, draft_a2a in (("DSPARK", MoeA2ABackend.NONE), ("NEXTN", None)):
            with self.subTest(algorithm=algorithm):
                rc, ModelRole, _ = self.launch(algorithm)
                installed = rc.get_model().execution_configs
                other = self.face("decode", "none")
                self.assertEqual(set(other.entries), set(installed))
                for role, entry in other.entries.items():
                    was = installed[role]
                    self.assertIs(
                        entry.shared_experts, was.shared_experts
                    )  # both faces hold the same experts
                    self.assertEqual(
                        (entry.quantization, entry.linear_attn_backends),
                        (was.quantization, was.linear_attn_backends),
                    )
                    self.assertEqual(
                        entry.moe_backends.is_draft, role is ModelRole.DRAFT
                    )
                    self.assertEqual(
                        entry.moe_backends.runner_backend,
                        was.moe_backends.runner_backend,
                    )
                self.assertIs(
                    other.entries[ModelRole.TARGET].moe_backends.a2a_backend,
                    MoeA2ABackend.NONE,
                )
                if draft_a2a is not None:
                    # a DSPARK draft runs in the target's layout: its all-to-all backend is the face's
                    self.assertIs(
                        other.entries[ModelRole.DRAFT].moe_backends.a2a_backend,
                        draft_a2a,
                    )
                rc.reset_context()

    def test_activating_a_face_changes_what_every_reader_of_the_backend_gets(self):
        from sglang.srt.configs.model_execution import (
            entry_leaf_values,
            model_execution_config,
            model_role_scope,
        )
        from sglang.srt.layers.moe.utils import (
            MoeA2ABackend,
            get_moe_a2a_backend,
            moe_backends_from_flags,
        )

        rc, ModelRole, scheduler = self.launch("DSPARK")
        layer = types.SimpleNamespace(mlp=None)
        home, other = (
            self.face("prefill", "megamoe", layer),
            self.face("decode", "none", layer),
        )

        def seen():
            """The backend as the scheduler's own work, a runner's forward of either model, and the launch's view read it."""
            out = [get_moe_a2a_backend()]  # in the scope the scheduler keeps open
            for role in (ModelRole.TARGET, ModelRole.DRAFT):
                with rc.get_model().override(
                    **entry_leaf_values(model_execution_config(role))
                ):  # ModelRunner.model_context()
                    out.append(get_moe_a2a_backend())
                with model_role_scope(role):
                    out.append(get_moe_a2a_backend())
            return set(
                out
                + [
                    moe_backends_from_flags().a2a_backend,
                    MoeA2ABackend(rc.get_exec().moe.moe_a2a_backend),
                ]
            )

        self.assertEqual(seen(), {MoeA2ABackend.MEGAMOE})
        with mock.patch.dict(os.environ, TWO_SHAPES):
            shape.activate(scheduler, other)
            self.assertEqual(seen(), {MoeA2ABackend.NONE})
            self.assertEqual(
                (layer.mlp, scheduler.require_mlp_sync), ("decode", False)
            )  # read again under the new backend
            self.assertEqual(
                rc.get_model().quantization, "target"
            )  # the scheduler is in the target's scope again
            shape.activate(scheduler, home)  # and back
            self.assertEqual(seen(), {MoeA2ABackend.MEGAMOE})
            self.assertEqual((layer.mlp, scheduler.require_mlp_sync), ("prefill", True))

    def test_what_kept_the_backend_it_was_built_under_follows_the_face(self):
        """Main's DeepSeek V4 decoder layers, model and replay tail read the all-to-all backend once, when they are
        built, and decide by it in the forward. Activating a face gives each its model's backend under that face;
        the MoE modules, of which each face has its own, are left alone."""
        import torch

        from sglang.srt.layers.moe.utils import MoeA2ABackend

        rc, ModelRole, scheduler = self.launch("DSPARK")

        def model(backend):
            class Layer(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.moe_a2a_backend = backend
                    self.mlp = torch.nn.Linear(1, 1)
                    self.mlp.moe_a2a_backend = backend  # a MoE module's own: its face's
                    self.mlp.transport = types.SimpleNamespace(moe_a2a_backend=backend)

            net = torch.nn.Sequential(Layer(), Layer())
            net.moe_a2a_backend, net.decoder_replay_tail = (
                backend,
                types.SimpleNamespace(moe_a2a_backend=backend),
            )
            net.other = types.SimpleNamespace(unrelated=1)
            return net

        target, draft = model(MoeA2ABackend.MEGAMOE), model(MoeA2ABackend.MEGAMOE)
        moe = {
            id(m)
            for net in (target, draft)
            for layer in net
            for m in layer.mlp.modules()
        }
        holders = shape._keeps_backend(target, moe)
        self.assertEqual(
            [type(h).__name__ for h in holders],
            ["Sequential", "SimpleNamespace", "Layer", "Layer"],
        )
        home, other = self.face("prefill", "megamoe"), self.face("decode", "none")
        for face in (home, other):
            face.mlps = []
            face.kept = [
                (h, face.entries[role].moe_backends.a2a_backend)
                for net, role in ((target, ModelRole.TARGET), (draft, ModelRole.DRAFT))
                for h in shape._keeps_backend(net, moe)
            ]

        def held(net):
            return {
                net.moe_a2a_backend,
                net.decoder_replay_tail.moe_a2a_backend,
                *(layer.moe_a2a_backend for layer in net),
            }

        with mock.patch.dict(os.environ, TWO_SHAPES):
            shape.activate(scheduler, other)
            self.assertEqual(
                (held(target), held(draft)),
                ({MoeA2ABackend.NONE}, {MoeA2ABackend.NONE}),
            )
            self.assertEqual(
                {layer.mlp.moe_a2a_backend for layer in target}
                | {layer.mlp.transport.moe_a2a_backend for layer in target},
                {MoeA2ABackend.MEGAMOE},
            )  # the MoE modules of the other face are other modules
            shape.activate(scheduler, home)
            self.assertEqual(
                (held(target), held(draft)),
                ({MoeA2ABackend.MEGAMOE}, {MoeA2ABackend.MEGAMOE}),
            )

    def test_the_decode_room_asked_about_is_what_the_decode_queue_asks_of_its_smallest_request(
        self,
    ):
        """_no_decode_room and DecodePreallocQueue must price the same request the same way, or a switch that
        passes here still leaves an engine that refuses every request (or one that would serve is refused)."""
        from array import array

        from sglang.srt.disaggregation.decode import DecodePreallocQueue
        from sglang.srt.managers.req import Req as EngineReq
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
        from sglang.srt.sampling.sampling_params import SamplingParams

        self.launch()
        page, asked = 256, []
        alloc = types.SimpleNamespace(
            size_swa=1024,
            page_size=page,
            alloc_extend_swa_tail=None,
            window_pool_names=lambda: ("swa",),
            request_allocators={"row": object()},
            prefill_ceiling=None,
            prealloc_ceiling_fits=lambda demand: asked.append(demand),
        )
        self.assertIsNone(
            shape._no_decode_room(
                types.SimpleNamespace(token_to_kv_pool_allocator=alloc)
            )
        )
        # the decode queue's own demand for a request of one token (reserved, for the ceiling), its window's tail one token
        queue = types.SimpleNamespace(
            token_to_kv_pool_allocator=alloc,
            num_reserved_decode_tokens=rc_disagg().num_reserved_decode_tokens,
            _uses_swa_tail_prealloc=lambda: True,
            _window_tails=lambda seq_len: {"swa": seq_len},
        )
        req = EngineReq("r", "", array("q", [1]), SamplingParams())
        full_required, windows = DecodePreallocQueue._prealloc_required(queue, req)
        theirs = DecodePreallocQueue._prealloc_demand(
            queue, req, full_required, reserved=True, state_slots=0
        )
        self.assertIsInstance(asked[0], KVDemand)
        self.assertEqual(asked[0], theirs)
        self.assertEqual(asked[0].window_tokens, windows)

    def test_the_table_is_replaced_only_on_an_engine_with_two_shapes_and_only_role_for_role(
        self,
    ):
        rc, ModelRole, scheduler = self.launch("DSPARK")
        other = self.face("decode", "none")
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE", None)
            with self.assertRaises(RuntimeError):
                rc.replace_model_execution_configs(other.entries)
            with self.assertRaises(
                RuntimeError
            ):  # and the scheduler is left in its scope
                shape.activate(scheduler, other)
            self.assertEqual(
                (
                    rc.get_model().quantization,
                    rc.get_model().moe_backends.a2a_backend.value,
                    rc.get_exec().moe.moe_a2a_backend,
                ),
                ("target", "megamoe", "megamoe"),
            )
        with mock.patch.dict(os.environ, TWO_SHAPES):
            with self.assertRaises(ValueError):
                rc.replace_model_execution_configs(
                    {ModelRole.TARGET: other.entries[ModelRole.TARGET]}
                )


if __name__ == "__main__":
    unittest.main()
