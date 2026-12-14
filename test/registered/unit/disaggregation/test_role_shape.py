"""Tests of srt/disaggregation/role_shape.py that need no engine: the arithmetic, the phases on one rank, and the
tokenizer's drive over the ranks, with the engine's modules stood in for (Stubbed); and, against the engine's own
runtime context, what a face's model execution configs are and what activating a face changes (Entries).
"""

import asyncio
import contextlib
import importlib.util
import os
import sys
import threading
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
    seq: Optional[int] = None


@dataclass
class Req:  # PdRoleSwitchReqInput
    new_role: str = ""
    prepare_only: bool = False
    phase: Optional[str] = None
    decode_cuda_graph_bs: Optional[list] = None
    decode_cuda_graph_memory_gb: Optional[float] = None
    target_shape: Optional[str] = None
    seq: Optional[int] = None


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
    _decode_graph_capture=lambda scheduler, req, role: (False, None),
    teardown_disaggregation=lambda scheduler: LOG.append("teardown"),
)
PLATFORM = types.SimpleNamespace(hip=True)
HELD = "PD_HELD"  # scheduler_components/request_list.py ListKind.PD_HELD
# what role_shape imports from the engine when it is called; in place only while this module's tests run
_ENGINE = mock.patch.dict(
    sys.modules,
    {
        m.__name__: m
        for m in (
            stub(
                "sglang.srt.managers.io_struct",
                PdRoleSwitchReqOutput=Out,
                tokenized_requests=lambda req: (req,) if isinstance(req, str) else (),
            ),
            stub(
                "sglang.srt.managers.utils",
                is_health_check_generate_req=lambda req: req.startswith("HEALTH_CHECK"),
            ),
            stub("sglang.srt.utils", is_hip=lambda: PLATFORM.hip),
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
            stub("sglang.srt.disaggregation", role_switch=RS),
            RS,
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
    """Where the checksums are kept, with every shape's there."""

    def has(self, keys):
        return True


@contextlib.contextmanager
def failing(st, step):
    """While the block runs, one step fails on this rank: the exchange that brings the decode face's bytes
    ("overwrite") or the face in force's ("rollback"), or the bytes do not have the checksum ("verify")."""
    if step == "verify":
        with mock.patch.object(st, "expected", lambda role: "another checksum"):
            yield
        return
    role = "decode" if step == "overwrite" else st.active
    st.lost.add(role)
    try:
        yield
    finally:
        st.lost.discard(role)


class Scheduler:
    def __init__(self, role="prefill"):
        self.disaggregation_mode = types.SimpleNamespace(value=role)
        self._pd_role_switch_unhealthy = self._pd_role_switch_in_progress = (
            self._event_loop_should_restart
        ) = False
        self.idle, self.held, self.return_health_check_ipcs = True, [], []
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
    # the faces whose bytes do not reach this rank's slots; no byte moves here
    st.lost = set()

    def reshard(role):
        if role in st.lost:
            raise RuntimeError("the exchange broke")

    st.reshard = reshard
    shape._STATE["st"] = st
    return st, layer


class Vote:
    """State.agree between threads that stand for ranks: every rank says ok or not at the same point, all get the
    worst answer. A rank that votes when the others do not breaks the barrier."""

    def __init__(self, n):
        self.said, self.result = [], None
        self.barrier = threading.Barrier(n, action=self.count)

    def count(self):
        self.result, self.said = all(self.said), []

    def __call__(self, ok):
        self.said.append(ok)
        self.barrier.wait(timeout=30)
        return self.result


def engine(ranks, heard=slice(None), failing_at=None):
    """-> send(request) for drive(): the ranks of one engine handle a request at the same time and vote together.
    heard: the ranks whose reply reaches the tokenizer. failing_at: (rank, phase, step), see ``failing``."""
    vote, here, sent = Vote(len(ranks)), threading.local(), []
    for _, st, _ in ranks:
        st.agree = vote
    by_thread = types.SimpleNamespace(
        get=lambda key, default=None: getattr(here, key, default)
    )

    async def send(req):
        phase = "prepare" if req.prepare_only else req.phase
        sent.append(phase)
        out = [None] * len(ranks)

        def run(k):
            s, here.st = ranks[k][0], ranks[k][1]
            if failing_at and failing_at[:2] == (k, phase):
                with failing(here.st, failing_at[2]):
                    out[k] = shape.handle(s, req)
            else:
                out[k] = shape.handle(s, req)

        with mock.patch.object(shape, "_STATE", by_thread):
            threads = [
                threading.Thread(target=run, args=(k,)) for k in range(len(ranks))
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
        assert None not in out, "a rank did not vote where the others did"
        return out[heard]

    send.sent = sent
    return send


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

    def test_a_commit_needs_the_stage_to_have_succeeded(self):
        """A stage that failed leaves the rank marked as begun, not as staged. A commit that arrives all the same
        changes nothing, and the rank is not trusted afterwards."""
        st, layer = state()
        s = Scheduler()
        with failing(st, "verify"):
            self.assertFalse(shape.handle(s, Req("decode", phase="stage")).success)
        self.assertTrue(st.dirty and not st.staged)
        r = shape.handle(s, Req("decode", phase="commit"))
        self.assertTrue(not r.success and not r.safe_to_restore)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertEqual((st.active, layer.mlp, LOG), ("prefill", "home", []))

    def test_a_commit_asks_again_whether_the_engine_is_idle(self):
        for busy in ("a request", "an input held since the stage", "a retract pause"):
            st, layer = state()
            s = Scheduler()
            self.assertTrue(shape.handle(s, Req("decode", phase="stage")).success)
            if busy == "a request":
                s.idle = False
            elif busy == "a retract pause":
                s.held.append(object())
            else:
                st.held.append("rid")
            r = shape.handle(s, Req("decode", phase="commit"))
            self.assertTrue(not r.success and r.safe_to_restore, busy)
            self.assertEqual((st.active, LOG, st.dirty), ("prefill", [], True), busy)
            self.assertFalse(s._pd_role_switch_unhealthy, busy)
            del st.held[:]
            self.assertTrue(shape.handle(s, Req("decode", phase="abort")).rolled_back)

    def test_inputs_received_while_a_stage_is_open_are_held(self):
        """Between the stage's reply and the commit the slots hold the other shape's bytes under the face in force:
        nothing may run over them. The inputs go on, in the order they came, once the stage is closed."""
        st, _ = state()
        s = Scheduler()
        commit, probe = object(), "HEALTH_CHECK_1"
        self.assertEqual(list(shape.admit(s, ["a", commit])), ["a", commit])
        st.dirty = True
        self.assertEqual(list(shape.admit(s, ["b", probe, commit, "c"])), [commit])
        self.assertEqual(st.held, ["b", "c"])
        self.assertEqual(s.return_health_check_ipcs, [None])  # acknowledged, not run
        got = []
        for req in shape.admit(s, ["d", commit, "e"]):
            got.append(req)
            if req is commit:  # what handling it does: the stage is closed
                st.dirty = False
        self.assertEqual(got, [commit, "b", "c", "d", "e"])
        self.assertEqual(st.held, [])
        shape._STATE.clear()  # no two shapes on this engine: the inputs are the scheduler's as they came
        inputs = ["a"]
        self.assertIs(shape.admit(s, inputs), inputs)

    def test_abort_leaves_an_unhealthy_rank_alone(self):
        """A commit that failed here left the role half built: bringing the old bytes back would make it look
        whole."""
        st, _ = state()
        s = Scheduler()
        shape.handle(s, Req("decode", phase="stage"))
        s._pd_role_switch_unhealthy = True
        with mock.patch.object(st, "overwrite") as overwrite:
            r = shape.handle(s, Req("decode", phase="abort"))
        self.assertTrue(not r.success and not r.safe_to_restore and st.dirty)
        overwrite.assert_not_called()

    def test_decode_graphs_that_do_not_fit_stop_the_switch_before_a_byte_moves(self):
        """role_switch.py's check of the graphs' footprint against the GPU's free memory is asked here too."""
        st, _ = state()
        s = Scheduler()
        req = Req("decode", phase="stage", decode_cuda_graph_memory_gb=64.0)
        asked = []
        with mock.patch.object(
            RS,
            "_decode_graph_capture",
            lambda scheduler, r, role: (asked.append((r, role)), "no headroom"),
        ):
            r = shape.handle(s, req)
            self.assertTrue(not r.success and r.safe_to_restore and not st.dirty)
            self.assertEqual((r.message, asked), ("no headroom", [(req, "decode")]))
            st2, _ = state(home="decode")  # toward prefill no graph is captured
            self.assertTrue(
                shape.handle(Scheduler("decode"), Req("prefill", phase="stage")).success
            )
            self.assertEqual(len(asked), 1)

    def test_two_shapes_are_refused_where_a_face_is_not_rebuilt_whole(self):
        megamoe = types.SimpleNamespace(is_megamoe=lambda: True)
        none = types.SimpleNamespace(is_megamoe=lambda: False)
        faces = {
            "prefill": types.SimpleNamespace(a2a=megamoe),
            "decode": types.SimpleNamespace(a2a=none),
        }
        layer = types.SimpleNamespace(mlp=None)
        shape._refuse_unsupported([layer], faces)
        # a layer that declared its MoE row transport for the backend it was built under
        with self.assertRaisesRegex(NotImplementedError, "row transport"):
            shape._refuse_unsupported(
                [layer, types.SimpleNamespace(mlp=None, ffn_boundary=object())], faces
            )
        with mock.patch.object(PLATFORM, "hip", False):
            with self.assertRaisesRegex(NotImplementedError, "megamoe outside ROCm"):
                shape._refuse_unsupported([layer], faces)
            shape._refuse_unsupported([layer], {"prefill": faces["decode"]})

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
            _draft_model_runners=lambda: (runner, types.SimpleNamespace(model=None)),
        )
        self.assertEqual(shape._draft_runners(s), [runner])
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
        """``lost``: the ranks the decode face's bytes do not reach."""
        ranks = []
        for k in range(8):
            st, layer = state(k)
            st.lost.update(["decode"] if k in lost else [])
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
            st.agree = lambda ok: False  # what the vote gives when rank 3 says no
            st.reshard = lambda role, k=k: moved.append(k)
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

    def test_one_rank_stands_for_all_whichever_reply_is_heard(self):
        """With attention TP only one rank of a DP group talks to the tokenizer. Rank 5's bytes do not have the
        checksum after the stage: the rank that is heard says so, and every rank is rolled back."""
        ranks = [(Scheduler(), *state(k)) for k in range(8)]
        send = engine(ranks, heard=slice(0, 1), failing_at=(5, "stage", "verify"))
        reply = asyncio.run(shape.drive(send, Req("decode"), lambda: None))
        self.assertEqual(send.sent, ["prepare", "stage", "abort"])
        self.assertTrue(not reply.success and reply.rolled_back)
        self.assertIn("another rank", reply.message)
        self.assertTrue(
            all(
                st.active == "prefill"
                and not st.dirty
                and not s._pd_role_switch_unhealthy
                for s, st, _ in ranks
            )
        )

    def test_a_rank_that_is_not_ready_holds_every_rank_back(self):
        """Rank 5 alone is busy and nobody hears it say so: no rank goes on, at the prepare already."""
        ranks = [(Scheduler(), *state(k)) for k in range(8)]
        ranks[5][0].idle = False
        send = engine(ranks, heard=slice(0, 1))
        reply = asyncio.run(shape.drive(send, Req("decode"), lambda: None))
        self.assertEqual(send.sent, ["prepare"])
        self.assertTrue(not reply.success and reply.safe_to_restore)
        self.assertTrue(all(not st.dirty for _, st, _ in ranks))
        # ... and all go when all are ready
        ranks[5][0].idle = True
        send = engine(ranks, heard=slice(0, 1))
        reply = asyncio.run(shape.drive(send, Req("decode"), lambda: None))
        self.assertEqual(send.sent, ["prepare", "stage", "commit"])
        self.assertTrue(
            reply.success and all(st.active == "decode" for _, st, _ in ranks)
        )

    def test_a_commit_every_rank_refuses_is_rolled_back(self):
        """An input came in between the stage and the commit: no rank commits, and the stage is undone like one
        that failed, so that the input runs in the old role over the old shape's bytes."""
        ranks = [(Scheduler(), *state(k)) for k in range(8)]
        inner = engine(ranks)

        async def send(req):
            if req.phase == "commit":
                for _, st, _ in ranks:
                    st.held.append("rid")
            return await inner(req)

        switched = []
        reply = asyncio.run(
            shape.drive(send, Req("decode"), lambda: switched.append(1))
        )
        self.assertEqual(inner.sent, ["prepare", "stage", "commit", "abort"])
        self.assertTrue(not reply.success and reply.rolled_back and switched == [])
        self.assertIn("not idle", reply.message)
        self.assertTrue(
            all(
                st.active == "prefill"
                and not st.dirty
                and layer.mlp == "home"
                and st.held == ["rid"]
                for _, st, layer in ranks
            )
        )
        self.assertEqual([x for x in LOG if x == "teardown"], [])

    def test_ranks_that_are_not_all_staged_are_not_rolled_back(self):
        """Rank 3's commit failed after the others' succeeded: rolling it back alone would leave it waiting for
        them in the exchange. Nobody moves, and the engine is not reported as safe."""
        ranks = [(Scheduler(), *state(k)) for k in range(4)]
        for k, (_, st, _) in enumerate(ranks):
            st.dirty = k == 3
        send = engine(ranks)
        with mock.patch.object(shape.State, "overwrite") as overwrite:
            reply = asyncio.run(
                shape.drive(send, Req("decode", phase="abort"), lambda: None)
            )
        overwrite.assert_not_called()
        self.assertTrue(not reply.success and not reply.safe_to_restore)
        self.assertTrue(all(s._pd_role_switch_unhealthy for s, _, _ in ranks))

    def test_replies_to_a_request_that_was_cut_short_do_not_answer_the_next(self):
        """The tokenizer's communicator hands a caller the replies that arrive while it waits. A drive cancelled in
        its stage leaves that stage's and its abort's replies on the way; a retry sent at once must not read them
        as the answers to its own prepare and stage."""
        spec = importlib.util.spec_from_file_location(
            "communicator", SRC.parent / "managers" / "communicator.py"
        )
        communicator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(communicator)
        ranks = [(Scheduler(), *state(k)) for k in range(2)]
        handled, took = [], 0.2  # what a stage and a rollback take on a rank

        async def run():
            inbox = asyncio.Queue()
            comm = communicator.FanOutCommunicator(inbox.put_nowait, len(ranks))

            async def schedulers():
                while True:
                    req = await inbox.get()
                    phase = "prepare" if req.prepare_only else req.phase
                    handled.append(phase)
                    if phase in ("stage", "abort"):
                        await asyncio.sleep(took)
                    for s, st, _ in ranks:
                        shape._STATE["st"] = st
                        comm.handle_recv(shape.handle(s, req))
                    await asyncio.sleep(0.01)  # the reply is on its way

            loop = asyncio.create_task(schedulers())
            first = asyncio.create_task(shape.drive(comm, Req("decode"), lambda: None))
            await asyncio.sleep(took / 4)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            reply = await shape.drive(comm, Req("decode"), lambda: None)
            await asyncio.sleep(3 * took)
            loop.cancel()
            return reply

        reply = asyncio.run(run())
        self.assertFalse(reply.success)
        self.assertIn("no reply to this request", reply.message)
        self.assertEqual(handled, ["prepare", "stage", "abort", "prepare"])
        self.assertTrue(
            all(st.active == "prefill" and not st.dirty for _, st, _ in ranks)
        )

    def test_a_failed_rollback_is_not_reported_as_safe(self):
        reply, sent, _, _ = self.run_switch(lost=range(8))
        self.assertTrue(reply.rolled_back)
        # every rank's overwrite fails and then one rank's rollback
        ranks = [(Scheduler(), state(k)[0]) for k in range(2)]
        ranks[0][1].lost.add("decode")
        ranks[1][1].lost.update(["decode", "prefill"])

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
