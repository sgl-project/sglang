"""In-place resharding (srt/disaggregation/m2n.py and the part of role_shape.py that describes a face to it), on CPU
with real bytes. A small MoE layer is "loaded" in two shapes on N ranks the way the engine's loaders cut it, each
shape's tensors go through the tile shuffles the engine runs after loading (copied below from aiter), and the ranks
reshard one shape into the other. The result must be, byte for byte, what loading in the other shape gives.

Both ways the engine keeps its shared expert: as modules of its own, and fused
into the routed experts' tensors (--enforce-shared-experts-fusion, the real launch arguments), where every
expert-parallel rank keeps a copy.
expert-parallel rank keeps a copy.
"""

import importlib.util
import os
import queue
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except (
    ImportError
):  # the engine's dependencies are not installed; this test does not need them

    def register_cpu_ci(*args, **kwargs):
        return None


register_cpu_ci(est_time=60, suite="base-a-test-cpu")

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


m2n, shape = load("m2n"), load("role_shape")
shape._resident = lambda t: True
# role_shape takes m2n from the engine's package when it reshards
_PACKAGE = types.ModuleType("sglang.srt.disaggregation")
_PACKAGE.m2n = m2n
_ENGINE = mock.patch.dict(sys.modules, {_PACKAGE.__name__: _PACKAGE, m2n.__name__: m2n})


def setUpModule():
    _ENGINE.start()


def tearDownModule():
    _ENGINE.stop()


FP4 = torch.float4_e2m1fn_x2
ROLES = ("prefill", "decode")


# ---- aiter's shuffles, as the engine calls them (https://github.com/ROCm/aiter/blob/main/aiter/ops/shuffle.py, MIT;
# ---- compared byte for byte with aiter 285579b62 inside the engine image, ut_m2n_container.py)
def shuffle_weight(x, layout=(16, 16), is_guinterleave=False, gate_up=False):
    x_type = x.dtype
    x = x.view(torch.uint8)
    if is_guinterleave:
        experts_cnt, N, K_pk = x.shape
        if gate_up:
            N = N // 2
        NLane, KPack = layout
        KLane = 64 // NLane
        N0, K0 = N // NLane, K_pk // (KLane * KPack)
        if gate_up:
            x_ = (
                x.view(experts_cnt, 2, N0, NLane, K0, KLane, KPack)
                .permute(0, 2, 1, 4, 5, 3, 6)
                .contiguous()
            )
        else:
            x_ = (
                x.view(experts_cnt, N0, NLane, K0, KLane, KPack)
                .permute(0, 1, 3, 4, 2, 5)
                .contiguous()
            )
        return x_.view(*x.shape).contiguous().view(x_type)
    IN, IK = layout
    BK, K, BN = IK * 2, 16 // x.element_size(), IN
    x_ = (
        x.view(-1, x.shape[-2] // BN, BN, x.shape[-1] // BK, BK // K, K)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
    )
    return x_.view(*x.shape).view(x_type)


def shuffle_scale(src, experts_cnt=None, is_guinterleave=False, gate_up=False):
    if not is_guinterleave:
        m, n = src.shape
        padded = torch.empty((m + 255) // 256 * 256, (n + 7) // 8 * 8, dtype=src.dtype)
        padded.view(torch.uint8).fill_(0x7F)
        padded[:m, :n] = src
        sm, sn = padded.shape
        return (
            padded.view(sm // 32, 2, 16, sn // 8, 2, 4)
            .permute(0, 3, 5, 2, 4, 1)
            .contiguous()
            .view(sm, sn)
        )
    n_experts, k_ = src.shape
    if k_ % 8 != 0:
        padded = torch.empty(n_experts, (k_ + 7) // 8 * 8, dtype=src.dtype)
        padded.view(torch.uint8).fill_(0x7F)
        padded[:, :k_] = src
        src, k_ = padded, padded.shape[1]
    n_ = n_experts // experts_cnt
    K1, N1 = k_ // 2 // 4, n_ // 16 // 2
    if gate_up:
        out = (
            src.view(experts_cnt, 2, N1, 16, K1, 2, 4)
            .permute(0, 2, 4, 6, 3, 5, 1)
            .contiguous()
        )
    else:
        out = (
            src.view(experts_cnt, N1, 2, 16, K1, 2, 4)
            .permute(0, 1, 4, 6, 3, 5, 2)
            .contiguous()
        )
    return out.view(*src.shape).contiguous()


# ---- a layer: its global tensors, and a module of one shape on one rank as the loaders and the quant methods leave it
N, EXPERTS, INTER, HIDDEN = (
    8,
    48,
    512,
    128,
)  # EP8: 6 experts a rank; TP8: 64 of the 512 intermediate columns a rank
W = {"prefill": dict(ep=N, tp=1, dense=1), "decode": dict(ep=1, tp=N, dense=N)}
BLOCK = 32  # rows and columns a block scale of the shared experts covers (128 in the engine; the test's layer is smaller)
FUSED = False  # the shared expert as expert number EXPERTS of the experts' tensors, not as modules of its own
LAYERS = 3
TABLE = [
    True,
    False,
    True,
]  # which layers carry the routing table: the engine's layers are not all the same size
PARTS, NATIVE = {}, {}


def world(seed):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randint(0, 256, s, generator=g, dtype=torch.uint8)  # noqa: E731
    e = EXPERTS + FUSED
    return {
        "w13": rnd(e, 2 * INTER, HIDDEN // 2),
        "w13_scale": rnd(e, 2 * INTER, HIDDEN // 32),
        "w2": rnd(e, HIDDEN, INTER // 2),
        "w2_scale": rnd(e, HIDDEN, INTER // 32),
        "shared_gu": rnd(2 * INTER, HIDDEN),
        "shared_gu_scale": rnd(2 * INTER // BLOCK, HIDDEN // BLOCK, 4),
        "shared_down": rnd(HIDDEN, INTER),
        "shared_down_scale": rnd(HIDDEN // BLOCK, INTER // BLOCK, 4),
        "gate": rnd(EXPERTS, HIDDEN, 2),
        "tid2eid": rnd(1000, 6, 4),
        "bias": rnd(EXPERTS, 2),
    }


def halves(rank, parts, n):  # the rows a rank holds of a merged gate/up projection
    piece = n // 2 // parts
    return torch.cat(
        [
            torch.arange(h * n // 2 + rank * piece, h * n // 2 + (rank + 1) * piece)
            for h in range(2)
        ]
    )


class Quant:
    def __init__(self, mega):
        self.mega = mega

    def process_weights_after_loading(self, layer):
        e = layer.w13_weight.shape[0]
        if self.mega:  # mega_moe_flydsl.build_mega_moe_experts_weights
            layer._mega_w1 = (
                shuffle_weight(layer.w13_weight.data, (16, 16), True, True)
                .view(torch.uint8)
                .contiguous()
            )
            layer._mega_w1_scale = shuffle_scale(
                layer.w13_weight_scale_inv.data.view(
                    -1, layer.w13_weight_scale_inv.shape[-1]
                ),
                e,
                True,
                True,
            ).contiguous()
            layer._mega_w2 = (
                shuffle_weight(layer.w2_weight.data, (16, 16), True, False)
                .view(torch.uint8)
                .contiguous()
            )
            layer._mega_w2_scale = shuffle_scale(
                layer.w2_weight_scale_inv.data.view(
                    -1, layer.w2_weight_scale_inv.shape[-1]
                ),
                e,
                True,
                False,
            ).contiguous()
            layer.w13_weight.data = layer._mega_w1.view(e, -1)
            layer.w13_weight_scale_inv.data = layer._mega_w1_scale.view(e, -1)
            layer.w2_weight.data = layer._mega_w2.view(e, -1)
            layer.w2_weight_scale_inv.data = layer._mega_w2_scale.view(e, -1)
        else:  # the plain aiter path: tile shuffle, block scales padded to whole tiles
            layer.w13_weight.data = shuffle_weight(layer.w13_weight.data)
            layer.w2_weight.data = shuffle_weight(layer.w2_weight.data)
            for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
                p = getattr(layer, name)
                p.data = shuffle_scale(p.data.view(-1, p.shape[-1]))


class Experts(nn.Module):
    def __init__(self, role, rank, glob=None):
        super().__init__()
        w = W[role]
        routed, i = EXPERTS // w["ep"], INTER // w["tp"]
        e = routed + FUSED
        (
            self.num_local_experts,
            self.intermediate_size_per_partition,
            self.num_fused_shared_experts,
        ) = e, i, int(FUSED)
        self.quant_method = Quant(role == "prefill")
        shapes = {
            "w13_weight": (e, 2 * i, HIDDEN // 2),
            "w13_weight_scale_inv": (e, 2 * i, HIDDEN // 32),
            "w2_weight": (e, HIDDEN, i // 2),
            "w2_weight_scale_inv": (e, HIDDEN, i // 32),
        }
        for name, s in shapes.items():
            dtype = FP4 if name in ("w13_weight", "w2_weight") else torch.uint8
            self.register_parameter(
                name,
                nn.Parameter(
                    torch.zeros(s, dtype=torch.uint8).view(dtype), requires_grad=False
                ),
            )
        if (
            glob is not None
        ):  # as FusedMoE._load_w13 / _load_w2 cut the checkpoint; a fused shared expert comes last
            er, tr = (rank, 0) if w["ep"] > 1 else (0, rank)
            mine = torch.tensor(
                list(range(er * routed, (er + 1) * routed)) + [EXPERTS] * FUSED
            )
            rows = halves(tr, w["tp"], 2 * INTER)
            self.w13_weight.data.view(torch.uint8).copy_(glob["w13"][mine][:, rows])
            self.w13_weight_scale_inv.data.copy_(glob["w13_scale"][mine][:, rows])
            self.w2_weight.data.view(torch.uint8).copy_(
                glob["w2"][mine][:, :, tr * i // 2 : (tr + 1) * i // 2]
            )
            self.w2_weight_scale_inv.data.copy_(
                glob["w2_scale"][mine][:, :, tr * i // 32 : (tr + 1) * i // 32]
            )


class Linear(nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.weight = nn.Parameter(weight.clone(), requires_grad=False)
        self.weight_scale_inv = nn.Parameter(
            scale.clone().view(torch.float32).squeeze(-1), requires_grad=False
        )


class Mlp(nn.Module):
    """DeepseekV2MoE as far as role_shape looks at it."""

    def __init__(self, role, rank, glob=None, table=True):
        super().__init__()
        g = glob or {k: torch.zeros_like(v) for k, v in world(0).items()}
        d, tr = W[role]["dense"], rank if W[role]["dense"] > 1 else 0
        rows, cols = (
            halves(tr, d, 2 * INTER),
            slice(tr * INTER // d, (tr + 1) * INTER // d),
        )
        self.experts = Experts(role, rank, glob)
        self.gate = nn.Linear(1, 1)
        self.gate.weight = nn.Parameter(
            g["gate"].clone().view(torch.bfloat16).squeeze(-1), requires_grad=False
        )
        self.gate.bias = None
        if table:  # the engine's first layers route by a table, the others carry a bias on the gate
            self.topk = nn.Module()
            self.topk.register_buffer(
                "tid2eid", g["tid2eid"].clone().view(torch.int32).squeeze(-1)
            )
        else:
            self.gate.e_score_correction_bias = nn.Parameter(
                g["bias"].clone().view(torch.bfloat16).squeeze(-1), requires_grad=False
            )
        if not FUSED:
            self.shared_experts = nn.Module()
            self.shared_experts.gate_up_proj = Linear(
                g["shared_gu"][rows],
                g["shared_gu_scale"][halves(tr, d, 2 * INTER // BLOCK)],
            )
            self.shared_experts.down_proj = Linear(
                g["shared_down"][:, cols],
                g["shared_down_scale"][
                    :, tr * INTER // BLOCK // d : (tr + 1) * INTER // BLOCK // d
                ],
            )


def widths(role):
    return lambda g: shape.moe_widths(N, 1, g, W[role]["ep"])


def native(role, rank, layer):
    """The bytes of a layer on a rank launched in that shape, as they lie in a slot, and where its tensors are."""
    key = (FUSED, role, rank, layer)
    if key not in NATIVE:
        mlp = Mlp(role, rank, world(100 + layer), TABLE[layer])
        shape._post(mlp)
        owned, at, total, _ = shape._lay(mlp)
        slot = torch.full((total,), 0xEE, dtype=torch.uint8)
        NATIVE[key] = (slot, shape._bind(owned, at, slot, move=True))
    return NATIVE[key]


def parts(role):
    """Per layer, as install keeps them: one description for each kind of layer."""
    for table in (True, False):
        if (FUSED, role, table) not in PARTS:
            PARTS[FUSED, role, table] = shape._parts(
                Mlp(role, 0, table=table), N, widths(role)
            )[0]
    return [PARTS[FUSED, role, table] for table in TABLE]


def new_slots(rank):
    """As install sizes them: slot j holds layer j under the lower face and layer j - 1 under the upper face."""
    size = {
        role: [native(role, rank, i)[0].numel() for i in range(LAYERS)]
        for role in ROLES
    }
    caps = [
        max(
            size[shape.LOWER][j] if j < LAYERS else 0,
            size[shape.UPPER][j - 1] if j else 0,
        )
        for j in range(LAYERS + 1)
    ]
    return [torch.full((cap,), 0xAA, dtype=torch.uint8) for cap in caps]


def spans_equal(a, b, spans):
    return all(torch.equal(a[o : o + n], b[o : o + n]) for o, n in spans)


class Wire:
    """swap() between threads that stand for ranks."""

    def __init__(self, n):
        self.q = {(a, b): queue.Queue() for a in range(n) for b in range(n)}

    def of(self, me):
        def swap(peer, out, n_in, into=None):
            self.q[me, peer].put(out.clone())
            got = self.q[peer, me].get(timeout=60)
            assert got.numel() == n_in
            return got if into is None else into.copy_(got)

        return swap


class Vote:
    """State.agree between threads: every rank says ok or not at the same point, all get the worst answer."""

    def __init__(self, n):
        self.said, self.result = [], None
        self.barrier = threading.Barrier(n, action=self.count)

    def count(self):
        self.result, self.said = all(self.said), []

    def __call__(self, ok):
        self.said.append(ok)
        self.barrier.wait(timeout=60)
        return self.result


def on_every_rank(fn):
    errors = {}

    def run(r):
        try:
            fn(r)
        except Exception as e:  # noqa: BLE001
            errors[r] = e

    threads = [threading.Thread(target=run, args=(r,)) for r in range(N)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "a rank is still waiting for a peer"
    return errors


class Plan(unittest.TestCase):
    def test_boxes(self):
        # an EP rank holds all 8 rows of its experts; a TP rank of 4 holds one row of each half
        self.assertEqual(m2n.shard(8, 4, 2, halves=2), [(2, 3), (6, 7)])
        with self.assertRaises(ValueError):
            m2n.shard(10, 4, 0)
        box = ((0, 4), (0, 8))
        self.assertEqual(
            sorted(m2n._minus(box, ((1, 2), (2, 6)))),
            [((0, 1), (0, 8)), ((1, 2), (0, 2)), ((1, 2), (6, 8)), ((2, 4), (0, 8))],
        )
        self.assertEqual(m2n._minus(box, ((4, 9), (0, 8))), [box])
        self.assertEqual(m2n._minus(box, ((0, 9), (0, 8))), [])
        self.assertEqual([m2n._at([(2, 3), (6, 7)], g) for g in (2, 6)], [0, 1])

    def test_every_byte_has_one_sender(self):
        ep = lambda n, fused=0: {
            "w": m2n.Part(
                [
                    [m2n.shard(16, n, r) + [(16, 16 + fused)] * (fused > 0), [(0, 8)]]
                    for r in range(n)
                ],
                1,
            )
        }  # noqa: E731
        tp = lambda n, fused=0: {
            "w": m2n.Part(
                [[[(0, 16 + fused)], m2n.shard(8, n, r, halves=2)] for r in range(n)], 1
            )
        }  # noqa: E731
        m2n.check(ep(4), tp(4))
        m2n.check(tp(4), ep(4))
        a, b = ep(8), tp(4)
        m2n.check(
            a, b
        )  # eight source ranks, four destination ranks: the plan does not need M = N
        self.assertEqual(sum(m2n.nbytes(a, b, s, 1) for s in range(8)), 16 * 2)
        whole, b = {"w": m2n.Part([[[(0, 16)], [(0, 8)]] for _ in range(4)], 1)}, tp(4)
        m2n.check(whole, b)
        self.assertEqual(
            [m2n.nbytes(whole, b, s, 2) for s in range(4)], [0, 0, 32, 0]
        )  # its own copy, nobody else's
        # a shared expert every EP rank keeps a copy of (expert 16): a TP rank takes its slice from its own copy
        a, b = ep(4, 1), tp(4, 1)
        m2n.check(a, b)
        self.assertEqual([m2n.nbytes(a, b, s, 2) for s in range(4)], [8, 8, 8 + 2, 8])
        m2n.check(
            b, a
        )  # and back, an EP rank gathers the shared expert from every TP rank's slice
        self.assertEqual([m2n.nbytes(b, a, s, 2) for s in range(4)], [(4 + 1) * 2] * 4)
        short, b = (
            {"w": m2n.Part([[m2n.shard(16, 4, r), [(0, 8)]] for r in range(3)], 1)},
            tp(4),
        )
        with self.assertRaises(ValueError):
            m2n.check(short, b)  # a rank's experts are missing
        with self.assertRaises(ValueError):
            m2n.check(
                ep(4), tp(4, 1)
            )  # the layouts disagree on how many experts there are


class Trace(unittest.TestCase):
    def test_the_post_load_step_is_followed_byte_by_byte(self):
        for role, layer in ((r, i) for r in ROLES for i in (0, 1)):
            p = parts(role)[layer]
            mlp = Mlp(role, 3, world(100 + layer), TABLE[layer])
            loaded = {
                name: t.clone().view(torch.uint8).reshape(-1)
                for _, name, t in shape._tensors(mlp)
            }
            slot, _ = native(role, 3, layer)
            self.assertEqual("topk.tid2eid" in p, TABLE[layer])
            self.assertEqual("gate.e_score_correction_bias" in p, not TABLE[layer])
            for name, part in p.items():
                units = m2n.size(part.dims[3])[0]
                served = slot[part.off : part.off + units * part.stride].view(
                    units, part.stride
                )
                where = (
                    torch.arange(part.stride)
                    if part.where is None
                    else part.where.long()
                )
                self.assertTrue(
                    torch.equal(served[:, where].reshape(-1), loaded[name]),
                    f"{role} {name}",
                )
        self.assertIsNotNone(
            parts("prefill")[0]["experts.w13_weight"].where
        )  # megamoe moved bytes
        self.assertEqual(
            parts("decode")[0]["experts.w2_weight_scale_inv"].pad_val.unique().tolist(),
            [0x7F],
        )  # 2 -> 8 columns
        self.assertIsNone(parts("prefill")[0]["gate.weight"].where)

    def test_a_step_that_changes_bytes_is_refused(self):
        t = torch.zeros(6, 64, dtype=torch.uint8)
        kept = m2n.probe([("w", t, 6)])
        with self.assertRaises(ValueError):
            m2n.decode(kept, [("w", t + 1)])
        kept = m2n.probe([("w", t, 6)])
        with self.assertRaises(ValueError):  # units changed places
            m2n.decode(kept, [("w", torch.cat([t[:5].flip(0), t[5:]]))])
        one = torch.zeros(
            1, 64, dtype=torch.uint8
        )  # a tensor without units that the step rearranges: not followed, refused
        kept = m2n.probe([("w", one, 1)])
        with self.assertRaises(ValueError):
            m2n.decode(kept, [("w", one.flip(1))])

    def test_the_pattern_is_drawn_on_the_cpu_whatever_the_default_device(self):
        """install traces inside `with torch.device(<the GPU>)`: a tensor created without a device lands there, and
        a CPU generator cannot fill it."""
        t = torch.zeros(6, 64, dtype=torch.uint8)
        with torch.device("meta"):
            kept = m2n.probe([("w", t, 6)])
            got = m2n.decode(kept, [("w", t)])
        self.assertEqual(kept["w"]["rnd"].device.type, "cpu")
        self.assertTrue(torch.equal(got["w"]["where"].long(), torch.arange(64)))

    def test_a_probe_laid_out_unlike_the_serving_module_shows(self):
        """m2n uses the probe module's offsets. install compares the layout _parts returns with the layout of the
        module that serves; a module that carries one tensor more has another."""
        _, said = shape._parts(Mlp("decode", 0), N, widths("decode"))
        mlp = Mlp("decode", 0, world(1))
        shape._post(mlp)
        self.assertEqual(shape._lay(mlp)[3], said)
        mlp.experts.a_cache_the_loader_left = torch.zeros(3)
        self.assertNotEqual(shape._lay(mlp)[3], said)


class Reshard(unittest.TestCase):
    fused = False

    @classmethod
    def setUpClass(cls):
        # Fused, a rank holds 49 experts under TP. aiter pads the block scales' rows to a multiple of 256 over all
        # experts together; the engine's sizes never need it (385 x 768 and 385 x 7168 rows), so the test's must not
        # either: 256 rows an expert.
        global FUSED, INTER, HIDDEN
        FUSED, INTER, HIDDEN = (True, 1024, 256) if cls.fused else (False, 512, 128)

    @classmethod
    def tearDownClass(cls):
        global FUSED, INTER, HIDDEN
        FUSED, INTER, HIDDEN = False, 512, 128

    def slots(self, role):
        """Every rank's slots with LAYERS layers resident in that shape."""
        out = []
        for r in range(N):
            slots = new_slots(r)
            for i in range(LAYERS):
                got, _ = native(role, r, i)
                slots[i + (role == shape.UPPER)][: got.numel()] = got
            out.append(slots)
        return out

    def check(self, slots, role):
        for r in range(N):
            for i in range(LAYERS):
                want, spans = native(role, r, i)
                self.assertTrue(
                    spans_equal(slots[r][i + (role == shape.UPPER)], want, spans),
                    f"{role} rank {r} layer {i}",
                )

    def go(self, slots, src, dst, layers, done=None, stop_after=None):
        wire, vote, up, a, b = (
            Wire(N),
            Vote(N),
            dst == shape.UPPER,
            parts(src),
            parts(dst),
        )
        done = done if done is not None else [[] for _ in range(N)]
        errors = on_every_rank(
            lambda r: m2n.shift(
                layers, up, a, b, r, N, slots[r], wire.of(r), done[r], vote, stop_after
            )
        )
        return done, errors

    def test_both_ways_give_what_loading_in_the_other_shape_gives(self):
        for a, b in zip(parts("prefill"), parts("decode")):
            m2n.check(a, b)
            m2n.check(b, a)
        slots = self.slots("prefill")
        self.assertEqual(self.go(slots, "prefill", "decode", range(LAYERS))[1], {})
        self.check(slots, "decode")
        self.assertEqual(
            self.go(slots, "decode", "prefill", range(LAYERS - 1, -1, -1))[1], {}
        )
        self.check(slots, "prefill")

    def test_a_move_that_stops_midway_is_undone(self):
        for start, other, order in (
            ("prefill", "decode", list(range(LAYERS))),
            ("decode", "prefill", list(range(LAYERS - 1, -1, -1))),
        ):
            slots = self.slots(start)
            done, _ = self.go(slots, start, other, order, stop_after=2)
            self.assertEqual(done[0], order[:2])
            self.go(slots, other, start, list(reversed(done[0])))
            self.check(slots, start)

    def test_one_rank_failing_stops_every_rank_at_the_same_layer_and_nobody_waits(self):
        """Rank 5 cannot gather its bytes for rank 2 in the second layer. It still takes its turns (its peers get
        bytes of the size they expect), every rank learns at the end of that layer that it does not count, and all
        stop having moved the first layer only: what an abort then moves back is the same on every rank."""
        slots, real, calls = self.slots("decode"), m2n.pack, []

        def pack(src, dst, me, peer, mem):
            if me == 5 and peer == 2:
                calls.append(1)
                if len(calls) == 2:
                    raise MemoryError("no room to gather")
            return real(src, dst, me, peer, mem)

        m2n.pack = pack
        try:
            done, errors = self.go(
                slots, "decode", "prefill", list(range(LAYERS - 1, -1, -1))
            )
        finally:
            m2n.pack = real
        self.assertEqual(sorted(errors), list(range(N)))
        self.assertIn("this rank", str(errors[5]))
        self.assertIn("another rank", str(errors[0]))
        self.assertTrue(all(d == [LAYERS - 1] for d in done))
        self.assertEqual(
            self.go(slots, "prefill", "decode", list(reversed(done[0])))[1], {}
        )
        self.check(slots, "decode")

    def test_a_rank_with_no_memory_for_what_it_takes_keeps_its_turns_too(self):
        """Rank 5 has no memory for what rank 2 sends it in the second layer: the exchange itself fails there, before
        anything is sent. It takes the bytes into the free slot instead (the layer does not count), so rank 2 is not
        left waiting, and every rank stops as when the gathering fails."""
        slots, real, calls = self.slots("decode"), Wire.of, []

        def of(wire, me):
            swap = real(wire, me)

            def short(peer, out, n_in, into=None):
                if me == 5 and peer == 2 and into is None:
                    calls.append(1)
                    if len(calls) == 2:
                        raise torch.OutOfMemoryError("no room for what it takes")
                return swap(peer, out, n_in, into)

            return short

        Wire.of = of
        try:
            done, errors = self.go(
                slots, "decode", "prefill", list(range(LAYERS - 1, -1, -1))
            )
        finally:
            Wire.of = real
        self.assertEqual(sorted(errors), list(range(N)))
        self.assertIn("this rank", str(errors[5]))
        self.assertIn("another rank", str(errors[2]))
        self.assertTrue(all(d == [LAYERS - 1] for d in done))
        self.assertEqual(
            self.go(slots, "prefill", "decode", list(reversed(done[0])))[1], {}
        )
        self.check(slots, "decode")

    def test_an_exchange_that_breaks_does_not_leave_move(self):
        """Whatever the exchange raises, this rank's part of the layer ends with an answer for the vote."""

        def broken(peer, out, n_in, into=None):
            raise RuntimeError("the link is down")

        a, b = parts("decode")[0], parts("prefill")[0]
        slots = self.slots("decode")[0]
        self.assertFalse(m2n.move(a, b, 0, N, slots[0], slots[1], broken))

    def test_most_of_a_rank_changes_hands(self):
        src, dst = parts("prefill")[0], parts("decode")[0]
        sent = sum(m2n.nbytes(src, dst, 0, d) for d in range(1, N))
        routed = sum(
            p.esize
            * (EXPERTS // N)
            * m2n._volume(tuple((0, n) for n in m2n.size(p.dims[0])[1:]))
            for name, p in src.items()
            if name.startswith("experts.")
        )
        self.assertEqual(
            sent, routed * (N - 1) // N
        )  # seven eighths of its routed experts leave; a shared expert stays


class ReshardFused(Reshard):
    fused = True


class State(unittest.TestCase):
    """role_shape.State.reshard over m2n: toward the other face, and back after a stage that is not committed."""

    def test_stage_then_abort_moves_back_what_was_moved(self):
        wire, vote = Wire(N), Vote(N)
        states = []
        for r in range(N):
            faces = {
                role: shape.Face(role, {}, {}, None, parts=parts(role))
                for role in ROLES
            }
            slots = new_slots(r)
            for i in range(LAYERS):
                got, spans = native("decode", r, i)
                slots[i][: got.numel()] = got
            st = shape.State(
                faces,
                "decode",
                shape.SumFiles("/nonexistent"),
                slots,
                r,
                "v",
                me=r,
                n=N,
                swap=wire.of(r),
            )
            st.agree = vote
            states.append(st)
        self.assertEqual(on_every_rank(lambda r: states[r].reshard("prefill")), {})
        self.assertEqual(states[0].moved, list(range(LAYERS - 1, -1, -1)))
        for r in range(N):
            for i in range(LAYERS):
                want, spans = native("prefill", r, i)
                self.assertTrue(spans_equal(states[r].slot("prefill", i), want, spans))
        self.assertEqual(
            on_every_rank(lambda r: states[r].reshard("decode")), {}
        )  # the face in force: an abort
        self.assertEqual(states[0].moved, [])
        for r in range(N):
            for i in range(LAYERS):
                want, spans = native("decode", r, i)
                self.assertTrue(spans_equal(states[r].slot("decode", i), want, spans))

    def test_checksums_live_in_files(self):
        with tempfile.TemporaryDirectory() as d:
            store = shape.make_store(f"m2n:{d}/sums")
            self.assertFalse(store.has(["w/v/decode-abc/r0/sum"]))
            store.write_sum("w/v/decode-abc/r0/sum", "f00d")
            self.assertTrue(store.has(["w/v/decode-abc/r0/sum"]))
            self.assertEqual(store.read_sum("w/v/decode-abc/r0/sum"), "f00d")
            for elsewhere in ("umbp:unix:/w.sock", "m2n:", d):
                with self.assertRaises(ValueError):  # nothing but a directory
                    shape.make_store(elsewhere)

    def test_an_engine_whose_bytes_differ_from_the_known_ones_says_so_at_launch(self):
        with tempfile.TemporaryDirectory() as d:
            st = shape.State(
                {"decode": shape.Face("decode", {}, {}, None)},
                "decode",
                shape.make_store(f"m2n:{d}"),
                [None, None],
                0,
                "v",
            )
            sums = iter(["aaa", "aaa", "bbb"])
            st.checksum = lambda role: next(sums)
            st.bake("decode")  # the first engine launched in the shape makes it known
            st.bake("decode")  # a second with the same bytes: nothing to do
            with self.assertRaises(RuntimeError):
                st.bake("decode")  # a third whose bytes differ


class Group(unittest.TestCase):
    def test_swap_over_a_real_process_group(self):
        """m2n.swap is torch.distributed's batched send/receive: four processes, gloo, one layer."""
        with tempfile.TemporaryDirectory() as d:
            code = (
                "import sys, torch, torch.distributed as dist\n"
                "rank, n, store = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]\n"
                f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
                "import test_m2n as t\n"
                "dist.init_process_group('gloo', init_method='file://' + store, rank=rank, world_size=n)\n"
                "ep = {'w': t.m2n.Part([[t.m2n.shard(16, n, r), [(0, 8)]] for r in range(n)], 1, stride=8)}\n"
                "tp = {'w': t.m2n.Part([[[(0, 16)], t.m2n.shard(8, n, r, halves=2)] for r in range(n)], 1, stride=8 // n)}\n"
                "glob = torch.arange(128, dtype=torch.uint8).view(16, 8)\n"
                "mine = glob[rank * 16 // n : (rank + 1) * 16 // n].reshape(-1).clone()\n"
                "out = torch.zeros(16 * 8 // n, dtype=torch.uint8)\n"
                "assert t.m2n.move(ep, tp, rank, n, mine, out, t.m2n.swap(dist.group.WORLD, list(range(n))))\n"
                "rows = torch.cat([torch.arange(h * 4 + rank * 4 // n, h * 4 + (rank + 1) * 4 // n) for h in range(2)])\n"
                "assert torch.equal(out.view(16, -1), glob[:, rows]), rank\n"
                # a device group that cannot exchange point to point: every rank goes on over the host group
                "out2 = torch.zeros(16 * 8 // n, dtype=torch.uint8)\n"
                "assert t.m2n.move(ep, tp, rank, n, mine, out2, t.m2n.swap('no such group', list(range(n)), host_group=dist.group.WORLD))\n"
                "assert torch.equal(out2, out), rank\n"
                "out3 = torch.zeros(16 * 8 // n, dtype=torch.uint8)\n"
                "assert t.m2n.move(ep, tp, rank, n, mine, out3, t.m2n.swap(None, list(range(n)), host_group=dist.group.WORLD, host_only=True))\n"
                "assert torch.equal(out3, out), rank\n"
                # a rank that cannot gather keeps its turns with no buffer of its own: nobody waits for it
                "def no_room(*a):\n    raise MemoryError('no room to gather')\n"
                "if rank == 1: t.m2n.pack = no_room\n"
                "out4 = torch.zeros(16 * 8 // n, dtype=torch.uint8)\n"
                "assert t.m2n.move(ep, tp, rank, n, mine.clone(), out4, t.m2n.swap(dist.group.WORLD, list(range(n)))) == (rank != 1)\n"
                "said = torch.tensor([1 if rank != 2 else 0]); dist.all_reduce(said, op=dist.ReduceOp.MIN)\n"  # State.agree's vote
                "assert said.item() == 0\n"
                "print('ok', rank)\n"
            )
            script = os.path.join(d, "rank.py")
            with open(script, "w") as f:
                f.write(code)
            procs = [
                subprocess.Popen(
                    [sys.executable, script, str(r), "4", os.path.join(d, "store")],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for r in range(4)
            ]
            for r, p in enumerate(procs):
                out, err = p.communicate(timeout=120)
                self.assertEqual(p.returncode, 0, err[-2000:])
                self.assertIn(f"ok {r}", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
