"""CPU checks for the Muse Spark static expert map (``SGLANG_ROCM_MUSE_EXPERT_MAP``).

The env var is read and the map parsed on first use, then cached, so each case overrides the env var and drops the
cache. Covers:
a valid map gives the slot of every checkpoint expert and the source order of stacked tensors; a mapped layer's
stacked tensor that is not [num_experts, ...] is rejected; a layer that is not a permutation (or holds non-integers),
a map without layers, or a malformed file (not an object, a bad num_experts, layers or layer key, a layer given
twice), is rejected with the file named; a map without a valid ep_size or model is rejected, and ``check`` refuses a map
planned for another expert-parallel size, model, expert count or layer count; a mapped MoE (router columns, expert
bias and stacked expert weights permuted together) gives the same output as the unmapped one; layers absent from the
map keep the checkpoint order; and every map shipped in ``rocm_muse_spark/maps`` names its expert-parallel size, model
and source, passes ``check`` for Muse Spark at that size only, and is a permutation of 256 experts for each of its
layers.

The model wiring (``MuseSparkTextForCausalLM`` methods on a small stub): a stacked and a per-expert checkpoint load put
checkpoint expert ``src[p]`` in physical slot ``p`` of the right expert-parallel rank; ``load_weights`` places the
router weight and expert bias of a mapped layer exactly once, as they load (checkpoint and model spellings, an unmapped
MoE layer untouched); partial loads (online weight updates: no tensors, unrelated tensors, only the bias or only the
router of a layer) re-place only what they carry; and the loaders that restore an already-placed state (sharded state:
the state copied in; remote instance: the parameters copied in; then the loader's ``post_load_weights``) leave it as it
is.
"""

import importlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import expert_map
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PKG = importlib.import_module("sglang.srt.rocm_muse_spark")
MAPS = Path(_PKG.__file__).parent / "maps"


def _drop_cached_map():
    expert_map._maps = None


class _ExpertMapCase(CustomTestCase):
    def setUp(self):
        # every case sets its own map; the overrides are undone and the cache dropped for whatever runs next
        self.addCleanup(_drop_cached_map)

    def _fresh(self, path):
        """Point SGLANG_ROCM_MUSE_EXPERT_MAP at ``path`` for the rest of the case and drop the cached map."""
        self.enterContext(envs.SGLANG_ROCM_MUSE_EXPERT_MAP.override(path))
        _drop_cached_map()
        return expert_map


class TestMuseStaticExpertMap(_ExpertMapCase):
    def _write(self, spec, meta=True):
        if meta:  # the metadata every map carries; an EP1 map passes any expert count
            spec = {"ep_size": 1, "model": "muse_spark_text", **spec}
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(spec, f)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_slot_and_source_order(self):
        src = [3, 0, 2, 1]
        m = self._fresh(self._write({"num_experts": 4, "layers": {"5": src}}))
        self.assertTrue(m.enabled())
        name = "model.layers.5.feed_forward.experts.w13_weight"
        for p, s in enumerate(src):
            self.assertEqual(m.physical_slot(name, s), p)
        self.assertEqual(m.source_order(name, 4), src)
        with self.assertRaises(ValueError):
            m.source_order(name, 8)

    def test_stacked_tensor_must_lead_with_experts(self):
        """A mapped layer's stacked tensor with another leading dim is rejected, not loaded in checkpoint order."""
        m = self._fresh(self._write({"num_experts": 4, "layers": {"5": [3, 0, 2, 1]}}))
        name = "model.layers.5.feed_forward.experts.w13_weight"
        self.assertEqual(m.stacked_source_order(name, (4, 8, 16), 4), [3, 0, 2, 1])
        for shape in ((2, 4, 8, 16), (1, 8, 16), ()):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(
                    ValueError, r"layer 5 .*shape " + re.escape(str(shape))
                ):
                    m.stacked_source_order(name, shape, 4)
        # an unmapped layer keeps any layout
        self.assertIsNone(
            m.stacked_source_order(
                "model.layers.6.feed_forward.experts.w2_weight", (2, 4, 8), 4
            )
        )

    def test_unmapped_layer_keeps_checkpoint_order(self):
        m = self._fresh(self._write({"num_experts": 4, "layers": {"5": [3, 0, 2, 1]}}))
        name = "model.layers.6.feed_forward.experts.w2_weight"
        self.assertEqual(m.physical_slot(name, 2), 2)
        self.assertIsNone(m.source_order(name, 4))
        self.assertEqual(m.physical_slot("lm_head.weight", 1), 1)

    def test_rejects_non_permutation(self):
        m = self._fresh(self._write({"num_experts": 4, "layers": {"1": [0, 0, 2, 3]}}))
        with self.assertRaises(ValueError):
            m.enabled()

    def test_off_without_env(self):
        m = self._fresh("")
        self.assertFalse(m.enabled())
        self.assertEqual(m.physical_slot("model.layers.3.x", 7), 7)

    def test_rejects_non_integer_and_empty(self):
        m = self._fresh(
            self._write({"num_experts": 4, "layers": {"1": [0, 1.5, 2, 3]}})
        )
        with self.assertRaises(ValueError):
            m.enabled()
        m = self._fresh(
            self._write({"num_experts": 4, "layers": {"1": [True, 0, 2, 3]}})
        )
        with self.assertRaises(ValueError):
            m.enabled()
        m = self._fresh(self._write({"num_experts": 4, "layers": {}}))
        with self.assertRaises(ValueError):
            m.enabled()

    def test_metadata_required(self):
        """A map must name the expert-parallel size (dividing num_experts) and the model it was planned for."""
        layers = {"1": [3, 0, 2, 1]}
        for spec in (
            {"num_experts": 4, "model": "muse_spark_text", "layers": layers},
            {
                "num_experts": 4,
                "ep_size": 3,
                "model": "muse_spark_text",
                "layers": layers,
            },
            {
                "num_experts": 4,
                "ep_size": 0,
                "model": "muse_spark_text",
                "layers": layers,
            },
            {
                "num_experts": 4,
                "ep_size": "2",
                "model": "muse_spark_text",
                "layers": layers,
            },
            {"num_experts": 4, "ep_size": 2, "layers": layers},
            {"num_experts": 4, "ep_size": 2, "model": "", "layers": layers},
        ):
            with self.subTest(spec={k: v for k, v in spec.items() if k != "layers"}):
                m = self._fresh(self._write(spec, meta=False))
                with self.assertRaises(ValueError):
                    m.enabled()

    def test_rejects_malformed_file(self):
        """A malformed map raises ValueError naming the file, instead of a KeyError / TypeError or a silent fix-up."""
        perm = [3, 0, 2, 1]
        meta = {"ep_size": 1, "model": "muse_spark_text"}
        for spec in (
            [perm],
            {**meta, "layers": {"1": perm}},
            {**meta, "num_experts": 4.0, "layers": {"1": perm}},
            {**meta, "num_experts": "4", "layers": {"1": perm}},
            {**meta, "num_experts": True, "layers": {"1": perm}},
            {**meta, "num_experts": 0, "layers": {"1": perm}},
            {**meta, "num_experts": 4, "layers": [perm]},
            {**meta, "num_experts": 4, "layers": {"1": 3}},
            {**meta, "num_experts": 4, "layers": {"one": perm}},
            {**meta, "num_experts": 4, "layers": {"-1": perm}},
            {**meta, "num_experts": 4, "layers": {"1": perm, "01": perm}},
        ):
            with self.subTest(spec=spec):
                path = self._write(spec, meta=False)
                m = self._fresh(path)
                with self.assertRaisesRegex(ValueError, re.escape(path)):
                    m.enabled()

    def test_check_refuses_another_placement(self):
        m = self._fresh(
            self._write({"num_experts": 4, "ep_size": 2, "layers": {"1": [3, 0, 2, 1]}})
        )
        m.check("muse_spark_text", 62, 4, 2)
        for args, field in (
            (("muse_spark_text", 62, 4, 4), "ep_size 2 "),
            (("muse_spark_text", 62, 4, 1), "ep_size 2 "),
            (("other_moe", 62, 4, 2), "model 'muse_spark_text'"),
            (("muse_spark_text", 62, 8, 2), "num_experts 4 "),
            (("muse_spark_text", 1, 4, 2), r"layers \[1\]"),
        ):
            with self.subTest(args=args):
                with self.assertRaisesRegex(ValueError, field):
                    m.check(*args)
        # without a map there is nothing to check
        self._fresh("").check("other_moe", 1, 8, 8)

    def test_mapped_moe_equals_unmapped(self):
        """Router columns, expert_bias and stacked expert weights permuted together give the same MoE output."""
        import torch

        torch.manual_seed(0)
        E, H, K, T = 8, 16, 2, 32
        src = [5, 2, 7, 0, 3, 6, 1, 4]
        m = self._fresh(self._write({"num_experts": E, "layers": {"3": src}}))
        router = torch.nn.Linear(H, E, bias=False)
        bias = torch.randn(E)
        experts = torch.randn(E, H, H)
        x = torch.randn(T, H)

        def moe(router_w, expert_bias, stack):
            scores = torch.sigmoid(x @ router_w.T)
            ids = torch.topk(scores + expert_bias, K, dim=-1).indices
            w = torch.gather(scores, 1, ids)
            return ids, torch.einsum(
                "tk,tkh->th", w, torch.einsum("th,tkhj->tkj", x, stack[ids])
            )

        ids0, out0 = moe(router.weight.detach().clone(), bias, experts)
        stack = experts[
            m.source_order("model.layers.3.feed_forward.experts.w13_weight", E)
        ]
        # the Muse router keeps its weight as [hidden, num_experts] (x @ W); the model places it on the last dim
        src_t = torch.tensor(src)
        w1 = router.weight.detach().T.contiguous()[..., src_t]
        ids1, out1 = moe(w1.T, bias[..., src_t], stack)
        # physical slot ids map back to the same checkpoint experts, and the output is unchanged
        self.assertTrue(torch.equal(src_t[ids1].sort(-1).values, ids0.sort(-1).values))
        torch.testing.assert_close(out1, out0, rtol=1e-5, atol=1e-5)

    def test_shipped_maps_are_permutations(self):
        maps = sorted(MAPS.glob("muse_ep*_verify_map.json"))
        self.assertTrue(maps, f"no maps under {MAPS}")
        for path in maps:
            with self.subTest(map=path.name):
                spec = json.loads(path.read_text())
                n = int(spec["num_experts"])
                self.assertEqual(n, 256)
                self.assertEqual(len(spec["layers"]), 62)
                # the file name and the map agree on the rank split it was planned for
                ep_size = spec["ep_size"]
                self.assertEqual(path.name, f"muse_ep{ep_size}_verify_map.json")
                self.assertEqual(spec["model"], "muse_spark_text")
                self.assertTrue(spec["source"].strip())
                for key, src in spec["layers"].items():
                    self.assertEqual(sorted(src), list(range(n)), (path.name, key))
                m = self._fresh(str(path))
                self.assertTrue(m.enabled())
                m.check("muse_spark_text", 62, n, ep_size)
                for other in (1, 2, 4, 8, 16):
                    if other != ep_size:
                        with self.assertRaisesRegex(ValueError, "ep_size"):
                            m.check("muse_spark_text", 62, n, other)


class TestMuseStaticExpertMapModelWiring(_ExpertMapCase):
    """``MuseSparkTextForCausalLM``'s map wiring, driven unbound on a stub: layers 0-2 dense, layer 3 a mapped MoE
    layer, layer 4 an unmapped MoE layer."""

    E, H, EP_SIZE, EP_RANK = 8, 6, 2, 1
    SRC = [5, 2, 7, 0, 3, 6, 1, 4]  # SRC[SRC] != SRC: a second permutation shows

    def setUp(self):
        import types
        from unittest import mock

        from sglang.srt.rocm_muse_spark import model as model_mod
        from sglang.srt.rocm_muse_spark import mxfp4_moe, router_pooler

        super().setUp()
        self.m = model_mod
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(
            {
                "ep_size": 1,
                "model": "muse_spark_text",
                "num_experts": self.E,
                "layers": {"3": self.SRC},
            },
            f,
        )
        f.close()
        self.addCleanup(os.unlink, f.name)
        self.map_path = f.name
        parallel = types.SimpleNamespace(
            moe_ep_size=self.EP_SIZE, moe_ep_rank=self.EP_RANK
        )
        # only the map work runs; every other post-load preparation is off
        for target, attr, value in (
            (model_mod, "get_parallel", lambda: parallel),
            (model_mod, "ulysses_enabled", lambda: False),
            (model_mod, "_TLX_ROUTER_GEMM", False),
            (model_mod, "_DENSE_TILED", False),
            (model_mod, "_PREFILL_DENSE_FP8", False),
            (router_pooler, "JOINT_ROUTER_POOLER", False),
            (mxfp4_moe, "GFX1250_A8W4", False),
            (mxfp4_moe, "A4W4_ENABLED", False),
        ):
            patcher = mock.patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _stub(self):
        import types

        import torch

        cls = self.m.MuseSparkTextForCausalLM

        class Stub(torch.nn.Module):
            load_weights = cls.load_weights
            post_load_weights = cls.post_load_weights
            _copy_expert_stack = cls._copy_expert_stack
            _load_single_expert = cls._load_single_expert
            _place_router_tensor = cls._place_router_tensor
            _WEIGHT_REMAPS = cls._WEIGHT_REMAPS
            _deinterleave_rope_halves = cls._deinterleave_rope_halves

        def moe_mlp(layer_idx):
            moe = self.m.MuseSpark1xMoE.__new__(self.m.MuseSpark1xMoE)
            torch.nn.Module.__init__(moe)
            moe.layer_idx, moe.num_experts = layer_idx, self.E
            # the model's router: [hidden, num_experts]
            moe.router = self.m.MuseSpark1xRouter(self.H, self.E, torch.float32)
            moe.router.weight.zero_()
            moe.register_buffer("expert_bias", torch.zeros(self.E))
            return moe

        layers = []
        for i in range(5):
            layer = torch.nn.Module()
            layer.mlp = moe_mlp(i) if i >= 3 else torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.pre_attn_norm = types.SimpleNamespace(weight=None)
            layer.post_attention_residual_gate = None
            layer.post_feedforward_residual_gate = None
            layer._fused_attn_boundary = None
            layers.append(layer)
        stub = Stub()
        stub.model = torch.nn.Module()
        stub.model.layers = torch.nn.ModuleList(layers)
        stub.config = types.SimpleNamespace(
            num_local_experts=self.E, tie_word_embeddings=False
        )
        stub.requant_nvfp4_experts = False
        stub.nvfp4_checkpoint = False
        stub._nvfp4_pending = {}
        return stub, layers[3].mlp, layers[4].mlp

    def _ckpt(self, layer, seed):
        """The checkpoint's router ([num_experts, hidden], released spelling) and expert bias of one layer."""
        import torch

        g = torch.Generator().manual_seed(seed)
        w = torch.randn(self.E, self.H, generator=g)
        b = torch.randn(self.E, generator=g)
        return (
            w,
            b,
            [
                (f"model.layers.{layer}.mlp.gate.weight", w.clone()),
                (f"model.layers.{layer}.mlp.gate.e_score_correction_bias", b.clone()),
            ],
        )

    def _assert_router(self, moe, w, b, src):
        import torch

        # router column p / bias entry p is checkpoint expert src[p] (identity: checkpoint order)
        self.assertTrue(torch.equal(moe.router.weight, w.T[:, src]))
        self.assertTrue(torch.equal(moe.expert_bias, b[src]))

    def test_checkpoint_experts_land_in_their_slots(self):
        """Stacked and per-expert loads: rank 1 of 2 holds checkpoint experts SRC[4:8] (layer 4 unmapped: 4..7)."""
        import torch

        self._fresh(self.map_path)
        stub, _, _ = self._stub()
        local = self.E // self.EP_SIZE
        start = self.EP_RANK * local
        ckpt = (
            torch.arange(self.E, dtype=torch.float32)
            .view(self.E, 1, 1)
            .expand(self.E, 4, 3)
        )
        for layer, want in ((3, self.SRC[start:]), (4, list(range(start, self.E)))):
            with self.subTest(layer=layer, load="stacked"):
                param = torch.zeros(local, 4, 3)
                stub._copy_expert_stack(
                    param, ckpt.clone(), f"model.layers.{layer}.mlp.experts.w2_weight"
                )
                self.assertEqual(param[:, 0, 0].tolist(), want)
            with self.subTest(layer=layer, load="per_expert"):
                prefix = f"model.layers.{layer}.mlp.experts"
                params = {
                    f"{prefix}.w13_weight": torch.full((local, 4, 3), -1.0),
                    f"{prefix}.w2_weight": torch.full((local, 2, 3), -1.0),
                }
                for e in range(self.E):
                    for proj, rows, val in (
                        ("gate_proj", 2, e),
                        ("up_proj", 2, 100 + e),
                        ("down_proj", 2, e),
                    ):
                        self.assertTrue(
                            stub._load_single_expert(
                                params,
                                f"{prefix}.{e}.{proj}.weight",
                                torch.full((rows, 3), float(val)),
                            )
                        )
                w13, w2 = params[f"{prefix}.w13_weight"], params[f"{prefix}.w2_weight"]
                self.assertEqual(w2[:, 0, 0].tolist(), want)
                self.assertEqual(w13[:, 0, 0].tolist(), want)
                self.assertEqual(w13[:, 2, 0].tolist(), [100 + e for e in want])

    def test_router_placed_once_as_it_loads(self):
        """A full load places the mapped layer's router and bias once; the unmapped MoE layer keeps checkpoint order."""
        self._fresh(self.map_path)
        stub, moe3, moe4 = self._stub()
        w3, b3, t3 = self._ckpt(3, seed=1)
        w4, b4, t4 = self._ckpt(4, seed=2)
        with self.assertLogs(self.m.logger, "INFO") as logs:
            stub.load_weights(t3 + t4)
        self.assertEqual(
            [l for l in logs.output if "Muse static expert map:" in l],
            [
                f"INFO:{self.m.logger.name}:Muse static expert map: 1 of 2 MoE layers re-placed"
            ],
        )
        self._assert_router(moe3, w3, b3, self.SRC)
        self._assert_router(moe4, w4, b4, list(range(self.E)))
        # the model's own spelling and layout ([hidden, num_experts], expert_bias) are placed the same way
        stub2, moe3b, _ = self._stub()
        stub2.load_weights(
            [
                ("model.layers.3.mlp.router.weight", w3.T.contiguous()),
                ("model.layers.3.mlp.expert_bias", b3.clone()),
            ]
        )
        self._assert_router(moe3b, w3, b3, self.SRC)

    def test_partial_loads_place_only_what_they_carry(self):
        """Online weight updates call load_weights with a subset of the tensors on the live, placed model."""
        import torch

        self._fresh(self.map_path)
        stub, moe3, moe4 = self._stub()
        w3, b3, t3 = self._ckpt(3, seed=1)
        w4, b4, t4 = self._ckpt(4, seed=2)
        stub.load_weights(t3 + t4)
        # an update without layer 3's router: nothing, an unrelated tensor, the unmapped layer's router
        for weights in ([], t4, [t4[0]]):
            with self.subTest(update=[n for n, _ in weights]):
                with self.assertNoLogs(self.m.logger, "INFO"):
                    stub.load_weights(weights)
                self._assert_router(moe3, w3, b3, self.SRC)
                self._assert_router(moe4, w4, b4, list(range(self.E)))
        # an update carrying only layer 3's bias, then only its router: each placed once, the other part kept
        w3n, b3n, t3n = self._ckpt(3, seed=3)
        stub.load_weights([t3n[1]])
        self.assertTrue(torch.equal(moe3.expert_bias, b3n[self.SRC]))
        self.assertTrue(torch.equal(moe3.router.weight, w3.T[:, self.SRC]))
        stub.load_weights([t3n[0]])
        self._assert_router(moe3, w3n, b3n, self.SRC)
        # the same full set again (a full-model update) gives the same placed state, not a second permutation
        stub.load_weights(t3n + t4)
        self._assert_router(moe3, w3n, b3n, self.SRC)
        self._assert_router(moe4, w4, b4, list(range(self.E)))

    def test_restoring_loaders_keep_the_placed_state(self):
        """Sharded-state and remote-instance loaders copy an already-placed state in, then call post_load_weights."""
        import torch

        from sglang.srt.model_loader.loader import post_load_weights

        self._fresh(self.map_path)
        stub, moe3, moe4 = self._stub()
        w3, b3, t3 = self._ckpt(3, seed=1)
        w4, b4, t4 = self._ckpt(4, seed=2)
        stub.load_weights(t3 + t4)
        for _ in range(2):
            post_load_weights(stub)
            self._assert_router(moe3, w3, b3, self.SRC)
        # sharded state (save_sharded_state on the placed model, then a fresh model loads it)
        fresh, fresh3, fresh4 = self._stub()
        fresh.load_state_dict(stub.state_dict())
        post_load_weights(fresh)
        self._assert_router(fresh3, w3, b3, self.SRC)
        self._assert_router(fresh4, w4, b4, list(range(self.E)))
        # remote instance (the parameters copied over from a serving instance, in place)
        remote, remote3, _ = self._stub()
        for (_, dst), (_, placed) in zip(
            remote.named_parameters(), stub.named_parameters()
        ):
            dst.data.copy_(placed.data)
        # expert_bias is a buffer, and the remote-instance transfer carries parameters only: check the router weight
        post_load_weights(remote)
        self.assertTrue(torch.equal(remote3.router.weight, w3.T[:, self.SRC]))

    def test_router_tensor_must_end_with_experts(self):
        import torch

        self._fresh(self.map_path)
        stub, _, _ = self._stub()
        with self.assertRaisesRegex(ValueError, r"not \[\.\.\., 8\]"):
            stub._place_router_tensor(
                "model.layers.3.mlp.router.weight", torch.zeros(self.E, self.H)
            )
        self.assertIsNone(
            stub._place_router_tensor(
                "model.layers.4.mlp.router.weight", torch.zeros(self.E, self.H)
            )
        )

    def test_no_map_no_permutation(self):
        self._fresh("")
        stub, moe3, _ = self._stub()
        w3, b3, t3 = self._ckpt(3, seed=1)
        stub.load_weights(t3)
        stub.load_weights([t3[1]])
        stub.post_load_weights()
        self._assert_router(moe3, w3, b3, list(range(self.E)))


if __name__ == "__main__":
    unittest.main()
