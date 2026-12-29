"""Consolidated CPU unit tests for AFD event graph, modeling, pricing, and serving."""

import copy
import json
import sys
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from sglang_simulator.afd.event_graph.coordinator import (
    DeadlockError,
    EventCoordinator,
)
from sglang_simulator.afd.event_graph.costs import CostTable, template
from sglang_simulator.afd.modeling import create_adapter
from sglang_simulator.afd.modeling.virtual_adapter import VIRTUAL_SOURCE_CONTROL
from sglang_simulator.afd.native_config import NativeAFDConfig
from sglang_simulator.afd.pricing import (
    AICSDK,
    LiveAICPricer,
    analytical_cost,
    resolve_system_bandwidths,
)
from sglang_simulator.afd.runner import simulate, step_summary
from sglang_simulator.simulation.manager.config import ConfigManager
from sglang_simulator.time_predictor import AFDTimePredictor
from sglang_simulator.time_predictor.afd import ctx_attn_flops_ratio
from sglang_simulator.time_predictor.base import (
    InferTimePredictor,
    ScheduleBatch,
    ScheduleRequest,
)

_QWEN = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "hidden_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 16,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "vocab_size": 1024,
}
_GLM = {
    "architectures": ["GlmMoeDsaForCausalLM"],
    "hidden_size": 256,
    "num_hidden_layers": 5,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "intermediate_size": 512,
    "moe_intermediate_size": 128,
    "first_k_dense_replace": 2,
    "n_routed_experts": 16,
    "n_shared_experts": 1,
    "num_experts_per_tok": 4,
    "vocab_size": 1024,
    "indexer_types": ["full", "full", "shared", "full", "shared"],
}
_DS = {
    "architectures": ["DeepseekV4ForCausalLM"],
    "hidden_size": 256,
    "num_hidden_layers": 5,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "moe_intermediate_size": 128,
    "n_routed_experts": 16,
    "n_shared_experts": 1,
    "num_experts_per_tok": 4,
    "vocab_size": 1024,
    "hc_mult": 4,
    "num_hash_layers": 2,
    "compress_ratios": [0, 4, 128, 4, 128],
    "index_topk": 512,
}


def _sim(routing="direct", b=32, kv=128, a=4, f=4, s=2, bk=None, mc=None, **extra):
    ad = create_adapter("afd", routing=routing)
    cfg = ad.template_config(
        batch_size=b,
        effective_kv=kv,
        ffn_ranks=f,
        attention_ranks=a,
        stages=s,
        attention_backend=bk,
        model_config=mc or dict(_QWEN),
    )
    cfg.update(extra)
    return ad, cfg, ad.cost_mapping(cfg)


def _formula_doc(doc, *, ns=10000.0, overrides=None):
    out = copy.deepcopy(doc)
    out["fixture"] = False
    for rec in out["costs"].values():
        rec.update(duration_ns=ns, basis="formula", equation="chk", source="chk")
    for key, val in (overrides or {}).items():
        out["costs"][key]["duration_ns"] = val
    return out


def _find(events, actor, kind, layer, stage):
    return next(
        e
        for e in events
        if e["actor"] == actor
        and e["kind"] == kind
        and e["metadata"]["layer"] == layer
        and e["metadata"]["stage"] == stage
    )


def _batch(specs, phase, prefill_count=None):
    return ScheduleBatch(
        reqs=[ScheduleRequest(e, p, rid) for rid, e, p in specs],
        prefill=(phase == "prefill"),
        prefill_count=prefill_count,
        forward_phase=phase,
    )


def _fake_aic(*, with_view=True, latency_fn=None, latency_ms=0.125):
    calls, db_calls = [], []

    class _Enum:
        def __init__(self, p):
            self._p = p

        def __getattr__(self, n):
            return f"{self._p}.{n}"

    class _Op:
        def __init__(self, op_type, *a, **kw):
            self.op_type, self.args, self.kwargs = op_type, a, kw

    class _Engine:
        def __init__(self, db, systems_path=None):
            self.db, self.systems_path = db, systems_path

        @classmethod
        def for_database(cls, db, systems_path=None):
            return cls(db, systems_path)

        def evaluate_ops_json(self, ops_json, **rt):
            calls.append({"ops_json": ops_json, "runtime": rt})
            ms = latency_fn(ops_json[0], rt) if latency_fn else latency_ms
            return [("op0", ms, None, "silicon")]

    def _mk_db(k, s, b, v, kw):
        db_calls.append((k, s, b, v, kw))
        return types.SimpleNamespace(
            version=v,
            system=s,
            system_spec={"gpu": {"mem_bw": 4.8e12}, "node": {"nvlink_bw": 450e9}},
        )

    pdb = types.SimpleNamespace(
        get_database=lambda s, b, v, **kw: _mk_db("get_database", s, b, v, kw),
        get_systems_paths=lambda: ["/mock/systems"],
    )
    if with_view:
        pdb.get_database_view = lambda s, b, v, **kw: _mk_db(
            "get_database_view", s, b, v, kw
        )
    ops = types.SimpleNamespace(
        **{
            n: (lambda *a, _n=n, **kw: _Op(_n, *a, **kw))
            for n in ("GEMM", "GenerationAttention", "ContextAttention", "MoE")
        }
    )
    common = types.SimpleNamespace(
        GEMMQuantMode=_Enum("GEMM"),
        KVCacheQuantMode=_Enum("KV"),
        FMHAQuantMode=_Enum("FMHA"),
        MoEQuantMode=_Enum("MoE"),
    )
    eng = types.SimpleNamespace(
        build_ops_json=lambda xs: [
            {"op_type": o.op_type, "args": o.args, "kwargs": o.kwargs} for o in xs
        ],
        EngineHandle=_Engine,
    )
    return (
        {
            "aisimulate": types.ModuleType("aisimulate"),
            "aisimulate.sdk": types.ModuleType("aisimulate.sdk"),
            "aisimulate.sdk.common": common,
            "aisimulate.sdk.operations": ops,
            "aisimulate.sdk.engine": eng,
            "aisimulate.sdk.perf_database": pdb,
        },
        calls,
        db_calls,
    )


class EventGraphAndCostTests(unittest.TestCase):
    def test_coordinator_ordering_deadlock_and_cost_guards(self):
        c = EventCoordinator()
        a = c.submit("a", "compute", 7, ("gpu0",))
        b = c.submit("b", "compute", 11, ("gpu1",))
        d = c.submit("d", "compute", 3, ("gpu0",), deps=(b,))
        self.assertEqual([c.finish(x) for x in (a, b, d)], [7, 11, 14])
        unres = c.reserve("b", "wait")
        with self.assertRaises(DeadlockError):
            c.drain()
        c.resolve(unres, deps=(d,), duration_ns=2, resources=("gpu0",))
        self.assertEqual(c.finish(unres), 16)

        cyc = EventCoordinator()
        x, y = cyc.reserve("a", "a"), cyc.reserve("b", "b")
        cyc.resolve(x, deps=(y,), duration_ns=1)
        cyc.resolve(y, deps=(x,), duration_ns=1)
        with self.assertRaises(DeadlockError):
            cyc.finish(y)

        mp = types.SimpleNamespace(
            expected_shapes=lambda: {"p": {"m": 4}},
            resolve=lambda k, m: ["p"],
            event_call=lambda e: ("p", {}),
        )
        rec = {"shape": {"m": 4}, "duration_ns": 500, "basis": "exact", "source": "m"}
        doc = {
            "schema_version": 1,
            "fixture": False,
            "deployment": {"mode": "afd"},
            "costs": {"p": rec},
        }
        self.assertEqual(CostTable(doc, mp).quote("p"), 500)
        for fn, pat in (
            (lambda d: d.update(schema_version=2), "SCHEMA_UNSUPPORTED"),
            (lambda d: d["costs"]["p"].update(shape={"m": 8}), "SHAPE_OR"),
            (lambda d: d["costs"]["p"].update(basis="formula"), "FORMULA"),
            (lambda d: d["costs"]["p"].update(basis="interpolation"), "NEIGH"),
            (lambda d: d["costs"].update(extra=dict(rec)), "KEYS_MISMATCH"),
        ):
            bad = copy.deepcopy(doc)
            fn(bad)
            with self.assertRaisesRegex(ValueError, pat):
                CostTable(bad, mp)

    def test_single_rank_zero_collectives_and_optional_prepare(self):
        for routing, zkeys in (
            ("direct", ("lm_hidden_gather", "logits_exchange")),
            ("f-side", ("all_gatherv", "reduce_scatterv", "lm_hidden_gather")),
        ):
            ad, cfg, mp = _sim(routing, b=4, kv=128, a=1, f=1, s=2, bk="fa3")
            doc = template(cfg, mp)
            for k in zkeys:
                doc["costs"][k]["duration_ns"] = 0
            res = simulate(doc, adapter=ad)
            sm = step_summary(res)
            self.assertEqual((res["total_devices"], "events" in sm), (2, False))
            self.assertEqual(
                len(step_summary(res, include_events=True)["events"]), sm["event_count"]
            )
            bad = copy.deepcopy(doc)
            bad["costs"]["qkv"]["duration_ns"] = 0
            with self.assertRaisesRegex(ValueError, "AFD_COST_INVALID"):
                CostTable(bad, mp)

        ad, cfg, mp = _sim("direct", b=48, kv=4096, a=4, f=4, s=2, bk="fa3")
        base = template(cfg, mp)
        bad_w = copy.deepcopy(base)
        bad_w["costs"]["lm_hidden_gather"]["duration_ns"] = 0
        with self.assertRaisesRegex(ValueError, "AFD_COST_INVALID"):
            CostTable(bad_w, mp)

        r0 = simulate(base, adapter=ad)
        wprep = copy.deepcopy(base)
        wprep["costs"]["lm_hidden_prepare"] = {
            "shape": mp.optional_shapes()["lm_hidden_prepare"],
            "duration_ns": 3500,
            "basis": "fixture",
            "source": "prep",
        }
        self.assertEqual(
            simulate(wprep, adapter=ad)["control_completion_ns"]
            - r0["control_completion_ns"],
            3500,
        )


class ModelingAndPrecisionTests(unittest.TestCase):
    def test_topologies_stages_backends_and_lookahead_overlap(self):
        for routing, a, f, s, bk in (
            ("f-side", 4, 4, 2, "trtllm_mha"),
            ("f-side", 4, 2, 1, "fa3"),
            ("f-side", 4, 2, 3, "triton"),
            ("direct", 4, 4, 2, "trtllm_mha"),
            ("direct", 2, 4, 2, "fa3"),
            ("direct", 4, 2, 3, "triton"),
        ):
            ad, cfg, mp = _sim(routing, a * s * 4, 256, a, f, s, bk)
            res = simulate(template(cfg, mp), adapter=ad)
            self.assertEqual(
                (res["source_control"], res["total_devices"]),
                (VIRTUAL_SOURCE_CONTROL, a + f),
            )
            if routing == "direct":
                self.assertEqual(
                    Counter(e["kind"] for e in res["events"])["direct_A2F_message"],
                    a * f * s * 2,
                )
            elif f < a:
                self.assertIn("pack", mp.expected_shapes())

        fad, lcfg, lmp = _sim("f-side", 32, 4096, 4, 2, 2)
        lev = simulate(
            _formula_doc(
                template(lcfg, lmp), overrides={"routed_experts_local_combine": 1e5}
            ),
            adapter=fad,
        )["events"]
        s0_moe = _find(lev, "F0", "router_deepgemm_module", 0, 0)
        s1_a2f = next(
            e
            for e in lev
            if e["actor"] == "wire"
            and e["kind"] == "A2F"
            and e["metadata"]["F"] == 0
            and e["metadata"]["layer"] == 0
            and e["metadata"]["stage"] == 1
        )
        self.assertLess(s1_a2f["start_ns"], s0_moe["finish_ns"])

    def test_glm_and_deepseek_v4_profiles_and_guards(self):
        for pl in ("ffn", "attention"):
            ad, c, m = _sim(
                "direct", 32, 4096, 4, 4, 2, "trtllm_dsa", _GLM, dense_placement=pl
            )
            ev = simulate(
                _formula_doc(
                    template(c, m), overrides={"routed_experts_local_combine": 2e5}
                ),
                adapter=ad,
            )["events"]
            cnt = Counter(e["kind"] for e in ev)
            self.assertEqual(
                (cnt["direct_A2F_message"], cnt["shared_up"], cnt["dense_A2F"]),
                (96, 24, 16 if pl == "ffn" else 0),
            )
            self.assertLess(
                _find(ev, "A0", "shared_up", 2, 0)["start_ns"],
                _find(ev, "F0", "routed_experts_local_combine", 2, 0)["finish_ns"],
            )

        ad, dc, dm = _sim("direct", 32, 4096, 4, 4, 2, "trtllm_dsa", _DS)
        self.assertTrue(
            {
                "mhc_pre",
                "attention_swa",
                "attention_csa",
                "attention_hca",
                "hash_router",
            }
            <= set(dm.expected_shapes())
        )
        dcnt = Counter(
            e["kind"] for e in simulate(template(dc, dm), adapter=ad)["events"]
        )
        self.assertEqual(
            (dcnt["mhc_pre"], dcnt["hash_router"], dcnt["router"]), (40, 16, 24)
        )

        for fn, pat in (
            (
                lambda x: x["model_config"].update(
                    architectures=["DeepseekV3ForCausalLM"]
                ),
                "STRUCTURE",
            ),
            (lambda x: x["model_config"].pop("hidden_size"), "BATCH_MISMATCH"),
            (lambda x: x.pop("model_config"), "PROFILE_CONFIG_UNSUPPORTED"),
            (
                lambda x: x["native_config"].update(experimental_direct_stage_rows=2),
                "AFD_DIRECT_BUFFER_CAPACITY",
            ),
        ):
            bad = copy.deepcopy(dc)
            fn(bad)
            with self.assertRaisesRegex(ValueError, pat):
                ad.cost_mapping(bad)

    def test_precision_recipes_and_native_config_guards(self):
        ad, bf_c, bm = _sim(
            "direct", 4, 128, 1, 1, 2, "fa3", {**_QWEN, "torch_dtype": "bfloat16"}
        )
        fp_mc = {
            **_QWEN,
            "torch_dtype": "bfloat16",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"},
        }
        _, _, fm = _sim("direct", 4, 128, 1, 1, 2, "fa3", fp_mc)
        bs, fs = bm.expected_shapes(), fm.expected_shapes()
        self.assertEqual(
            (
                bs["qkv"]["recipe"],
                bs["routed_experts_local_combine"]["recipe"],
                bs["fa3_decode"]["dtype"],
            ),
            ("BF16", "BF16", "BF16"),
        )
        self.assertTrue(
            "FP8" in fs["qkv"]["recipe"] and fs["fa3_decode"]["dtype"] == "FP8"
        )
        ov = ad.cost_mapping(
            {**bf_c, "kv_cache_dtype": "fp8", "gemm_recipe": "BF16_g"}
        ).expected_shapes()
        self.assertEqual(
            (ov["qkv"]["recipe"], ov["fa3_decode"]["dtype"]), ("BF16_g", "FP8")
        )

        for mc, pat in (
            ({**_QWEN, "torch_dtype": "float16"}, "AFD_DTYPE_UNSUPPORTED"),
            (
                {**_QWEN, "quantization_config": {"quant_method": "awq"}},
                "QUANTIZATION",
            ),
        ):
            with self.assertRaisesRegex(ValueError, pat):
                ad.cost_mapping({**bf_c, "model_config": mc})
        with self.assertRaisesRegex(ValueError, "AFD_KV_CACHE_DTYPE_UNSUPPORTED"):
            ad.cost_mapping({**bf_c, "kv_cache_dtype": "int8"})
        tamp = template(bf_c, bm)
        tamp["costs"]["qkv"]["shape"]["recipe"] = fs["qkv"]["recipe"]
        with self.assertRaisesRegex(ValueError, "SHAPE_OR_SOURCE"):
            CostTable(tamp, bm)

        for expr, pat in (
            (lambda: create_adapter("afd", routing="bad"), "ROUTING_UNSUPPORTED"),
            (
                lambda: NativeAFDConfig.parse(
                    {"ffn_backend": "direct", "lanes": 4, "stages": 0}
                ),
                "CONFIG_INVALID",
            ),
            (
                lambda: NativeAFDConfig.parse(
                    {"ffn_backend": "fixed", "attention_lanes": 4, "lanes": 3}
                ),
                "LAYOUT_UNSUPPORTED",
            ),
            (
                lambda: NativeAFDConfig.parse(
                    {"ffn_backend": "direct", "lanes": 4, "attention_backend": "bad"}
                ),
                "ATTENTION_PROFILE_UNSUPPORTED",
            ),
        ):
            with self.assertRaisesRegex(ValueError, pat):
                expr()


class LivePricingAndServingTests(unittest.TestCase):
    def _model(self):
        hf = {**_QWEN, "torch_dtype": "bfloat16"}
        return types.SimpleNamespace(
            hf_config=types.SimpleNamespace(to_dict=lambda: dict(hf)),
            hidden_size=hf["hidden_size"],
        )

    def _afd_cfg(self, **kw):
        return {
            "ffn_backend": "direct",
            "attention_lanes": 2,
            "lanes": 2,
            "stages": 2,
            "attention_backend": "fa3",
            "experimental_direct_stage_rows": 32,
            **kw,
        }

    def test_aic_sdk_and_live_pricer_cache_and_fallback(self):
        with self.assertRaisesRegex(ValueError, "AIC API"):
            AICSDK("legacy")
        with self.assertRaisesRegex(ValueError, "Unable to resolve"):
            resolve_system_bandwidths(types.SimpleNamespace(), "unknown_hw")
        self.assertEqual(
            analytical_cost(
                "lm_hidden_gather",
                {"world": 1, "global_bytes": 1024},
                bw=4.8e12,
                link=450e9,
            )["duration_ns"],
            0.0,
        )

        mods, calls, db_calls = _fake_aic(with_view=True, latency_ms=0.2)
        with mock.patch.dict(sys.modules, mods):
            sdk = AICSDK("auto")
            db = sdk.database(
                "h200_sxm",
                "sglang",
                "0.5.14",
                systems_paths=["/tmp"],
                database_mode="SILICON",
            )
            self.assertEqual(db_calls[-1][0], "get_database_view")
            self.assertEqual(
                sdk.query(db, "gemm", m=16, n=64, k=32, quant="bfloat16")["latency_ms"],
                0.2,
            )
            sdk.query(
                db,
                "context_attention",
                b=4,
                s=1024,
                prefix=256,
                n=32,
                n_kv=4,
                head_size=128,
                quant="bfloat16",
                imbalance_correction_scale=1.25,
            )
            self.assertEqual(
                (calls[-1]["runtime"]["is_context"], calls[-1]["runtime"]["prefix"]),
                (True, 256),
            )
            with self.assertRaises(NotImplementedError):
                sdk.query(db, "unknown_op", quant="bfloat16")

            pricer = LiveAICPricer.from_system("h200_sxm", backend_version="0.5.14")
            ad, cfg, _ = _sim(
                "direct", 16, 4096, 2, 2, 2, "fa3", {**_QWEN, "torch_dtype": "bfloat16"}
            )
            doc = pricer.build_cost_document(cfg, ad)
            self.assertGreater(simulate(doc, adapter=ad)["step_ms"], 0.0)
            m0 = pricer.cache_misses
            pricer.build_cost_document(cfg, ad)
            self.assertTrue(pricer.cache_misses == m0 and pricer.cache_hits > 0)

            gad, gcfg, _ = _sim("direct", 16, 4096, 2, 2, 2, "trtllm_dsa", _GLM)
            with self.assertRaisesRegex(ValueError, "whole-attention family"):
                pricer.build_cost_document(gcfg, gad)

        fb_mods, _, fb_db = _fake_aic(with_view=False, latency_ms=0.0)
        with mock.patch.dict(sys.modules, fb_mods):
            sdk = AICSDK("aisimulate")
            db = sdk.database(
                "h200_sxm",
                "sglang",
                "0.5.14",
                systems_paths=["/tmp"],
                database_mode="SILICON",
            )
            self.assertEqual(fb_db[-1][0], "get_database")
            with self.assertRaisesRegex(ValueError, "invalid latency"):
                sdk.query(db, "gemm", m=4, n=8, k=8, quant="bfloat16")

    def test_predictor_homogeneous_parity_and_dynamic_serving_lifecycle(self):
        ov = {"fa3_decode": 80000.0, "routed_experts_local_combine": 50000.0}
        cb = lambda k, s: {
            "shape": s,
            "duration_ns": ov.get(k, 12000.0),
            "basis": "formula",
            "equation": "chk",
            "source": "chk",
        }
        pred = AFDTimePredictor(
            self._model(), afd_config=self._afd_cfg(), cost_provider=cb
        )
        self.assertIsInstance(pred, InferTimePredictor)
        dur = pred.predict_step(
            (_batch([(f"r{i}", 1, 4) for i in range(16)], "decode"),)
        )
        ad, cfg, mp = _sim(
            "direct", 16, 5, 2, 2, 2, "fa3", {**_QWEN, "torch_dtype": "bfloat16"}
        )
        ref = simulate(
            _formula_doc(template(cfg, mp), ns=12000.0, overrides=ov), adapter=ad
        )
        sm = pred.last_step_summary()
        self.assertEqual(
            (round(dur * 1e9), sm["execution_mode"], sm["critical_path"]),
            (ref["control_completion_ns"], "homogeneous_decode", ref["critical_path"]),
        )
        self.assertEqual(
            len(pred.completion_offsets([f"r{i}" for i in range(16)], dur)), 16
        )

        def lat(op, rt):
            if op["op_type"] == "GenerationAttention":
                return 0.05 + 0.0001 * rt["batch_size"] * rt["s"]
            if op["op_type"] == "ContextAttention":
                return 0.1 + 0.0002 * rt["batch_size"] * rt["s"] * rt.get(
                    "imbalance_correction_scale", 1.0
                )
            return 0.02 + 0.0005 * (rt.get("x") or 1)

        mods, calls, _ = _fake_aic(with_view=True, latency_fn=lat)
        with mock.patch.dict(sys.modules, mods):
            pricer = LiveAICPricer.from_system("h200_sxm", backend_version="0.5.14")
            dp = AFDTimePredictor(
                self._model(),
                afd_config=self._afd_cfg(),
                pricer=pricer,
                write_events=True,
            )
            d1 = dp.predict_step(
                (_batch([("p0", 64, 0), ("p1", 128, 32), ("p2", 32, 0)], "prefill"),)
            )
            self.assertEqual(dp.last_step_summary()["total_tokens"], 224)
            self.assertTrue(
                any(c["ops_json"][0]["op_type"] == "ContextAttention" for c in calls)
            )
            dp.completion_offsets(["p0", "p1", "p2"], d1)

            mix = _batch(
                [("p3", 96, 16), ("p0", 1, 64), ("p1", 1, 160), ("p2", 1, 32)],
                "mixed",
                1,
            )
            dp.completion_offsets(["p3", "p0", "p1", "p2"], dp.predict_step((mix,)))
            short_d = dp.predict_step(
                (
                    _batch(
                        [("p0", 1, 64), ("p1", 1, 64), ("p2", 1, 64), ("p3", 1, 64)],
                        "decode",
                    ),
                )
            )
            self.assertEqual(
                dp.last_step_summary()["execution_mode"], "homogeneous_decode"
            )
            long_d = dp.predict_step(
                (
                    _batch(
                        [("p0", 1, 64), ("p1", 1, 8192), ("p2", 1, 64), ("p3", 1, 64)],
                        "decode",
                    ),
                )
            )
            self.assertGreater(long_d, short_d)
            self.assertEqual(
                dp.last_step_summary()["execution_mode"], "dynamic_request_aware"
            )
            pinned = {k: dp._placements[k] for k in ("p0", "p2")}
            dp.predict_step((_batch([("p0", 1, 65), ("p2", 1, 65)], "decode"),))
            self.assertEqual({k: dp._placements[k] for k in ("p0", "p2")}, pinned)
            self.assertGreater(pricer.cache_hits, 0)

    def test_config_manager_top_level_afd_and_guards(self):
        model = self._model()
        example = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "sim_configs"
            / "aisimulate_afd_silicon.json"
        )
        raw = json.loads(example.read_text(encoding="utf-8"))
        raw["predictor"]["fixture_duration_ns"] = 10000
        raw["afd"] = {
            "ffn_backend": "fixed",
            "attention_lanes": 4,
            "lanes": 2,
            "stages": 2,
            "attention_backend": "fa3",
        }
        ConfigManager._raw_config = raw
        try:
            pred = ConfigManager.get_inference_time_predictor(model, None, None)
            self.assertIsInstance(pred, AFDTimePredictor)
            dur = pred.predict_step(
                (_batch([(f"r{i}", 1, 10 + i * 5) for i in range(5)], "decode"),)
            )
            pred.completion_offsets([f"r{i}" for i in range(5)], dur)

            ConfigManager._raw_config = {
                "predictor": {"name": "replay"},
                "afd": raw["afd"],
            }
            with self.assertRaisesRegex(ValueError, "predictor.name='aisimulate'"):
                ConfigManager.get_inference_time_predictor(model, None, None)
        finally:
            ConfigManager.reset_config_cache()

        cfg = self._afd_cfg()
        for attr in ("pp_size", "dp_size", "attn_dp_size", "cp_size", "dcp_size"):
            with self.assertRaisesRegex(ValueError, "UNSUPPORTED_PARALLEL"):
                AFDTimePredictor(
                    model,
                    config=types.SimpleNamespace(**{attr: 2}),
                    afd_config=cfg,
                    fixture_duration_ns=1e4,
                )
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED_PARALLEL"):
            AFDTimePredictor(
                model,
                afd_config=cfg,
                fixture_duration_ns=1e4,
                disaggregation_mode="prefill",
            )
        with self.assertRaisesRegex(ValueError, "AFD_REQUEST_MODEL_PROFILE_MISMATCH"):
            AFDTimePredictor(
                types.SimpleNamespace(hf_config=_GLM),
                afd_config=raw["afd"],
                fixture_duration_ns=1e4,
            )
        self.assertGreater(
            ctx_attn_flops_ratio([ScheduleRequest(10, 0), ScheduleRequest(100, 0)]), 1.0
        )
