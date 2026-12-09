"""Boot-time PP layer split from per-GPU speed: the search, its constraints, the
cost model, the gathered decision and the switch."""

import itertools
import os
import random
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.distributed import pp_partition_auto as ppa
from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

EXAMPLE = os.path.join(
    os.path.dirname(__file__), "pp_partition_cost_model_example.json"
)
UNIFORM = ppa.PPPartitionCostModel()
# A hybrid layout: one full-attention layer in every four, the rest linear attention.
HYBRID = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(48)]
LINEAR_LAYERS = [i for i in range(48) if i % 4 != 3]
HYBRID_COST = ppa.PPPartitionCostModel(
    layer_cost={"full_attention": 2.6, "linear_attention": 1.0},
    first_stage_cost=0.5,
    last_stage_cost=1.5,
)


def _costs(search, part, speed):
    starts = [sum(part[:s]) for s in range(len(part))]
    return [search.cost(s, starts[s], n) * speed[s] for s, n in enumerate(part)]


def _splits(num_layers, pp_size):
    for cuts in itertools.combinations(range(1, num_layers), pp_size - 1):
        bounds = (0,) + cuts + (num_layers,)
        yield tuple(b - a for a, b in zip(bounds, bounds[1:]))


def _example():
    with open(EXAMPLE, "rb") as f:
        return ppa.PPPartitionCostModel.from_json(f.read(), HYBRID)


class TestBestPartition(CustomTestCase):
    def test_uniform_layers_and_gpus_keep_the_default_split(self):
        """With nothing to balance, turning the search on changes no layer range."""
        for num_layers, pp_size in ((93, 8), (10, 4), (61, 4), (32, 8)):
            part, _ = ppa.best_partition(
                ["layer"] * num_layers, speed=[1.0] * pp_size, m=UNIFORM
            )
            ranges = [get_pp_indices(num_layers, s, pp_size) for s in range(pp_size)]
            self.assertEqual(part, tuple(end - start for start, end in ranges))

    def test_matches_exhaustive_search(self):
        """The least slowest stage, then the least sum of squares, then the smallest
        split; checked against every split of small hybrid models."""
        rng = random.Random(0)
        for _ in range(20):
            num_layers, pp_size = rng.randint(8, 14), rng.randint(2, 4)
            kinds = [
                rng.choice(("full_attention", "linear_attention"))
                for _ in range(num_layers)
            ]
            speed = [round(rng.uniform(0.9, 1.1), 3) for _ in range(pp_size)]
            search = ppa._Search(
                kinds, m=HYBRID_COST, pp_size=pp_size, memory=None, proxy_tokens=0
            )
            feasible = [
                p
                for p in _splits(num_layers, pp_size)
                if all(search.feasible(s, sum(p[:s]), n, 0.0) for s, n in enumerate(p))
            ]
            if not feasible:
                with self.assertRaises(RuntimeError):
                    ppa.best_partition(kinds, speed=speed, m=HYBRID_COST)
                continue

            def key(p):
                costs = [round(c, 6) for c in _costs(search, p, speed)]
                return (max(costs), round(sum(c * c for c in costs), 6), p)

            expected = min(feasible, key=key)
            part, value = ppa.best_partition(kinds, speed=speed, m=HYBRID_COST)
            self.assertEqual(part, expected)
            self.assertAlmostEqual(value, key(expected)[0], places=5)

    def test_a_slow_gpu_gets_less_work_and_every_stage_keeps_every_layer_kind(self):
        speed = [1.0, 1.0, 1.08, 1.0]
        part, value = ppa.best_partition(HYBRID, speed=speed, m=HYBRID_COST)
        search = ppa._Search(
            HYBRID, m=HYBRID_COST, pp_size=4, memory=None, proxy_tokens=0
        )
        reference = ppa.default_partition(48, 4)
        self.assertLess(value, max(_costs(search, reference, speed)))
        self.assertLess(part[2], max(part[0], part[1], part[3]))
        start = 0
        for n in part:
            self.assertEqual(
                set(HYBRID[start : start + n]), {"full_attention", "linear_attention"}
            )
            start += n

    def test_only_kinds_present_on_every_default_stage_are_required(self):
        full = {3, 7, 11, 15, 19, 23, 26}
        kinds = [
            "full_attention" if i in full else "linear_attention" for i in range(27)
        ]
        reference = ppa.default_partition(27, 8)
        self.assertEqual(reference, (3, 3, 3, 3, 3, 4, 4, 4))
        part, _ = ppa.best_partition(kinds, speed=[1.0] * 8, m=UNIFORM)
        self.assertEqual(part, reference)
        search = ppa._Search(kinds, m=UNIFORM, pp_size=8, memory=None, proxy_tokens=0)
        self.assertTrue(search.feasible(0, 0, 3, kv_floor_tokens=0.0))
        self.assertFalse(search.feasible(0, 3, 1, kv_floor_tokens=0.0))
        part, _ = ppa.best_partition(kinds, speed=[0.8] + [1.0] * 7, m=UNIFORM)
        starts = [sum(part[:s]) for s in range(8)]
        self.assertTrue(
            all(
                "linear_attention" in kinds[start : start + n]
                for start, n in zip(starts, part)
            )
        )


class TestMemoryBounds(CustomTestCase):
    """Each bound binds: without it the search picks a split that breaks it."""

    def test_every_stage_keeps_the_kv_floor(self):
        """KV token capacity is the stage minimum; the split may not lower it."""
        m = _example()
        memory = ppa.StageMemory(static_bytes=(80e9,) * 4, free_bytes=(20e9,) * 4)
        search = ppa._Search(
            HYBRID,
            m=m,
            pp_size=4,
            memory=memory,
            proxy_tokens=0,
            linear_layers=LINEAR_LAYERS,
        )
        # The last stage holds the LM head and runs on the fastest GPU.
        speed = [1.1, 1.0, 1.0, 0.85]
        free, free_value = ppa.best_partition(HYBRID, speed=speed, m=m)
        floor = search.min_kv_capacity(ppa.default_partition(48, 4))
        self.assertLess(search.min_kv_capacity(free), floor)

        part, value = ppa.best_partition(
            HYBRID,
            speed=speed,
            m=m,
            memory=memory,
            kv_floor_tokens=floor,
            linear_layers=LINEAR_LAYERS,
        )
        self.assertGreaterEqual(search.min_kv_capacity(part), floor)
        self.assertGreater(value, free_value)

    def test_linear_state_is_charged_at_the_largest_stage_on_every_rank(self):
        # Compare the search objective without the default-retention margin.
        m = msgspec.structs.replace(_example(), min_gain=0.0)
        speed = [1.0, 0.9, 1.1, 1.0]

        def capacity(part):
            stages = [
                HYBRID[sum(part[:s]) : sum(part[: s + 1])] for s in range(len(part))
            ]
            # Match main's fixed --max-mamba-cache-size pool: even a stage with
            # fewer linear layers pays for the largest stage's state.
            state = max(k.count("linear_attention") for k in stages) * 1e9
            return min(
                (80e9 - len(k) * 4e9 - state - (6e9 if s == 3 else 0))
                / (k.count("full_attention") * 20000)
                for s, k in enumerate(stages)
            )

        floor = capacity(ppa.default_partition(48, 4))
        self.assertAlmostEqual(floor, 283333.3333333333)
        # Previously selected: its last stage falls 5.9% below the floor.
        self.assertAlmostEqual(capacity((13, 13, 10, 12)), 266666.6666666667)
        part, report = ppa.resolve(
            kinds=HYBRID,
            linear_layers=LINEAR_LAYERS,
            pp_rank=0,
            pp_size=4,
            all_gather=lambda row: [_row(s, f) for s, f in enumerate(speed)],
            measure=lambda: (1.0, 0),
            pre_model_load_bytes=100e9,
            mem_fraction_static=0.8,
            m=m,
            proxy_tokens=0,
        )
        self.assertGreaterEqual(capacity(part), floor)
        self.assertEqual(report["kv_floor_tokens"], int(floor))
        self.assertEqual(report["kv_tokens_min"], int(capacity(part)))

        # Check the objective across different linear-layer caps, including ties.
        search = ppa._Search(HYBRID, m=m, pp_size=4, memory=None, proxy_tokens=0)

        def key(p):
            costs = [round(c, 6) for c in _costs(search, p, speed)]
            return max(costs), round(sum(c * c for c in costs), 6), p

        feasible = [
            p
            for p in _splits(48, 4)
            if all(
                set(HYBRID[sum(p[:s]) : sum(p[: s + 1])]) == set(HYBRID)
                for s in range(4)
            )
            and capacity(p) >= floor
        ]
        self.assertEqual(part, min(feasible, key=key))

    def test_activation_headroom_bounds_the_stage_that_sends_the_largest_proxy(self):
        """A stage's activations grow with its end layer here; its headroom outside
        the static pools must stay non-negative."""
        m = msgspec.structs.replace(
            _example(), kv_bytes_per_token={}, layer_cost={}, last_stage_cost=0.0
        )
        tokens = 8192
        memory = ppa.StageMemory(static_bytes=(80e9,) * 4, free_bytes=(1.35e9,) * 4)
        search = ppa._Search(HYBRID, m=m, pp_size=4, memory=memory, proxy_tokens=tokens)
        starts = [0, 12, 24, 36]
        self.assertLess(min(search.headroom(s, starts[s], 12) for s in range(4)), 0)

        part, _ = ppa.best_partition(
            HYBRID,
            speed=[1.0] * 4,
            m=m,
            memory=memory,
            kv_floor_tokens=0.0,
            proxy_tokens=tokens,
        )
        starts = [sum(part[:s]) for s in range(4)]
        self.assertTrue(
            all(search.headroom(s, starts[s], n) >= 0 for s, n in enumerate(part))
        )

        tight = ppa.StageMemory(static_bytes=(80e9,) * 4, free_bytes=(1e9,) * 4)
        with self.assertRaises(RuntimeError):
            ppa.best_partition(
                HYBRID,
                speed=[1.0] * 4,
                m=m,
                memory=tight,
                kv_floor_tokens=0.0,
                proxy_tokens=tokens,
            )


class TestHybridStateLayers(CustomTestCase):
    def _check_pool(self, full_layers, state_layers, expected_kinds):
        config = SimpleNamespace(num_hidden_layers=12, is_hybrid_swa=False)
        hybrid = SimpleNamespace(
            full_attention_layer_ids=full_layers,
            mamba2_cache_params=SimpleNamespace(layers=state_layers),
        )
        with patch(
            "sglang.srt.configs.hybrid_arch.mambaish_config", return_value=hybrid
        ):
            kinds, linear_layers = ppa.layer_layout(config)
        self.assertEqual(kinds, expected_kinds)
        self.assertEqual(list(linear_layers), state_layers)
        memory = ppa.StageMemory(static_bytes=(100.0,) * 2, free_bytes=(25.0,) * 2)
        speed = [0.9, 1.1]

        def capacity(part):
            starts = [0, part[0]]
            # Main's fixed state pool uses the largest stage's count of actual
            # state layers. MLP/MoE layers do not allocate any of that pool.
            max_state = max(
                sum(start <= i < start + n for i in state_layers)
                for start, n in zip(starts, part)
            )
            return min(
                (100.0 - 2.0 * n - 8.0 * max_state)
                / kinds[start : start + n].count("full_attention")
                for start, n in zip(starts, part)
                if "full_attention" in kinds[start : start + n]
            )

        for fraction in (1.0, 0.7):
            m = ppa.PPPartitionCostModel(
                layer_weight_bytes={k: 2.0 for k in kinds},
                layer_state_bytes={k: 999.0 if k == "layer" else 8.0 for k in kinds},
                kv_bytes_per_token={"full_attention": 1.0},
                kv_floor=fraction,
            )
            search = ppa._Search(
                kinds,
                m=m,
                pp_size=2,
                memory=memory,
                proxy_tokens=0,
                linear_layers=linear_layers,
            )
            self.assertEqual(search._linear[-1], len(state_layers))
            for part in _splits(12, 2):
                self.assertAlmostEqual(search.min_kv_capacity(part), capacity(part))
            part, report = ppa.resolve(
                kinds=kinds,
                linear_layers=linear_layers,
                pp_rank=0,
                pp_size=2,
                all_gather=lambda row: [_row(s, f) for s, f in enumerate(speed)],
                measure=lambda: (1.0, 0),
                pre_model_load_bytes=125.0,
                mem_fraction_static=0.8,
                m=m,
                proxy_tokens=0,
            )
            floor = fraction * capacity((6, 6))
            self.assertEqual(report["kv_floor_tokens"], int(floor))
            self.assertEqual(report["kv_tokens_min"], int(capacity(part)))
            required = set(kinds[:6]) & set(kinds[6:])
            feasible = [
                p
                for p in _splits(12, 2)
                if all(
                    required <= set(stage) for stage in (kinds[: p[0]], kinds[p[0] :])
                )
                and capacity(p) >= floor
            ]

            def key(p):
                costs = [round(c, 6) for c in _costs(search, p, speed)]
                return max(costs), round(sum(c * c for c in costs), 6), p

            self.assertEqual(part, min(feasible, key=key))

    def test_nemotron_mlp_and_moe_layers_have_no_state(self):
        # NemotronH pattern M-*E: Mamba, MLP, attention, MoE.
        self._check_pool(
            [2, 6, 10],
            [0, 4, 8],
            ["linear_attention", "layer", "full_attention", "layer"] * 3,
        )

    def test_falcon_h1_attention_layers_also_have_state(self):
        self._check_pool(list(range(12)), list(range(12)), ["full_attention"] * 12)

    def test_compressed_kv_swa_without_layer_ids_uses_one_kind(self):
        config = SimpleNamespace(
            num_hidden_layers=12, is_hybrid_swa=True, swa_attention_layer_ids=None
        )
        with patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None):
            kinds, state_layers = ppa.layer_layout(config)
        self.assertEqual(kinds, ["layer"] * 12)
        self.assertEqual(state_layers, ())


class TestCostModel(CustomTestCase):
    def test_the_example_is_valid_and_bad_input_is_rejected(self):
        self.assertEqual(_example().layer_cost["full_attention"], 2.6)
        bad = {
            "unknown field": b'{"layer_costs": {"full_attention": 2.0}}',
            "unknown layer kind": b'{"layer_cost": {"full_attn": 2.0}}',
            "negative layer cost": b'{"layer_cost": {"full_attention": -1.0}}',
            "proxy table length": b'{"proxy_bytes_per_token": [1.0, 2.0]}',
            "kv floor": b'{"kv_floor": 1.5}',
            "negative min gain": b'{"min_gain": -0.01}',
            "min gain too large": b'{"min_gain": 1.0}',
            "non-finite min gain": b'{"min_gain": 1e999}',
            "zero layer cost": b'{"layer_cost": {"full_attention": 0.0}}',
            "negative weight extra": b'{"first_stage_weight_bytes": -1.0}',
        }
        for name, data in bad.items():
            with (
                self.subTest(name),
                self.assertRaises((msgspec.ValidationError, ValueError)),
            ):
                ppa.PPPartitionCostModel.from_json(data, HYBRID)
        # A fitted negative intercept is accepted, but no split may give a stage a
        # non-positive cost, which the sum of squares would count as positive.
        m = ppa.PPPartitionCostModel.from_json(b'{"last_stage_cost": -3.5}', HYBRID)
        search = ppa._Search(HYBRID, m=m, pp_size=4, memory=None, proxy_tokens=0)
        self.assertFalse(search.feasible(3, 45, 3, 0.0))
        part, _ = ppa.best_partition(HYBRID, speed=[1.0, 1.0, 1.0, 0.5], m=m)
        starts = [sum(part[:s]) for s in range(4)]
        self.assertTrue(
            all(search.cost(s, starts[s], n) > 0 for s, n in enumerate(part))
        )


def _row(pp_rank, speed, error=""):
    return ppa._RankRow(pp_rank, speed, 0, error)


class TestResolve(CustomTestCase):
    def _resolve(self, rows, **kwargs):
        args = dict(
            kinds=HYBRID,
            linear_layers=LINEAR_LAYERS,
            pp_rank=0,
            pp_size=4,
            all_gather=lambda row: rows,
            measure=lambda: (1.0, 0),
            pre_model_load_bytes=100e9,
            mem_fraction_static=0.8,
            m=HYBRID_COST,
            proxy_tokens=8192,
        )
        args.update(kwargs)
        return ppa.resolve(**args)

    def test_small_burn_noise_keeps_the_default_61_layer_pp8_split(self):
        rng = random.Random(0)
        reference = ppa.default_partition(61, 8)
        changed_without_margin = 0
        for _ in range(20):
            speed = [1.0 + rng.gauss(0.0, 0.0007) for _ in range(8)]
            factors, _ = ppa._speed_factors(speed, 1.0)
            optimum, _ = ppa.best_partition(["layer"] * 61, speed=factors, m=UNIFORM)
            changed_without_margin += optimum != reference
            part, report = self._resolve(
                [_row(s, f) for s, f in enumerate(speed)],
                kinds=["layer"] * 61,
                linear_layers=(),
                pp_size=8,
                m=UNIFORM,
            )
            self.assertEqual(part, reference)
            self.assertTrue(report["kept_default"])
            self.assertLess(report["predicted_gain"], 0.01)
            self.assertEqual(report["split_max_cost"], report["reference_max_cost"])
        self.assertGreater(changed_without_margin, 0)

    def test_real_speed_difference_rebalances_unless_json_margin_is_higher(self):
        for data, expected in ((b"{}", (5, 3)), (b'{"min_gain": 0.05}', (4, 4))):
            with self.subTest(data=data):
                model = ppa.PPPartitionCostModel.from_json(data, ["layer"] * 8)
                part, report = self._resolve(
                    [_row(0, 1.0), _row(1, 1.3)],
                    kinds=["layer"] * 8,
                    linear_layers=(),
                    pp_size=2,
                    m=model,
                    fixed_speed=("1.0", "1.3"),
                )
                self.assertEqual(part, expected)
                self.assertEqual(report["kept_default"], expected == (4, 4))
                self.assertEqual(report["min_gain"], model.min_gain)
                self.assertAlmostEqual(report["predicted_gain"], 1 / 26, places=6)

    def test_margin_does_not_keep_a_default_split_without_headroom(self):
        model = ppa.PPPartitionCostModel(
            proxy_bytes_per_token=[0.0] * 4 + [30.0] + [0.0] * 4,
        )
        part, report = self._resolve(
            [_row(0, 1.0), _row(1, 1.0)],
            kinds=["layer"] * 8,
            linear_layers=(),
            pp_size=2,
            m=model,
            pre_model_load_bytes=100.0,
            proxy_tokens=1,
        )
        self.assertEqual(part, (3, 5))
        self.assertFalse(report["kept_default"])
        self.assertEqual(report["predicted_gain"], -0.25)
        self.assertTrue(all(value >= 0 for value in report["headroom_mib"]))

    def test_each_stage_runs_at_its_slowest_rank(self):
        # Two ranks per stage; stage 2's slow rank decides its speed.
        rows = [_row(s, 1.0) for s in range(4)] + [_row(2, 1.16)]
        rows += [_row(s, 1.0) for s in (0, 1, 3)]
        part, report = self._resolve(rows)
        expected, _ = ppa.best_partition(
            HYBRID, speed=[1.0, 1.0, 1.16, 1.0], m=HYBRID_COST
        )
        self.assertEqual(part, expected)
        self.assertGreaterEqual(report["predicted_gain"], UNIFORM.min_gain)
        self.assertEqual(report["split"], list(part))
        self.assertEqual(len(report["rank_speed"]), 8)

    def test_all_zero_kv_bytes_per_token_sets_no_kv_floor(self):
        """A KV table whose values are all 0 (pure Mamba) holds no KV, so it sets no
        floor and the split still resolves."""
        speed = [1.0, 1.0, 1.16, 1.0]
        expected, _ = ppa.best_partition(HYBRID, speed=speed, m=HYBRID_COST)
        for kv in (
            {"linear_attention": 0.0},
            {"full_attention": 0.0, "linear_attention": 0.0},
        ):
            with self.subTest(kv=kv):
                m = msgspec.structs.replace(
                    HYBRID_COST,
                    kv_bytes_per_token=kv,
                    layer_state_bytes={"linear_attention": 1e9},
                )
                part, report = self._resolve(
                    [_row(s, f) for s, f in enumerate(speed)], m=m
                )
                self.assertEqual(part, expected)
                self.assertFalse(report["kept_default"])
                self.assertNotIn("kv_floor_tokens", report)

    def test_one_rank_failing_fails_every_rank_with_its_error(self):
        """A failure before the gather (burn OOM, bad factors) must not leave the
        other ranks waiting: the failing rank still joins and all ranks raise."""

        def measure():
            raise torch.OutOfMemoryError("burn buffers")

        def gather(row):
            self.assertIn("burn buffers", row.error)
            return [row] + [_row(s, 1.0) for s in (1, 2, 3)]

        with self.assertRaisesRegex(RuntimeError, "rank 0: .*burn buffers"):
            self._resolve(None, all_gather=gather, measure=measure)
        rows = [_row(s, 1.0) for s in (1, 2, 3)] + [_row(0, 0.0, "boom")]
        with self.assertRaisesRegex(RuntimeError, "rank 3: boom"):
            self._resolve(rows)
        for speed, message in (
            (("1.0", "2.0"), "needs 4 positive factors"),
            (("1.0", "x", "1.0", "1.0"), "could not convert string to float"),
        ):
            with self.assertRaisesRegex(RuntimeError, f"rank 0: .*{message}"):
                self._resolve(None, all_gather=lambda row: [row], fixed_speed=speed)

    def test_an_outlier_is_clamped_against_the_healthy_stages(self):
        """Factors are taken against the median stage, so a disturbed GPU neither
        shifts the healthy stages nor loosens its own bound."""
        rows = [_row(0, 1.6)] + [_row(s, 1.0) for s in (1, 2, 3)]
        part, report = self._resolve(rows)
        self.assertEqual(report["clamped_stages"], [0])
        self.assertEqual(report["factors"], [ppa._FACTOR_BOUNDS[1], 1.0, 1.0, 1.0])
        expected, _ = ppa.best_partition(
            HYBRID, speed=[ppa._FACTOR_BOUNDS[1], 1.0, 1.0, 1.0], m=HYBRID_COST
        )
        self.assertEqual(part, expected)


class TestMaybeApply(CustomTestCase):
    """The switch, the conflict with a fixed split, and the result reaching
    get_pp_indices, with a fake two-rank world on this process."""

    CONFIG = SimpleNamespace(num_hidden_layers=8, is_hybrid_swa=False, hidden_size=8)

    def _run(
        self,
        speed,
        cost_model="",
        pre_model_load_memory=80.0,
        model_path=None,
        use_mla_backend=False,
        **server_args_fields,
    ):
        hybrid = SimpleNamespace(
            full_attention_layer_ids=[3, 7],
            mamba2_cache_params=SimpleNamespace(layers=[0, 1, 2, 4, 5, 6]),
        )

        def all_gather_object(out, obj, group=None):
            out[0] = obj
            if isinstance(obj, ppa._RankRow):
                out[1] = msgspec.structs.replace(obj, pp_rank=1, speed=1.3)
            else:
                out[1] = (None, "")

        with ExitStack() as stack:
            stack.enter_context(
                published_topology(role="scheduler", pp_size=2, **server_args_fields)
            )
            if model_path is not None:
                stack.enter_context(get_model().override(model_path=model_path))
            for env, value in (
                (envs.SGLANG_ENABLE_PP_PARTITION_AUTO, True),
                (envs.SGLANG_PP_PARTITION_AUTO_SPEED, speed),
                (envs.SGLANG_PP_PARTITION_AUTO_COST_MODEL, cost_model),
            ):
                stack.enter_context(env.override(value))
            for target, value in (
                ("sglang.srt.configs.hybrid_arch.mambaish_config", hybrid),
                (
                    "sglang.srt.distributed.parallel_state.get_world_group",
                    SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=None),
                ),
                ("torch.cuda.is_available", True),
            ):
                stack.enter_context(patch(target, return_value=value))
            stack.enter_context(
                patch("torch.distributed.all_gather_object", all_gather_object)
            )
            ppa.maybe_apply(
                model_config=self.CONFIG,
                is_draft_worker=False,
                use_mla_backend=use_mla_backend,
                mem_fraction_static=0.8,
                pre_model_load_memory=pre_model_load_memory,
            )
            return envs.SGLANG_PP_LAYER_PARTITION.get(), get_pp_indices(8, 0, 2)

    def test_the_split_reaches_get_pp_indices(self):
        with envs.SGLANG_PP_LAYER_PARTITION.override(None):
            # Stage 1 is 30% slower: it gives up one layer and keeps both kinds.
            self.assertEqual(self._run("1.0,1.3"), ("5,3", (0, 5)))
        self.assertNotEqual(envs.SGLANG_PP_LAYER_PARTITION.get(), "5,3")

    def test_failures_and_conflicts_raise_on_every_rank(self):
        with envs.SGLANG_PP_LAYER_PARTITION.override("4,4"):
            with self.assertRaisesRegex(RuntimeError, "mutually exclusive"):
                self._run("1.0,1.3")
        with envs.SGLANG_PP_LAYER_PARTITION.override(None):
            with self.assertRaisesRegex(RuntimeError, "needs 2 positive factors"):
                self._run("1.0")
            with self.assertRaisesRegex(RuntimeError, "rank 0: .*No such file"):
                self._run("1.0,1.3", cost_model="/nonexistent/cost.json")

    def test_off_runs_no_collective(self):
        with (
            envs.SGLANG_ENABLE_PP_PARTITION_AUTO.override(False),
            envs.SGLANG_PP_LAYER_PARTITION.override(None),
            published_topology(role="scheduler", pp_size=2),
            patch(
                "sglang.srt.distributed.parallel_state.get_world_group",
                side_effect=AssertionError("no collective when off"),
            ),
        ):
            ppa.maybe_apply(
                model_config=self.CONFIG,
                is_draft_worker=False,
                use_mla_backend=False,
                mem_fraction_static=0.8,
                pre_model_load_memory=80.0,
            )
            self.assertIsNone(envs.SGLANG_PP_LAYER_PARTITION.get())

    def test_weight_cache_is_rejected_before_measuring(self):
        for mode in ("daemon", "client"):
            with (
                self.subTest(mode=mode),
                envs.SGLANG_PP_LAYER_PARTITION.override(None),
                patch.object(ppa, "resolve") as resolve,
                self.assertRaisesRegex(
                    RuntimeError, "rank 0: .*weight-cache-mode.*default split"
                ),
            ):
                self._run("1.0,1.3", weight_cache_mode=mode)
            resolve.assert_not_called()

    def test_rank_sharded_loaders_are_rejected_before_measuring(self):
        for load_format, model_path in (
            ("sharded_state", None),
            ("remote", "redis://localhost:6379/model"),
        ):
            with (
                self.subTest(load_format=load_format, model_path=model_path),
                envs.SGLANG_PP_LAYER_PARTITION.override(None),
                patch.object(ppa, "resolve") as resolve,
                self.assertRaisesRegex(
                    RuntimeError, "rank 0: .*load-format.*pp_rank.*layer names"
                ),
            ):
                self._run(
                    "1.0,1.3",
                    load_format=load_format,
                    model_path=model_path,
                )
            resolve.assert_not_called()

    def test_remote_filesystem_loaders_are_allowed(self):
        for url in (
            "s3://bucket/model",
            "az://container/model",
            "https://account.blob.core.windows.net/container/model",
        ):
            with self.subTest(url=url), envs.SGLANG_PP_LAYER_PARTITION.override(None):
                self.assertEqual(
                    self._run(
                        "1.0,1.3",
                        load_format="remote",
                        model_path=url,
                    ),
                    ("5,3", (0, 5)),
                )

    def test_pp_decode_is_rejected_before_measuring(self):
        for use_mla_backend in (False, True):
            with (
                self.subTest(use_mla_backend=use_mla_backend),
                envs.SGLANG_PP_LAYER_PARTITION.override(None),
                patch.object(ppa, "resolve") as resolve,
                self.assertRaisesRegex(
                    RuntimeError,
                    "rank 0: .*disaggregation-mode decode.*same layer range",
                ),
            ):
                self._run(
                    "1.0,1.3",
                    disaggregation_mode="decode",
                    use_mla_backend=use_mla_backend,
                )
            resolve.assert_not_called()

    def test_non_pp_decode_skips_auto(self):
        with (
            envs.SGLANG_ENABLE_PP_PARTITION_AUTO.override(True),
            envs.SGLANG_PP_LAYER_PARTITION.override(None),
            published_topology(
                role="scheduler", pp_size=1, disaggregation_mode="decode"
            ),
            patch(
                "sglang.srt.distributed.parallel_state.get_world_group",
                side_effect=AssertionError("no collective for non-PP decode"),
            ),
        ):
            ppa.maybe_apply(
                model_config=self.CONFIG,
                is_draft_worker=False,
                use_mla_backend=False,
                mem_fraction_static=0.8,
                pre_model_load_memory=80.0,
            )
            self.assertIsNone(envs.SGLANG_PP_LAYER_PARTITION.get())

    def test_pd_mha_prefill_is_rejected_before_measuring(self):
        with (
            envs.SGLANG_PP_LAYER_PARTITION.override(None),
            patch.object(ppa, "resolve") as resolve,
            self.assertRaisesRegex(
                RuntimeError,
                "rank 0: .*disaggregation-mode prefill.*MHA.*"
                "get_mha_kv_ptrs_with_pp.*explicit SGLANG_PP_LAYER_PARTITION",
            ),
        ):
            self._run("1.0,1.3", disaggregation_mode="prefill", use_mla_backend=False)
        resolve.assert_not_called()

    def test_pd_mla_prefill_is_allowed_and_warns_about_the_decode_split(self):
        with (
            envs.SGLANG_PP_LAYER_PARTITION.override(None),
            self.assertLogs(ppa.logger, level="WARNING") as logs,
        ):
            self.assertEqual(
                self._run(
                    "1.0,1.3", disaggregation_mode="prefill", use_mla_backend=True
                ),
                ("5,3", (0, 5)),
            )
        self.assertEqual(len(logs.output), 1)
        self.assertIn("decode not to use PP at the same pp_size (2)", logs.output[0])
        self.assertIn("explicit SGLANG_PP_LAYER_PARTITION", logs.output[0])
        self.assertIn("cannot verify the decode split", logs.output[0])

    def test_hicache_storage_requires_layer_aware_keys_before_measuring(self):
        with (
            envs.SGLANG_PP_LAYER_PARTITION.override(None),
            patch.object(ppa, "resolve") as resolve,
            self.assertRaisesRegex(
                RuntimeError,
                "rank 0: .*hicache-storage-key-scheme unified.*wrong layers",
            ),
        ):
            self._run("1.0,1.3", hicache_storage_backend="file")
        resolve.assert_not_called()
        for backend, scheme in (("file", "unified"), (None, "rank-suffix")):
            with (
                self.subTest(backend=backend, scheme=scheme),
                envs.SGLANG_PP_LAYER_PARTITION.override(None),
            ):
                self.assertEqual(
                    self._run(
                        "1.0,1.3",
                        hicache_storage_backend=backend,
                        hicache_storage_key_scheme=scheme,
                    ),
                    ("5,3", (0, 5)),
                )

    def test_proxy_tokens_use_the_prefill_limit_and_keep_headroom_binding(self):
        m = ppa.PPPartitionCostModel(proxy_bytes_per_token=[0.0] + [1e6] * 7 + [0.0])
        with (
            tempfile.NamedTemporaryFile() as f,
            envs.SGLANG_PP_LAYER_PARTITION.override(None),
        ):
            f.write(msgspec.json.encode(m))
            f.flush()
            for chunked, maximum in ((8192, 16384), (-1, 8192)):
                with (
                    self.subTest(chunked=chunked),
                    self.assertRaisesRegex(RuntimeError, "the activation headroom"),
                ):
                    self._run(
                        "1.0,1.3",
                        cost_model=f.name,
                        pre_model_load_memory=5.0,
                        chunked_prefill_size=chunked,
                        max_prefill_tokens=maximum,
                    )
            for chunked, maximum in ((1, 8192), (-1, 1)):
                with (
                    self.subTest(chunked=chunked, maximum=maximum),
                    envs.SGLANG_PP_LAYER_PARTITION.override(None),
                ):
                    self.assertEqual(
                        self._run(
                            "1.0,1.3",
                            cost_model=f.name,
                            pre_model_load_memory=5.0,
                            chunked_prefill_size=chunked,
                            max_prefill_tokens=maximum,
                        ),
                        ("5,3", (0, 5)),
                    )
            # An explicit cost-model token count takes precedence over both limits.
            f.seek(0)
            f.truncate()
            f.write(msgspec.json.encode(msgspec.structs.replace(m, proxy_tokens=1)))
            f.flush()
            self.assertEqual(
                self._run(
                    "1.0,1.3",
                    cost_model=f.name,
                    pre_model_load_memory=5.0,
                    chunked_prefill_size=-1,
                    max_prefill_tokens=0,
                ),
                ("5,3", (0, 5)),
            )

    def test_proxy_tokens_follow_the_runtime_prefill_buffer_ceiling(self):
        m = ppa.PPPartitionCostModel(proxy_bytes_per_token=[0.0] * 9)
        with tempfile.NamedTemporaryFile() as f:
            f.write(msgspec.json.encode(m))
            f.flush()
            for dynamic, chunked, maximum, expected in (
                (True, 8192, 16384, 16384),
                (True, 8192, 4096, 10240),
                (False, 8192, 16384, 8192),
                (True, -1, 4096, 4096),
                (False, -1, 4096, 4096),
            ):
                with (
                    self.subTest(dynamic=dynamic, chunked=chunked, maximum=maximum),
                    envs.SGLANG_PP_LAYER_PARTITION.override(None),
                    patch.object(ppa, "resolve", return_value=((4, 4), {})) as resolve,
                ):
                    self._run(
                        "1.0,1.3",
                        cost_model=f.name,
                        enable_dynamic_chunking=dynamic,
                        chunked_prefill_size=chunked,
                        max_prefill_tokens=maximum,
                    )
                    self.assertEqual(resolve.call_args.kwargs["proxy_tokens"], expected)

    def test_proxy_model_without_a_positive_token_count_fails_before_measuring(self):
        m = ppa.PPPartitionCostModel(proxy_bytes_per_token=[0.0] * 9)
        with (
            tempfile.NamedTemporaryFile() as f,
            envs.SGLANG_PP_LAYER_PARTITION.override(None),
        ):
            f.write(msgspec.json.encode(m))
            f.flush()
            for maximum in (0, -1):
                with (
                    self.subTest(max_prefill_tokens=maximum),
                    patch.object(ppa, "resolve") as resolve,
                    self.assertRaisesRegex(
                        RuntimeError, "proxy_bytes_per_token requires positive"
                    ),
                ):
                    self._run(
                        "1.0,1.3",
                        cost_model=f.name,
                        chunked_prefill_size=-1,
                        max_prefill_tokens=maximum,
                    )
                resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
