"""Unit tests for LoRAMemoryPool's MoE expert-parallel (EP) handling.

Covers the behaviour whose failure would be silent: deterministic slot/LRU
state across ranks, in-place slot clearing, global->local expert-id remapping
of routed weights, replicated shared-expert loads, and the expert-id
convention shared with `StandardDispatcher`. Per-rank buffer-shape layouts
live in `test_mem_pool_layouts.py` (weekly).

`LoRAMemoryPool` is instantiated via `__new__` with only the fields the code
under test reads, so the tests stay hermetic (CPU-only, no distributed groups).

Usage:
    python3 test/registered/unit/lora/test_mem_pool_ep_unit.py
"""

from sglang.test.ci.ci_register import register_cpu_ci

# CPU-only unit test; no CUDA/distributed dependencies.
register_cpu_ci(est_time=1, suite="base-a-test-cpu")

import types
import unittest
import unittest.mock as mock

import torch

# Loaded before the patch.dict stub below, which unloads every module first
# imported inside it while their torch op registrations stay.
import sglang.srt.lora.utils  # noqa: F401
from sglang.srt.lora.eviction_policy import get_eviction_policy


class _FakeBaseLayerWithLoRA:
    pass


class _FakeFusedMoEWithLoRA(_FakeBaseLayerWithLoRA):
    pass


_LORA_LAYERS_STUB = types.ModuleType("sglang.srt.lora.layers")
_LORA_LAYERS_STUB.BaseLayerWithLoRA = _FakeBaseLayerWithLoRA
_LORA_LAYERS_STUB.FusedMoEWithLoRA = _FakeFusedMoEWithLoRA
_LORA_LAYERS_STUB.unwrap_lora_layer = lambda module: (
    module.base_layer if isinstance(module, _FakeBaseLayerWithLoRA) else module
)
_LORA_ADAPTER_STUB = types.ModuleType("sglang.srt.lora.lora")
_LORA_ADAPTER_STUB.LoRAAdapter = object
with mock.patch.dict(
    "sys.modules",
    {
        "sglang.srt.lora.layers": _LORA_LAYERS_STUB,
        "sglang.srt.lora.lora": _LORA_ADAPTER_STUB,
    },
):
    from sglang.srt.lora.mem_pool import (
        EMPTY_SLOT,
        LoRAMemoryPool,
    )


class _IdentityMoeSlices:
    def slice_moe_lora_a_weights(self, weights, _rank, _target):
        return weights

    def slice_moe_lora_b_weights(self, weights, _rank, _target):
        return weights


class _FakeSharedMoeLayer(_IdentityMoeSlices):
    is_shared_fused_moe = True

    def __init__(self, tp_rank: int = 0):
        self.moe_tp_rank = tp_rank


class _FakeRoutedMoeLayer(_FakeFusedMoEWithLoRA, _IdentityMoeSlices):
    def __init__(self, tp_rank: int = 0):
        object.__setattr__(
            self,
            "base_layer",
            types.SimpleNamespace(
                moe_tp_rank=tp_rank,
                is_shared_fused_moe=False,
            ),
        )

    def slice_moe_lora_a_weights(self, weights, _rank, _target):
        return weights

    def slice_moe_lora_b_weights(self, weights, _rank, _target):
        return weights


class _FakeDenseLayer:
    def slice_lora_a_weights(self, weights):
        return weights

    def slice_lora_b_weights(self, weights):
        return weights


def _load_lora_weight_to_buffer(pool, **kwargs):
    with mock.patch.dict("sys.modules", {"sglang.srt.lora.layers": _LORA_LAYERS_STUB}):
        return pool.load_lora_weight_to_buffer(**kwargs)


def _make_pool(
    *,
    num_experts_global: int,
    moe_ep_size: int,
    moe_ep_rank: int,
    moe_use_local_expert_ids: bool,
) -> LoRAMemoryPool:
    """Construct a minimal LoRAMemoryPool for helper-level tests.

    Bypasses `__init__` (which requires a real base model, HF config, and
    device allocations) and sets only the fields consulted by the EP
    helpers under test.
    """
    pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
    pool.moe_ep_size = moe_ep_size
    pool.moe_ep_rank = moe_ep_rank
    pool.moe_use_local_expert_ids = moe_use_local_expert_ids
    # Helpers under test in this module don't consult moe_tp_size, but set
    # defaults so accidental reads don't AttributeError.
    pool.moe_tp_size = 1
    pool.moe_tp_rank = 0
    if moe_use_local_expert_ids and num_experts_global % moe_ep_size == 0:
        pool._num_experts_local = num_experts_global // moe_ep_size
    else:
        pool._num_experts_local = num_experts_global
    return pool


class _IterationOrderedSet(set):
    def __init__(self, values, iteration_order):
        super().__init__(values)
        self.iteration_order = iteration_order

    def __iter__(self):
        return iter(self.iteration_order)


class TestDeterministicPoolSlots(unittest.TestCase):
    @staticmethod
    def _prepare(iteration_order):
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.max_device_loras = 4
        pool.uid_to_buffer_id = {}
        pool.buffer_id_to_uid = [EMPTY_SLOT] * 4
        pool.eviction_policy = get_eviction_policy("lru")
        loaded = []
        pool.load_lora_weight_to_buffer = lambda uid, slot, *_args: loaded.append(
            (uid, slot)
        )
        uids = _IterationOrderedSet(
            {None, "adapter-a", "adapter-b", "adapter-c"}, iteration_order
        )

        pool.prepare_lora_batch(
            cur_uids=uids,
            lora_adapters={},
            lora_modules=[],
            lora_refs={},
            lora_embed_tokens_module=None,
            lora_lm_head_module=None,
        )
        return loaded, list(pool.eviction_policy.access_order)

    def test_uid_iteration_order_does_not_change_slots_or_lru(self):
        forward = [None, "adapter-a", "adapter-b", "adapter-c"]
        reverse = list(reversed(forward))
        expected = (
            [
                (None, 0),
                ("adapter-a", 1),
                ("adapter-b", 2),
                ("adapter-c", 3),
            ],
            ["adapter-a", "adapter-b", "adapter-c"],
        )

        self.assertEqual(self._prepare(forward), expected)
        self.assertEqual(self._prepare(reverse), expected)

    @staticmethod
    def _evict_after_touch(iteration_order):
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.max_device_loras = 4
        pool.uid_to_buffer_id = {
            None: 0,
            "adapter-a": 1,
            "adapter-b": 2,
            "adapter-c": 3,
        }
        pool.buffer_id_to_uid = [None, "adapter-a", "adapter-b", "adapter-c"]
        pool.eviction_policy = get_eviction_policy("lru")
        for uid in ("adapter-a", "adapter-b", "adapter-c"):
            pool.eviction_policy.mark_used(uid)
        pool.load_lora_weight_to_buffer = lambda *_args: None
        common = dict(
            lora_adapters={},
            lora_modules=[],
            lora_refs={},
            lora_embed_tokens_module=None,
            lora_lm_head_module=None,
        )

        pool.prepare_lora_batch(
            cur_uids=_IterationOrderedSet(
                {"adapter-a", "adapter-b", "adapter-c"}, iteration_order
            ),
            **common,
        )
        pool.prepare_lora_batch(cur_uids={"adapter-d"}, **common)
        return pool.uid_to_buffer_id, list(pool.eviction_policy.access_order)


class TestBufferSlotClearing(unittest.TestCase):
    @staticmethod
    def _buffers(pool):
        layered = [
            tensor
            for buffers in (*pool.A_buffer.values(), *pool.B_buffer.values())
            for tensor in buffers
        ]
        direct = [
            tensor
            for buffers in (
                pool.embedding_A_buffer,
                pool.embedding_B_buffer,
                pool.lm_head_A_buffer,
                pool.lm_head_B_buffer,
                pool.new_embeddings_buffer,
            )
            for tensor in buffers.values()
        ]
        return layered + direct

    @classmethod
    def _make_pool(cls):
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.num_layer = 2
        pool.A_buffer = {"a": [torch.ones(2, 1, 2) for _ in range(2)]}
        pool.B_buffer = {"b": [torch.full((2, 1, 2), float("nan")) for _ in range(2)]}
        pool.embedding_A_buffer = {"a": torch.ones(2, 1, 2)}
        pool.embedding_B_buffer = {"b": torch.full((2, 1, 2), float("nan"))}
        pool.lm_head_A_buffer = {"a": torch.ones(2, 1, 2)}
        pool.lm_head_B_buffer = {"b": torch.full((2, 1, 2), float("inf"))}
        pool.new_embeddings_buffer = {"embeddings": torch.full((2, 1, 2), float("nan"))}
        for tensor in cls._buffers(pool):
            tensor[1].fill_(7)

        pool.uid_to_buffer_id = {"adapter": 0}
        pool.buffer_id_to_uid = ["adapter", "other"]
        pool.eviction_policy = get_eviction_policy("lru")
        pool.eviction_policy.mark_used("adapter")
        return pool

    def test_remove_lora_clears_slot_in_place_and_residency(self):
        pool = self._make_pool()
        tensors = self._buffers(pool)
        pointers = [tensor.data_ptr() for tensor in tensors]

        self.assertEqual(pool.remove_lora("adapter"), 0)

        for tensor, pointer in zip(tensors, pointers):
            torch.testing.assert_close(tensor[0], torch.zeros_like(tensor[0]))
            torch.testing.assert_close(tensor[1], torch.full_like(tensor[1], 7))
            self.assertTrue(torch.isfinite(tensor).all())
            self.assertEqual(tensor.data_ptr(), pointer)
        self.assertNotIn("adapter", pool.uid_to_buffer_id)
        self.assertIs(pool.buffer_id_to_uid[0], EMPTY_SLOT)
        self.assertNotIn("adapter", pool.eviction_policy.access_order)


class TestGlobalToLocalExpertId(unittest.TestCase):
    """`_global_to_local_expert_id` — the per-rank filter + remap."""

    def test_rank2_of_ep4_owns_third_quarter(self):
        pool = _make_pool(
            num_experts_global=8,
            moe_ep_size=4,
            moe_ep_rank=2,
            moe_use_local_expert_ids=True,
        )
        # Owned globals 4, 5 -> local 0, 1
        self.assertEqual(pool._global_to_local_expert_id(4), 0)
        self.assertEqual(pool._global_to_local_expert_id(5), 1)
        for gid in (0, 1, 2, 3, 6, 7):
            self.assertIsNone(pool._global_to_local_expert_id(gid))


class TestIterLocalExpertWeightsDict(unittest.TestCase):
    """`_iter_local_expert_weights` with dict input (the common case)."""

    def test_sparse_dict_only_yields_owned_experts(self):
        """Adapters may only target a subset of experts. The iterator must
        still correctly filter and remap whatever subset is provided.
        """
        pool = _make_pool(
            num_experts_global=8,
            moe_ep_size=4,
            moe_ep_rank=2,
            moe_use_local_expert_ids=True,
        )
        # Only globals 1, 4, 5, 7 present in adapter.
        weights = {
            1: torch.full((2,), 1.0),
            4: torch.full((2,), 4.0),
            5: torch.full((2,), 5.0),
            7: torch.full((2,), 7.0),
        }
        cache_keys = {gid: f"expert.{gid}" for gid in weights}
        # Rank 2 owns globals 4, 5 -> locals 0, 1.
        got = {
            lid: w.tolist()
            for lid, w, _ in pool._iter_local_expert_weights(weights, cache_keys)
        }
        self.assertEqual(got, {0: [4.0, 4.0], 1: [5.0, 5.0]})


class TestSharedMoeProductionLoad(unittest.TestCase):
    def test_shared_outer_with_missing_or_sparse_inner_factors(self):
        for suffix, expert_path in (
            ("_shared_moe", "shared_experts"),
            ("_moe", "experts"),
        ):
            with self.subTest(suffix=suffix):
                pool = _make_pool(
                    num_experts_global=2,
                    moe_ep_size=1,
                    moe_ep_rank=0,
                    moe_use_local_expert_ids=False,
                )
                pool.num_layer = 1
                pool.max_lora_rank = 2
                pool.target_modules = {"gate_up_proj", "down_proj"}
                pool.experts_shared_outer_loras = True
                pool.strict_loading = True
                pool.lora_added_tokens_size = 0
                pool.pin_memory_available = False
                pool.enable_lora_overlap_loading = False
                pool.max_rank_spaced_layout = False
                pool.base_model = object()
                pool.A_buffer = {
                    f"gate_up_proj{suffix}": [torch.full((1, 1, 4, 5), -1.0)],
                    f"down_proj{suffix}": [torch.full((1, 2, 2, 3), -1.0)],
                }
                pool.B_buffer = {
                    f"gate_up_proj{suffix}": [torch.full((1, 2, 6, 2), -1.0)],
                    f"down_proj{suffix}": [torch.full((1, 1, 5, 2), -1.0)],
                }
                pool.embedding_A_buffer = {}
                pool.embedding_B_buffer = {}
                pool.lm_head_A_buffer = {}
                pool.lm_head_B_buffer = {}
                pool.new_embeddings_buffer = {}

                adapter = types.SimpleNamespace(
                    config=types.SimpleNamespace(r=2),
                    scaling=2.5,
                    layers=[
                        types.SimpleNamespace(
                            weights={
                                f"model.layers.0.mlp.{expert_path}.gate_up_proj."
                                "lora_A.weight": torch.ones(1, 4, 5),
                                f"model.layers.0.mlp.{expert_path}.down_proj."
                                "lora_B.weight": torch.ones(1, 5, 2),
                            },
                            pinned_weights={},
                        )
                    ],
                    embedding_layers={},
                    added_tokens_embeddings={},
                )
                module = (
                    _FakeSharedMoeLayer()
                    if suffix == "_shared_moe"
                    else _FakeRoutedMoeLayer()
                )

                def load(weights):
                    adapter.layers[0].weights = weights
                    _load_lora_weight_to_buffer(
                        pool,
                        uid="adapter",
                        buffer_id=0,
                        lora_adapter=adapter,
                        lora_modules=[{"experts": module}],
                        lora_embed_tokens_module=None,
                        lora_lm_head_module=None,
                    )

                outer = adapter.layers[0].weights
                gate, down = f"gate_up_proj{suffix}", f"down_proj{suffix}"
                gate_b = pool.B_buffer[gate][0][0]
                down_a = pool.A_buffer[down][0][0]
                load(outer)
                self.assertEqual(torch.count_nonzero(down_a), 0)
                self.assertEqual(torch.count_nonzero(gate_b), 0)

                prefix = f"model.layers.0.mlp.{expert_path}.1"
                inner = {
                    f"{prefix}.gate_up_proj.lora_B.weight": torch.ones(6, 2),
                    f"{prefix}.down_proj.lora_A.weight": torch.ones(2, 3),
                }
                for weights in (outer | inner, inner | outer):
                    load(weights)
                    self.assertTrue((pool.A_buffer[gate][0] == 1).all())
                    self.assertTrue((pool.B_buffer[down][0] == adapter.scaling).all())
                    self.assertEqual(torch.count_nonzero(gate_b[0]), 0)
                    self.assertEqual(torch.count_nonzero(down_a[0]), 0)
                    self.assertTrue((gate_b[1] == adapter.scaling).all())
                    self.assertTrue((down_a[1] == 1).all())


class TestMoeSlotRankReuse(unittest.TestCase):
    def test_smaller_rank_reuse_zeroes_the_previous_tails(self):
        """MoE LoRA kernels read every physical-rank row and column, so a rank-2
        adapter reusing a rank-4 slot must leave zeros past its rank: in A after
        both the gate block and the up block (each at its max-rank offset), and
        in B."""
        hidden, inter, max_rank, experts = 3, 5, 4, 2
        pool = _make_pool(
            num_experts_global=experts,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_use_local_expert_ids=False,
        )
        pool.num_layer = 1
        pool.max_lora_rank = max_rank
        pool.target_modules = {"gate_up_proj", "down_proj"}
        pool.experts_shared_outer_loras = False
        pool.strict_loading = True
        pool.lora_added_tokens_size = 0
        pool.pin_memory_available = False
        pool.enable_lora_overlap_loading = False
        pool.max_rank_spaced_layout = False
        pool.base_model = object()
        pool.A_buffer = {
            "gate_up_proj_moe": [torch.zeros(1, experts, 2 * max_rank, hidden)],
            "down_proj_moe": [torch.zeros(1, experts, max_rank, inter)],
        }
        pool.B_buffer = {
            "gate_up_proj_moe": [torch.zeros(1, experts, 2 * inter, max_rank)],
            "down_proj_moe": [torch.zeros(1, experts, hidden, max_rank)],
        }
        pool.embedding_A_buffer = {}
        pool.embedding_B_buffer = {}
        pool.lm_head_A_buffer = {}
        pool.lm_head_B_buffer = {}
        pool.new_embeddings_buffer = {}

        def adapter(rank, start):
            def ramp(*shape):
                return (
                    torch.arange(start, start + torch.Size(shape).numel())
                    .reshape(shape)
                    .float()
                )

            prefix = "model.layers.0.mlp.experts"
            weights = {}
            for expert in range(experts):
                for name, shape in (
                    ("gate_up_proj.lora_A", (2 * rank, hidden)),
                    ("gate_up_proj.lora_B", (2 * inter, rank)),
                    ("down_proj.lora_A", (rank, inter)),
                    ("down_proj.lora_B", (hidden, rank)),
                ):
                    weights[f"{prefix}.{expert}.{name}.weight"] = ramp(*shape)
            return types.SimpleNamespace(
                config=types.SimpleNamespace(r=rank),
                scaling=2.0,
                layers=[types.SimpleNamespace(weights=weights, pinned_weights={})],
                embedding_layers={},
                added_tokens_embeddings={},
            )

        small = adapter(rank=2, start=1000)
        for uid, lora in (("rank4", adapter(rank=4, start=1)), ("rank2", small)):
            _load_lora_weight_to_buffer(
                pool,
                uid=uid,
                buffer_id=0,
                lora_adapter=lora,
                lora_modules=[{"experts": _FakeRoutedMoeLayer()}],
                lora_embed_tokens_module=None,
                lora_lm_head_module=None,
            )

        weights = small.layers[0].weights
        gate_up_a = pool.A_buffer["gate_up_proj_moe"][0][0]
        down_a = pool.A_buffer["down_proj_moe"][0][0]
        gate_up_b = pool.B_buffer["gate_up_proj_moe"][0][0]
        down_b = pool.B_buffer["down_proj_moe"][0][0]
        for expert in range(experts):
            with self.subTest(expert=expert):
                prefix = f"model.layers.0.mlp.experts.{expert}"
                stacked_a = weights[f"{prefix}.gate_up_proj.lora_A.weight"]
                for block in range(2):  # gate, then up, each at block * max_rank
                    rows = gate_up_a[expert, block * max_rank : (block + 1) * max_rank]
                    torch.testing.assert_close(
                        rows[:2], stacked_a[block * 2 : (block + 1) * 2]
                    )
                    self.assertEqual(torch.count_nonzero(rows[2:]), 0)
                torch.testing.assert_close(
                    down_a[expert, :2], weights[f"{prefix}.down_proj.lora_A.weight"]
                )
                self.assertEqual(torch.count_nonzero(down_a[expert, 2:]), 0)
                for buffer, name in (
                    (gate_up_b, "gate_up_proj"),
                    (down_b, "down_proj"),
                ):
                    torch.testing.assert_close(
                        buffer[expert, :, :2],
                        weights[f"{prefix}.{name}.lora_B.weight"] * small.scaling,
                    )
                    self.assertEqual(torch.count_nonzero(buffer[expert, :, 2:]), 0)


class TestMaxRankSpacedDenseLoad(unittest.TestCase):
    def test_stacked_a_spaced_at_max_rank_and_stale_tails_zeroed(self):
        """A low-rank adapter reusing a higher-rank slot must land with stacked A
        slice p at row p * max_lora_rank and zeroed rank tails."""
        max_r, r, hidden, out = 4, 2, 5, 6
        pool = _make_pool(
            num_experts_global=1,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_use_local_expert_ids=False,
        )
        pool.num_layer = 1
        pool.tp_rank = 0
        pool.max_lora_rank = max_r
        pool.target_modules = {"qkv_proj"}
        pool.experts_shared_outer_loras = False
        pool.strict_loading = True
        pool.lora_added_tokens_size = 0
        pool.pin_memory_available = False
        pool.enable_lora_overlap_loading = False
        pool.max_rank_spaced_layout = True
        pool.base_model = object()
        # Stale contents left by an evicted rank-max_r adapter.
        pool.A_buffer = {"qkv_proj": [torch.full((1, 3 * max_r, hidden), -7.0)]}
        pool.B_buffer = {"qkv_proj": [torch.full((1, out, max_r), -7.0)]}
        pool.embedding_A_buffer = {}
        pool.embedding_B_buffer = {}
        pool.lm_head_A_buffer = {}
        pool.lm_head_B_buffer = {}
        pool.new_embeddings_buffer = {}

        qkv_a = torch.arange(3 * r * hidden, dtype=torch.float32).reshape(3 * r, hidden)
        qkv_b = torch.arange(out * r, dtype=torch.float32).reshape(out, r)
        adapter = types.SimpleNamespace(
            config=types.SimpleNamespace(r=r),
            scaling=1.0,
            layers=[
                types.SimpleNamespace(
                    weights={
                        "model.layers.0.self_attn.qkv_proj.lora_A.weight": qkv_a,
                        "model.layers.0.self_attn.qkv_proj.lora_B.weight": qkv_b,
                    },
                    pinned_weights={},
                )
            ],
            embedding_layers={},
            added_tokens_embeddings={},
        )

        _load_lora_weight_to_buffer(
            pool,
            uid="rank2",
            buffer_id=0,
            lora_adapter=adapter,
            lora_modules=[{"model.layers.0.self_attn.qkv_proj": _FakeDenseLayer()}],
            lora_embed_tokens_module=None,
            lora_lm_head_module=None,
        )

        expected_a = torch.zeros(3 * max_r, hidden)
        for p in range(3):
            expected_a[p * max_r : p * max_r + r] = qkv_a[p * r : (p + 1) * r]
        expected_b = torch.zeros(out, max_r)
        expected_b[:, :r] = qkv_b
        torch.testing.assert_close(pool.A_buffer["qkv_proj"][0][0], expected_a)
        torch.testing.assert_close(pool.B_buffer["qkv_proj"][0][0], expected_b)


class TestHybridMoELayerPruning(unittest.TestCase):
    def test_prunes_moe_buffers_on_dense_layers(self):
        class _FakeFusedMoE(torch.nn.Module):
            def __init__(self, shared: bool = False):
                super().__init__()
                self.is_shared_fused_moe = shared
                self.w = torch.nn.Parameter(torch.zeros(1))

        class _Block(torch.nn.Module):
            def __init__(self, *, dense: bool, shared_moe: bool = False):
                super().__init__()
                self.mlp = torch.nn.Module()
                if dense:
                    self.mlp.gate_up_proj = torch.nn.Linear(8, 8, bias=False)
                else:
                    self.mlp.experts = _FakeFusedMoE(shared=False)
                    if shared_moe:
                        self.mlp.shared_experts = _FakeFusedMoE(shared=True)

        base_model = torch.nn.Module()
        base_model.config = types.SimpleNamespace()
        base_model.model = torch.nn.Module()
        base_model.model.layers = torch.nn.ModuleList(
            [
                _Block(dense=True),
                _Block(dense=False),
                _Block(dense=True),
                _Block(dense=False, shared_moe=True),
            ]
        )

        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.target_modules = {"gate_up_proj"}
        pool.num_layer = 4
        pool.lora_layer_ids = {0, 1, 2, 3}
        pool.max_lora_rank = 4
        pool.dtype = torch.float32
        pool.lora_added_tokens_size = 0
        pool.has_embed_tokens_lora = False
        pool.has_lm_head_lora = False
        pool.A_buffer = {}
        pool.B_buffer = {}
        pool._get_num_local_experts = lambda _m: 4
        pool.get_lora_A_shape = lambda *a: (2, 4, 4, 8)
        pool.get_lora_B_shape = lambda *a: (2, 4, 8, 4)

        linear_stub = types.ModuleType("sglang.srt.layers.linear")
        linear_stub.LinearBase = torch.nn.Linear
        moe_stub = types.ModuleType("sglang.srt.layers.moe.fused_moe_triton.layer")
        moe_stub.FusedMoE = _FakeFusedMoE
        with mock.patch.dict(
            "sys.modules",
            {
                "sglang.srt.layers.linear": linear_stub,
                "sglang.srt.layers.moe.fused_moe_triton.layer": moe_stub,
            },
        ):
            pool.init_buffers(base_model)

        for buf in (pool.A_buffer, pool.B_buffer):
            self.assertEqual(
                [t is not None for t in buf["gate_up_proj"]],
                [True, False, True, False],
            )
            self.assertEqual(
                [t is not None for t in buf["gate_up_proj_moe"]],
                [False, True, False, True],
            )
            self.assertEqual(
                [t is not None for t in buf["gate_up_proj_shared_moe"]],
                [False, False, False, True],
            )


if __name__ == "__main__":
    unittest.main()
