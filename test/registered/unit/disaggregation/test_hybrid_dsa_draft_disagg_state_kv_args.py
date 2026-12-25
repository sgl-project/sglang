"""The EAGLE/NEXTN draft's DSA index cache and kpool tail of a hybrid DSA pool
(e.g. GLM-5.3-Flash) register behind the target's, in the same components."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.dsa_cache_layer_split import (
    LayerSplitDSATokenToKVPool,
    LayerSplitIndexKeyCache,
)
from sglang.srt.mem_cache.index_key_cache_hip import Fp4IndexKeyCache
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_LAYERS = 45


def _dsa_pool(tag, layers):
    pool = object.__new__(DSATokenToKVPool)
    pool.use_dsa = True
    pool.dtype = torch.float8_e4m3fn
    pool.dsa_kv_cache_store_fp8 = False
    pool.kv_lora_rank, pool.qk_rope_head_dim = 512, 64
    pool.layer_num = layers
    pool.model_layer_ids = tuple(range(layers))
    pool.index_kpool = 4
    pool.kpool_use_compress = True
    pool.index = [f"{tag}I{i}" for i in range(layers)]
    pool.tails = [f"{tag}TK{i}" for i in range(layers)] + [
        f"{tag}TS{i}" for i in range(layers)
    ]
    pool.get_state_buf_infos = lambda: (
        list(pool.index),
        [4096] * layers,
        [256] * layers,
    )
    pool.get_compress_tail_buf_infos = lambda: (
        list(pool.tails),
        [640] * len(pool.tails),
        [64] * len(pool.tails),
    )
    return pool


def _hybrid_pool(full_kv_pool, use_dsa=True):
    pool = object.__new__(HybridLinearKVPool)
    pool.use_dsa = use_dsa
    pool.full_kv_pool = full_kv_pool
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: None, wrapped_view=lambda: full_kv_pool
    )
    pool.get_state_buf_infos = lambda: (["mamba"], [8], [9])
    pool.get_state_dim_per_tensor = lambda: [1]
    pool.get_state_conv_shard_groups = lambda: [None]
    pool.get_state_slice_outer_counts = lambda: [1]
    pool.get_state_layer_ids = lambda: [0]
    return pool


class TestHybridDsaDraftDisaggStateKvArgs(CustomTestCase):
    def setUp(self):
        self.target_dsa = _dsa_pool("t", 11)
        self.target = _hybrid_pool(self.target_dsa)

    def _run(self, draft):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(
            None,
            allocator,
            draft_token_to_kv_pool=draft,
            num_hidden_layers=NUM_LAYERS,
        )
        kv_args = KVArgs()
        setup_state_kv_args(
            kv_args, storage, draft_token_to_kv_pool=draft, total_kv_layers=NUM_LAYERS
        )
        return kv_args

    def test_index_k_ids_follow_owned_buffers(self):
        pool = object.__new__(LayerSplitDSATokenToKVPool)
        pool.model_layer_ids = (12, 16, 20, 24)
        pool.layer_num = 4
        pool.start_layer = 8
        pool._is_layer_owned = lambda layer: layer in (10, 11)
        cache = object.__new__(LayerSplitIndexKeyCache)
        cache.pool = pool
        pool.index_key_cache = cache
        self.assertEqual(pool.get_index_k_state_layer_ids(), [20, 24])

    def test_fp4_index_k_ids_cover_key_and_exponent_pages(self):
        """FP4 registers all key pages before the exponent pages for each pool."""
        target = _dsa_pool("t", 2)
        target.model_layer_ids = (4, 12)
        self.target = _hybrid_pool(target)
        draft = _dsa_pool("d", 1)
        for pool in (target, draft):
            cache = object.__new__(Fp4IndexKeyCache)
            cache.pool = pool
            cache.buffer = [torch.empty(1, 64, dtype=torch.uint8) for _ in pool.index]
            cache.scale_buffer = [
                torch.empty(1, 4, dtype=torch.uint8) for _ in pool.index
            ]
            pool.index_k_fp4 = True
            pool.index_key_cache = cache
            pool.get_state_buf_infos = cache.state_buf_infos

        args = self._run(draft)
        i = args.state_types.index(StateType.DSA)
        self.assertEqual(args.state_item_lens[i], [64, 64, 4, 4, 64, 4])
        self.assertEqual(
            args.state_layer_ids[i], [4, 12, 4, 12, NUM_LAYERS, NUM_LAYERS]
        )

    def test_plain_dsa_publishes_global_index_k_ids(self):
        self.target = _dsa_pool("t", 4)
        self.target.model_layer_ids = (12, 13, 14, 18)
        self.target.layer_router = SimpleNamespace(
            sub_pool=lambda kind: None, wrapped_view=lambda: None
        )
        args = self._run(None)
        self.assertEqual(
            args.state_layer_ids[args.state_types.index(StateType.DSA)],
            [12, 13, 14, 18],
        )

    def test_draft_entries_follow_the_targets_in_the_same_components(self):
        draft = _dsa_pool("d", 1)
        self.target_dsa.model_layer_ids = tuple(range(0, 44, 4))
        kv_args = self._run(draft)
        self.assertEqual(kv_args.dsa_kv_format, "raw_fp8:512:64")
        self.target_dsa.dsa_kv_cache_store_fp8 = True
        self.assertEqual(self._run(draft).dsa_kv_format, "fp8_ds_mla:512:64")
        self.assertEqual(kv_args.state_layer_ids[1], [*range(0, 44, 4), NUM_LAYERS])
        self.assertEqual(
            kv_args.state_types, [StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL]
        )
        self.assertEqual(kv_args.state_data_ptrs[1], self.target_dsa.index + ["dI0"])
        self.assertEqual(kv_args.state_item_lens[1], [256] * 12)
        self.assertEqual(
            kv_args.state_data_ptrs[2], self.target_dsa.tails + ["dTK0", "dTS0"]
        )
        self.assertEqual(kv_args.state_item_lens[2], [64] * 24)
        # Set for every pool: a PP stage's MHA sender reads it to place V.
        self.assertEqual(kv_args.hidden_kv_layers, NUM_LAYERS)

    def test_corrector_window_then_draft_ring_follow_the_storage(self):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(None, allocator, num_hidden_layers=NUM_LAYERS)
        ring = SimpleNamespace(
            paged=False,
            ring_buf_infos=lambda: (["ring"], [64], [8]),
            floor_buf_infos=lambda: (["ring_floor"], [16], [4]),
        )
        corrector = SimpleNamespace(
            buf_infos=lambda: (["window"], [128], [32]),
            floor_buf_infos=lambda: (["window_floor"], [16], [4]),
        )
        tail = [
            StateType.CORRECTOR_RING,
            StateType.REQUEST_ROW,
            StateType.DRAFT_RING,
            StateType.REQUEST_ROW,
        ]
        for kwargs, ptrs in (
            (
                dict(draft_kv_ring=ring, corrector_context=corrector),
                [["window"], ["window_floor"], ["ring"], ["ring_floor"]],
            ),
            (dict(empty_draft_kv_ring=True, empty_corrector_context=True), [[]] * 4),
        ):
            kv_args = KVArgs()
            setup_state_kv_args(kv_args, storage, total_kv_layers=NUM_LAYERS, **kwargs)
            self.assertEqual(kv_args.state_types[-4:], tail)
            self.assertEqual(kv_args.state_data_ptrs[-4:], ptrs)
            self.assertNotIn(StateType.CORRECTOR_RING, kv_args.state_types[:-4])


if __name__ == "__main__":
    unittest.main()
