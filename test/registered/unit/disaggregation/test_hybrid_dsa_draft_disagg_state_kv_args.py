"""The EAGLE/NEXTN draft's DSA index cache and kpool tail of a hybrid DSA pool
(e.g. GLM-5.3-Flash) register behind the target's, in the same components."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MHATokenToKVPool,
    MHATokenToKVPoolMXFP8,
)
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

    def test_draft_entries_follow_the_targets_in_the_same_components(self):
        draft = _dsa_pool("d", 1)
        kv_args = self._run(draft)
        self.assertEqual(kv_args.dsa_kv_format, "raw_fp8:512:64")
        self.target_dsa.dsa_kv_cache_store_fp8 = True
        self.assertEqual(self._run(draft).dsa_kv_format, "fp8_ds_mla:512:64")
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

    def test_hybrid_linear_pool_exports_full_kv_block_scales(self):
        """A HybridLinearKVPool wrapping an MXFP8 or per-token FP4 full-attention
        pool must register its full-attention KV scales under StateType.BLOCK_SCALE
        with aligned global layer_ids; otherwise PD disaggregation drops the scales
        silently for MXFP8 (e.g. Qwen3.5 --kv-cache-dtype mxfp8)."""
        layer_ids = [3, 7, 3, 7]
        scale_ptrs = [0xA000, 0xA100, 0xB000, 0xB100]
        scale_lens = [4096] * 4
        scale_item_lens = [256] * 4

        from sglang.srt.mem_cache.device_pool_info import KVScaleLayout

        for pool_cls, extra_attrs in (
            (
                MHATokenToKVPoolMXFP8,
                {
                    "_mha_buffer_info": lambda: SimpleNamespace(
                        scales=SimpleNamespace(layout=KVScaleLayout.MXFP8_INTERLEAVED)
                    ),
                },
            ),
            (
                MHATokenToKVPool,
                {
                    "k_scale_buffer": [object(), object()],
                    "_mha_buffer_info": lambda: SimpleNamespace(
                        scales=SimpleNamespace(layout=KVScaleLayout.TOKEN)
                    ),
                },
            ),
        ):
            with self.subTest(full_pool=pool_cls.__name__):
                full_pool = object.__new__(pool_cls)
                full_pool.get_kv_scale_buf_infos = lambda: (
                    list(scale_ptrs),
                    list(scale_lens),
                    list(scale_item_lens),
                )
                for attr, val in extra_attrs.items():
                    setattr(full_pool, attr, val)

                hybrid = _hybrid_pool(full_pool, use_dsa=False)
                hybrid.get_kv_layer_ids = lambda: list(layer_ids)
                allocator = SimpleNamespace(
                    storage=None, state=None, get_kvcache=lambda: hybrid
                )
                storage = StaticKVStorage(None, allocator, num_hidden_layers=8)
                kv_args = KVArgs()
                setup_state_kv_args(kv_args, storage, total_kv_layers=8)

                self.assertEqual(
                    kv_args.state_types, [StateType.MAMBA, StateType.BLOCK_SCALE]
                )
                self.assertEqual(kv_args.state_data_ptrs[1], scale_ptrs)
                self.assertEqual(kv_args.state_data_lens[1], scale_lens)
                self.assertEqual(kv_args.state_item_lens[1], scale_item_lens)
                self.assertEqual(kv_args.state_layer_ids[1], layer_ids)


if __name__ == "__main__":
    unittest.main()
