"""The EAGLE/NEXTN draft's DSA index cache and kpool tail of a hybrid DSA pool
(e.g. GLM-5.3-Flash) register behind the target's, in the same components."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import (
    get_dsa_tail_state_indices,
    setup_state_kv_args,
)
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_LAYERS = 45


def _dsa_pool(tag, layers):
    pool = object.__new__(DSATokenToKVPool)
    pool.use_dsa = True
    pool.dtype = torch.float8_e4m3fn
    pool.dsa_kv_cache_store_fp8 = False
    pool.kv_lora_rank, pool.qk_rope_head_dim = 512, 64
    pool.layer_num = layers
    pool.get_request_row_buf_infos = lambda: ([], [], [])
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


def _window_pool(full, tag, windows):
    pool = object.__new__(SWAKVPool)
    pool.full_kv_pool = full
    pool.swa_kv_pool = object.__new__(MLATokenToKVPool)
    pool.layer_num = full.layer_num + windows
    pool.layers_mapping = {i: (i, False) for i in range(full.layer_num)}
    pool.layers_mapping.update({full.layer_num + i: (i, True) for i in range(windows)})
    pool.swa_kv_pool.get_contiguous_buf_infos = lambda: (
        [f"{tag}W{i}" for i in range(windows)],
        [1024] * windows,
        [128] * windows,
    )
    return pool


def _hybrid_pool(full_kv_pool, use_dsa=True):
    pool = object.__new__(HybridLinearKVPool)
    pool.use_dsa = use_dsa
    pool.use_mla = True
    layers = range(full_kv_pool.layer_num)
    pool.full_attention_layer_id_mapping = {4 * i + 3: i for i in layers}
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

    def test_window_preserves_full_index_and_scale_geometry(self):
        """Even-sized lists need a DSA entry alongside the window."""
        full = _dsa_pool("t", 4)
        full.index_kpool = 1
        full.kpool_use_compress = False
        full.index_head_dim = 128
        full.index_bytes_per_token = 132
        full.tails = []
        full.get_request_row_buf_infos = lambda: (["raw"], [256], [16])
        self.target = _window_pool(full, "t", 6)
        args = self._run(None)
        self.assertEqual(
            args.state_types, [StateType.SWA, StateType.DSA, StateType.REQUEST_ROW]
        )
        self.assertEqual(args.state_data_ptrs[2], ["raw"])
        self.assertEqual(args.state_data_ptrs[1], full.index)
        self.assertEqual(args.dsa_index_k_token_bytes, (128, 4))
        self.assertEqual(args.dsa_kv_format, "raw_fp8:512:64")

    def test_window_draft_and_compressed_index(self):
        """The draft window and index must both reach the decode peer."""
        full = _dsa_pool("t", 3)
        self.target = _window_pool(full, "t", 5)
        for count in (0, 1):
            with self.subTest(draft_full=count):
                draft_full = _dsa_pool("d", count)
                args = self._run(_window_pool(draft_full, "d", 1))
                self.assertEqual(
                    args.state_types,
                    [StateType.SWA, StateType.SWA, StateType.DSA, StateType.DSA_TAIL],
                )
                self.assertEqual(args.state_data_ptrs[1], ["dW0"])
                self.assertEqual(args.state_data_ptrs[2], full.index + draft_full.index)
                self.assertEqual(args.state_data_ptrs[3], full.tails + draft_full.tails)
                self.assertEqual(
                    get_dsa_tail_state_indices(self.target, 2, 7),
                    get_dsa_tail_state_indices(full, 2, 7),
                )

    def test_draft_entries_follow_the_targets_in_the_same_components(self):
        from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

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
        self.assertEqual(kv_args.state_layer_ids[1], [*range(3, 44, 4), NUM_LAYERS])
        self.assertEqual(
            kv_args.state_data_ptrs[2], self.target_dsa.tails + ["dTK0", "dTS0"]
        )
        self.assertEqual(kv_args.state_item_lens[2], [64] * 24)
        # Set for every pool: a PP stage's MHA sender reads it to place V.
        self.assertEqual(kv_args.hidden_kv_layers, NUM_LAYERS)

        self.target_dsa.index_k_fp4 = True
        rows = self.target_dsa.get_state_buf_infos()
        self.target_dsa.get_state_buf_infos = lambda: tuple(group * 2 for group in rows)
        ids = self._run(draft).state_layer_ids[1]
        pairs = build_transfer_entry_pairs([7, 7, NUM_LAYERS], ids, 3, 23)
        self.assertEqual(pairs, [(0, 1), (1, 12), (2, 22)])

    def test_subpage_index_and_pending_request_row(self):
        self.enterContext(published_topology(device="cpu"))
        row = torch.zeros(4, dtype=torch.int32)
        entry = ([row.data_ptr()], [row.nbytes], [row.element_size()], [3])

        class _TailCache:
            nbytes = 16

            def cpu_copy(self, req_pool_index):
                return {}

            def load_cpu_copy(self, kv_cache_cpu_dict, req_pool_index):
                pass

            def on_disagg_decode_commit(self, *, slot, seq_len, is_fake_transfer):
                pass

            def qsa_pending_state_entries(self):
                return entry

        mla = dict(kv_lora_rank=16, qk_rope_head_dim=16, kv_cache_dim=32)
        cpu = dict(dtype=torch.bfloat16, device="cpu", enable_memory_saver=False)
        pages = dict(size=128, page_size=64, layer_num=1, index_head_dim=128)
        # A provider missing any unconditionally-called member is rejected at
        # construction instead of crashing the first host offload.
        with self.assertRaises(TypeError):
            DSATokenToKVPool(
                **mla,
                **cpu,
                **pages,
                index_kpool=4,
                request_tail_cache=SimpleNamespace(nbytes=16),
            )
        # Sub-64-token MLA pages stay rejected; only the 64-token page with
        # 16 or 64 index keys per page is admitted.
        with self.assertRaises(AssertionError):
            DSATokenToKVPool(**mla, **{**cpu, **pages, "page_size": 16}, index_kpool=1)
        pool = DSATokenToKVPool(
            **mla, **cpu, **pages, index_kpool=4, request_tail_cache=_TailCache()
        )
        self.target = _hybrid_pool(pool)
        args = self._run(None)
        self.assertEqual(args.state_types[1:], [StateType.DSA, StateType.QSA_PENDING])
        self.assertEqual(args.state_item_lens[1:], [[16 * 132], [4]])
        self.assertEqual(args.state_layer_ids[1:], [[3], [3]])
        self.assertEqual(args.state_data_ptrs[2], [row.data_ptr()])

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
