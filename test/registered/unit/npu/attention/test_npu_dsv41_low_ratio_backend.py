"""
Unit tests for the DeepSeek-V4.1 low-ratio (NPU) path in
sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend and the row layout
helpers in ...hardware_backend.npu.dsv4.dsv4_memory_pool.

Everything here is pure device-agnostic torch arithmetic plus a stub for the
``ds41`` operator module, so the suite runs on CPU without an Ascend device.
"""

import sys
import unittest
from itertools import pairwise
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()  # must precede any import that pulls in torch_npu

import sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend as dsv4_backend
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
    LowRatioCompressAscendBackendMixin,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_prefill_graph import (
    Dsv4PrefillGraphMetadata,
    Dsv41PrefillGraphMetadata,
)
from sglang.srt.hardware_backend.npu.dsv4 import (
    dsv4_memory_pool,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
    DSV4NPUTokenToKVPool,
    DSV41NPUSingleKVPool,
)
from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import (
    NPURequestWindowController,
    NPURequestWindowMemory,
)
from sglang.srt.mem_cache import dsv41_request_window
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DSV41_INDEX_PAGE_SIZE,
    DeepSeekV4TokenToKVPool,
    get_dsv4_indexer_bytes_per_token,
)
from sglang.srt.mem_cache.dsv41_request_window import RequestWindowSpec, WindowLayout
from sglang.srt.mem_cache.registry import create_unified_radix_cache
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode


class TestDraftRingLayout(CustomTestCase):
    def test_wrapped_rows_and_page_table_reuse(self):
        from sglang.kernels.ops.speculative.dspark.dspark_attn_metadata import (
            swa_ring_rows,
        )
        from sglang.srt.hardware_backend.npu.dsv4.ring_layout import (
            ring_page_table,
            ring_req_positions,
        )

        req = torch.tensor([2, 1])
        slots, pos = ring_req_positions(req, torch.tensor([7, 8, 15, 16]))
        self.assertEqual(swa_ring_rows(slots, pos, 8).tolist(), [23, 16, 15, 8])

        self.assertEqual(ring_page_table(req, 2).tolist(), [[4, 5], [2, 3]])
        self.assertEqual(ring_page_table(req.flip(0), 2).tolist(), [[2, 3], [4, 5]])


class _Ds41Stub(ModuleType):
    """Stand-in for the entry points ``_ds41_ops`` returns.

    Only the metadata entry points are exercised by these tests; each returns
    a real int32 tensor so the graph-buffer ``torch.zeros_like`` probe works.
    """

    def __init__(self):
        super().__init__("ds41_stub")
        self.mixed_quant_sparse_flash_mla_dsl = MagicMock(return_value=(None, None))
        self.quant_lightning_indexer_dsl = MagicMock(
            return_value=(None, None, None, None)
        )
        self.quant_sparse_lightning_indexer_dsl = MagicMock(return_value=(None, None))
        self.compressor = MagicMock()
        self.indexer_prologue_k_dsl = MagicMock()

    @staticmethod
    def mixed_quant_sparse_flash_mla_metadata_dsl(*args, **kwargs):
        # The operator returns (2 * cube_core_num,) int32.
        return torch.zeros(48, dtype=torch.int32)

    @staticmethod
    def quant_lightning_indexer_metadata_dsl(*args, **kwargs):
        # QLI metadata is a fixed 1024 int32.
        return torch.zeros(1024, dtype=torch.int32)

    @staticmethod
    def quant_sparse_lightning_indexer_metadata_dsl(*args, **kwargs):
        # QSLI metadata is a fixed 1024 int32.
        return torch.zeros(1024, dtype=torch.int32)


DS41 = _Ds41Stub()
# Keep the real resolver for routing tests; other tests use CPU metadata stubs.
_real_ds41_ops = dsv4_backend._ds41_ops


def setUpModule():
    # Only this module exercises the packed A5 ABI. Restore the original
    # operators and architecture probes before collecting other NPU tests.
    unittest.enterModuleContext(patch.object(dsv4_backend, "_ds41_ops", lambda: DS41))
    for module in (dsv4_backend, dsv4_memory_pool):
        unittest.enterModuleContext(
            patch.object(module, "is_npu_arch35", return_value=True)
        )


def tearDownModule():
    # pytest runs the module hooks without unittest's cleanup phase.
    unittest.doModuleCleanups()
    dsv4_backend._loc_pad_value.cache_clear()


def _low_ratio_backend(*, ratios=(1, 2), window=128):
    backend = DeepseekV4AscendAttnBackend.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_compress_ratios = (0,) + tuple(ratios)
    backend._dsv4_unique_compress_ratios = list(
        dict.fromkeys(backend._dsv4_compress_ratios)
    )
    backend._dsv4_has_low_ratio = any(
        r in (1, 2) for r in backend._dsv4_compress_ratios
    )
    backend._dsv4_is_v41_model = backend._dsv4_has_low_ratio
    backend._dsv4_sliding_window_size = window
    backend._dsv4_q_head_num = 64
    backend._dsv4_head_dim = 512
    backend._dsv4_index_topk = 512
    backend._dsv4_index_n_heads = 32
    backend._dsv4_index_head_dim = 128
    backend.page_size = 128
    # No candidate source: -1 makes _dsv41_candidate_ratio return None and the
    # seeding skip; the stub still needs the attribute.
    backend._dsv41_candidate_source_layer = -1
    backend._is_dspark_algorithm = False
    backend.forward_metadata = SimpleNamespace()
    backend.graph_metadata = {}
    # The real pool exposes qk_nope/qk_rope head dims but no ``head_dim``; keep
    # the stub bare so a regression to ``pool.head_dim`` fails here.
    backend.token_to_kv_pool = SimpleNamespace()
    return backend


class TestDecoderReplay(CustomTestCase):
    @patch.object(dsv4_backend, "is_npu_arch35", return_value=False)
    def test_prefill_stores_full_source_and_scores_only_tail(self, _arch):
        backend = _low_ratio_backend()
        backend._decoder_replay = True
        backend._replay_alignment = 2
        backend.token_to_kv_pool.translate_loc_from_full_to_swa = lambda loc: loc
        full = backend.forward_metadata
        full.swa_page_table = torch.arange(1, 34, dtype=torch.int32)[None, :]
        full.actual_seq_lengths_q_pa_cpu = torch.tensor([0, 4097])
        rows = torch.arange(4097)
        batch = SimpleNamespace(
            positions=rows,
            out_cache_loc=rows + 128,
            seq_lens=torch.tensor([4097]),
            seq_lens_cpu=torch.tensor([4097]),
            extend_seq_lens_cpu=[4097],
            return_logprob=False,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            encoder_swa_replay=False,
            global_num_token_non_padded_cpu=4097,
            global_num_token_non_padded=torch.tensor(4097),
            num_token_non_padded=torch.tensor(4097),
            dp_real_rows_gpu=None,
        )
        layer = SimpleNamespace(
            layer_id=20,
            compress_ratio=1,
            compressor=object(),
            indexer=SimpleNamespace(owns_k=True, is_candidate_source=True),
        )
        stored = []
        backend._low_ratio_compress = lambda layer, x, pos, batch: x
        backend._dsv41_index_k_store = lambda layer, latent: stored.append(latent)
        backend._dsv41_index_full_topk = lambda layer, x, q, pos, batch, candidate: (
            pos,
            x,
        )
        ops = SimpleNamespace(metadata=lambda *args, **kw: kw)
        with patch.object(dsv4_backend, "_dsv41_a3_ops", return_value=ops):
            backend.tail_forward_metadata = backend._build_late_layer_tail_metadata(
                batch
            )
        backend.write_tail_source_kv(
            layer=layer, x=rows, positions=rows, forward_batch=batch
        )
        saved = backend.enter_late_layer_tail(batch)
        fm = backend.forward_metadata
        tail = fm.late_layer_tail
        backend.forward_low_ratio_sources(
            layer=layer,
            x=tail.rows(rows),
            q_lora=tail.rows(rows),
            positions=tail.positions,
            forward_batch=batch,
        )
        self.assertEqual(len(stored), 1)
        torch.testing.assert_close(stored[0], rows)
        torch.testing.assert_close(fm.c1_topk_indices, rows[-128:])
        torch.testing.assert_close(fm.dsv41_candidate_blocks, rows[-128:])
        self.assertEqual(
            fm.kernel_metadata["c1a_metadata"]["seqused_ori_kv"].item(), 128
        )
        self.assertEqual(
            fm.kernel_metadata["c1a_metadata"]["seqused_cmp_kv"].item(), 4097
        )
        self.assertEqual(batch.out_cache_loc[0].item(), 4097)
        self.assertEqual(batch.num_token_non_padded.item(), 128)
        backend.exit_late_layer_tail(saved, batch)
        self.assertEqual(batch.num_token_non_padded.item(), 4097)
        self.assertIs(backend.forward_metadata, full)
        self.assertIsNone(backend.tail_source_kv_layer_id)
        torch.testing.assert_close(batch.out_cache_loc, rows + 128)


def _seed_graph_index_page_tables(backend, *, bs, cols):
    """Mirror ``_init_dsv4_graph_buffers``: one shared index-page-table buffer
    per low ratio, sized (bs, cols * blocks_per_page); ``_init_dsv41_graph_metadata``
    binds each bucket's metadata to its ``[:bs]`` row slice."""
    for ratio in backend._dsv41_low_ratios():
        blocks_per_page = (backend.page_size // ratio) // DSV41_INDEX_PAGE_SIZE
        backend.graph_metadata[f"dsv41_index_page_table_c{ratio}"] = torch.full(
            (bs, cols * blocks_per_page), -1, dtype=torch.int32
        )


def _batch(*, positions, out_cache_loc, seq_lens, batch_size):
    return SimpleNamespace(
        positions=torch.tensor(positions, dtype=torch.int64),
        out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        batch_size=batch_size,
    )


def _eager_ratio_metadata(batch, ratios=(1, 2), *, block_tables=None):
    """Run the eager builder for ``ratios``; return its forward metadata."""
    backend = _low_ratio_backend()
    if block_tables is None:
        block_tables = torch.zeros((batch.batch_size, 1), dtype=torch.int32)
    backend.forward_metadata = SimpleNamespace(block_tables=block_tables)
    for ratio in ratios:
        backend._build_dsv41_ratio_metadata(batch, ratio)
    return backend.forward_metadata


def _replay_decode_rows(batch, live):
    """Run the decode replay refresh into freshly captured graph buffers."""
    backend = _low_ratio_backend()
    metadata = SimpleNamespace(
        block_tables=torch.zeros((len(live), 1), dtype=torch.int32),
        actual_seq_lengths_q_pa=torch.arange(len(live) + 1, dtype=torch.int32),
        kernel_metadata={},
    )
    _seed_graph_index_page_tables(backend, bs=len(live), cols=1)
    backend._init_dsv41_graph_metadata(
        metadata, bs=len(live), device="cpu", num_tokens=len(live)
    )
    backend.forward_metadata = metadata
    ctx = SimpleNamespace(
        fm=metadata,
        bs=len(live),
        live_seq_lens=torch.tensor(live, dtype=torch.int32),
        forward_batch=batch,
    )
    backend._refresh_graph_dsv41_1d(ctx)
    return metadata


class TestRowLayout(CustomTestCase):
    """Row widths must match the operators' documented byte layouts.

    The format follows the *side* of the attention, not the layer's compress
    ratio: a ratio-1 aggregate is still read as ``cmp_kv``.
    """

    def test_window_row_is_the_origin_544b_layout(self):
        # ori_kv: nope[448] + rope[64] = 512B FP8 E4M3 + 16 BF16 scales.
        kv_dim, dtype = NPUDSV4KVLayout.V41_SWA_FP8.kv_info(448, 64)
        self.assertEqual(kv_dim, 544)
        self.assertEqual(dtype, torch.float8_e4m3fn)

    def test_compressed_row_is_the_320b_layout_for_both_ratios(self):
        # cmp_kv: 256B packed FP4 E2M1 + 32 BF16 scales, whatever the ratio.
        kv_dim, dtype = NPUDSV4KVLayout.V41_CMP_FP4.kv_info(448, 64)
        self.assertEqual(kv_dim, 320)
        self.assertEqual(dtype, torch.uint8)

    def test_quant_modes_match_the_two_sides(self):
        self.assertEqual(NPUDSV4KVLayout.V41_SWA_FP8.quant, ("mxfp8_bf16", 32))
        self.assertEqual(NPUDSV4KVLayout.V41_CMP_FP4.quant, ("mxfp4_bf16", 16))

    def test_index_row_is_fp4_packed_pairs(self):
        # 64 payload bytes + 4 scale bytes per 128-dim row == 68.
        self.assertEqual(get_dsv4_indexer_bytes_per_token(128, True), 68)

    def test_empty_head_dim_is_rejected(self):
        with self.assertRaises(AssertionError):
            NPUDSV4KVLayout.V41_CMP_FP4.kv_info(0, 0)


class TestPoolFactory(CustomTestCase):
    """Pools arrive at the NPU factory pre-tagged with their row format.

    ``_window_kv_layout()`` tags the non-compressed pools and
    ``compressed_kv_layout()`` the compressed ones, so ``_make_kv_pool``
    only ever sees ``NPUDSV4KVLayout`` members and never sniffs the
    generation from the compression ratios.
    """

    def _make(self, *, page_size, global_page_size, kv_layout):
        calls = {}

        def record(name):
            def factory(*args, **kwargs):
                calls[name] = kwargs
                return name

            return factory

        fake_self = SimpleNamespace(
            c128_page_size=128,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
        )
        with (
            patch.object(
                dsv4_memory_pool,
                "DSV41NPUSingleKVPool",
                record("DSV41NPUSingleKVPool"),
            ),
            patch.object(
                dsv4_memory_pool,
                "NPUDeepSeekV4SingleKVPool",
                record("NPUDeepSeekV4SingleKVPool"),
            ),
        ):
            out = dsv4_memory_pool.DSV4NPUTokenToKVPool._make_kv_pool(
                fake_self,
                size=1024,
                page_size=page_size,
                dtype=torch.bfloat16,
                layer_num=4,
                device="cpu",
                enable_memory_saver=False,
                global_page_size=global_page_size,
                kv_layout=kv_layout,
            )
        return out, calls

    def test_window_pool_is_the_fp8_side(self):
        out, calls = self._make(
            page_size=128,
            global_page_size=128,
            kv_layout=NPUDSV4KVLayout.V41_SWA_FP8,
        )
        self.assertEqual(out, "DSV41NPUSingleKVPool")
        self.assertIs(
            calls["DSV41NPUSingleKVPool"]["layout"], NPUDSV4KVLayout.V41_SWA_FP8
        )
        # One row per slot: the window page is the global page.
        self.assertEqual(calls["DSV41NPUSingleKVPool"]["kernel_page_size"], 128)

    def test_compressed_pools_are_fp4(self):
        # A ratio-1 compressed page keeps the global page; a ratio-2 page holds
        # global // 2 rows. Both take the compressed row format.
        for page_size in (128, 64):
            with self.subTest(page_size=page_size):
                out, calls = self._make(
                    page_size=page_size,
                    global_page_size=128,
                    kv_layout=NPUDSV4KVLayout.V41_CMP_FP4,
                )
                self.assertEqual(out, "DSV41NPUSingleKVPool")
                self.assertIs(
                    calls["DSV41NPUSingleKVPool"]["layout"],
                    NPUDSV4KVLayout.V41_CMP_FP4,
                )
                self.assertEqual(
                    calls["DSV41NPUSingleKVPool"]["kernel_page_size"], page_size
                )

    def test_v4_window_pool_arrives_pre_tagged(self):
        out, calls = self._make(
            page_size=128,
            global_page_size=128,
            kv_layout=NPUDSV4KVLayout.V4_FP8,
        )
        self.assertEqual(out, "NPUDeepSeekV4SingleKVPool")
        self.assertIs(
            calls["NPUDeepSeekV4SingleKVPool"]["layout"], NPUDSV4KVLayout.V4_FP8
        )
        self.assertEqual(calls["NPUDeepSeekV4SingleKVPool"]["kernel_page_size"], 128)

    def test_v4_c4_pool_keeps_its_native_page(self):
        out, calls = self._make(
            page_size=32,
            global_page_size=128,
            kv_layout=NPUDSV4KVLayout.V4_FP8,
        )
        self.assertEqual(out, "NPUDeepSeekV4SingleKVPool")
        self.assertNotIn("DSV41NPUSingleKVPool", calls)
        # A c4 page keeps its native page as the kernel view.
        self.assertEqual(calls["NPUDeepSeekV4SingleKVPool"]["kernel_page_size"], 32)

    def test_untyped_layout_is_rejected(self):
        # Every pool arrives pre-tagged; a raw shared value is a caller bug.
        with self.assertRaises(AssertionError):
            self._make(page_size=128, global_page_size=128, kv_layout=KVLayout.V4)

    def _pool(self, compression_ratios, **extra):
        """A bare pool instance: ``_is_v41_model`` is a method, so the fake
        self must be of the real class (a plain namespace cannot carry it)."""
        pool = DSV4NPUTokenToKVPool.__new__(DSV4NPUTokenToKVPool)
        pool.compression_ratios = tuple(compression_ratios)
        for key, value in extra.items():
            setattr(pool, key, value)
        return pool

    def test_decode_radix_cache_layouts(self):
        from sglang.srt.mem_cache.tree_cache_builder import validate_decode_radix_cache

        def validate(pool):
            validate_decode_radix_cache(
                model_config=SimpleNamespace(
                    is_compressed_kv_arch=True, is_hybrid_swa_compress=False
                ),
                token_to_kv_pool=pool,
                is_hybrid_swa=True,
                enable_hierarchical_cache=False,
            )

        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool._unified_kv = True
        validate(pool)
        pool._unified_kv = False
        with self.assertRaisesRegex(ValueError, "KV layout"):
            validate(pool)
        with self.assertRaisesRegex(ValueError, "KV layout"):
            validate(SimpleNamespace(_unified_kv=True, compression_ratios=(0, 1, 2)))

        for ratios in ((0, 1), (0, 2), (0, 1, 2)):
            with self.subTest(ratios=ratios):
                validate(self._pool(ratios, _unified_kv=False))

        for ratios, generation in (
            ((0, 4, 128), "v4"),
            ((0, 1, 128), "v41"),
            ((0,), "v41"),
            ((0, 1, 2), "v4"),
        ):
            pool = self._pool(ratios, _npu_window_generation=generation)
            with (
                self.subTest(ratios=ratios, generation=generation),
                self.assertRaisesRegex(ValueError, "KV layout"),
            ):
                validate(pool)

    def test_window_layout_resolves_the_row_format(self):
        fake = self._pool((0, 1, 2))
        self.assertIs(
            DSV4NPUTokenToKVPool._window_kv_layout(fake),
            NPUDSV4KVLayout.V41_SWA_FP8,
        )
        fake_v4 = self._pool((0, 4, 128))
        with patch.object(dsv4_memory_pool, "is_npu_arch35", return_value=True):
            self.assertIs(
                DSV4NPUTokenToKVPool._window_kv_layout(fake_v4),
                NPUDSV4KVLayout.V4_FP8,
            )
        with patch.object(dsv4_memory_pool, "is_npu_arch35", return_value=False):
            self.assertIs(
                DSV4NPUTokenToKVPool._window_kv_layout(fake_v4),
                NPUDSV4KVLayout.V4_BF16,
            )

    def test_pinned_generation_overrides_the_ratio_list(self):
        # A draft worker pins the V4 generation while its ratio list is empty:
        # its forward still runs the V4 sparse-attention op.
        draft = self._pool((0,), _npu_window_generation="v4")
        with patch.object(dsv4_memory_pool, "is_npu_arch35", return_value=True):
            self.assertIs(
                DSV4NPUTokenToKVPool._window_kv_layout(draft),
                NPUDSV4KVLayout.V4_FP8,
            )
            self.assertIs(
                DSV4NPUTokenToKVPool.compressed_kv_layout(draft, 1),
                NPUDSV4KVLayout.V4_FP8,
            )
        pinned_v41 = self._pool((0,), _npu_window_generation="v41")
        self.assertIs(
            DSV4NPUTokenToKVPool._window_kv_layout(pinned_v41),
            NPUDSV4KVLayout.V41_SWA_FP8,
        )

    def test_compressed_kv_layout_tags_every_ratio(self):
        fake = self._pool((0, 1, 2))
        self.assertIs(
            DSV4NPUTokenToKVPool.compressed_kv_layout(fake, 1),
            NPUDSV4KVLayout.V41_CMP_FP4,
        )
        fake_v4 = self._pool((0, 4, 128))
        with patch.object(dsv4_memory_pool, "is_npu_arch35", return_value=True):
            self.assertIs(
                DSV4NPUTokenToKVPool.compressed_kv_layout(fake_v4, 4),
                NPUDSV4KVLayout.V4_FP8,
            )
        with patch.object(dsv4_memory_pool, "is_npu_arch35", return_value=False):
            self.assertIs(
                DSV4NPUTokenToKVPool.compressed_kv_layout(fake_v4, 128),
                NPUDSV4KVLayout.V4_BF16,
            )


class TestPairStatePool(CustomTestCase):
    """The ratio-2 pending-pair state must expose the physical bank the fused
    ``ds41.compressor`` reads as ``state_cache``.

    The community factory allocates the same ring but keeps the flat
    ``page_size=1`` default, on which ``state_cache_3d`` raises; the A5 CYCLE
    ABI addresses one request bank per ``state_block_table`` row, so the NPU
    override has to turn the second-axis page size on.
    """

    def _make(self):
        fake_self = SimpleNamespace(
            num_req_slots=5,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            device="cpu",
            get_ring_size=lambda ratio: 2,
        )
        return dsv4_memory_pool.DSV4NPUTokenToKVPool._make_pair_state_pool(
            fake_self, enable_memory_saver=False
        )

    def test_pair_state_is_paged_for_the_state_cache_view(self):
        pool = self._make()
        self.assertEqual(pool.ratio, 2)
        self.assertEqual(pool.page_size, 2)
        cache = pool.state_cache_3d  # would raise on the flat default
        self.assertEqual(cache.shape[1], 2)
        self.assertEqual(cache.shape[2], 2 * (448 + 64))
        # One request bank per row: every req_pool_idx is addressable.
        self.assertGreaterEqual(cache.shape[0], 5)

    def test_pair_state_row_is_the_kv_score_pair(self):
        pool = self._make()
        # score (second half) is -inf-initialized; kv is zeroed.
        cache = pool.state_cache_3d
        self.assertTrue(torch.isneginf(cache[0, :, -1]).all())
        self.assertTrue((cache[0, :, 0] == 0).all())


class TestIndexerBufferAccessors(CustomTestCase):
    """Index K and its scale live on the per-ratio index pool.

    ``get_index_k``/``get_index_scale`` are defined by ``DSV41NPUIndexerPool``;
    the token-to-KV pool has to resolve the layer's *ratio* first and then pass
    the per-ratio ``compress_layer_id``. Reading them straight off the
    token-to-KV pool (or passing a ``compress_layer_id`` where a ``layer_id`` is
    expected) is an AttributeError / wrong-buffer bug.
    """

    def _fake(self, mapping, pools):
        return SimpleNamespace(
            layer_mapping=mapping,
            wait_layer_transfer=lambda _lid: None,
            _indexer_pool=lambda ratio: pools[ratio],
        )

    def test_routes_by_ratio_and_passes_the_per_ratio_index(self):
        seen = {}
        k_buf = torch.zeros((2, 64, 1, 64), dtype=torch.uint8)
        s_buf = torch.zeros((2, 64, 1, 4), dtype=torch.uint8)

        def serve(tag, buf):
            def fn(compress_layer_id):
                seen[tag] = compress_layer_id
                return buf

            return fn

        idx_pool = SimpleNamespace(
            get_index_k=serve("k_cid", k_buf),
            get_index_scale=serve("s_cid", s_buf),
        )
        mapping = [
            SimpleNamespace(compress_ratio=1, compress_layer_id=0),
            # Ratio 2's source is also index 0 of ITS ratio's pool.
            SimpleNamespace(compress_ratio=2, compress_layer_id=0),
        ]
        fake = self._fake(mapping, {1: idx_pool, 2: idx_pool})
        cls = dsv4_memory_pool.DSV4NPUTokenToKVPool

        self.assertIs(cls.get_index_k(fake, 1), k_buf)
        self.assertIs(cls.get_index_scale(fake, 0), s_buf)
        self.assertEqual(seen["k_cid"], 0)
        self.assertEqual(seen["s_cid"], 0)


class TestPdBufferEnumeration(CustomTestCase):
    """``get_contiguous_buf_infos`` must describe the V4.1 pools, not nothing.

    V4.1 has no C4 pool, so keying the description off ``c4_kv_pool`` returned
    an empty main component: a PD peer would register no compressed KV and
    transfer nothing. V4.1's main component is the per-ratio compressed KV
    followed by that ratio's index K then index scale, one item per full page
    (the index pools page at ``DSV41_INDEX_PAGE_SIZE``, so their item is the run
    of index pages tiling a full page).
    """

    def _pool(self, *, ratios, page_size, kv_layers=2, index_layers=1):
        kv_pools = {}
        index_pools = {}
        for ratio in ratios:
            kv_pools[ratio] = SimpleNamespace(
                kv_buffer=[
                    torch.zeros((4, page_size // ratio, 1, 320), dtype=torch.uint8)
                    for _ in range(kv_layers)
                ]
            )
            index_pools[ratio] = SimpleNamespace(
                index_k_buffer=[
                    torch.zeros((8, DSV41_INDEX_PAGE_SIZE, 1, 64), dtype=torch.uint8)
                    for _ in range(index_layers)
                ],
                index_scale_buffer=[
                    torch.zeros((8, DSV41_INDEX_PAGE_SIZE, 1, 4), dtype=torch.uint8)
                    for _ in range(index_layers)
                ],
                page_size=DSV41_INDEX_PAGE_SIZE,
            )
        fake = SimpleNamespace(
            c4_kv_pool=None,
            c128_kv_pool=None,
            kv_pools=kv_pools,
            page_size=page_size,
            _indexer_pool=lambda ratio: index_pools[ratio],
        )
        return (
            dsv4_memory_pool.DSV4NPUTokenToKVPool.get_contiguous_buf_infos(fake),
            kv_pools,
            index_pools,
        )

    def test_c128_scan_of_a_v41_pool_is_empty_instead_of_raising(self):
        fake = SimpleNamespace(c128_kv_pool=None)
        self.assertEqual(
            dsv4_memory_pool.DSV4NPUTokenToKVPool.get_c128_kv_buf_infos(fake),
            ([], [], []),
        )

    def test_each_ratio_registers_its_kv_then_index_k_then_index_scale(self):
        page_size = 256
        (ptrs, lens, items), kv_pools, index_pools = self._pool(
            ratios=(1, 2), page_size=page_size, kv_layers=2, index_layers=1
        )
        index_pages = page_size // DSV41_INDEX_PAGE_SIZE
        # Ratio 1 first (KV, K, scale), then ratio 2 -- the fixed order both PD
        # peers derive from the shared compression config. Ratio-1 compressed KV
        # item is one physical page; ratio 2 pages at half the full page.
        self.assertEqual(
            items,
            [
                page_size * 320,
                page_size * 320,
                DSV41_INDEX_PAGE_SIZE * 64 * index_pages,
                DSV41_INDEX_PAGE_SIZE * 4 * index_pages,
                (page_size // 2) * 320,
                (page_size // 2) * 320,
                DSV41_INDEX_PAGE_SIZE * 64 * (index_pages // 2),
                DSV41_INDEX_PAGE_SIZE * 4 * (index_pages // 2),
            ],
        )
        for buf, ptr in zip(
            (
                *kv_pools[1].kv_buffer,
                *index_pools[1].index_k_buffer,
                *index_pools[1].index_scale_buffer,
                *kv_pools[2].kv_buffer,
                *index_pools[2].index_k_buffer,
                *index_pools[2].index_scale_buffer,
            ),
            ptrs,
        ):
            self.assertEqual(ptr, buf.data_ptr())
        self.assertEqual(lens[0], kv_pools[1].kv_buffer[0].nbytes)

    def test_a_stage_without_low_ratios_describes_nothing(self):
        (ptrs, lens, items), _, _ = self._pool(ratios=(), page_size=128)
        self.assertEqual((ptrs, lens, items), ([], [], []))


class TestCompact1d(CustomTestCase):
    """``_stable_compact_1d``: compact into a fixed buffer without NonZero.

    The helper lives on the concrete backend since the verify/seq-metadata
    unification; the mixin owns the row-value formulas, not the compaction.
    """

    def test_dense_front_with_custom_fill(self):
        dst = torch.full((5,), 99, dtype=torch.int32)
        values = torch.tensor([10, 20, 30], dtype=torch.int64)
        keep = torch.tensor([True, False, True], dtype=torch.bool)
        DeepseekV4AscendAttnBackend._stable_compact_1d(dst, values, keep, fill=-1)
        self.assertEqual(dst.tolist(), [10, 30, -1, -1, -1])

    def test_overflow_rows_are_dropped_instead_of_raised(self):
        dst = torch.full((2,), 7, dtype=torch.int32)
        values = torch.tensor([1, 2, 3], dtype=torch.int64)
        keep = torch.tensor([True, True, True])
        DeepseekV4AscendAttnBackend._stable_compact_1d(dst, values, keep, fill=0)
        self.assertEqual(dst.tolist(), [1, 2])

    def test_size_mismatch_is_rejected(self):
        dst = torch.zeros(3, dtype=torch.int32)
        with self.assertRaises(ValueError):
            DeepseekV4AscendAttnBackend._stable_compact_1d(
                dst, torch.tensor([1, 2]), torch.tensor([True]), fill=0
            )


class TestWindowIndices(CustomTestCase):
    @staticmethod
    def _request_window(dtype):
        spec = RequestWindowSpec.create(
            num_slots=4,
            layers=1,
            page_size=4,
            capacity=16,
            workspace_rows=124,
            kv_layout=NPUDSV4KVLayout.V41_SWA_FP8,
            flat_row_bytes=4 * dtype.itemsize,
        )
        return NPURequestWindowMemory(spec, dtype=dtype, device="cpu").view

    def test_default_request_window_keeps_padded_page_size(self):
        from sglang.srt.mem_cache.kv.memory.request_window import RequestWindowMemory

        layout = KVLayout.V41
        spec = RequestWindowSpec.create(
            num_slots=2,
            layers=1,
            page_size=4,
            capacity=16,
            workspace_rows=124,
            kv_layout=layout,
        )
        memory_cls, dtype, row_bytes = DeepSeekV4TokenToKVPool._request_window_config(
            SimpleNamespace(),
            layout,
            torch.uint8,
        )
        self.assertIsNone(row_bytes)
        memory = memory_cls(spec, dtype=dtype, device="cpu")
        self.assertIs(type(memory), RequestWindowMemory)
        self.assertEqual(memory.view.state.kv_cache_total_dim, layout.bytes_per_token)
        self.assertEqual(memory.view.state.kv_buffer[0].shape[-1], layout.page_bytes(4))
        self.assertEqual(memory.view.state.dtype, torch.uint8)

    def test_packed_window_shares_rows_and_exports_only_state(self):
        for layout, nope, dtype, width in (
            (NPUDSV4KVLayout.V41_SWA_FP8, 448, torch.float8_e4m3fn, 544),
            (NPUDSV4KVLayout.V41_SWA_FP8, 512, torch.float8_e4m3fn, 640),
            (NPUDSV4KVLayout.V41_BF16, 448, torch.bfloat16, 512),
            (NPUDSV4KVLayout.V41_BF16, 512, torch.bfloat16, 576),
        ):
            pool = SimpleNamespace(
                num_req_slots=3,
                sliding_window=128,
                qk_nope_head_dim=nope,
                qk_rope_head_dim=64,
                compress_state_pools=[],
                indexer_compress_state_pools=[],
            )
            with self.subTest(layout=layout, nope=nope):
                memory_cls, storage_dtype, row_bytes = (
                    DSV4NPUTokenToKVPool._request_window_config(
                        pool, layout, torch.uint8
                    )
                )
                self.assertEqual(
                    layout.page_bytes(128, nope, 64), 128 * width * dtype.itemsize
                )
                spec = RequestWindowSpec.create(
                    num_slots=pool.num_req_slots,
                    layers=2,
                    page_size=128,
                    capacity=pool.sliding_window,
                    workspace_rows=256,
                    kv_layout=layout,
                    flat_row_bytes=row_bytes,
                )
                memory = memory_cls(spec, dtype=storage_dtype, device="cpu")
                window = memory.view
                self.assertEqual(memory.nbytes, memory.spec.nbytes)
                self.assertEqual(
                    window.state.kv_cache_total_dim, width * dtype.itemsize
                )
                pool.request_window = window
                pages = window.state.kv_buffer
                ptrs, sizes, items = DSV4NPUTokenToKVPool.get_state_buf_infos(pool)
                self.assertEqual(ptrs, [p.data_ptr() for p in pages])
                self.assertEqual(sizes, [p.nbytes for p in pages])
                self.assertEqual(items, [128 * width * dtype.itemsize] * 2)
                req = torch.tensor([1])
                staged = window.build_extend_layout(
                    req, torch.arange(128), counts=[128], window=128
                )
                window.activate(staged)
                buf = window.buffer(1)
                self.assertEqual(
                    buf.data_ptr(), window.workspace.kv_buffer[0].data_ptr()
                )
                self.assertEqual(buf.shape, (256 + 128, width))
                self.assertEqual(buf.dtype, dtype)
                buf[128:256].view(torch.uint8).fill_(17)
                window.commit(1)
                window.activate(
                    window.build_direct_layout(
                        req, torch.tensor([128]), tokens_per_req=1, window=128
                    )
                )
                ring = window.buffer(1)
                self.assertIs(window.buffer(1), ring)
                self.assertEqual(ring.data_ptr(), ptrs[1])
                self.assertEqual(ring.dtype, dtype)
                self.assertTrue((ring[128:256].view(torch.uint8) == 17).all())
                self.assertTrue((pages[0] == 0).all())
                memory.reset_rows([1])
                self.assertTrue((window.tags[:, 128:256] == -1).all())
                with self.assertRaisesRegex(RuntimeError, "workspace too small"):
                    window.activate(SimpleNamespace(size=257))

    def test_causal_window_is_left_clamped_and_none_padded(self):
        backend = _low_ratio_backend(window=4)
        batch = _batch(
            positions=[0, 1, 5],
            out_cache_loc=[0, 0, 0],
            seq_lens=[1, 2, 6],
            batch_size=3,
        )
        indices, lengths = backend._dsv41_window_indices(batch)
        self.assertEqual(indices.shape, (3, 1, 4))
        self.assertEqual(indices.dtype, torch.int32)
        # position 0 -> [0, -1, -1, -1]; position 1 -> [0, 1, -1, -1];
        # position 5 -> [2, 3, 4, 5].
        self.assertEqual(
            indices[:, 0, :].tolist(), [[0, -1, -1, -1], [0, 1, -1, -1], [2, 3, 4, 5]]
        )
        self.assertEqual(lengths[:, 0].tolist(), [1, 2, 4])

    def test_extend_window_visibility_and_commit(self):
        slots = torch.tensor([1, 2, 3])
        positions = torch.cat((torch.arange(3, 5), torch.arange(30, 50)))
        window = self._request_window(torch.float8_e4m3fn)
        for counts in ([2, 20, 0], [2, 0, 20]):
            for floors in ((0, 0), (2, 29), (5, 35)):
                with self.subTest(counts=counts, floors=floors):
                    floor = torch.tensor([floors[0]] * 2 + [floors[1]] * 20)
                    layout = window.build_extend_layout(
                        slots,
                        positions,
                        counts=counts,
                        window=8,
                        floor=floor,
                    )
                    self.assertIsInstance(layout, WindowLayout)
                    self.assertTrue(
                        torch.equal(
                            layout.write_loc,
                            torch.arange(
                                layout.history_loc.numel(),
                                layout.size,
                                dtype=torch.int32,
                            ),
                        )
                    )
                    self.assertEqual(
                        layout.size,
                        layout.history_loc.numel() + positions.numel(),
                    )
                    logical_positions = torch.cat((layout.history_pos, layout.pos))
                    for row, position in enumerate(positions.tolist()):
                        group = 0 if row < 2 else 1
                        indices = layout.indices[row, : layout.lengths[row]].long()
                        visible = logical_positions[indices]
                        expected = list(
                            range(max(0, floors[group], position - 7), position + 1)
                        )
                        self.assertEqual(sorted(visible.tolist()), expected)
                    keep = layout.commit_mask
                    commit_dst = window.row_loc(layout.req[keep], layout.pos[keep])
                    commit_tags = layout.pos[keep]
                    self.assertEqual(commit_dst.unique().numel(), 18)
                    valid = layout.history_valid
                    src = layout.history_src[valid]
                    byte_state = window.state.kv_buffer[0].view(-1, 4)
                    width = byte_state.shape[-1]
                    history = (
                        layout.history_pos[valid].byte()[:, None].expand(-1, width)
                    )
                    byte_state.index_copy_(0, src, history)
                    window.tags[0].index_copy_(0, src, layout.history_pos[valid])
                    window.activate(layout)
                    staged = window.buffer(0).view(torch.uint8)
                    staged.index_copy_(
                        0,
                        layout.write_loc.long(),
                        positions.byte()[:, None].expand(-1, width),
                    )
                    window.commit(0)
                    self.assertTrue(
                        torch.equal(window.tags[0, commit_dst], commit_tags)
                    )
                    self.assertTrue(
                        torch.equal(
                            byte_state[commit_dst],
                            commit_tags.byte()[:, None].expand(-1, width),
                        )
                    )

        for bad_counts in ([2, 19, 0], [2, 21, 0]):
            with (
                self.subTest(counts=bad_counts),
                self.assertRaisesRegex(ValueError, "rows for"),
            ):
                window.build_extend_layout(
                    slots, positions, counts=bad_counts, window=8
                )
        with self.assertRaisesRegex(ValueError, "request slots"):
            window.build_extend_layout(
                slots[:2], positions, counts=[2, 20, 0], window=8
            )

    def test_extend_commit_suffix_and_device_counts(self):
        req = torch.tensor([3, 1])
        pos = torch.cat((torch.arange(20), torch.arange(2)))
        for counts in ([20, 2], torch.tensor([20, 2])):
            window = self._request_window(torch.float8_e4m3fn)
            layout = window.build_extend_layout(req, pos, counts=counts, window=8)
            self.assertEqual(layout.commit_mask.tolist(), [False] * 4 + [True] * 18)
            window.activate(layout)
            data = torch.arange(22, dtype=torch.uint8)[:, None].expand(-1, 4)
            window.buffer(0).view(torch.uint8)[layout.write_loc.long()] = data
            window.commit(0)
            dst = window.row_loc(layout.req[4:], pos[4:])
            self.assertTrue(
                torch.equal(window.state.kv_buffer[0].view(-1, 4)[dst], data[4:])
            )
            self.assertTrue(torch.equal(window.tags[0, dst], pos[4:]))

    def test_incompatible_commit_does_not_modify_layout(self):
        window = self._request_window(torch.float8_e4m3fn)
        req, pos = torch.tensor([1, 2]), torch.arange(24)
        layout = window.build_extend_layout(req, pos, counts=[12, 12], window=8)
        other = window.build_extend_layout(
            req.flip(0), pos + 1, counts=[20, 4], window=8
        )
        before = layout.req.clone()
        with self.assertRaisesRegex(ValueError, "commit geometry"):
            layout.copy_(other)
        self.assertTrue(torch.equal(layout.req, before))

    def test_buffers_are_reused_when_the_row_count_matches(self):
        backend = _low_ratio_backend(window=4)
        batch = _batch(
            positions=[0, 1], out_cache_loc=[0, 0], seq_lens=[1, 2], batch_size=2
        )
        first, lengths_first = backend._dsv41_window_indices(batch)
        second, lengths_second = backend._dsv41_window_indices(batch)
        self.assertIs(first, second)
        self.assertIs(lengths_first, lengths_second)

    def test_dummy_history_skips_empty_groups(self):
        window = self._request_window(torch.float8_e4m3fn)
        layout = window.build_extend_layout(
            torch.tensor([0, 1]), torch.arange(16, 18), counts=[2, 0], window=16
        )
        window.activate(layout)
        window.initialize_dummy_history()
        self.assertEqual(window.tags[0, :16].tolist(), list(range(16)))

    def test_direct_pages_resolve_shared_ring_rows(self):
        from sglang.srt.mem_cache.dsv41_request_window import direct_window_layout

        window = self._request_window(torch.float8_e4m3fn)
        req = torch.tensor([3, 1])
        pos = torch.tensor([15, 16, 17, 1, 2, 3])
        layout = window.build_direct_layout(req, pos, tokens_per_req=3, window=8)
        reference = direct_window_layout(
            req.repeat_interleave(3), pos, capacity=window.capacity, window=8
        )
        local = layout.indices.long()
        pages = layout.page_table.repeat_interleave(3, dim=0)
        physical = pages.gather(1, local.clamp_min(0) // window.page_size)
        rows = physical * window.page_size + local % window.page_size
        self.assertTrue(torch.equal(rows.masked_fill(local < 0, -1), reference.indices))
        self.assertTrue(torch.equal(layout.write_loc, reference.write_loc))
        self.assertTrue(torch.equal(layout.lengths, reference.lengths))

    def test_direct_layout_refresh_preserves_addresses(self):
        window = self._request_window(torch.float8_e4m3fn)
        live = torch.tensor([True] * 3 + [False] * 6)
        layout = window.build_direct_layout(
            torch.tensor([1, 0, 0]),
            torch.cat((torch.arange(8, 11), torch.zeros(6, dtype=torch.int64))),
            tokens_per_req=3,
            window=8,
            live=live,
        )
        self.assertEqual(layout.lengths.tolist(), [8, 8, 8, 0, 0, 0, 0, 0, 0])
        self.assertTrue(torch.equal(layout.commit_mask, live))
        self.assertTrue((layout.write_loc[~live] == window.sink_row).all())
        pointers = {
            name: getattr(layout, name).data_ptr()
            for name in layout.__struct_fields__
            if torch.is_tensor(getattr(layout, name))
        }
        refreshed = window.build_direct_layout(
            torch.tensor([2, 3, 0]),
            torch.cat(
                (
                    torch.arange(20, 23),
                    torch.arange(40, 43),
                    torch.zeros(3, dtype=torch.int64),
                )
            ),
            tokens_per_req=3,
            window=8,
            live=torch.tensor([True] * 6 + [False] * 3),
        )
        layout.copy_(refreshed)
        for name, address in pointers.items():
            self.assertEqual(getattr(layout, name).data_ptr(), address)
            self.assertTrue(
                torch.equal(getattr(layout, name), getattr(refreshed, name))
            )
        self.assertEqual(layout.req.tolist(), [2] * 3 + [3] * 3 + [0] * 3)

    def test_staged_history_check_after_capture(self):
        window = self._request_window(torch.float8_e4m3fn)
        staged = window.build_extend_layout(
            torch.tensor([2, 3]),
            torch.cat((torch.arange(20, 23), torch.arange(40, 43))),
            counts=[3, 3],
            window=8,
        )
        window.activate(staged)
        with (
            patch.object(
                dsv41_request_window, "get_is_capture_mode", return_value=True
            ),
            patch.object(
                dsv41_request_window,
                "resolve_level",
                return_value=dsv41_request_window.InvariantCheckLevel.WARN,
            ),
            patch.object(dsv41_request_window, "expect") as validate,
        ):
            staged_rows = window.buffer(0)
            self.assertIs(window.buffer(0), staged_rows)
            self.assertEqual(window.prepared, (0, True))
            validate.assert_not_called()
            with patch.object(
                dsv41_request_window, "get_is_capture_mode", return_value=False
            ):
                with patch.object(
                    dsv41_request_window,
                    "is_device_stream_capturing",
                    return_value=True,
                ):
                    window.buffer(0)
                    validate.assert_not_called()
                window.buffer(0)
            self.assertEqual(window.prepared, (0, False))
            validate.assert_called_once()

    def test_ragged_graph_only_writes_live_requests(self):
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        window = self._request_window(torch.float8_e4m3fn)
        ragged = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=[2, 1, 3], grid=[8], device=torch.device("cpu")
        )
        ctrl = NPURequestWindowController(
            window=window,
            page_size=4,
            sliding_window=8,
            device=torch.device("cpu"),
            graph_tokens_per_req=3,
        )
        fb = SimpleNamespace(
            forward_mode=dsv4_backend.ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor([3, 1, 0]),
            positions=torch.arange(8),
            out_cache_loc=torch.arange(4, 12),
            num_padding=1,
            spec_info=SimpleNamespace(draft_token_num=3),
        )
        fm = SimpleNamespace()
        ctrl.init_forward(fm, fb, ragged_layout=ragged, graph_shape=(8, 3))
        self.assertEqual(
            fm.request_window_layout.commit_mask.tolist(), [True] * 3 + [False] * 5
        )
        fb.out_cache_loc[0] = ctrl.page_size - 1
        ctrl.refresh_graph_in_graph(
            fm.request_window_layout, fb, raw_bs=1, ragged_layout=ragged
        )
        self.assertEqual(
            fm.request_window_layout.commit_mask.tolist(), [False, True] + [False] * 6
        )
        fb.out_cache_loc[0] = ctrl.page_size
        ctrl.init_forward(fm, fb, ragged_layout=ragged)
        self.assertEqual(
            fm.request_window_layout.commit_mask.tolist(), [True] * 6 + [False] * 2
        )

    def test_controller_switch_and_graph_refresh(self):
        window = self._request_window(torch.float8_e4m3fn)
        controller = NPURequestWindowController(
            window=window,
            page_size=4,
            sliding_window=8,
            device=torch.device("cpu"),
            graph_tokens_per_req=3,
        )
        for mode, width in (
            (dsv4_backend.ForwardMode.DECODE, 1),
            (dsv4_backend.ForwardMode.TARGET_VERIFY, 3),
        ):
            fb = SimpleNamespace(
                forward_mode=mode,
                batch_size=3,
                spec_info=SimpleNamespace(draft_token_num=width),
                req_pool_indices_cpu=torch.tensor([1, 0, 0]),
                positions=torch.arange(10, 10 + 3 * width),
                out_cache_loc=torch.tensor([4] * width + [0] * (2 * width)),
                seq_lens_cpu=torch.tensor([10 + width, 0, 0]),
            )
            fm = SimpleNamespace()
            active = window.layout
            prepared = window.prepared
            controller.init_forward(fm, fb)
            self.assertIs(window.layout, active)
            self.assertEqual(window.prepared, prepared)
            self.assertIs(fm.swa_loc, fm.request_window_layout.write_loc)
            backend = _low_ratio_backend(window=8)
            backend.request_window = window
            backend.request_window_controller = controller
            backend.forward_metadata = fm
            self.assertIs(backend.get_swa_out_cache_loc(fb), fm.swa_loc)
            self.assertIs(window.layout, fm.request_window_layout)
            self.assertTrue(window.layout.direct)
            self.assertTrue((fm.swa_loc[width:] == window.sink_row).all())
            self.assertTrue((window.layout.lengths[width:] == 0).all())

            tail_fb = SimpleNamespace(**vars(fb))
            tail_fb.positions = fb.positions + 1
            tail_fm = SimpleNamespace()
            controller.init_forward(tail_fm, tail_fb)
            self.assertIs(window.layout, fm.request_window_layout)
            tail_fm.late_layer_tail = SimpleNamespace(positions=tail_fb.positions)
            tail_fm.full_out_cache_loc = tail_fb.out_cache_loc
            backend.enable_decoder_swa_bounded_replay = True
            backend._build_npu_forward_metadata = MagicMock(return_value=fm)
            backend._build_late_layer_tail_metadata = MagicMock(return_value=tail_fm)
            window.activate(tail_fm.request_window_layout)
            backend.init_forward_metadata(
                SimpleNamespace(forward_mode=dsv4_backend.ForwardMode.EXTEND)
            )
            self.assertIs(window.layout, fm.request_window_layout)
            positions = fb.positions
            saved = backend.enter_late_layer_tail(fb)
            self.assertIs(window.layout, tail_fm.request_window_layout)
            backend.exit_late_layer_tail(saved, fb)
            self.assertIs(window.layout, fm.request_window_layout)
            self.assertIs(fb.positions, positions)
            idle_fb = SimpleNamespace(
                forward_mode=dsv4_backend.ForwardMode.IDLE,
                out_cache_loc=torch.zeros(1),
            )
            idle_loc = torch.tensor([8])
            with patch.object(
                window, "activate_idle", return_value=idle_loc
            ) as activate_idle:
                self.assertIs(backend.get_swa_out_cache_loc(idle_fb), idle_loc)
                activate_idle.assert_called_once_with(1)

            fb.req_pool_indices = torch.tensor([1, 2, 3])
            fb.out_cache_loc.fill_(4)
            fb.num_padding = 1
            active = window.layout
            controller.init_forward(fm, fb, graph_shape=(3 * width, width))
            self.assertIs(window.layout, active)
            graph_layout = fm.request_window_layout
            self.assertEqual(
                fm.dsv41_win_sparse_indices.data_ptr(), graph_layout.indices.data_ptr()
            )
            self.assertEqual(
                fm.dsv41_win_topk_length.data_ptr(), graph_layout.lengths.data_ptr()
            )
            backend._activate_request_window()
            self.assertIs(window.layout, graph_layout)
            pointers = {
                name: getattr(graph_layout, name).data_ptr()
                for name in graph_layout.__struct_fields__
                if torch.is_tensor(getattr(graph_layout, name))
            }
            expected = torch.tensor([True] * (2 * width) + [False] * width)
            self.assertTrue(torch.equal(graph_layout.commit_mask, expected))
            for raw_bs, idle, short in (
                (2, False, False),
                (0, False, False),
                (2, True, False),
                (2, False, True),
            ):
                fb.positions = torch.arange(10, 10 + 3 * width)
                if short:
                    fb.positions = fb.positions[:width]
                controller.refresh_graph_in_graph(
                    graph_layout, fb, raw_bs=raw_bs, is_idle=idle
                )
                live = (
                    expected
                    if raw_bs and not idle and not short
                    else torch.zeros(3 * width, dtype=torch.bool)
                )
                self.assertTrue(torch.equal(graph_layout.commit_mask, live))
                self.assertTrue((graph_layout.lengths[~live] == 0).all())
                self.assertTrue(
                    (graph_layout.write_loc[~live] == window.sink_row).all()
                )
                for name, address in pointers.items():
                    self.assertEqual(getattr(graph_layout, name).data_ptr(), address)
            fb.positions = torch.arange(10, 10 + 3 * width)
            controller.refresh_graph_in_graph(graph_layout, fb, raw_bs=3)
            self.assertTrue(graph_layout.commit_mask.all())
            self.assertIs(fm.swa_page_table, graph_layout.page_table)
            self.assertEqual(
                fm.swa_page_table.shape, (3, window.capacity // window.page_size)
            )
            incompatible = window.build_direct_layout(
                torch.tensor([1, 2, 3]),
                fb.positions,
                tokens_per_req=width,
                window=7,
            )
            with self.assertRaisesRegex(ValueError, "geometry"):
                graph_layout.copy_(incompatible)


class TestCompressedTopkLength(CustomTestCase):
    def test_lengths_follow_the_compressed_position_and_are_capped(self):
        backend = _low_ratio_backend()
        backend._dsv4_index_topk = 3
        batch = _batch(
            positions=[1, 5, 20],
            out_cache_loc=[0, 0, 0],
            seq_lens=[2, 6, 21],
            batch_size=3,
        )
        self.assertEqual(
            backend._dsv41_cmp_topk_length(batch, 2)[:, 0].tolist(), [1, 3, 3]
        )
        self.assertEqual(
            backend._dsv41_cmp_topk_length(batch, 1)[:, 0].tolist(), [2, 3, 3]
        )


class TestRatioMetadata(CustomTestCase):
    """``_build_dsv41_ratio_metadata`` derives slots as ``full_loc // ratio``."""

    def _build(self, ratio, batch, block_tables=None):
        return _eager_ratio_metadata(batch, (ratio,), block_tables=block_tables)

    def test_ratio2_prefill_compacts_group_closers(self):
        # positions 0..5 all live (one request), out slots >= one page so the
        # reserved page-0 filter keeps them.
        batch = _batch(
            positions=[0, 1, 2, 3, 4, 5],
            out_cache_loc=[200, 201, 202, 203, 204, 205],
            seq_lens=[6],
            batch_size=1,
        )
        fm = self._build(2, batch)
        # Rows exist for the group-closing tokens (odd positions).
        self.assertEqual(fm.c2_loc.tolist(), [100, 101, 102, -1])
        self.assertEqual(fm.positions_cmp_padding_c2.tolist(), [0, 2, 4, 0])
        # No per-step compressed-length metadata copy: seqused_k /
        # cmp_residual_k are derived from seq_lens where they are consumed.
        self.assertFalse(hasattr(fm, "dsv41_cmp_seq_lens_c2"))
        self.assertFalse(hasattr(fm, "dsv41_cmp_seq_remainders_c2"))

        batch.encoder_swa_compress_rows = torch.tensor([2, 3, 4, 5])
        fm = self._build(2, batch)
        self.assertEqual(fm.c2_loc.tolist(), [-1, 101, 102, -1])
        self.assertEqual(fm.positions_cmp_padding_c2.tolist(), [0, 2, 4, 0])

    def test_ratio2_decode_keeps_a_per_request_row(self):
        # Two requests decoding one token each; only request 0 closes a pair.
        batch = _batch(
            positions=[3, 4], out_cache_loc=[205, 208], seq_lens=[4, 5], batch_size=2
        )
        fm = self._build(2, batch)
        self.assertEqual(fm.c2_loc.tolist(), [102, -1])
        self.assertEqual(fm.positions_cmp_padding_c2.tolist(), [2, 0])

    def test_ratio1_keeps_per_token_rows(self):
        # ratio 1 has no fused compressor: rows stay per-token, slots are the
        # full slots themselves.
        batch = _batch(
            positions=[0, 1, 2],
            out_cache_loc=[200, 201, 202],
            seq_lens=[3],
            batch_size=1,
        )
        fm = self._build(1, batch)
        self.assertEqual(fm.c1_loc.tolist(), [200, 201, 202])
        self.assertEqual(fm.positions_cmp_padding_c1.tolist(), [0, 1, 2])
        batch.encoder_swa_compress_rows = torch.tensor([0, 2])
        fm = self._build(1, batch)
        self.assertEqual(fm.c1_loc.tolist(), [200, -1, 202])
        self.assertEqual(fm.positions_cmp_padding_c1.tolist(), [0, 0, 2])

    def test_padding_rows_are_skipped(self):
        # out_cache_loc 0 marks a DP padding row; it must never become a slot.
        batch = _batch(
            positions=[0, 0], out_cache_loc=[200, 0], seq_lens=[1, 0], batch_size=2
        )
        fm = self._build(1, batch)
        self.assertEqual(fm.c1_loc.tolist(), [200, -1])

    def test_ratio1_keeps_token_order_when_a_row_is_dropped(self):
        # ratio 1's latent is the plain wkv projection, so row i is token i:
        # a gap becomes -1 in place; compacting would shift later rows onto
        # the wrong latent row.
        batch = _batch(
            positions=[0, 1, 2],
            out_cache_loc=[200, 0, 202],
            seq_lens=[1, 0, 3],
            batch_size=3,
        )
        fm = self._build(1, batch)
        self.assertEqual(fm.c1_loc.tolist(), [200, -1, 202])
        self.assertEqual(fm.positions_cmp_padding_c1.tolist(), [0, 0, 2])

    def test_compressed_page_table_aliases_the_full_one(self):
        block_tables = torch.tensor([[7, 8]], dtype=torch.int32)
        batch = _batch(positions=[1], out_cache_loc=[201], seq_lens=[2], batch_size=1)
        fm = self._build(2, batch, block_tables=block_tables)
        self.assertIs(fm.c2_page_table, block_tables)
        # (page_size // ratio) // DSV41_INDEX_PAGE_SIZE index pages per full page.
        pages_per_full = (128 // 2) // DSV41_INDEX_PAGE_SIZE
        self.assertEqual(pages_per_full, 1)
        self.assertIs(fm.c2_index_page_table, block_tables)

    def test_index_page_table_expands_to_the_index_pool_page(self):
        # Full page p owns the CONSECUTIVE index pages [k*p, k*p + k); repeating
        # the full id would score the wrong K.
        block_tables = torch.tensor([[7, 8]], dtype=torch.int32)
        batch = _batch(positions=[1], out_cache_loc=[201], seq_lens=[2], batch_size=1)
        fm = self._build(1, batch, block_tables=block_tables)
        blocks_per_page = (128 // 1) // DSV41_INDEX_PAGE_SIZE
        self.assertEqual(blocks_per_page, 2)
        self.assertEqual(fm.c1_index_page_table.tolist(), [[14, 15, 16, 17]])


class TestGraphBuffers(CustomTestCase):
    def test_init_allocates_stable_buffers_and_dispatch_tables(self):
        backend = _low_ratio_backend()
        metadata = SimpleNamespace(
            block_tables=torch.zeros((4, 2), dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.arange(5, dtype=torch.int32),
        )
        metadata.kernel_metadata = {}
        _seed_graph_index_page_tables(backend, bs=4, cols=2)
        backend._init_dsv41_graph_metadata(metadata, bs=4, device="cpu", num_tokens=4)

        # Decode bucket: one row per request, tail filled with the skip sentinel.
        self.assertEqual(metadata.c1_loc.shape, (4,))
        self.assertTrue(torch.all(metadata.c1_loc == -1))
        self.assertEqual(metadata.positions_cmp_padding_c1.shape, (4,))
        self.assertEqual(metadata.dsv41_win_sparse_indices.shape, (4, 1, 128))
        self.assertEqual(metadata.dsv41_win_topk_length.shape, (4, 1))
        self.assertEqual(metadata.dsv41_cmp_topk_length_c2.shape, (4, 1))
        # MQSMLA metadata is (2 * cube cores,), not the V4 fixed 1024.
        self.assertEqual(metadata.kernel_metadata["win_metadata"].shape, (48,))
        self.assertEqual(metadata.kernel_metadata["c1a_metadata"].shape, (48,))
        self.assertEqual(metadata.kernel_metadata["c2a_metadata"].shape, (48,))
        # QLI metadata is the fixed 1024.
        self.assertEqual(metadata.kernel_metadata["c1a_qli_metadata"].shape, (1024,))
        self.assertEqual(metadata.kernel_metadata["c2a_qli_metadata"].shape, (1024,))

        metadata.request_window_layout = SimpleNamespace()
        indices = metadata.dsv41_win_sparse_indices
        lengths = metadata.dsv41_win_topk_length
        lengths.fill_(3)
        backend._init_dsv41_graph_metadata(metadata, bs=4, device="cpu", num_tokens=4)
        self.assertIs(metadata.dsv41_win_sparse_indices, indices)
        self.assertIs(metadata.dsv41_win_topk_length, lengths)
        self.assertTrue((lengths == 3).all())

    def test_graph_index_page_table_is_a_shared_graph_buffer_row_slice(self):
        backend = _low_ratio_backend()
        block_tables = torch.tensor([[7, 8]], dtype=torch.int32)
        metadata = SimpleNamespace(
            block_tables=block_tables,
            actual_seq_lengths_q_pa=torch.arange(2, dtype=torch.int32),
            kernel_metadata={},
        )
        _seed_graph_index_page_tables(backend, bs=1, cols=2)
        backend._init_dsv41_graph_metadata(metadata, bs=1, device="cpu", num_tokens=1)
        # ratio 2 pages at the full granule (k=1): its slice aliases the shared
        # graph buffer's storage, never the block-table alias.
        self.assertIsNot(metadata.c2_index_page_table, block_tables)
        self.assertEqual(metadata.c2_index_page_table.shape, (1, 2))
        shared = backend.graph_metadata["dsv41_index_page_table_c2"]
        self.assertEqual(metadata.c2_index_page_table.data_ptr(), shared.data_ptr())
        # ratio 1 needs two index pages per full page -> widened row [2p, 2p+1].
        self.assertEqual(metadata.c1_index_page_table.shape, (1, 4))

    def test_replay_refresh_expands_the_index_page_table(self):
        backend = _low_ratio_backend()
        backend.page_size = 128
        metadata = SimpleNamespace(
            block_tables=torch.tensor([[7, 8]], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.arange(2, dtype=torch.int32),
            kernel_metadata={},
        )
        _seed_graph_index_page_tables(backend, bs=1, cols=2)
        backend._init_dsv41_graph_metadata(metadata, bs=1, device="cpu", num_tokens=1)
        c1_pt_before = metadata.c1_index_page_table
        batch = _batch(positions=[1], out_cache_loc=[201], seq_lens=[2], batch_size=1)
        backend.forward_metadata = metadata
        ctx = SimpleNamespace(
            fm=metadata,
            bs=1,
            live_seq_lens=torch.tensor([2], dtype=torch.int32),
            forward_batch=batch,
        )
        # The unified replay refresh expands the index page tables before the
        # mode-specific rows (the 1d refresh no longer does it itself).
        backend._refresh_graph_dsv41_index_page_tables(metadata)
        backend._refresh_graph_dsv41_1d(ctx)
        # Address is stable (the captured graph holds it) and the content is the
        # [k*p, k*p + k) expansion of the refreshed block table.
        self.assertIs(metadata.c1_index_page_table, c1_pt_before)
        self.assertEqual(metadata.c1_index_page_table.tolist(), [[14, 15, 16, 17]])
        self.assertEqual(metadata.c2_index_page_table.tolist(), [[7, 8]])

    def test_compressed_side_reuses_the_full_page_table(self):
        """``cmp_block_table`` is the FULL table: page id == compressed page id.

        The compressed pools keep the FULL page numbering, so the shared
        ``block_tables`` serves both the MQSMLA compressed side and the
        index-page expansion; rebinding it instead of refreshing in place
        would leave these aliases pointing at capture-time pages.
        """
        backend = _low_ratio_backend()
        block_tables = torch.tensor([[7, 8]], dtype=torch.int32)
        metadata = SimpleNamespace(
            block_tables=block_tables,
            actual_seq_lengths_q_pa=torch.arange(2, dtype=torch.int32),
            kernel_metadata={},
        )
        _seed_graph_index_page_tables(backend, bs=1, cols=2)
        backend._init_dsv41_graph_metadata(metadata, bs=1, device="cpu", num_tokens=1)
        self.assertIs(metadata.c1_page_table, block_tables)
        self.assertIs(metadata.c2_page_table, block_tables)

    def test_replay_refresh_expands_the_refreshed_table_not_a_capture_snapshot(self):
        backend = _low_ratio_backend()
        backend.page_size = 128
        block_tables = torch.tensor([[7, 8]], dtype=torch.int32)
        metadata = SimpleNamespace(
            block_tables=block_tables,
            actual_seq_lengths_q_pa=torch.arange(2, dtype=torch.int32),
            kernel_metadata={},
        )
        _seed_graph_index_page_tables(backend, bs=1, cols=2)
        backend._init_dsv41_graph_metadata(metadata, bs=1, device="cpu", num_tokens=1)
        # The parent's replay refresh rewrites the shared table in place.
        block_tables[0, 0] = 9
        backend.forward_metadata = metadata
        batch = _batch(positions=[1], out_cache_loc=[201], seq_lens=[2], batch_size=1)
        ctx = SimpleNamespace(
            fm=metadata,
            bs=1,
            live_seq_lens=torch.tensor([2], dtype=torch.int32),
            forward_batch=batch,
        )
        backend._refresh_graph_dsv41_index_page_tables(metadata)
        backend._refresh_graph_dsv41_1d(ctx)
        # ratio 2 pages 1:1, ratio 1 expands each full page into two index pages.
        self.assertEqual(metadata.c2_index_page_table.tolist(), [[9, 8]])
        self.assertEqual(metadata.c1_index_page_table.tolist(), [[18, 19, 16, 17]])

    def test_replay_refresh_writes_into_the_same_buffers(self):
        backend = _low_ratio_backend()
        metadata = SimpleNamespace(
            block_tables=torch.zeros((2, 2), dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.arange(0, 3, dtype=torch.int32),
        )
        metadata.kernel_metadata = {}
        _seed_graph_index_page_tables(backend, bs=2, cols=2)
        backend._init_dsv41_graph_metadata(metadata, bs=2, device="cpu", num_tokens=2)
        loc_before = metadata.c1_loc
        win_before = metadata.dsv41_win_sparse_indices

        backend.forward_metadata = metadata
        batch = _batch(
            positions=[3, 4], out_cache_loc=[205, 208], seq_lens=[4, 5], batch_size=2
        )
        ctx = SimpleNamespace(
            fm=metadata,
            bs=2,
            live_seq_lens=torch.tensor([4, 5], dtype=torch.int32),
            forward_batch=batch,
        )
        backend._refresh_graph_dsv41_1d(ctx)
        # The dispatch-table pass refreshes the window index / length buffers.
        backend._dsv41_attention_kernel_metadata(batch)

        # Addresses are stable (the captured graph holds them) and the contents
        # match the eager derivation.
        self.assertIs(metadata.c1_loc, loc_before)
        self.assertIs(metadata.dsv41_win_sparse_indices, win_before)
        self.assertEqual(metadata.c1_loc.tolist(), [205, 208])
        self.assertEqual(metadata.c2_loc.tolist(), [102, -1])
        self.assertEqual(metadata.dsv41_win_topk_length.tolist(), [[4], [5]])
        # Window = [max(0, p - window + 1), p]; with window=128 both rows start
        # at 0 and the tail is the -1 pad.
        self.assertEqual(
            metadata.dsv41_win_sparse_indices[0, 0, :5].tolist(), [0, 1, 2, 3, -1]
        )
        self.assertEqual(
            metadata.dsv41_win_sparse_indices[1, 0, :6].tolist(), [0, 1, 2, 3, 4, -1]
        )
        self.assertEqual(metadata.dsv41_cmp_topk_length_c2.tolist(), [[2], [2]])

    def test_verify_candidate_metadata_has_one_length_per_query(self):
        backend = _low_ratio_backend(ratios=(1, 2, 1))
        backend._dsv41_candidate_source_layer = 1
        backend._dsv41_index_source_layers = (1, 3)
        backend._dsv41_candidate_block_size = 8
        backend._dsv41_candidate_topk_blocks = 16

        def schedule(*, candidate_block_length, cu_seqlens_q, **kwargs):
            self.assertEqual(candidate_block_length.numel(), int(cu_seqlens_q[-1]))
            return torch.zeros(1024, dtype=torch.int32)

        with patch.object(
            DS41, "quant_sparse_lightning_indexer_metadata_dsl", schedule
        ):
            for bs, width in ((1, 1), (1, 2), (2, 6)):
                with self.subTest(bs=bs, width=width):
                    metadata = SimpleNamespace(
                        block_tables=torch.zeros((bs, 2), dtype=torch.int32),
                        actual_seq_lengths_q_pa=torch.arange(bs + 1, dtype=torch.int32)
                        * width,
                        kernel_metadata={},
                    )
                    _seed_graph_index_page_tables(backend, bs=bs, cols=2)
                    backend._init_dsv41_graph_metadata(
                        metadata, bs, "cpu", num_tokens=bs * width
                    )

    def test_a3_graph_metadata_sizes_dynamically_and_updates_in_place(self):
        for meta_len in (1024, 2048):
            with self.subTest(meta_len=meta_len):
                backend = _low_ratio_backend(ratios=(1, 2))
                _seed_graph_index_page_tables(backend, bs=4, cols=2)
                produced = []

                def stub_metadata(*args, batch_size, has_cmp_kv, cmp_ratio, **kwargs):
                    val = len(produced) + 1
                    tensor = torch.full(
                        (meta_len,),
                        val * 100 + batch_size * 10 + cmp_ratio + int(has_cmp_kv),
                        dtype=torch.int32,
                    )
                    produced.append(tensor)
                    return tensor

                a3_ops = SimpleNamespace(metadata=stub_metadata)
                expected_keys = ("win_metadata", "c1a_metadata", "c2a_metadata")
                with (
                    patch.object(dsv4_backend, "is_npu_arch35", return_value=False),
                    patch.object(dsv4_backend, "_dsv41_a3_ops", return_value=a3_ops),
                ):
                    meta_bs1 = SimpleNamespace(
                        block_tables=torch.zeros((1, 2), dtype=torch.int32),
                        actual_seq_lengths_q_pa=torch.arange(2, dtype=torch.int32),
                        actual_seq_lengths_kv=torch.tensor([16], dtype=torch.int32),
                        kernel_metadata={},
                    )
                    backend._init_dsv41_graph_metadata(meta_bs1, 1, "cpu", num_tokens=1)

                    self.assertEqual(set(meta_bs1.kernel_metadata), set(expected_keys))
                    self.assertEqual(len(produced), 3)
                    captured_bufs = {}
                    captured_ptrs = {}
                    for k, expected in zip(expected_keys, produced):
                        buf = meta_bs1.kernel_metadata[k]
                        self.assertEqual(buf.shape, (meta_len,))
                        self.assertEqual(buf.dtype, torch.int32)
                        self.assertIsNot(buf, expected)
                        self.assertTrue(torch.equal(buf, expected))
                        captured_bufs[k] = buf
                        captured_ptrs[k] = buf.data_ptr()

                    # Refreshing another bucket of the same metadata shape must
                    # reuse and update the same persistent buffer storage in place.
                    produced.clear()
                    meta_bs2 = SimpleNamespace(
                        block_tables=torch.zeros((2, 2), dtype=torch.int32),
                        actual_seq_lengths_q_pa=torch.arange(3, dtype=torch.int32),
                        actual_seq_lengths_kv=torch.tensor([32, 48], dtype=torch.int32),
                        kernel_metadata={},
                    )
                    backend._init_dsv41_graph_metadata(meta_bs2, 2, "cpu", num_tokens=2)

                    self.assertEqual(len(produced), 3)
                    for k, expected in zip(expected_keys, produced):
                        refreshed = meta_bs2.kernel_metadata[k]
                        self.assertIs(refreshed, captured_bufs[k])
                        self.assertEqual(refreshed.data_ptr(), captured_ptrs[k])
                        self.assertTrue(torch.equal(refreshed, expected))


class TestSinks(CustomTestCase):
    def test_missing_sink_becomes_an_explicit_zero_tensor(self):
        backend = _low_ratio_backend()
        sinks = backend._dsv41_attention_sinks(None, torch.device("cpu"), 64)
        self.assertEqual(sinks.shape, (64,))
        self.assertEqual(sinks.dtype, torch.float32)
        self.assertEqual(sinks.abs().sum().item(), 0.0)
        # Cached, so the graph sees one stable tensor.
        self.assertIs(
            sinks, backend._dsv41_attention_sinks(None, torch.device("cpu"), 64)
        )

    def test_provided_sink_is_flattened_and_cast(self):
        backend = _low_ratio_backend()
        sink = torch.arange(64, dtype=torch.float16).unsqueeze(0)
        out = backend._dsv41_attention_sinks(sink, torch.device("cpu"), 64)
        self.assertEqual(out.shape, (64,))
        self.assertEqual(out.dtype, torch.float32)


class TestForwardDispatch(CustomTestCase):
    def _batch_for_dispatch(self):
        return SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))

    def test_ratio_outside_the_generation_is_rejected(self):
        backend = _low_ratio_backend()
        backend._forward_low_ratio_attention = MagicMock()
        with self.assertRaises(ValueError):
            backend.forward(
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1),
                SimpleNamespace(layer_id=0),
                self._batch_for_dispatch(),
                compress_ratio=4,
                save_kv_cache=False,
            )

    def test_low_ratios_go_through_the_mqsmla_path(self):
        backend = _low_ratio_backend()
        backend._forward_low_ratio_attention = MagicMock(return_value="OUT")
        q = torch.zeros(1)
        layer = SimpleNamespace(layer_id=0)
        batch = self._batch_for_dispatch()
        for ratio in (0, 1, 2):
            self.assertEqual(
                backend.forward(
                    q,
                    torch.zeros(1),
                    torch.zeros(1),
                    layer,
                    batch,
                    compress_ratio=ratio,
                    save_kv_cache=False,
                ),
                "OUT",
            )
        self.assertEqual(backend._forward_low_ratio_attention.call_count, 3)

    def test_v4_backend_still_rejects_v41_ratios(self):
        backend = _low_ratio_backend(ratios=())
        with self.assertRaises(ValueError):
            backend.forward(
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1),
                SimpleNamespace(layer_id=0),
                self._batch_for_dispatch(),
                compress_ratio=1,
                save_kv_cache=False,
            )


class TestIndexerTPShard(CustomTestCase):
    def setUp(self):
        self.parallel = SimpleNamespace(
            attn_tp_size=2,
            attn_tp_rank=0,
            attn_tp_group=SimpleNamespace(),
            attn_cp_size=1,
            attn_dcp_size=1,
        )
        self.enterContext(
            patch.object(dsv4_backend, "is_npu_arch35", return_value=False)
        )
        self.enterContext(
            patch.object(dsv4_backend, "get_parallel", return_value=self.parallel)
        )
        self.flag = dsv4_backend.envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD
        self.enterContext(self.flag.override(True))

    def _prefill(self, requests, mode=ForwardMode.EXTEND):
        backend = _low_ratio_backend()
        offsets = [0]
        positions = []
        for prefix, rows in requests:
            offsets.append(offsets[-1] + rows)
            positions.extend(range(prefix, prefix + rows))
        batch = _batch(
            positions=positions,
            out_cache_loc=range(128, 128 + len(positions)),
            seq_lens=[prefix + rows for prefix, rows in requests],
            batch_size=len(requests),
        )
        batch.forward_mode = mode
        fm = backend.forward_metadata
        fm.actual_seq_lengths_q_pa = torch.tensor(offsets, dtype=torch.int32)
        fm.actual_seq_lengths_q_pa_cpu = fm.actual_seq_lengths_q_pa
        fm.block_tables = torch.arange(16 * len(requests), dtype=torch.int32).view(
            -1, 16
        )
        backend._build_low_ratio_compress_metadata(batch)
        return backend, batch

    def test_full_and_sparse_match_replicated_rows(self):
        # Encode each row's identity and last visible key in the operator output.
        # A wrong Q/W/position slice, KV rebase or candidate slice changes it.
        def score(q, k, w, topk, candidates=None, **kw):
            ratio = kw["cmp_ratio"]
            n = q.shape[0]
            self.assertGreater(n, 0)
            cu = kw["cu_seqlens_q"].tolist()
            self.assertEqual((cu[0], cu[-1]), (0, n))
            self.assertEqual(kw["block_table"].shape[0], len(cu) - 1)
            end = kw["seqused_k"] * ratio
            if ratio > 1:
                end = end + kw["cmp_residual_k"]
            visible, pages = [], []
            for i, (start, stop) in enumerate(pairwise(cu)):
                visible.append((end[i] + torch.arange(start + 1 - stop, 1)) // ratio)
                pages.append(kw["block_table"][i, 0].expand(stop - start))
            indices = torch.stack(
                (q, w, torch.cat(visible), torch.cat(pages)), dim=1
            ).int()
            if "candidate_topk_blocks" in kw:
                return indices, None, q[:, None].int(), torch.empty(0)
            if candidates is not None:
                torch.testing.assert_close(candidates[:, 0], q.int())
            return indices, None

        ops = SimpleNamespace(indexer=score, sparse_indexer=score)
        self.enterContext(patch.object(dsv4_backend, "_dsv41_a3_ops", return_value=ops))

        def run(requests, ratio, mode):
            backend, batch = self._prefill(requests, mode)
            backend._dsv4_index_topk = 4
            rows = batch.positions.numel()
            fm = backend.forward_metadata
            backend.token_to_kv_pool.get_index_k = lambda lid: None
            backend._dsv41_index_q = lambda layer, x, q, pos: (q + pos, None, x)
            indexer = SimpleNamespace(
                owns_k=False,
                index_head_dim=128,
                candidate_topk_blocks=1,
                candidate_block_size=8,
                is_candidate_source=False,
                uses_candidates=False,
            )
            layer = SimpleNamespace(layer_id=0, compress_ratio=ratio, indexer=indexer)
            q = torch.arange(rows)

            def forward():
                backend._low_ratio_index_topk(
                    layer, None, q * 2, q, batch.positions, batch
                )
                return getattr(fm, f"c{ratio}_topk_indices")

            full = forward()
            indexer.is_candidate_source = True
            source = forward()
            blocks = fm.dsv41_candidate_blocks[0]
            indexer.is_candidate_source = False
            indexer.uses_candidates = True
            return (full, source, forward()), blocks

        def compare(world, requests, ratio, mode=ForwardMode.EXTEND):
            self.parallel.attn_tp_size = world
            rows = sum(n for _, n in requests)
            per = (rows + world - 1) // world
            with self.flag.override(False):
                expected, all_blocks = run(requests, ratio, mode)
            # Record every rank's contribution, then replay in rank order.
            parts = [[] for _ in range(world)]

            def record(tensor, dim):
                self.assertEqual(dim, 0)
                self.assertEqual(tensor.shape, (per, 4))  # Only TopK is gathered.
                rank = self.parallel.attn_tp_rank
                parts[rank].append(tensor)
                return tensor.new_full((world * per, tensor.shape[1]), -1)

            self.parallel.attn_tp_group.all_gather = record
            for rank in range(world):
                self.parallel.attn_tp_rank = rank
                run(requests, ratio, mode)
                self.assertEqual(len(parts[rank]), 3)

            def replay(tensor, dim):
                contributions = next(gathers)
                torch.testing.assert_close(
                    tensor, contributions[self.parallel.attn_tp_rank]
                )
                return torch.cat(contributions, dim=dim)

            self.parallel.attn_tp_group.all_gather = replay
            for rank in range(world):
                self.parallel.attn_tp_rank = rank
                gathers = iter(zip(*parts))
                actual, blocks = run(requests, ratio, mode)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    blocks, all_blocks[rank * per : (rank + 1) * per]
                )

        compare(2, [(0, 1152)], 1)
        compare(2, [(127, 512)], 2)
        compare(3, [(3, 512)], 2)
        compare(4, [(1, 129), (128, 200), (7, 184)], 2)
        compare(8, [(0, 512), (128, 1)], 1, ForwardMode.MIXED)
        compare(32, [(128, 513)], 2)  # Final rank is empty.

    def test_sparse_rejects_padded_candidate_rows(self):
        # TP2 gathers 257 rows per rank, but rank 1 has only 256 real queries.
        self.parallel.attn_tp_rank = 1
        backend, batch = self._prefill([(0, 513)])
        backend.forward_metadata.dsv41_candidate_blocks = (
            torch.zeros((257, 1), dtype=torch.int32),
            torch.empty(0),
        )
        layer = SimpleNamespace(layer_id=1, compress_ratio=1, indexer=SimpleNamespace())
        q = batch.positions
        with self.assertRaisesRegex(RuntimeError, "257 rows published, 256 needed"):
            backend._dsv41_index_qsli_topk(layer, q, q, q, batch)

    def test_fallbacks_and_metadata_reset(self):
        backend, _ = self._prefill([(1, 511)])
        self.assertIsNone(backend.forward_metadata.dsv41_index_shard)
        backend, batch = self._prefill([(1, 512)])
        fm = backend.forward_metadata
        self.assertIsNotNone(fm.dsv41_index_shard)
        for obj, attr, value in (
            (self.parallel, "attn_tp_size", 1),
            (self.parallel, "attn_cp_size", 2),
            (self.parallel, "attn_dcp_size", 2),
            (dsv4_backend, "is_npu_arch35", lambda: True),
            (batch, "forward_mode", ForwardMode.DECODE),
            (batch, "forward_mode", ForwardMode.TARGET_VERIFY),
            (fm, "dsv4_prefill_graph_state", object()),
        ):
            with patch.object(obj, attr, value, create=True):
                self.assertIsNone(backend._dsv41_a3_index_shard(batch, [1, 2]))
        with self.flag.override(False):
            backend._build_low_ratio_compress_metadata(batch)
        self.assertIsNone(fm.dsv41_index_shard)


class TestIndexerRopeSource(CustomTestCase):
    """``_dsv41_index_full_topk`` gathers Q's RoPE from the LAYER, not the indexer.

    ``DeepseekV41Indexer`` is built without ``freqs_cis``/``rotary_emb`` (only
    the compressor and C4Indexer get them), so reading them off the indexer
    raises AttributeError on the first index source layer.
    """

    def _fake_indexer(self, n_heads, index_head_dim):
        return SimpleNamespace(
            n_heads=n_heads,
            index_head_dim=index_head_dim,
            rope_head_dim=64,
            wq_b=lambda ql: (torch.zeros(ql.shape[0], n_heads * index_head_dim), None),
            head_weights=lambda x: torch.zeros(x.shape[0], n_heads),
        )

    def _run(
        self, *, ratio, seq_lens, n_heads=4, index_head_dim=128, packed=64, topk=3
    ):
        """Run ``_dsv41_index_full_topk`` against stubbed ops; return what QLI saw."""
        import sglang.srt.hardware_backend.npu.dsv4.dsv4_rope as rope_mod

        seen = {}
        sentinel = torch.zeros(8, 2)

        class _RopeStub:
            def __init__(self, freqs_cis, rotary_emb=None):
                seen["freqs_cis"] = freqs_cis

            # The backend reaches the table through ``for_freqs`` (a classmethod
            # on the real Dsv4NpuRoPE), so the stub must expose it too.
            @staticmethod
            def for_freqs(freqs_cis, rotary_emb=None):
                return _RopeStub(freqs_cis, rotary_emb)

            def get_cos_sin(self, *args, **kwargs):
                return (
                    torch.zeros(1, 1, 1, 64),
                    torch.zeros(1, 1, 1, 64),
                )

            @staticmethod
            def apply_rotary_mul_inplace(*args, **kwargs):
                return None

        class _QLI:
            def __call__(self, **kwargs):
                seen["qli_kwargs"] = kwargs
                return torch.zeros(1, topk, dtype=torch.int32), None, None, None

        backend = _low_ratio_backend()
        backend._dsv4_index_topk = topk
        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.arange(0, 2, dtype=torch.int32),
            **{
                f"c{ratio}_index_page_table": torch.zeros((1, 2), dtype=torch.int32),
                "kernel_metadata": {
                    f"c{ratio}a_qli_metadata": torch.zeros(1024, dtype=torch.int32)
                },
            },
        )
        backend.token_to_kv_pool = SimpleNamespace(
            # The K and scale buffers are per-ratio, so the pool resolves them
            # from a layer_id -- never from a per-ratio compress_layer_id.
            get_index_k=lambda lid: (
                seen.setdefault("k_layer_id", lid),
                torch.zeros((1, 64, 1, packed), dtype=torch.uint8),
            )[1],
            get_index_scale=lambda lid: (
                seen.setdefault("scale_layer_id", lid),
                torch.zeros((1, 64, 1, 4), dtype=torch.uint8),
            )[1],
        )
        layer = SimpleNamespace(
            layer_id=1,
            compress_ratio=ratio,
            freqs_cis=sentinel,
            rotary_emb=None,
            indexer=self._fake_indexer(n_heads, index_head_dim),
        )
        with (
            patch.object(
                dsv4_backend,
                "npu_quant_ops",
                SimpleNamespace(
                    dynamic_mx_quant=lambda q, dst_type=None: (
                        torch.zeros(q.shape[0], n_heads, packed, dtype=torch.uint8),
                        torch.zeros(q.shape[0], n_heads, 4, dtype=torch.uint8),
                    )
                ),
                create=True,
            ),
            patch.object(rope_mod, "Dsv4NpuRoPE", _RopeStub),
            patch.object(DS41, "quant_lightning_indexer_dsl", _QLI()),
        ):
            # The non-candidate path returns ``(scored, None)``.
            out, _ = backend._dsv41_index_full_topk(
                layer,
                torch.zeros(1, 8),
                torch.zeros(1, 8),
                torch.tensor([0]),
                # seqused_k / cmp_residual_k come from this batch's seq_lens
                # (a graph input refreshed every replay), not from a captured
                # metadata tensor.
                SimpleNamespace(seq_lens=torch.tensor(seq_lens, dtype=torch.int32)),
            )
        return seen, sentinel, layer, out

    def test_query_rope_gathers_the_layer_table(self):
        seen, sentinel, layer, out = self._run(ratio=1, seq_lens=[3])
        self.assertIs(seen["freqs_cis"], sentinel)
        self.assertEqual(seen["k_layer_id"], layer.layer_id)
        self.assertEqual(seen["scale_layer_id"], layer.layer_id)
        self.assertEqual(out.tolist(), [[0, 0, 0]])
        # The layer's compressed table drives Q's rope: the partial slice is
        # the index head's trailing rope_head_dim.
        self.assertEqual(seen["qli_kwargs"]["cmp_ratio"], 1)
        self.assertEqual(seen["qli_kwargs"]["seqused_k"].tolist(), [3])
        # Ratio 1 has no unfinished group, so the residual must stay None.
        self.assertIsNone(seen["qli_kwargs"]["cmp_residual_k"])

    def test_lengths_come_from_seq_lens_not_from_captured_metadata(self):
        # A ratio-2 layer: seqused_k is the compressed length, cmp_residual_k
        # the live remainder. 7 tokens -> 3 full pairs + 1 left over; neither
        # value may come from a metadata field (there is none).
        seen, _, _, _ = self._run(ratio=2, seq_lens=[7])
        self.assertEqual(seen["qli_kwargs"]["seqused_k"].tolist(), [3])
        self.assertEqual(seen["qli_kwargs"]["cmp_residual_k"].tolist(), [1])
        self.assertEqual(seen["qli_kwargs"]["cmp_ratio"], 2)


class TestLowRatioAttentionBody(CustomTestCase):
    """``_forward_low_ratio_attention`` wires both KV sides into MQSMLA.

    The window side is always present (explicit indices + the SWA page table);
    the compressed side is added for ratio 1/2 with its own indices, page table
    and per-query top-k lengths.
    """

    def _run(self, *, ratio, seq_lens, topk_indices=True, window=4):
        seen = {}

        class _MQSMLA:
            def __call__(self, q, **kwargs):
                seen["q"] = q
                seen["kwargs"] = kwargs
                return torch.zeros(q.shape[0], 64, 512), None

        backend = _low_ratio_backend(window=window)
        # Ratio 0 is dispatched under the "win" attention type, the low ratios
        # under "c{r}a" (the same key the metadata op is probed with).
        attention_type = "win" if ratio == 0 else f"c{ratio}a"
        fm = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.arange(0, 2, dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor(seq_lens, dtype=torch.int32),
            swa_page_table=torch.zeros((1, 2), dtype=torch.int32),
            # The metadata pass owns the window geometry: the body reads these
            # graph-resident buffers instead of recomputing them.
            dsv41_win_sparse_indices=torch.zeros((1, 1, window), dtype=torch.int32),
            dsv41_win_topk_length=torch.full(
                (1, 1), min(window, seq_lens[0]), dtype=torch.int32
            ),
            **{
                f"c{ratio}_page_table": torch.zeros((1, 2), dtype=torch.int32),
                "kernel_metadata": {
                    f"{attention_type}_metadata": torch.zeros(48, dtype=torch.int32)
                },
            },
        )
        if topk_indices:
            setattr(
                fm,
                f"c{ratio}_topk_indices",
                torch.zeros((1, backend._dsv4_index_topk), dtype=torch.int32),
            )
        if ratio > 0:
            setattr(
                fm,
                f"dsv41_cmp_topk_length_c{ratio}",
                torch.full((1, 1), seq_lens[0] // ratio, dtype=torch.int32),
            )
        backend.forward_metadata = fm
        backend.token_to_kv_pool = SimpleNamespace(
            head_dim=512,
            get_swa_buffer=lambda lid: torch.zeros(
                (1, window, 1, 544), dtype=torch.uint8
            ),
            get_compress_buffer=lambda lid, compressed: torch.zeros(
                (1, 2, 1, 320), dtype=torch.uint8
            ),
        )
        layer = SimpleNamespace(layer_id=3, scaling=0.1)
        batch = SimpleNamespace(
            positions=torch.tensor([seq_lens[0] - 1], dtype=torch.int64),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            batch_size=1,
        )
        with patch.object(DS41, "mixed_quant_sparse_flash_mla_dsl", _MQSMLA()):
            out = backend._forward_low_ratio_attention(
                torch.zeros(1, 64, 512), layer, batch, None, ratio
            )
        return seen, fm, layer, out

    def test_both_sides_are_wired_with_their_own_block_tables(self):
        seen, fm, layer, out = self._run(ratio=2, seq_lens=[7])
        kw = seen["kwargs"]
        self.assertEqual(out.shape, (1, 64, 512))
        self.assertEqual(seen["q"].shape, (1, 64, 512))
        # Window side: explicit ascending indices + lengths, addressed by the
        # SWA page table (the window pool holds every token).
        self.assertIs(kw["ori_sparse_indices"], fm.dsv41_win_sparse_indices)
        self.assertIs(kw["ori_topk_length"], fm.dsv41_win_topk_length)
        self.assertIs(kw["ori_block_table"], fm.swa_page_table)
        self.assertEqual(kw["ori_topk_length"].tolist(), [[4]])
        # Compressed side.
        self.assertEqual(kw["cmp_kv"].shape, (1, 2, 1, 320))
        self.assertIs(kw["cmp_block_table"], fm.c2_page_table)
        self.assertEqual(kw["cmp_sparse_indices"].shape, (1, 1, 512))
        self.assertIs(kw["metadata"], fm.kernel_metadata["c2a_metadata"])
        # Per-query lengths come from the metadata pass, which derives them
        # from the live positions: p = 6 -> the 7th token closes the 3rd pair,
        # capped by index_topk.
        self.assertEqual(kw["cmp_topk_length"].tolist(), [[3]])
        self.assertNotIn("seqused_cmp_kv", kw)
        self.assertNotIn("seqused_ori_kv", kw)
        # One float32 sink per Q head, shared by every row.
        self.assertEqual(kw["sinks"].shape, (64,))
        self.assertEqual(kw["sinks"].dtype, torch.float32)
        self.assertEqual(kw["quant_mode"], 1)
        self.assertEqual(kw["softmax_scale"], layer.scaling)
        self.assertEqual((kw["layout_q"], kw["layout_kv"]), ("TND", "PA_BBND"))

    def test_window_only_ratio_drops_the_compressed_side(self):
        seen, fm, _, _ = self._run(ratio=0, seq_lens=[7])
        self.assertNotIn("cmp_kv", seen["kwargs"])
        self.assertIs(seen["kwargs"]["ori_block_table"], fm.swa_page_table)

    def test_missing_topk_indices_fails_loudly(self):
        # A missing topk is a wiring bug: raise rather than attend to a stale
        # buffer.
        with self.assertRaises(RuntimeError):
            self._run(ratio=2, seq_lens=[7], topk_indices=False)


class TestCompressedRowIdentity(CustomTestCase):
    """One flat row addresses the compressed KV pool and the indexer-K pool alike.

    ``fm.c{r}_loc = full_loc // ratio`` is written by both operators and
    re-derived from their page tables; that only holds while each FULL page
    owns the consecutive index pages [k*p, k*p + k), the convention
    ``expand_index_page_table`` implements.
    """

    def test_index_rows_equal_compressed_rows_across_a_full_page(self):
        from sglang.srt.layers.attention.dsv4.metadata import (
            expand_index_page_table,
        )
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
        )

        page_size = 256
        table = torch.tensor([[7, 8]], dtype=torch.int32)
        for ratio in (1, 2):
            slots_per_page = page_size // ratio
            self.assertEqual(slots_per_page % DSV41_INDEX_PAGE_SIZE, 0)
            index_table = expand_index_page_table(
                table,
                full_page_size=page_size,
                compress_ratio=ratio,
                index_page_size=DSV41_INDEX_PAGE_SIZE,
            )
            for row_in_page in range(page_size):
                full_loc = 7 * page_size + row_in_page
                # What the epilog / prologue write.
                written = full_loc // ratio
                # What the operators read: compressed slot q of FULL page 7
                # sits at column q // 64 of the index table.
                q = row_in_page // ratio
                column = q // DSV41_INDEX_PAGE_SIZE
                index_page = int(index_table[0, column])
                read = index_page * DSV41_INDEX_PAGE_SIZE + q % DSV41_INDEX_PAGE_SIZE
                self.assertEqual(read, written, (ratio, row_in_page))

    def test_compressed_pool_slot_matches_the_full_page_table_lookup(self):
        """`c{r}_loc` is a flat *physical* row; the operator re-derives that same
        row from `fm.c{r}_page_table`.

        Compressed page j is FULL page j, so the full page table doubles as the
        compressed one; with a permuted table the two sides only agree because
        both carry the same physical page id.
        """
        table = torch.tensor([[5, 1, 9, 2]], dtype=torch.int32)
        for ratio in (1, 2):
            backend = _low_ratio_backend()
            page_size = backend.page_size
            slots_per_page = page_size // ratio
            positions, out_loc = [], []
            for full_page, phys in enumerate(table[0].tolist()):
                for row_in_page in range(page_size):
                    positions.append(full_page * page_size + row_in_page)
                    out_loc.append((phys * page_size + row_in_page))
            backend._build_dsv41_ratio_metadata(
                _batch(
                    positions=positions,
                    out_cache_loc=out_loc,
                    seq_lens=[len(positions)],
                    batch_size=1,
                ),
                ratio,
            )
            loc = getattr(backend.forward_metadata, f"c{ratio}_loc")
            completed = [
                (positions[i], out_loc[i])
                for i in range(len(positions))
                if positions[i] % ratio == ratio - 1 and out_loc[i] >= page_size
            ]
            # ratio 1 masks in place, ratio >= 2 compacts; dropping the -1 skips
            # (the documented "skip" sentinel) leaves both in position order.
            self.assertEqual(
                [int(v) for v in loc.tolist() if v != -1],
                [full_loc // ratio for _, full_loc in completed],
            )
            for position, full_loc in completed:
                written = full_loc // ratio
                # What the operator reads: the LOGICAL compressed row is what the
                # sparse indices carry; its page comes from the full page table.
                logical = position // ratio
                page = int(table[0, logical // slots_per_page])
                read = page * slots_per_page + logical % slots_per_page
                self.assertEqual(read, written, (ratio, position))


class TestIndexStepGuards(CustomTestCase):
    def test_candidate_configuration_fails_loudly(self):
        backend = _low_ratio_backend()
        layer = SimpleNamespace(
            layer_id=24,
            compress_ratio=1,
            indexer=SimpleNamespace(
                owns_k=False, is_candidate_source=False, uses_candidates=True
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "no published candidate blocks"):
            backend._low_ratio_index_topk(
                layer, None, torch.zeros(1), torch.zeros(1), torch.zeros(1), None
            )

    def test_index_k_store_requires_the_latent(self):
        backend = _low_ratio_backend()
        layer = SimpleNamespace(
            layer_id=2, compress_ratio=2, indexer=SimpleNamespace(owns_k=True)
        )
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_k_store(layer, None)


class TestC128ComponentGating(CustomTestCase):
    """The C128 sidecar component must only attach where a C128 pool exists.

    DeepSeek-V4.1 keeps the NPU req pool (so ``req_to_c128_sidecar`` exists)
    but runs on the generic SWA allocator, which has no ``c128_attn_allocator``;
    attaching the component there makes its hooks dereference that attribute.
    """

    def _components_for(self, compress_ratios, *, sidecar=True):
        captured = {}

        class _StubCache:
            def __init__(self, params):
                captured["tree_components"] = tuple(params.tree_components)

        req_to_token_pool = (
            SimpleNamespace(req_to_c128_sidecar=torch.zeros(1, 1, dtype=torch.int32))
            if sidecar
            else SimpleNamespace()
        )
        # The registry writes the slots onto ``params.tree_slots`` and the cache
        # reads ``params.tree_components``, which is a derived property of that
        # field -- so params must be the real dataclass, not a plain namespace.
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=SimpleNamespace(storage=None, size=1024),
            page_size=1,
            sliding_window_size=128,
        )
        ctx = SimpleNamespace(
            server_args=None,
            params=params,
            is_hybrid_swa=True,
            is_hybrid_ssm=False,
            full_tokens_per_layer=1024,
            enable_hierarchical_cache=False,
            model_config=SimpleNamespace(compress_ratios=compress_ratios),
            tp_worker=None,
        )
        with (
            patch(
                "sglang.srt.mem_cache.registry.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_retraction_backup=None
                ),
            ),
            patch(
                "sglang.srt.mem_cache.registry.get_memory",
                return_value=SimpleNamespace(
                    enable_unified_cache_external_linker=False
                ),
            ),
        ):
            create_unified_radix_cache(ctx, cache_class=_StubCache)
        return captured["tree_components"]

    def test_dsv4_keeps_the_c128_component(self):
        components = self._components_for((0, 0) + (4,) * 2 + (128,) * 2)
        self.assertIn(ComponentType.C128, components)

    def test_dsv41_drops_the_c128_component(self):
        components = self._components_for((0, 0) + (2,) * 2 + (1,) * 2)
        self.assertNotIn(ComponentType.C128, components)
        self.assertIn(ComponentType.SWA, components)

    def test_missing_sidecar_pool_never_registers_the_component(self):
        components = self._components_for((128,), sidecar=False)
        self.assertNotIn(ComponentType.C128, components)


class TestLowRatioCompressGuards(CustomTestCase):
    def test_ratio2_rejects_a_fused_compressor_module(self):
        """The op call reads `wkv`/`wgate`; a fused `wkv_gate` module must fail loud.

        `fused_low_ratio_compress_supported()` is CUDA-only, so NPU always builds
        the unfused module; if that ever changed, the kernel call would die with an
        AttributeError on `compressor.wkv` instead of saying what is wrong.
        """
        backend = _low_ratio_backend()
        layer = SimpleNamespace(
            compress_ratio=2,
            layer_id=2,
            compressor=SimpleNamespace(use_fused_gate=True),
        )
        with patch.object(dsv4_backend, "is_npu_arch35", return_value=True):
            with self.assertRaises(AssertionError):
                backend._low_ratio_compress(layer, torch.zeros(1, 8), None, None)


class TestEagerGraphMetadataParity(CustomTestCase):
    """Eager prefill and aclgraph replay must derive the same rows.

    They are two independent implementations of one contract: the eager builder
    reads ``forward_batch.positions`` and compacts, the replay path derives
    positions from ``live_seq_lens`` and compacts (ratio 2) or writes them in
    place (ratio 1, where every real token closes its group). A divergence here
    would make prefill and decode disagree about which slot each compressed row
    belongs to.
    """

    def test_ratio_rows_match_between_eager_and_replay(self):
        batch = _batch(
            positions=[3, 4], out_cache_loc=[205, 208], seq_lens=[4, 5], batch_size=2
        )
        eager = _eager_ratio_metadata(batch)
        graph = _replay_decode_rows(batch, live=[4, 5])

        # ratio 1: every real token closes its group -> per-token rows.
        self.assertEqual(eager.c1_loc.tolist(), graph.c1_loc.tolist())
        self.assertEqual(eager.c1_loc.tolist(), [205, 208])
        self.assertEqual(
            eager.positions_cmp_padding_c1.tolist(),
            graph.positions_cmp_padding_c1.tolist(),
        )
        # ratio 2: only the second token of a pair closes it, so row 1 is the
        # group start (0) and the unfinished pair leaves the skip sentinel.
        self.assertEqual(eager.c2_loc.tolist(), graph.c2_loc.tolist())
        self.assertEqual(eager.c2_loc.tolist(), [102, -1])
        self.assertEqual(eager.positions_cmp_padding_c2.tolist(), [2, 0])
        self.assertEqual(
            eager.positions_cmp_padding_c2.tolist(),
            graph.positions_cmp_padding_c2.tolist(),
        )

    def test_mid_batch_dropped_row_matches_between_eager_and_replay(self):
        # A dropped row between two live ones: ratio 2 skips it (closes no
        # group); ratio 1 leaves the sentinel in place so the row index still
        # matches the latent's token order.
        batch = _batch(
            positions=[3, 4, 5],
            out_cache_loc=[205, 0, 208],
            seq_lens=[4, 0, 6],
            batch_size=3,
        )
        eager = _eager_ratio_metadata(batch)
        graph = _replay_decode_rows(batch, live=[4, 0, 6])

        self.assertEqual(eager.c1_loc.tolist(), [205, -1, 208])
        self.assertEqual(
            eager.positions_cmp_padding_c1.tolist(),
            [3, 0, 5],
        )
        self.assertEqual(eager.c1_loc.tolist(), graph.c1_loc.tolist())
        self.assertEqual(
            eager.positions_cmp_padding_c1.tolist(),
            graph.positions_cmp_padding_c1.tolist(),
        )
        self.assertEqual(eager.c2_loc.tolist(), [102, 104, -1])
        self.assertEqual(eager.c2_loc.tolist(), graph.c2_loc.tolist())
        self.assertEqual(
            eager.positions_cmp_padding_c2.tolist(),
            graph.positions_cmp_padding_c2.tolist(),
        )

    def test_padding_rows_are_dropped_identically(self):
        # Row 1 is a graph-padding row: no live tokens and the dummy-page slot.
        batch = _batch(
            positions=[3, 0], out_cache_loc=[205, 0], seq_lens=[4, 4], batch_size=2
        )
        graph = _replay_decode_rows(batch, live=[4, 0])
        self.assertEqual(graph.c1_loc.tolist(), [205, -1])
        # The eager path never sees padding rows (it slices to the real tokens),
        # so its per-ratio rows are the same dense prefix.
        real = _batch(positions=[3], out_cache_loc=[205], seq_lens=[4], batch_size=1)
        eager = _eager_ratio_metadata(real, (1,))
        self.assertEqual(eager.c1_loc.tolist(), [205])
        self.assertEqual(graph.c1_loc[:1].tolist(), eager.c1_loc.tolist())

    def test_padded_live_replay_keeps_real_slots(self):
        # A padded replay (raw_bs < bucket bs) hands the backend the RAW
        # out_cache_loc: the live rows still wrote tokens this step, so their
        # compression rows must refresh; only the padding row skips.
        batch = _batch(
            positions=[3, 4], out_cache_loc=[205, 208], seq_lens=[4, 5], batch_size=2
        )
        graph = _replay_decode_rows(batch, live=[4, 5, 0])
        self.assertEqual(graph.c1_loc.tolist(), [205, 208, -1])
        self.assertEqual(graph.positions_cmp_padding_c1.tolist(), [3, 4, 0])
        self.assertEqual(graph.c2_loc.tolist(), [102, -1, -1])
        self.assertEqual(graph.positions_cmp_padding_c2.tolist(), [2, 0, 0])
        # The eager prefix (the two live rows alone) matches the graph rows.
        eager = _eager_ratio_metadata(batch)
        self.assertEqual(graph.c1_loc[:2].tolist(), eager.c1_loc.tolist())
        self.assertEqual(graph.c2_loc[:2].tolist(), eager.c2_loc.tolist())

        backend = _low_ratio_backend(window=4)
        backend.page_size = 4
        backend.is_hybrid_swa = False
        backend.req_to_token = torch.arange(128).reshape(4, 32)
        backend.speculative_num_draft_tokens = 3
        backend._dsv4_has_low_ratio = False
        backend.request_window = SimpleNamespace(activate=MagicMock())
        backend.request_window_controller = SimpleNamespace(
            refresh_graph_in_graph=MagicMock()
        )
        layout = SimpleNamespace(pos=torch.zeros(2, dtype=torch.int64))
        captured = SimpleNamespace(
            request_window_layout=layout,
            block_tables=torch.zeros((2, 8), dtype=torch.int32),
        )
        fallback = SimpleNamespace(
            request_window_layout=layout,
            block_tables=torch.zeros((2, 8), dtype=torch.int32),
        )
        backend.forward_metadata = captured
        backend._refresh_graph_kernel_metadata = MagicMock()
        fb = SimpleNamespace(
            forward_mode=dsv4_backend.ForwardMode.DECODE,
            batch_size=2,
            req_pool_indices=torch.tensor([1, 2]),
            seq_lens=torch.tensor([8, 8]),
            seq_lens_cpu=torch.tensor([8, 8]),
            spec_info=None,
        )
        npu = SimpleNamespace(is_current_stream_capturing=lambda: True)
        with patch.object(dsv4_backend.torch, "npu", npu, create=True):
            backend.init_forward_metadata_in_graph(fb)
        self.assertEqual(captured._window_in_graph_mode, fb.forward_mode)
        self.assertIsNone(getattr(fallback, "_window_in_graph_mode", None))
        for name in (
            "_refresh_cycle_state_block_table",
            "_refresh_graph_seq_metadata",
            "_refresh_v4_compress_page_tables",
            "_refresh_graph_decode_rows",
            "_refresh_graph_verify_rows",
            "_refresh_graph_explicit_state_block_tables",
            "_refresh_graph_swa_metadata_direct",
            "_refresh_graph_dspark_sparse_metadata",
        ):
            setattr(backend, name, MagicMock())
        for metadata, mode, calls in (
            (captured, dsv4_backend.ForwardMode.DECODE, 0),
            (fallback, dsv4_backend.ForwardMode.DECODE, 1),
            (captured, dsv4_backend.ForwardMode.TARGET_VERIFY, 1),
        ):
            backend.graph_metadata = {2: metadata}
            fb.forward_mode = mode
            ctx = SimpleNamespace(
                fm=metadata,
                forward_batch=fb,
                bs=2,
                raw_bs=1,
                graph_mode=mode,
                is_idle_replay=False,
                ragged_layout=None,
            )
            backend._build_dsv4_graph_replay_ctx = lambda batch, ctx=ctx: ctx
            backend.request_window_controller.refresh_graph_in_graph.reset_mock()
            backend._refresh_graph_kernel_metadata.reset_mock()
            backend._apply_dsv4_graph_metadata(
                metadata_key=2, forward_batch=fb, in_capture=False
            )
            self.assertEqual(
                backend.request_window_controller.refresh_graph_in_graph.call_count,
                calls,
            )
            self.assertEqual(backend._refresh_graph_kernel_metadata.call_count, calls)
            if calls:
                self.assertEqual(
                    backend.request_window_controller.refresh_graph_in_graph.call_args.kwargs,
                    {"raw_bs": 1, "is_idle": False, "ragged_layout": None},
                )


class TestVerifyGraphGuards(CustomTestCase):
    """The verify replay seam and the startup spec gate.

    ``_refresh_graph_verify_rows`` owns the verify replay: a live window
    refreshes the low-ratio 1-D rows, an idle replay neutralizes them, and a
    stage without low ratios (V4 model or draft worker) keeps its silent
    bypass. DeepSeek-V4.1 enables compact verify for DSpark on A3 and A5.
    """

    def _run_verify_rows(self, *, has_low_ratio=True, is_idle=False):
        """Run ``_refresh_graph_verify_rows`` with the refresh pair stubbed.

        Returns which of the verify refresh/clear pair fired.
        """
        backend = _low_ratio_backend()
        backend._dsv4_has_low_ratio = has_low_ratio
        backend.forward_metadata = SimpleNamespace(
            start_pos=torch.zeros(1, dtype=torch.int32),
            seqused=torch.zeros(1, dtype=torch.int32),
        )
        verify_calls = []
        backend._refresh_graph_dsv41_verify_1d = lambda ctx: verify_calls.append(
            "refresh"
        )
        backend._clear_graph_dsv41_verify_metadata = lambda ctx: verify_calls.append(
            "clear"
        )
        ctx = SimpleNamespace(
            fm=backend.forward_metadata,
            bs=1,
            has_compress=False,
            is_idle_replay=is_idle,
            ragged_layout=None,
            verify_lens=None,
            tokens_per_bs=3,
            device=torch.device("cpu"),
            live_seq_lens=torch.tensor([6], dtype=torch.int32),
            forward_batch=SimpleNamespace(),
        )
        backend._refresh_graph_verify_rows(ctx)
        return verify_calls

    def test_live_verify_replay_refreshes(self):
        self.assertEqual(self._run_verify_rows(), ["refresh"])

    def test_idle_replay_clears(self):
        # Idle ranks skip the model body, so nothing is scattered: just clear.
        self.assertEqual(self._run_verify_rows(is_idle=True), ["clear"])

    def test_stage_without_low_ratios_keeps_the_silent_bypass(self):
        # A V4 model, or a draft worker whose ratio list was emptied, has no
        # low-ratio metadata to refresh.
        self.assertEqual(self._run_verify_rows(has_low_ratio=False), [])

    def _validate_spec(
        self, *, is_v41=True, is_none=False, is_dspark=False, is_dflash=False
    ):
        backend = _low_ratio_backend()
        backend._dsv4_is_v41_model = is_v41
        spec = SimpleNamespace(
            is_none=lambda: is_none,
            is_dspark=lambda: is_dspark,
            is_dflash=lambda: is_dflash,
        )
        return backend, spec

    def _gate(self, *, mode=RaggedVerifyMode.STATIC, **spec_kwargs):
        """Run ``_validate_spec_support`` on a V4.1 backend under ``mode``."""
        backend, spec = self._validate_spec(**spec_kwargs)
        with patch.object(dsv4_backend, "read_ragged_verify_mode", lambda: mode):
            backend._validate_spec_support(spec)

    def test_v41_accepts_dspark_under_static(self):
        self._gate(is_dspark=True)

    def test_v41_rejects_a_non_dspark_algorithm(self):
        # The low-ratio rows assume the STATIC request-major rectangle; another
        # algorithm would scatter this step's compressed rows to stale slots.
        with self.assertRaisesRegex(ValueError, "DSpark"):
            self._gate()

    def test_v41_rejects_dflash(self):
        # DFlash shares DFlashVerifyInfo with DSpark but is a distinct algorithm.
        with self.assertRaisesRegex(ValueError, "DSpark"):
            self._gate(is_dflash=True)

    def test_v41_accepts_compact_on_a5(self):
        with patch.object(dsv4_backend, "is_npu_arch35", return_value=True):
            self._gate(mode=RaggedVerifyMode.COMPACT, is_dspark=True)

    def test_v41_accepts_compact_on_a3(self):
        with patch.object(dsv4_backend, "is_npu_arch35", return_value=False):
            self._gate(mode=RaggedVerifyMode.COMPACT, is_dspark=True)

    def test_request_window_accepts_static_and_compact_verify(self):
        """Request window supports both static and compact verify modes."""
        backend, spec = self._validate_spec(is_dspark=True)
        backend.token_to_kv_pool.request_window = object()
        for mode in (RaggedVerifyMode.STATIC, RaggedVerifyMode.COMPACT):
            with patch.object(
                dsv4_backend,
                "read_ragged_verify_mode",
                return_value=mode,
            ):
                backend._validate_spec_support(spec)

    def test_v41_rejects_cap_accept_on_a5(self):
        with (
            patch.object(dsv4_backend, "is_npu_arch35", return_value=True),
            self.assertRaisesRegex(ValueError, "SGLANG_RAGGED_VERIFY_MODE"),
        ):
            self._gate(mode=RaggedVerifyMode.CAP_ACCEPT, is_dspark=True)

    def test_no_spec_decoding_is_not_gated(self):
        # The constraints are about speculative decoding; a decode-only V4.1 run
        # is unaffected even if a ragged env value is left set.
        self._gate(is_none=True, mode=RaggedVerifyMode.COMPACT)

    def test_a_v4_model_is_not_gated(self):
        # V4 (ratios 4/128) runs EAGLE / NGRAM / DSpark / DFLASH on any mode. The
        # gate reads the generation, not the ratio list, so a draft worker (whose
        # ratios are emptied but whose generation still resolves) is gated too.
        self._gate(is_v41=False, mode=RaggedVerifyMode.COMPACT)


def _dsv41_llm_pool(row_dim, dtype, layout):
    """A ``DSV41NPUSingleKVPool`` with just the ``kv_buffer`` the writers read."""
    pool = object.__new__(DSV41NPUSingleKVPool)
    pool.layout = layout
    pool.kv_buffer = [torch.zeros(2, 4, 1, row_dim, dtype=dtype)]
    return pool


class TestV41PoolWritePath(CustomTestCase):
    """The V4.1 pool writers must hand ``kv_compress_epilog_v2`` exactly its ABI:
    a 2-D ``[N, kvCacheCol]`` cache in the row dtype, a **bf16** ``[T, d]``
    source, an int64 slot mapping (``-1`` skips a row), and one of the three
    legal ``(quant_mode, quant_group_size)`` pairs with ``x_scale`` pinned to
    1.0. Stubbing the operator makes all of it CPU-checkable.
    """

    _SELF = SimpleNamespace(qk_nope_head_dim=448, qk_rope_head_dim=64)

    def _write(self, *, buf, loc, cache, layout):
        # The writer calls the ``sgl_kernel_npu`` wrapper directly (imported at
        # module level), not ``torch.ops.custom``, so the recorder has to
        # replace that name.
        recorder = MagicMock(name="kv_compress_epilog_v2")
        with patch.object(dsv4_memory_pool, "kv_compress_epilog_v2", recorder):
            DSV4NPUTokenToKVPool._write_dsv41_packed_kv(
                self._SELF, buf=buf, loc=loc, cache=cache, layout=layout
            )
        return recorder

    def test_window_row_uses_the_mxfp8_group32_abi(self):
        buf = torch.zeros(2, 4, 1, 544, dtype=torch.float8_e4m3fn)
        recorder = self._write(
            buf=buf,
            loc=torch.tensor([[0, 1], [2, 3]], dtype=torch.int64),
            # float32 in: the writer must cast to the bf16 the op requires.
            cache=torch.zeros(4, 1, 512, dtype=torch.float32),
            layout=NPUDSV4KVLayout.V41_SWA_FP8,
        )
        self.assertEqual(recorder.call_count, 1)
        args, kwargs = recorder.call_args
        self.assertEqual(tuple(args[0].shape), (8, 544))
        self.assertEqual(args[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(args[1].shape), (4, 512))
        self.assertEqual(args[1].dtype, torch.bfloat16)
        self.assertEqual(args[2].dtype, torch.int64)
        self.assertEqual(args[2].tolist(), [0, 1, 2, 3])
        self.assertEqual(
            kwargs,
            {
                "quant_group_size": 32,
                "quant_mode": "mxfp8_bf16",
                "round_scale": True,
                "x_scale": 1.0,
            },
        )

    def test_compressed_row_uses_the_mxfp4_group16_abi(self):
        buf = torch.zeros(2, 4, 1, 320, dtype=torch.uint8)
        recorder = self._write(
            buf=buf,
            loc=torch.tensor([5, -1], dtype=torch.int64),
            cache=torch.zeros(2, 1, 512, dtype=torch.bfloat16),
            layout=NPUDSV4KVLayout.V41_CMP_FP4,
        )
        args, kwargs = recorder.call_args
        self.assertEqual(tuple(args[0].shape), (8, 320))
        self.assertEqual(args[0].dtype, torch.uint8)
        # The -1 sentinel reaches the operator (which skips it); the writer must
        # not compress or drop it itself.
        self.assertEqual(args[2].tolist(), [5, -1])
        self.assertEqual(kwargs["quant_mode"], "mxfp4_bf16")
        self.assertEqual(kwargs["quant_group_size"], 16)
        self.assertEqual(kwargs["x_scale"], 1.0)

    def test_write_rejects_a_cache_that_is_not_head_dim_wide(self):
        with self.assertRaisesRegex(RuntimeError, "last dim 512"):
            self._write(
                buf=torch.zeros(2, 4, 1, 544, dtype=torch.float8_e4m3fn),
                loc=torch.zeros(1, dtype=torch.int64),
                cache=torch.zeros(1, 1, 448),
                layout=NPUDSV4KVLayout.V41_SWA_FP8,
            )

    def test_write_rejects_a_slot_count_mismatch(self):
        with self.assertRaisesRegex(RuntimeError, "one slot per token"):
            self._write(
                buf=torch.zeros(2, 4, 1, 320, dtype=torch.uint8),
                loc=torch.zeros(2, dtype=torch.int64),
                cache=torch.zeros(3, 1, 512),
                layout=NPUDSV4KVLayout.V41_CMP_FP4,
            )


class TestV41PoolWriteDispatch(CustomTestCase):
    """``set_compress_buffer`` / ``set_swa_buffer`` must pick the V4.1 row format
    by the *pool class*, never by the layer's ratio, and must not fall through
    to the V4 writer or the generic PA_ND store.
    """

    def _ns(self, *, ratio, pool):
        return SimpleNamespace(
            layer_mapping={
                7: SimpleNamespace(
                    compress_ratio=ratio, compress_layer_id=0, compress_kv_pool=pool
                )
            },
        )

    def test_compress_buffer_rejects_a_scale_for_the_v41_row(self):
        pool = _dsv41_llm_pool(320, torch.uint8, NPUDSV4KVLayout.V41_CMP_FP4)
        ns = self._ns(ratio=1, pool=pool)
        ns._write_dsv41_packed_kv = MagicMock()
        kv = SimpleNamespace(device=SimpleNamespace(type="npu"))
        with self.assertRaisesRegex(AssertionError, "not from a separate scale"):
            DSV4NPUTokenToKVPool.set_compress_buffer(
                ns,
                7,
                torch.tensor([0], dtype=torch.int64),
                kv,
                torch.zeros(1, 1),
                False,
            )


def _metadata_recorder(shape):
    """Operator stub that records its call and answers a probe-shaped tensor."""
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.zeros(*shape, dtype=torch.int32)

    return record, calls


class TestKernelMetadataBuilders(CustomTestCase):
    """The two eager metadata builders are the only place where the backend
    config + live ``seq_lens`` become the ds41 operators' dispatch arguments,
    and the aclgraph replay refresh calls the very same functions -- so a wrong
    argument is wrong on every step, and handing back a *new* tensor instead of
    refreshing the captured buffer would silently detach the graph.
    """

    def _backend(self, *, bs=2, tokens_per_req=1):
        backend = _low_ratio_backend()
        metadata = SimpleNamespace(
            block_tables=torch.zeros((bs, 2), dtype=torch.int32),
            # The graph path refreshes this from the launch metadata; both builders
            # read it straight off forward_metadata.
            actual_seq_lengths_q_pa=(
                torch.arange(bs + 1, dtype=torch.int32) * tokens_per_req
            ),
        )
        metadata.kernel_metadata = {}
        _seed_graph_index_page_tables(backend, bs=bs, cols=2)
        backend._init_dsv41_graph_metadata(
            metadata,
            bs=bs,
            device="cpu",
            num_tokens=bs * tokens_per_req,
        )
        backend.forward_metadata = metadata
        return backend, metadata

    def _batch(self):
        return _batch(
            positions=[1, 2], out_cache_loc=[201, 202], seq_lens=[5, 6], batch_size=2
        )

    def test_mqsmla_metadata_is_one_table_per_ratio_from_the_config(self):
        backend, fm = self._backend()
        recorder, calls = _metadata_recorder((48,))
        with patch.object(DS41, "mixed_quant_sparse_flash_mla_metadata_dsl", recorder):
            out = backend._dsv41_attention_kernel_metadata(self._batch())

        self.assertEqual(set(out), {"win_metadata", "c1a_metadata", "c2a_metadata"})
        # aclgraph binds the address at capture: refresh in place, never rebind.
        for key in out:
            self.assertIs(out[key], fm.kernel_metadata[key])
        self.assertEqual(len(calls), 3)

        # Call order is (ratio 0, *low_ratios): the window table first, with
        # has_cmp_kv=False and an all-zero compressed length (no compressed pool).
        win_kwargs = calls[0][1]
        self.assertIs(win_kwargs["ori_topk_length"], fm.dsv41_win_topk_length)
        self.assertIs(win_kwargs["has_cmp_kv"], False)
        self.assertTrue(torch.all(win_kwargs["cmp_topk_length"] == 0))
        self.assertEqual(
            win_kwargs["cmp_topk_length"].shape, win_kwargs["ori_topk_length"].shape
        )

        for (_, kwargs), ratio in zip(calls[1:], (1, 2)):
            self.assertEqual(tuple(kwargs["ori_topk_length"].shape), (2, 1))
            self.assertIs(kwargs["has_cmp_kv"], True)
            # The per-query compressed length is the graph-resident buffer, so
            # the mixed builder refreshes rather than allocates.
            self.assertIs(
                kwargs["cmp_topk_length"],
                getattr(fm, f"dsv41_cmp_topk_length_c{ratio}"),
            )

        for args, kwargs in calls:
            self.assertEqual(kwargs["num_heads_q"], 64)
            self.assertEqual(kwargs["num_heads_kv"], 1)
            self.assertEqual(kwargs["head_dim"], 512)
            self.assertEqual(kwargs["quant_mode"], 1)
            self.assertEqual(kwargs["layout_q"], "TND")
            self.assertEqual(kwargs["layout_kv"], "PA_BBND")
            self.assertIs(kwargs["has_ori_kv"], True)
            self.assertIs(kwargs["cu_seqlens_q"], fm.actual_seq_lengths_q_pa)

    def test_mqsmla_metadata_takes_head_dim_from_the_backend_config(self):
        """The DSV4 pool has no ``head_dim`` attribute, so the width must come
        from the backend config (reading it off the pool is an AttributeError).
        """
        backend, _ = self._backend()
        backend._dsv4_head_dim = 384  # a value only the backend config carries
        backend.token_to_kv_pool = SimpleNamespace()  # exactly the real pool's API
        recorder, calls = _metadata_recorder((48,))
        with patch.object(DS41, "mixed_quant_sparse_flash_mla_metadata_dsl", recorder):
            backend._dsv41_attention_kernel_metadata(self._batch())
        for _, kwargs in calls:
            self.assertEqual(kwargs["head_dim"], 384)

    def test_qli_metadata_derives_the_lengths_and_the_residual_per_ratio(self):
        backend, fm = self._backend()
        recorder, calls = _metadata_recorder((1024,))
        with patch.object(DS41, "quant_lightning_indexer_metadata_dsl", recorder):
            out = backend._dsv41_index_kernel_metadata(self._batch())

        self.assertEqual(set(out), {"c1a_qli_metadata", "c2a_qli_metadata"})
        for key in out:
            self.assertIs(out[key], fm.kernel_metadata[key])
        self.assertEqual(len(calls), 2)

        r1 = calls[0][1]
        r2 = calls[1][1]
        # seqused_k is the compressed length, seq_lens // ratio.
        self.assertEqual(r1["seqused_k"].tolist(), [5, 6])
        self.assertEqual(r2["seqused_k"].tolist(), [2, 3])
        # mask_mode=3 with cmp_ratio != 1 also needs the remainder; ratio 1 must
        # not send one at all (the operator picks its path off cmp_ratio).
        self.assertIsNone(r1["cmp_residual_k"])
        self.assertEqual(r2["cmp_residual_k"].tolist(), [1, 0])

        for kwargs, ratio in ((r1, 1), (r2, 2)):
            self.assertEqual(kwargs["cmp_ratio"], ratio)
            self.assertEqual(kwargs["mask_mode"], 3)
            self.assertEqual(kwargs["batch_size"], 2)
            # The index-side widths, not the attention-side ones (64 / 512).
            self.assertEqual(kwargs["num_heads_q"], 32)
            self.assertEqual(kwargs["num_heads_k"], 1)
            self.assertEqual(kwargs["head_dim"], 128)
            self.assertEqual(kwargs["topk"], 512)
            self.assertIsNone(kwargs["seqused_q"])
            self.assertIs(kwargs["cu_seqlens_q"], fm.actual_seq_lengths_q_pa)
            self.assertEqual(kwargs["layout_q"], "TND")
            self.assertEqual(kwargs["layout_k"], "PA_BBND")

    def test_qli_dispatch_preserves_explicit_verify_lengths_and_padding(self):
        backend, _ = self._backend()
        # The graph supplies final lengths while the batch still holds prefixes.
        kv_lens = torch.tensor([8, 0], dtype=torch.int32)
        recorder, calls = _metadata_recorder((1024,))
        with patch.object(DS41, "quant_lightning_indexer_metadata_dsl", recorder):
            backend._dsv41_index_kernel_metadata(self._batch(), kv_lens=kv_lens)

        self.assertEqual(calls[0][1]["seqused_k"].tolist(), [8, 0])
        self.assertEqual(calls[1][1]["seqused_k"].tolist(), [4, 0])
        self.assertEqual(calls[1][1]["cmp_residual_k"].tolist(), [0, 0])

    def test_qli_metadata_is_skipped_until_the_query_metadata_exists(self):
        # The index builder must not depend on the compress pass having run.
        backend, fm = self._backend()
        fm.actual_seq_lengths_q_pa = None
        recorder, calls = _metadata_recorder((1024,))
        with patch.object(DS41, "quant_lightning_indexer_metadata_dsl", recorder):
            self.assertEqual(backend._dsv41_index_kernel_metadata(self._batch()), {})
        self.assertEqual(calls, [])

    def test_zero_candidate_blocks_build_no_candidate_tables(self):
        """#49779: candidate_topk_blocks 0 turns the candidate scheme off, so a
        configured source layer gets no candidate or QSLI table in graph capture
        or in the eager builder."""
        backend = _low_ratio_backend()
        backend._dsv41_candidate_source_layer = 1
        backend._dsv41_index_source_layers = (1, 2)
        backend._dsv41_candidate_block_size = 8
        backend._dsv41_candidate_topk_blocks = 0
        metadata = SimpleNamespace(
            block_tables=torch.zeros((2, 2), dtype=torch.int32),
            # The capture path sets this before the builder; the builder probes the
            # variable-size dispatch tables with it.
            actual_seq_lengths_q_pa=torch.arange(3, dtype=torch.int32),
            kernel_metadata={},
        )
        _seed_graph_index_page_tables(backend, bs=2, cols=2)
        backend._init_dsv41_graph_metadata(metadata, bs=2, device="cpu", num_tokens=2)
        backend.forward_metadata = metadata

        out = backend._dsv41_index_kernel_metadata(self._batch())

        self.assertEqual(set(out), {"c1a_qli_metadata", "c2a_qli_metadata"})
        self.assertFalse(
            [
                key
                for key in metadata.kernel_metadata
                if "candidate" in key or "qsli" in key
            ]
        )


class _Mode:
    """ForwardMode stand-in with just the predicates the backend consults."""

    def __init__(self, name):
        self._name = name

    def is_decode(self):
        return self._name == "decode"

    def is_extend_without_speculative(self):
        return self._name == "extend"

    def is_target_verify(self):
        return self._name == "target_verify"

    def is_draft_extend_v2(self):
        return self._name == "draft_extend_v2"


def _verify_batch(
    *,
    positions,
    out_cache_loc,
    seq_lens,
    batch_size,
    draft_token_num,
    mode="target_verify",
):
    """A verify-shaped batch: request-major rows, ``draft_token_num`` per request."""
    batch = _batch(
        positions=positions,
        out_cache_loc=out_cache_loc,
        seq_lens=seq_lens,
        batch_size=batch_size,
    )
    batch.forward_mode = _Mode(mode)
    batch.spec_info = SimpleNamespace(draft_token_num=draft_token_num)
    return batch


class TestVerifyMetadataGate(CustomTestCase):
    """The eager low-ratio builder must serve target verify and nothing new."""

    def _build(self, mode, ratios=(1, 2)):
        backend = _low_ratio_backend(ratios=ratios)
        backend.forward_metadata.block_tables = torch.zeros((1, 2), dtype=torch.int32)
        batch = _verify_batch(
            positions=[5, 6, 7],
            out_cache_loc=[300, 301, 302],
            seq_lens=[5],
            batch_size=1,
            draft_token_num=3,
            mode=mode,
        )
        backend._build_low_ratio_compress_metadata(batch)
        return backend.forward_metadata

    def test_target_verify_builds_the_low_ratio_metadata(self):
        fm = self._build("target_verify")
        # pos 5 closes the CROSS-BLOCK pair (4,5) and pos 7 the in-block (6,7):
        # every group closer in the window lands a row, not just the last one.
        self.assertEqual(fm.c2_loc.tolist(), [150, 151])
        self.assertEqual(fm.positions_cmp_padding_c2.tolist(), [4, 6])
        # ratio 1 stays the per-token identity, in token order.
        self.assertEqual(fm.c1_loc.tolist(), [300, 301, 302])
        self.assertEqual(fm.positions_cmp_padding_c1.tolist(), [5, 6, 7])

    def test_draft_extend_v2_is_deliberately_not_served(self):
        # Its start_pos/seqused producers never run for it, so building the
        # locs would anchor them on a stale chunk start -- a silent misalignment.
        fm = self._build("draft_extend_v2")
        self.assertFalse(hasattr(fm, "c1_loc"))
        self.assertFalse(hasattr(fm, "c2_loc"))

    def test_decode_is_still_served(self):
        backend = _low_ratio_backend()
        backend.forward_metadata.block_tables = torch.zeros((1, 2), dtype=torch.int32)
        batch = _batch(positions=[3], out_cache_loc=[205], seq_lens=[4], batch_size=1)
        batch.forward_mode = _Mode("decode")
        backend._build_low_ratio_compress_metadata(batch)
        self.assertEqual(backend.forward_metadata.c2_loc.tolist(), [102])

    def test_draft_instance_without_ratios_is_a_no_op(self):
        fm = self._build("target_verify", ratios=())
        self.assertFalse(hasattr(fm, "c2_loc"))
        self.assertFalse(hasattr(fm, "c1_loc"))


class TestQliKvLens(CustomTestCase):
    """QLI/QSLI's ``seqused_k`` is the FINAL KV length.

    ``final_len // ratio`` where final_len includes the rows this block writes.
    Device ``seq_lens`` satisfies that for decode (pos+1) but stays at the
    live/prefix length for verify, undercounting the completed groups.
    """

    def test_decode_keeps_reading_device_seq_lens(self):
        backend = _low_ratio_backend()
        for batch in (
            SimpleNamespace(
                seq_lens=torch.tensor([7], dtype=torch.int32), batch_size=1
            ),  # legacy no-mode callers
            SimpleNamespace(
                seq_lens=torch.tensor([7], dtype=torch.int32),
                batch_size=1,
                forward_mode=_Mode("decode"),
            ),
        ):
            self.assertEqual(backend._dsv41_qli_kv_lens(batch).tolist(), [7])

    def test_verify_ignores_stale_cpu_mirror(self):
        backend = _low_ratio_backend()
        backend.forward_metadata = SimpleNamespace(
            seq_lens_cpu_int=torch.tensor([3], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([9], dtype=torch.int32),
        )
        batch = SimpleNamespace(
            seq_lens=torch.tensor([6], dtype=torch.int32),
            batch_size=1,
            forward_mode=_Mode("target_verify"),
        )
        self.assertEqual(backend._dsv41_qli_kv_lens(batch).tolist(), [9])

    def test_verify_reads_device_final_lengths_without_mirror(self):
        backend = _low_ratio_backend()
        backend.forward_metadata = SimpleNamespace(
            seq_lens_cpu_int=None,
            actual_seq_lengths_kv=torch.tensor([9], dtype=torch.int32),
        )
        batch = SimpleNamespace(
            seq_lens=torch.tensor([6], dtype=torch.int32),
            batch_size=1,
            forward_mode=_Mode("target_verify"),
        )
        self.assertEqual(backend._dsv41_qli_kv_lens(batch).tolist(), [9])

    def test_verify_dispatch_tables_use_the_final_length(self):
        backend = _low_ratio_backend()
        seen = []
        real = DS41.quant_lightning_indexer_metadata_dsl

        def spy(**kwargs):
            seen.append(kwargs)
            return real(**kwargs)

        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.arange(0, 3, dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([9, 8], dtype=torch.int32),
            kernel_metadata={},
        )
        batch = _verify_batch(
            positions=[6, 7, 8, 5, 6, 7],
            out_cache_loc=[300, 301, 302, 400, 401, 402],
            seq_lens=[6, 5],
            batch_size=2,
            draft_token_num=3,
        )
        with patch.object(DS41, "quant_lightning_indexer_metadata_dsl", spy):
            backend._dsv41_index_kernel_metadata(batch)
        # ratio 1 first, then ratio 2; the bound is the final length:
        # 9//2 == 4 covers the group pos 7 closes.
        self.assertIsNone(seen[0]["cmp_residual_k"])
        self.assertEqual(seen[0]["seqused_k"].tolist(), [9, 8])
        self.assertEqual(seen[1]["seqused_k"].tolist(), [4, 4])
        self.assertEqual(seen[1]["cmp_residual_k"].tolist(), [1, 0])

    def test_decode_dispatch_tables_keep_reading_seq_lens(self):
        backend = _low_ratio_backend()
        seen = []
        real = DS41.quant_lightning_indexer_metadata_dsl

        def spy(**kwargs):
            seen.append(kwargs)
            return real(**kwargs)

        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.arange(0, 3, dtype=torch.int32),
            seq_lens_cpu_int=torch.tensor([9, 8], dtype=torch.int32),
            kernel_metadata={},
        )
        batch = _batch(
            positions=[6, 5], out_cache_loc=[0, 0], seq_lens=[6, 5], batch_size=2
        )
        batch.forward_mode = _Mode("decode")
        with patch.object(DS41, "quant_lightning_indexer_metadata_dsl", spy):
            backend._dsv41_index_kernel_metadata(batch)
        # Decode ignores the final mirror.
        self.assertEqual(seen[1]["seqused_k"].tolist(), [3, 2])


class TestVerifyPaddingRows(CustomTestCase):
    """The dead-row rule must cover verify-shaped buckets (t = bs * W).

    A graph bucket's padding rows carry seq_lens == 0 and stale captured
    positions; the decode rule's ``numel == t`` match never holds for W > 1,
    so without the per-row expansion they would read a stale window.
    """

    def test_verify_window_zeroes_padding_rows(self):
        backend = _low_ratio_backend(window=4)
        backend._dsv4_index_topk = 3
        batch = _verify_batch(
            positions=[4, 5, 99, 99],
            out_cache_loc=[300, 301, 0, 0],
            seq_lens=[5, 0],
            batch_size=2,
            draft_token_num=2,
        )
        indices, lengths = backend._dsv41_window_indices(batch)
        self.assertEqual(lengths[:, 0].tolist(), [4, 4, 0, 0])
        # Live rows unchanged; padding rows emit no indices at all.
        self.assertEqual(indices[0, 0].tolist(), [1, 2, 3, 4])
        self.assertEqual(indices[1, 0].tolist(), [2, 3, 4, 5])
        self.assertEqual(indices[2, 0].tolist(), [-1, -1, -1, -1])
        self.assertEqual(
            backend._dsv41_cmp_topk_length(batch, 2)[:, 0].tolist(), [2, 3, 0, 0]
        )
        self.assertEqual(
            backend._dsv41_cmp_topk_length(batch, 1)[:, 0].tolist(), [3, 3, 0, 0]
        )

    def test_decode_rows_keep_the_per_row_rule(self):
        backend = _low_ratio_backend(window=4)
        batch = _batch(
            positions=[0, 1], out_cache_loc=[0, 0], seq_lens=[0, 2], batch_size=2
        )
        batch.forward_mode = _Mode("decode")
        _, lengths = backend._dsv41_window_indices(batch)
        self.assertEqual(lengths[:, 0].tolist(), [0, 2])

    def test_variable_extend_rows_are_left_untouched(self):
        mask = LowRatioCompressAscendBackendMixin._dsv41_live_row_mask(
            SimpleNamespace(
                seq_lens=torch.tensor([2, 3], dtype=torch.int32),
                forward_mode=_Mode("extend"),
            ),
            t=5,
        )
        self.assertIsNone(mask)

    def test_idle_dp_dummy_window_reads_nothing(self):
        # Graph-mode idle participation builds a TARGET_VERIFY dummy with
        # seq_lens == 1 (< W); the plain ``seq_lens > 0`` rule misreads it as
        # live and faults. With the final KV lengths every row must zero.
        backend = _low_ratio_backend(window=4)
        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([1], dtype=torch.int32)
        )
        batch = _verify_batch(
            positions=[0, 0],
            out_cache_loc=[0, 0],
            seq_lens=[1],
            batch_size=1,
            draft_token_num=2,
        )
        indices, lengths = backend._dsv41_window_indices(batch)
        self.assertEqual(lengths[:, 0].tolist(), [0, 0])
        self.assertTrue((indices[:, 0] == -1).all())
        self.assertEqual(
            backend._dsv41_cmp_topk_length(batch, 2)[:, 0].tolist(), [0, 0]
        )
        # A busy window on the same shape keeps its live rows (final = W + L > W).
        backend.forward_metadata.actual_seq_lengths_kv = torch.tensor(
            [3], dtype=torch.int32
        )
        _, lengths = backend._dsv41_window_indices(batch)
        self.assertEqual(lengths[:, 0].tolist(), [1, 1])


class TestVerifyGraphRefresh(CustomTestCase):
    """``_refresh_graph_verify_rows`` writes the captured buffers with the same
    values the eager builder derives -- element for element -- and the decode
    refresh touches only the rows it owns."""

    def _graph_metadata(self, backend, bs, tokens_per_req, *, num_tokens=None):
        n_tok = bs * tokens_per_req if num_tokens is None else int(num_tokens)
        actual_seq_lengths_q_pa = (
            torch.arange(bs + 1, dtype=torch.int32) * tokens_per_req
            if num_tokens is None
            else torch.tensor([0, *([n_tok] * bs)], dtype=torch.int32)
        )
        metadata = SimpleNamespace(
            block_tables=torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)[:bs],
            actual_seq_lengths_q_pa=actual_seq_lengths_q_pa,
            kernel_metadata={},
        )
        _seed_graph_index_page_tables(backend, bs=bs, cols=2)
        backend._init_dsv41_graph_metadata(
            metadata,
            bs=bs,
            device="cpu",
            num_tokens=n_tok,
        )
        # The backend class allocates these shared buffers for every bucket
        # (init_forward_metadata_capture_cuda_graph); mirror that here.
        metadata.actual_seq_lengths_kv = torch.zeros(bs, dtype=torch.int32)
        metadata.dsv41_live_mask_buf = torch.zeros(n_tok, dtype=torch.bool)
        metadata.start_pos = torch.zeros(bs, dtype=torch.int32)
        metadata.seqused = torch.zeros(bs, dtype=torch.int32)
        backend.forward_metadata = metadata
        return metadata

    def _ctx(self, metadata, *, bs, live, positions, out_cache_loc, w=3):
        live_tensor = torch.tensor(live, dtype=torch.int32)
        final_tensor = torch.tensor(
            [v + w if v > 0 else 0 for v in live], dtype=torch.int32
        )
        return SimpleNamespace(
            fm=metadata,
            graph_mode=_Mode("target_verify"),
            bs=bs,
            raw_bs=sum(1 for v in live if v > 0),
            tokens_per_bs=w,
            device=torch.device("cpu"),
            has_compress=False,
            is_idle_replay=False,
            ragged_layout=None,
            verify_lens=None,
            live_seq_lens=live_tensor,
            live_seq_lens_cpu=live_tensor,
            final_seq_lens_cpu=final_tensor,
            forward_batch=SimpleNamespace(
                positions=torch.tensor(positions, dtype=torch.int64),
                out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.int64),
                seq_lens=live_tensor,
            ),
        )

    _WINDOW = ([6, 7, 8, 5, 6, 7], [300, 301, 302, 400, 401, 402])

    def test_replay_matches_eager_elementwise(self):
        backend = _low_ratio_backend()
        metadata = self._graph_metadata(backend, bs=2, tokens_per_req=3)
        captured = (
            metadata.c1_loc,
            metadata.c2_loc,
            metadata.positions_cmp_padding_c1,
            metadata.positions_cmp_padding_c2,
        )
        # Eager reference on the same (unpadded) window.
        eager = SimpleNamespace(block_tables=metadata.block_tables)
        backend.forward_metadata = eager
        batch = _verify_batch(
            positions=[6, 7, 8, 5, 6, 7],
            out_cache_loc=[300, 301, 302, 400, 401, 402],
            seq_lens=[6, 5],
            batch_size=2,
            draft_token_num=3,
        )
        for ratio in (1, 2):
            backend._build_dsv41_ratio_metadata(batch, ratio)
        # Replay into the captured buffers and compare.
        positions, out_cache_loc = self._WINDOW
        ctx = self._ctx(
            metadata,
            bs=2,
            live=[6, 5],
            positions=positions,
            out_cache_loc=out_cache_loc,
        )
        backend._refresh_graph_seq_metadata(ctx)
        backend._refresh_graph_verify_rows(ctx)
        self.assertEqual(metadata.c1_loc.tolist(), eager.c1_loc.tolist())
        self.assertEqual(metadata.c2_loc.tolist(), eager.c2_loc.tolist())
        self.assertEqual(
            metadata.positions_cmp_padding_c1.tolist(),
            eager.positions_cmp_padding_c1.tolist(),
        )
        self.assertEqual(
            metadata.positions_cmp_padding_c2.tolist(),
            eager.positions_cmp_padding_c2.tolist(),
        )
        # Same objects: the captured graph holds these addresses.
        for ref, now in zip(
            captured,
            (
                metadata.c1_loc,
                metadata.c2_loc,
                metadata.positions_cmp_padding_c1,
                metadata.positions_cmp_padding_c2,
            ),
        ):
            self.assertIs(ref, now)
        # Compressor chunk start = live prefix, usage = the whole window.
        self.assertEqual(metadata.start_pos.tolist(), [6, 5])
        self.assertEqual(metadata.seqused.tolist(), [3, 3])

    def test_padding_rows_neutralize_stale_capture_values(self):
        backend = _low_ratio_backend()
        metadata = self._graph_metadata(backend, bs=2, tokens_per_req=3)
        # Request 1 is padding: stale captured positions, no raw window slots.
        ctx = self._ctx(
            metadata,
            bs=2,
            live=[6, 0],
            positions=[6, 7, 8, 99, 99, 99],
            out_cache_loc=[300, 301, 302],
        )
        backend._refresh_graph_seq_metadata(ctx)
        backend._refresh_graph_verify_rows(ctx)
        self.assertEqual(metadata.c2_loc.tolist(), [150, -1, -1, -1, -1])
        self.assertEqual(metadata.c1_loc.tolist(), [300, 301, 302, -1, -1, -1])
        self.assertEqual(metadata.positions_cmp_padding_c2.tolist(), [6, 0, 0, 0, 0])
        self.assertEqual(metadata.start_pos.tolist(), [6, 0])
        self.assertEqual(metadata.seqused.tolist(), [3, 0])

    @patch.object(dsv4_backend, "is_npu_arch35", return_value=True)
    def test_in_graph_verify_rows_refresh_live_padding_and_idle(self, _):
        backend = _low_ratio_backend()
        metadata = self._graph_metadata(backend, bs=2, tokens_per_req=3)
        metadata.dsv41_verify_metadata_in_graph = True
        positions, slots = self._WINDOW
        ctx = self._ctx(
            metadata, bs=2, live=[6, 5], positions=positions, out_cache_loc=slots
        )
        with (
            patch.object(backend, "_refresh_graph_dsv41_verify_1d") as refresh,
            patch.object(backend, "_refresh_graph_dsv41_index_page_tables") as pages,
            patch.object(backend, "_dsv41_attention_kernel_metadata") as attention,
            patch.object(backend, "_dsv41_index_kernel_metadata") as indexer,
        ):
            for live, idle, expected_c1, expected_c2, expected_pos in (
                ([6, 5], False, slots, [150, 200, 201, -1, -1], [6, 4, 6, 0, 0]),
                (
                    [6, 0],
                    False,
                    slots[:3] + [-1] * 3,
                    [150] + [-1] * 4,
                    [6, 0, 0, 0, 0],
                ),
                ([6, 5], True, [-1] * 6, [-1] * 5, [0] * 5),
            ):
                with self.subTest(live=live, idle=idle):
                    ctx.live_seq_lens.copy_(torch.tensor(live))
                    final = torch.tensor(
                        [length + 3 if length and not idle else 0 for length in live],
                        dtype=torch.int32,
                    )
                    ctx.final_seq_lens_cpu.copy_(final)
                    ctx.is_idle_replay = idle
                    backend._refresh_graph_seq_metadata(ctx)
                    # Padded rows can still contain previous-step positions and slots.
                    backend._refresh_graph_verify_rows(ctx)
                    backend.init_forward_metadata_in_graph(ctx.forward_batch)
                    self.assertEqual(metadata.c1_loc.tolist(), expected_c1)
                    self.assertEqual(metadata.c2_loc.tolist(), expected_c2)
                    self.assertEqual(
                        metadata.positions_cmp_padding_c2.tolist(), expected_pos
                    )
                    torch.testing.assert_close(
                        indexer.call_args.kwargs["kv_lens"], final
                    )
            refresh.assert_not_called()
            self.assertEqual(pages.call_count, 3)
            self.assertEqual(attention.call_count, 3)
            self.assertEqual(indexer.call_count, 3)

    @patch.object(dsv4_backend, "is_npu_arch22", return_value=True)
    @patch.object(dsv4_backend, "is_npu_arch35", return_value=False)
    def test_arch22_static_verify_replay(self, _arch35, _arch22):
        """A bucket must use eager schedules if replay leaves any row stale."""

        def schedule(*args, seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv, **kwargs):
            lengths = (seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv)
            return torch.cat([x for x in lengths if x is not None])

        with patch.object(
            dsv4_backend,
            "_dsv41_a3_ops",
            return_value=SimpleNamespace(metadata=schedule),
        ):
            for probe in (
                "supported",
                "unsupported",
                "stale",
                "constant",
                "broadcast",
                "frozen_odd",
            ):
                with self.subTest(probe=probe):
                    self._check_arch22_verify_replay(probe)

    def test_arch22_smla_eager_probe_errors(self):
        def probe(error):
            return dsv4_backend.can_capture_smla_metadata(
                metadata=SimpleNamespace(
                    dsv4_max_input_capacity=3,
                    actual_seq_lengths_kv=torch.ones(2, dtype=torch.int32),
                ),
                window_size=128,
                build_schedules=MagicMock(side_effect=error),
            )

        self.assertFalse(probe(RuntimeError("unsupported probe length")))
        with self.assertRaises(torch.OutOfMemoryError):
            probe(torch.OutOfMemoryError())

    def _check_arch22_verify_replay(self, probe):
        backend = _low_ratio_backend()
        backend.device = torch.device("cpu")
        backend._is_dspark_algorithm = backend._dsv41_device_seq_lens = True
        backend.is_draft_worker = backend._is_dspark_draft_worker = False
        backend.is_hybrid_swa = backend._dsv4_has_c4 = False
        backend._dsv4_graph_tokens_per_req = 3
        backend._dsv41_smla_capture_by_bs = {}
        backend._dsv4_state_pools_by_ratio = {}
        backend._graph_table_high_water = {}
        in_graph = probe == "supported"
        backend.req_to_token = torch.arange(768).view(3, 256)
        backend.token_to_kv_pool.translate_loc_from_full_to_swa = lambda loc: loc
        for key in ("block_tables", "swa_page_table"):
            backend.graph_metadata[key] = torch.zeros((2, 2), dtype=torch.int32)
        _seed_graph_index_page_tables(backend, bs=2, cols=2)

        positions, slots = self._WINDOW
        # TP padding extends only the flat token axis beyond the six query rows.
        batch = _verify_batch(
            positions=positions + [99, 99],
            out_cache_loc=slots + [999, 999],
            seq_lens=[6, 5],
            batch_size=2,
            draft_token_num=3,
        )
        batch.req_pool_indices = torch.tensor([1, 2])
        batch.ragged_verify_layout = None
        # Short prefixes and a single SWA window share one scheduling tile.
        outputs = []
        schedule = dsv4_backend._dsv41_a3_ops().metadata

        def probe_schedule(*args, **kwargs):
            lengths = kwargs["seqused_ori_kv"]
            if probe == "constant" and kwargs["cmp_residual_kv"] is not None:
                lengths = torch.zeros_like(lengths)
            output = torch.zeros_like(schedule(*args, **kwargs))
            output[: lengths.numel()].copy_(lengths // 256)
            outputs.append((output, lengths.clone() if probe == "stale" else lengths))
            return output

        def replay_schedules():
            for output, lengths in outputs:
                if probe == "broadcast":
                    lengths = lengths[:1].expand_as(lengths)
                step = 2 if probe == "frozen_odd" else 1
                output[: lengths.numel() : step].copy_(lengths[::step] // 256)

        with (
            patch.object(torch, "npu", create=True) as npu,
            patch.object(dsv4_backend._dsv41_a3_ops(), "metadata", probe_schedule),
        ):
            if probe == "unsupported":
                npu.graph.side_effect = RuntimeError("capture unsupported")
            npu.graph.return_value.__enter__.side_effect = outputs.clear
            npu.NPUGraph.return_value.replay.side_effect = replay_schedules
            smaller = SimpleNamespace(**vars(batch))
            smaller.batch_size = 1
            smaller.seq_lens = batch.seq_lens[:1]
            backend.init_forward_metadata_out_graph(smaller, in_capture=True)
            self.assertEqual(
                backend.forward_metadata.dsv41_verify_smla_in_graph,
                probe in ("supported", "broadcast", "frozen_odd"),
            )
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
        fm = backend.graph_metadata[2]
        self.assertEqual(fm.dsv41_verify_smla_in_graph, in_graph)
        self.assertEqual(npu.NPUGraph.call_count, 2)
        c1, c2 = fm.c1_loc, fm.c2_loc
        tables = fm.kernel_metadata.copy()
        for active, page, kept in (
            (2, 2, [150, 200, 201]),
            (1, 4, [150]),
            (0, 2, []),
            (2, 2, [150, 200, 201]),
        ):
            replay = SimpleNamespace(**vars(batch))
            replay.actual_forward_mode = (
                ForwardMode.TARGET_VERIFY if active else ForwardMode.IDLE
            )
            replay.num_padding = 2 - active if active else 0
            replay.out_cache_loc = batch.out_cache_loc[: active * 3]
            if active == 1:
                replay.req_pool_indices = batch.req_pool_indices.flip(0)
            kv = [9 if active else 1, 8 if active == 2 else 1]
            previous = tables["win_metadata"].clone()
            old_slots = c1.clone(), c2.clone()
            backend.init_forward_metadata_out_graph(replay)
            torch.testing.assert_close((c1, c2), old_slots)
            expected = previous if in_graph else torch.tensor(kv, dtype=torch.int32)
            torch.testing.assert_close(tables["win_metadata"], expected)
            backend.init_forward_metadata_in_graph(batch)

            self.assertEqual(fm.seqused.tolist(), [3] * active + [0] * (2 - active))
            self.assertEqual(
                fm.dsv41_live_mask_buf.tolist(),
                [True] * (active * 3) + [False] * (6 - active * 3),
            )
            self.assertEqual(c1.tolist(), slots[: active * 3] + [-1] * (6 - active * 3))
            self.assertEqual(c2.tolist(), kept + [-1] * (5 - len(kept)))
            self.assertEqual(
                fm.positions_cmp_padding_c2.tolist(),
                [6, 4, 6][: len(kept)] + [0] * (5 - len(kept)),
            )
            self.assertEqual(
                fm.c1_index_page_table[0, :2].tolist(), [page * 2, page * 2 + 1]
            )
            self.assertEqual(fm.c2_index_page_table[0, 0].item(), page)
            self.assertEqual(tables["win_metadata"].tolist(), kv)
            self.assertEqual(tables["c1a_metadata"].tolist(), kv + kv)
            self.assertEqual(
                tables["c2a_metadata"].tolist(),
                kv + [x // 2 for x in kv] + [x % 2 for x in kv],
            )

    def test_replay_refreshes_the_index_page_tables(self):
        backend = _low_ratio_backend()
        backend.page_size = 128
        metadata = self._graph_metadata(backend, bs=2, tokens_per_req=3)
        metadata.block_tables[0, 0] = 11
        backend._refresh_graph_dsv41_index_page_tables(metadata)
        # ratio 2 pages 1:1 with the full table; ratio 1 doubles every full page.
        self.assertEqual(metadata.c2_index_page_table.tolist(), [[11, 8], [9, 10]])
        self.assertEqual(metadata.c1_index_page_table[0].tolist(), [22, 23, 16, 17])

    def test_idle_clear_neutralizes_the_metadata(self):
        backend = _low_ratio_backend()
        metadata = self._graph_metadata(backend, bs=2, tokens_per_req=3)
        metadata.c2_loc.fill_(5)
        metadata.positions_cmp_padding_c2.fill_(9)
        metadata.c1_loc.fill_(5)
        metadata.dsv41_cmp_topk_length_c2.fill_(3)
        metadata.dsv41_win_sparse_indices.fill_(7)
        metadata.dsv41_win_topk_length.fill_(4)
        metadata.start_pos.fill_(6)
        metadata.seqused.fill_(3)
        backend._clear_graph_dsv41_verify_metadata(SimpleNamespace(fm=metadata))
        self.assertEqual(metadata.c2_loc.tolist(), [-1] * 5)
        self.assertEqual(metadata.c1_loc.tolist(), [-1] * 6)
        self.assertEqual(metadata.positions_cmp_padding_c2.tolist(), [0] * 5)
        self.assertEqual(metadata.dsv41_cmp_topk_length_c2.tolist(), [[0]] * 6)
        # Zero length with a legal first index: the window side skips instead
        # of feeding MQSMLA an in-prefix -1. Column 0 stays 0; the rest read
        # nothing.
        self.assertTrue((metadata.dsv41_win_sparse_indices[:, :, 1:] == -1).all())
        self.assertTrue((metadata.dsv41_win_sparse_indices[:, :, 0] == 0).all())
        self.assertEqual(metadata.dsv41_win_topk_length.tolist(), [[0]] * 6)
        self.assertEqual(metadata.start_pos.tolist(), [0, 0])
        self.assertEqual(metadata.seqused.tolist(), [0, 0])

    def test_decode_replay_leaves_the_verify_rows_alone(self):
        # Decode owns the shared scalars and the c{1,2} rows; the verify-only
        # topk lengths must survive untouched, or a decode step would inherit a
        # verify step's sparse map.
        backend = _low_ratio_backend()
        metadata = self._graph_metadata(backend, bs=2, tokens_per_req=1)
        metadata.dsv41_win_topk_length.fill_(4)
        metadata.dsv41_cmp_topk_length_c2.fill_(3)
        ctx = self._ctx(
            metadata,
            bs=2,
            live=[6, 5],
            positions=[5, 4],
            out_cache_loc=[300, 400],
            w=1,  # decode feeds one row per request.
        )
        backend._refresh_graph_decode_rows(ctx)
        # start_pos = last live position, seqused = live flag.
        self.assertEqual(metadata.start_pos.tolist(), [5, 4])
        self.assertEqual(metadata.seqused.tolist(), [1, 1])
        self.assertEqual(metadata.c1_loc.tolist(), [300, 400])
        self.assertEqual(metadata.positions_cmp_padding_c1.tolist(), [5, 4])
        self.assertTrue((metadata.dsv41_win_topk_length == 4).all())
        self.assertTrue((metadata.dsv41_cmp_topk_length_c2 == 3).all())


class TestDs41OperatorResolver(CustomTestCase):
    """The seven kernel routes retain the compressor wrapper and caching."""

    def test_resolver_uses_public_kernel_apis(self):
        operator_groups = {
            "sgl_kernel_npu.operators.attention": (
                "compressor_v2",
                "mixed_quant_sparse_flash_mla_dsl",
                "mixed_quant_sparse_flash_mla_metadata_dsl",
            ),
            "sgl_kernel_npu.operators.indexer": (
                "indexer_prologue_k_dsl",
                "quant_lightning_indexer_dsl",
                "quant_lightning_indexer_metadata_dsl",
                "quant_sparse_lightning_indexer_dsl",
                "quant_sparse_lightning_indexer_metadata_dsl",
            ),
        }
        stub_modules = {}
        expected_entries = {}
        for module_name, names in operator_groups.items():
            module = ModuleType(module_name)
            for name in names:
                expected_entries[name] = object()
                setattr(module, name, expected_entries[name])
            stub_modules[module_name] = module
        # The namespace exposes the wrapper under its role, not its module name.
        expected_entries["compressor"] = expected_entries.pop("compressor_v2")
        with patch.dict(sys.modules, stub_modules):
            _real_ds41_ops.cache_clear()
            try:
                resolved_entries = _real_ds41_ops()
                self.assertIs(_real_ds41_ops(), resolved_entries)
                self.assertEqual(vars(resolved_entries), expected_entries)
            finally:
                _real_ds41_ops.cache_clear()


def _v41_prefill_backend():
    backend = _low_ratio_backend()
    backend.device = "cpu"
    backend.req_to_token_pool = SimpleNamespace(row_width=512)
    backend.token_to_kv_pool.translate_loc_from_full_to_swa = lambda loc: loc
    return backend


def _v41_kernel_metadata():
    return {
        "win_metadata": torch.zeros(48, dtype=torch.int32),
        "c1a_metadata": torch.zeros(48, dtype=torch.int32),
        "c2a_metadata": torch.zeros(48, dtype=torch.int32),
        "c1a_qli_metadata": torch.zeros(1024, dtype=torch.int32),
        "c2a_qli_metadata": torch.zeros(1024, dtype=torch.int32),
    }


def _v41_prefill_seed(
    *,
    num_tokens,
    extent,
    prefix,
    block_tables,
    swa_page_table=None,
    cycle=0,
):
    c2_capacity = min(num_tokens, num_tokens // 2 + 1)
    return SimpleNamespace(
        actual_seq_lengths_q=torch.tensor([extent], dtype=torch.int32),
        actual_seq_lengths_q_pa=torch.tensor([0, extent], dtype=torch.int32),
        actual_seq_lengths_kv=torch.tensor([prefix + extent], dtype=torch.int32),
        seqused=torch.tensor([extent], dtype=torch.int32),
        start_pos=torch.tensor([prefix], dtype=torch.int32),
        positions_cmp_padding_c1=torch.zeros(num_tokens, dtype=torch.int64),
        positions_cmp_padding_c2=torch.zeros(c2_capacity, dtype=torch.int64),
        c1_loc=torch.full((num_tokens,), -1, dtype=torch.int32),
        c2_loc=torch.full((c2_capacity,), -1, dtype=torch.int32),
        block_tables=block_tables,
        swa_page_table=(block_tables if swa_page_table is None else swa_page_table),
        kernel_metadata=_v41_kernel_metadata(),
        dsv4_cycle_state_block_table=torch.tensor([cycle], dtype=torch.int32),
    )


def _v41_prefill_batch(*, positions, out_cache_loc, req_index=2):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        global_num_token_non_padded_cpu=len(positions),
        positions=torch.tensor(positions, dtype=torch.int64),
        out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.int64),
        batch_size=1,
        req_pool_indices=torch.tensor([req_index], dtype=torch.int32),
    )


class TestV41PrefillGraphMetadata(CustomTestCase):
    """The V4.1 contract owns capacity buffers and refreshes them in place."""

    def _allocate(self, *, num_tokens=8, separate_swa=False):
        backend = _v41_prefill_backend()
        full = torch.tensor(
            [[1, 2, 3, 4]] if separate_swa else [[0, 0, 0, 0]],
            dtype=torch.int32,
        )
        swa = torch.tensor([[9, 9, 9, 9]], dtype=torch.int32) if separate_swa else full
        seed = _v41_prefill_seed(
            num_tokens=num_tokens,
            extent=num_tokens,
            prefix=0,
            block_tables=full,
            swa_page_table=swa,
        )
        state = Dsv41PrefillGraphMetadata.allocate(
            backend=backend, seed=seed, num_tokens=num_tokens
        )
        return backend, seed, state, full, swa

    def test_allocate_binds_generation_fields_and_shared_page_table(self):
        _, seed, state, full, _ = self._allocate()
        self.assertIsInstance(state, Dsv41PrefillGraphMetadata)
        self.assertEqual(state.win_sparse_indices.shape, (8, 1, 128))
        self.assertEqual(state.win_topk_length.shape, (8, 1))
        self.assertEqual(state.cmp_topk_length[1].shape, (8, 1))
        self.assertEqual(state.positions[2].shape, (5,))
        self.assertEqual(state.locs[2].shape, (5,))
        # Without an explicit bound, capture reserves the full request-pool width.
        self.assertEqual(state.full_block_table.shape, (1, 4))
        self.assertEqual(state.index_page_tables[1].shape, (1, 8))
        self.assertEqual(state.index_page_tables[2].shape, (1, 4))
        self.assertIs(seed.block_tables, state.full_block_table)
        self.assertIs(seed.swa_page_table, state.swa_page_table)
        self.assertIs(state.swa_page_table, state.full_block_table)
        self.assertIs(seed.c1_page_table, state.full_block_table)
        self.assertIs(seed.c2_page_table, state.full_block_table)
        self.assertIs(seed.c1_index_page_table, state.index_page_tables[1])
        self.assertIs(seed.c2_index_page_table, state.index_page_tables[2])
        self.assertIs(seed.dsv41_win_sparse_indices, state.win_sparse_indices)
        self.assertIs(seed.dsv4_prefill_graph_state, state)
        self.assertIs(seed.kernel_metadata, state.kernel_metadata)
        self.assertEqual(
            {key: tensor.shape for key, tensor in state.kernel_metadata.items()},
            {key: tensor.shape for key, tensor in _v41_kernel_metadata().items()},
        )
        self.assertIsNone(seed.c1_topk_indices)
        self.assertIsNone(seed.dsv41_candidate_blocks)
        # The generation contracts are exclusive: no V4 c4/c128 fields or
        # explicit per-token state tables leak into a V4.1 capture.
        self.assertFalse(hasattr(seed, "positions_cmp_padding_c4"))
        self.assertFalse(hasattr(seed, "c4_page_table"))
        self.assertFalse(hasattr(seed, "c4_loc"))
        self.assertEqual(seed.dsv4_explicit_state_block_tables, {})
        self.assertFalse(hasattr(state, "state_tables"))
        self.assertFalse(hasattr(state, "c4_page_table"))

    def test_context_bound_rounds_up_before_index_page_expansion(self):
        backend = _v41_prefill_backend()
        seed = _v41_prefill_seed(
            num_tokens=8,
            extent=8,
            prefix=0,
            block_tables=torch.zeros((1, 1), dtype=torch.int32),
            swa_page_table=torch.zeros((1, 1), dtype=torch.int32),
        )
        # The bound covers three full pages, between the seed's one and the pool's four.
        state = Dsv41PrefillGraphMetadata.allocate(
            backend=backend, seed=seed, num_tokens=8, max_context_len=257
        )
        self.assertEqual(seed.block_tables.shape, (1, 3))
        self.assertEqual(seed.swa_page_table.shape, (1, 3))
        self.assertEqual(seed.c1_index_page_table.shape, (1, 6))
        self.assertEqual(seed.c2_index_page_table.shape, (1, 3))

        live = _v41_prefill_seed(
            num_tokens=8,
            extent=1,
            prefix=256,
            block_tables=torch.tensor([[3, 4, 5]], dtype=torch.int32),
            swa_page_table=torch.tensor([[6, 7, 8]], dtype=torch.int32),
        )
        state.refresh(
            backend=backend,
            live=live,
            forward_batch=_v41_prefill_batch(positions=[256], out_cache_loc=[640]),
        )
        self.assertEqual(seed.swa_page_table.tolist(), [[6, 7, 8]])
        self.assertEqual(seed.c1_index_page_table.tolist(), [[6, 7, 8, 9, 10, 11]])
        self.assertEqual(seed.c2_index_page_table.tolist(), [[3, 4, 5]])

    def test_refresh_updates_in_place_and_neutralizes_dead_rows(self):
        backend, seed, state, _, _ = self._allocate()
        pointers = {
            name: getattr(state, name).data_ptr()
            for name in (
                "full_block_table",
                "swa_page_table",
                "win_sparse_indices",
                "win_topk_length",
                "live_mask",
                "positions_token",
            )
        }
        live = _v41_prefill_seed(
            num_tokens=8,
            extent=5,
            prefix=3,
            block_tables=torch.tensor([[3, 4, 5, 6]], dtype=torch.int32),
            cycle=2,
        )
        state.refresh(
            backend=backend,
            live=live,
            forward_batch=_v41_prefill_batch(
                positions=[3, 4, 5, 6, 7, 0, 0, 0],
                out_cache_loc=[200, 201, 202, 203, 204],
                req_index=2,
            ),
        )
        for name, pointer in pointers.items():
            self.assertEqual(getattr(state, name).data_ptr(), pointer)
        self.assertEqual(state.positions_token.tolist(), [3, 4, 5, 6, 7, 0, 0, 0])
        self.assertEqual(
            state.live_mask.tolist(),
            [True, True, True, True, True, False, False, False],
        )
        self.assertEqual(state.positions[1].tolist(), [3, 4, 5, 6, 7, 0, 0, 0])
        self.assertEqual(state.locs[1].tolist(), [200, 201, 202, 203, 204, -1, -1, -1])
        # ratio 2 keeps only group closers, compacted, with a skip tail.
        self.assertEqual(state.positions[2].tolist(), [2, 4, 6, 0, 0])
        self.assertEqual(state.locs[2].tolist(), [100, 101, 102, -1, -1])
        self.assertEqual(state.win_topk_length[:, 0].tolist(), [4, 5, 6, 7, 8, 0, 0, 0])
        self.assertEqual(
            state.cmp_topk_length[1][:, 0].tolist(), [4, 5, 6, 7, 8, 0, 0, 0]
        )
        self.assertEqual(
            state.cmp_topk_length[2][:, 0].tolist(), [2, 2, 3, 3, 4, 0, 0, 0]
        )
        self.assertEqual(state.full_block_table.tolist(), [[3, 4, 5, 6]])
        self.assertEqual(state.cycle_state_block_table.tolist(), [2])
        self.assertIs(seed.actual_seq_lengths_q_pa, state.actual_q_pa)
        self.assertIs(seed.dsv41_live_mask_buf, state.live_mask)
        self.assertEqual(
            state.index_page_tables[1].tolist(), [[6, 7, 8, 9, 10, 11, 12, 13]]
        )

    def test_separate_swa_table_stays_distinct_from_the_full_table(self):
        backend, seed, state, _, _ = self._allocate(separate_swa=True)
        self.assertFalse(state.swa_shared_with_full)
        self.assertIsNot(state.full_block_table, state.swa_page_table)
        live = _v41_prefill_seed(
            num_tokens=8,
            extent=5,
            prefix=3,
            block_tables=torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
            swa_page_table=torch.tensor([[5, 6, 7, 8]], dtype=torch.int32),
        )
        state.refresh(
            backend=backend,
            live=live,
            forward_batch=_v41_prefill_batch(
                positions=[3, 4, 5, 6, 7, 0, 0, 0],
                out_cache_loc=[200, 201, 202, 203, 204],
            ),
        )
        self.assertEqual(state.full_block_table.tolist(), [[1, 2, 3, 4]])
        self.assertEqual(state.swa_page_table.tolist(), [[5, 6, 7, 8]])
        self.assertIs(seed.c1_page_table, state.full_block_table)

    def test_token_overflow_raises_instead_of_truncating(self):
        backend, _, state, _, _ = self._allocate(num_tokens=8)
        live = _v41_prefill_seed(
            num_tokens=8,
            extent=5,
            prefix=3,
            block_tables=torch.tensor([[3, 4, 5, 6]], dtype=torch.int32),
        )
        with self.assertRaisesRegex(RuntimeError, "token overflow"):
            state.refresh(
                backend=backend,
                live=live,
                forward_batch=_v41_prefill_batch(
                    positions=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                    out_cache_loc=[200, 201, 202, 203, 204],
                ),
            )

    def test_idle_replay_neutralizes_all_state(self):
        backend, _, state, _, _ = self._allocate(num_tokens=4)
        idle = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: True),
            global_num_token_non_padded_cpu=0,
        )
        state.refresh(backend=backend, live=SimpleNamespace(), forward_batch=idle)
        self.assertEqual(state.live_mask.tolist(), [False, False, False, False])
        self.assertEqual(state.locs[1].tolist(), [-1, -1, -1, -1])
        self.assertEqual(state.win_topk_length.tolist(), [[0], [0], [0], [0]])
        self.assertEqual(state.win_sparse_indices[:, 0, 0].tolist(), [0, 0, 0, 0])
        self.assertEqual(state.cycle_state_block_table.tolist(), [0])
        self.assertEqual(state.actual_q_pa.tolist(), [0, 1])

    def test_topk_outputs_are_kept_per_layer(self):
        _, _, state, _, _ = self._allocate()
        first = torch.zeros((8, 4), dtype=torch.int32)
        second = torch.ones((8, 4), dtype=torch.int32)
        self.assertIs(state.stage_topk(3, first), first)
        self.assertIs(state.stage_topk(4, second), second)
        self.assertIs(state.topk_by_layer[3], first)
        self.assertIs(state.topk_by_layer[4], second)


class TestV41TopkSourceResolution(unittest.TestCase):
    """Consumer layers read the last same-ratio index source's top-k."""

    def _backend(self):
        backend = _low_ratio_backend()
        backend._dsv4_compress_ratios = [0, 1, 1, 2, 2, 1, 1, 2, 2]
        backend._dsv41_index_source_layers = (1, 3, 5, 7)
        return backend

    def test_consumers_resolve_to_the_preceding_same_ratio_source(self):
        backend = self._backend()
        self.assertEqual(backend._dsv41_topk_source_for(2, 1), 1)
        self.assertEqual(backend._dsv41_topk_source_for(4, 2), 3)
        self.assertEqual(backend._dsv41_topk_source_for(6, 1), 5)
        self.assertEqual(backend._dsv41_topk_source_for(8, 2), 7)
        # A source layer resolves to itself; before any source there is none.
        self.assertEqual(backend._dsv41_topk_source_for(3, 2), 3)
        self.assertIsNone(backend._dsv41_topk_source_for(0, 1))
        self.assertIsNone(backend._dsv41_topk_source_for(2, 2))

    def test_consumer_reads_the_sources_staged_output(self):
        backend = self._backend()
        staged = torch.ones(3, dtype=torch.int32)
        shared = torch.zeros(3, dtype=torch.int32)
        fm = SimpleNamespace(
            dsv4_prefill_graph_state=SimpleNamespace(topk_by_layer={3: staged}),
            c2_topk_indices=shared,
        )
        self.assertIs(backend._dsv41_topk_for_layer(fm, 4, 2), staged)
        self.assertIs(backend._dsv41_topk_for_layer(fm, 3, 2), staged)
        # Eager metadata has no graph state: the shared attribute is the
        # current source's output.
        eager = SimpleNamespace(c2_topk_indices=shared)
        self.assertIs(backend._dsv41_topk_for_layer(eager, 4, 2), shared)


class TestV41DispatchMetadata(unittest.TestCase):
    """Capacity buffers must produce the same dispatch key set as eager."""

    def test_attention_keys_and_dead_rows(self):
        backend = _low_ratio_backend(window=4)
        win = torch.zeros((6, 1), dtype=torch.int32)
        cmp_1 = torch.zeros((6, 1), dtype=torch.int32)
        cmp_2 = torch.zeros((6, 1), dtype=torch.int32)
        out = backend._dsv41_attention_dispatch_metadata(
            cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
            win_lengths=win,
            cmp_lengths_by_ratio={1: cmp_1, 2: cmp_2},
        )
        self.assertEqual(set(out), {"win_metadata", "c1a_metadata", "c2a_metadata"})

    def test_index_candidate_keys_follow_the_configured_source(self):
        backend = _low_ratio_backend()
        backend._dsv41_candidate_source_layer = 1
        backend._dsv41_candidate_topk_blocks = 64
        backend._dsv41_candidate_block_size = 8
        backend._dsv41_index_source_layers = (1, 2)
        out = backend._dsv41_index_dispatch_metadata(
            cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
            kv_lens=torch.tensor([4], dtype=torch.int32),
            positions=torch.arange(4, dtype=torch.int64),
            batch_size=1,
        )
        self.assertEqual(
            set(out),
            {
                "c1a_qli_metadata",
                "c2a_qli_metadata",
                "c1a_qli_candidate_metadata",
                "c1a_qsli_metadata",
            },
        )

    def test_window_capacity_tail_has_negative_one_and_zero_length(self):
        backend = _low_ratio_backend(window=4)
        positions = torch.tensor([0, 1, 0, 0], dtype=torch.int64)
        live = torch.tensor([True, True, False, False])
        indices = torch.zeros((4, 1, 4), dtype=torch.int32)
        lengths = torch.zeros((4, 1), dtype=torch.int32)
        backend._dsv41_fill_window_buffers(
            positions=positions, live_mask=live, indices=indices, lengths=lengths
        )
        self.assertEqual(lengths[:, 0].tolist(), [1, 2, 0, 0])
        self.assertEqual(
            indices[:, 0, :].tolist(),
            [[0, -1, -1, -1], [0, 1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        )


class TestV41PrefillCapability(unittest.TestCase):
    """The contract gate is one switch for metadata, source and attention."""

    def _backend(self, *, ratios=(1, 2)):
        backend = _low_ratio_backend(ratios=ratios)
        backend.is_draft_worker = False
        backend.enable_encoder_swa_bounded_replay = False
        backend.enable_decoder_swa_bounded_replay = False
        return backend

    def _patch(self, *, breakable=True, arch35=True, cp=1, dcp=1, pp=1):
        return patch.multiple(
            dsv4_backend,
            check_cuda_graph_backend=MagicMock(return_value=breakable),
            get_parallel=MagicMock(
                return_value=SimpleNamespace(
                    attn_cp_size=cp, attn_dcp_size=dcp, pp_size=pp
                )
            ),
            is_npu_arch35=MagicMock(return_value=arch35),
        )

    def test_prefill_graph_off_keeps_v41_on_the_eager_break_path(self):
        with self._patch(breakable=False):
            self.assertFalse(self._backend()._supports_dsv4_prefill_graph_capture())

    def test_supported_v41_config_is_accepted(self):
        with self._patch():
            self.assertTrue(self._backend()._supports_dsv4_prefill_graph_capture())

    def test_bounded_replay_keeps_window_and_tail_metadata_eager(self):
        with self._patch():
            for encoder, decoder in ((True, False), (False, True), (True, True)):
                backend = self._backend()
                backend.enable_encoder_swa_bounded_replay = encoder
                backend.enable_decoder_swa_bounded_replay = decoder
                self.assertFalse(backend._supports_dsv4_prefill_graph_capture())

    def test_v4_path_is_unchanged(self):
        with self._patch():
            self.assertTrue(
                self._backend(ratios=(4, 128))._supports_dsv4_prefill_graph_capture()
            )

    def test_metadata_protocol_is_selected_by_generation(self):
        self.assertIs(
            self._backend()._prefill_graph_metadata_cls(),
            Dsv41PrefillGraphMetadata,
        )
        self.assertIs(
            self._backend(ratios=(4, 128))._prefill_graph_metadata_cls(),
            Dsv4PrefillGraphMetadata,
        )

    def test_unsupported_parallel_is_rejected_and_a3_stays_eager(self):
        with self._patch(cp=2):
            with self.assertRaisesRegex(ValueError, "without CP/DCP"):
                self._backend()._supports_dsv4_prefill_graph_capture()
        with self._patch(pp=2):
            with self.assertRaisesRegex(ValueError, "requires PP=1"):
                self._backend()._supports_dsv4_prefill_graph_capture()
        with self._patch(arch35=False):
            # A3 has no C1/C2 index or candidate buffers; the capability gate
            # falls back to eager instead of raising.
            self.assertFalse(self._backend()._supports_dsv4_prefill_graph_capture())


class TestV41PrefillAdmission(unittest.TestCase):
    def test_mixed_and_over_context_batches_are_rejected(self):
        backend = _low_ratio_backend()
        backend.max_context_len = 10
        mixed = SimpleNamespace(
            forward_mode=SimpleNamespace(is_mixed=lambda: True, is_idle=lambda: False),
            _original_forward_mode=None,
            seq_lens_cpu=torch.tensor([1], dtype=torch.int32),
        )
        self.assertFalse(backend.can_run_prefill_cuda_graph(mixed))
        self.assertFalse(backend.vote_prefill_cuda_graph(mixed))
        long = SimpleNamespace(
            forward_mode=SimpleNamespace(is_mixed=lambda: False, is_idle=lambda: False),
            _original_forward_mode=None,
            seq_lens_cpu=torch.tensor([11], dtype=torch.int32),
        )
        self.assertFalse(backend.can_run_prefill_cuda_graph(long))
        self.assertFalse(backend.vote_prefill_cuda_graph(long))
        converted = SimpleNamespace(
            forward_mode=SimpleNamespace(is_mixed=lambda: False, is_idle=lambda: False),
            _original_forward_mode=SimpleNamespace(is_decode=lambda: True),
            seq_lens_cpu=torch.tensor([1], dtype=torch.int32),
        )
        self.assertFalse(backend.can_run_prefill_cuda_graph(converted))
        ok = SimpleNamespace(
            forward_mode=SimpleNamespace(is_mixed=lambda: False, is_idle=lambda: False),
            _original_forward_mode=None,
            seq_lens_cpu=torch.tensor([9], dtype=torch.int32),
        )
        self.assertTrue(backend.can_run_prefill_cuda_graph(ok))
        self.assertTrue(backend.vote_prefill_cuda_graph(ok))


class TestA3C2LIMetadataAndSkipOutputMask(unittest.TestCase):
    def _a3_backend(self):
        backend = _low_ratio_backend()
        backend._dsv41_candidate_source_layer = 1
        backend._dsv41_index_source_layers = (1, 2)
        backend._dsv41_candidate_block_size = 8
        backend._dsv41_candidate_topk_blocks = 2048
        backend._dsv4_index_n_heads = 32
        backend._dsv4_index_head_dim = 128
        backend._dsv4_index_topk = 512
        backend._dsv4_q_head_num = 64
        backend._dsv4_head_dim = 512
        backend._dsv4_sliding_window_size = 512
        backend.page_size = 128
        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.tensor([0, 3, 7], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 3, 7],
            c1_index_page_table=torch.zeros((2, 4), dtype=torch.int32),
            c2_index_page_table=torch.zeros((2, 4), dtype=torch.int32),
            swa_page_table=torch.zeros((2, 4), dtype=torch.int32),
            kernel_metadata={"win_metadata": torch.zeros(16, dtype=torch.int32)},
        )
        return backend

    def test_a3_eager_prefill_builds_and_reuses_c2_li_metadata(self):
        backend = self._a3_backend()
        meta_tensor = torch.arange(2048, dtype=torch.int32)
        meta_calls = []
        indexer_calls = []

        def fake_meta(**kwargs):
            meta_calls.append(kwargs)
            return meta_tensor

        def fake_indexer(q, k, w, topk, **kwargs):
            indexer_calls.append(kwargs)
            t = q.shape[0]
            indices = torch.zeros((t, 1, topk), dtype=torch.int32)
            if "candidate_topk_blocks" in kwargs:
                return (
                    indices,
                    torch.empty(0),
                    torch.zeros((t, 1, 4), dtype=torch.int32),
                    torch.empty(0, dtype=torch.int32),
                )
            return indices, torch.empty(0)

        fake_ops = SimpleNamespace(
            indexer=fake_indexer,
            indexer_metadata=fake_meta,
        )
        batch = SimpleNamespace(
            forward_mode=dsv4_backend.ForwardMode.EXTEND,
            batch_size=2,
            seq_lens=torch.tensor([4097, 4096], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([4097, 4096], dtype=torch.int32),
            extend_num_tokens=7,
        )
        backend.token_to_kv_pool = SimpleNamespace(
            get_index_k=lambda layer_id: torch.zeros((4, 128, 1, 128))
        )
        backend._dsv41_index_q = lambda layer, x, q_lora, pos: (
            torch.zeros((7, 32, 128)),
            None,
            torch.ones((7, 32)),
        )

        with (
            patch.object(dsv4_backend, "is_npu_arch35", return_value=False),
            patch.object(dsv4_backend, "_dsv41_a3_ops", return_value=fake_ops),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        ):
            built = backend._dsv41_index_kernel_metadata(batch)
            self.assertEqual(set(built), {"c2a_li_metadata"})
            self.assertIs(built["c2a_li_metadata"], meta_tensor)
            self.assertEqual(len(meta_calls), 1)
            self.assertEqual(meta_calls[0]["seqused_k"].tolist(), [2048, 2048])
            self.assertEqual(meta_calls[0]["cmp_residual_k"].tolist(), [1, 0])
            self.assertEqual(meta_calls[0]["cmp_ratio"], 2)
            self.assertEqual(meta_calls[0]["mask_mode"], 3)
            self.assertEqual(meta_calls[0]["layout_q"], "TND")
            self.assertEqual(meta_calls[0]["layout_k"], "PA_BBND")

            backend.forward_metadata.kernel_metadata.update(built)
            q_lora = torch.zeros((7, 16))
            for layer_id in (2, 8, 14):
                layer = SimpleNamespace(
                    layer_id=layer_id,
                    compress_ratio=2,
                    indexer=SimpleNamespace(
                        index_head_dim=128,
                        candidate_topk_blocks=2048,
                        candidate_block_size=8,
                    ),
                )
                backend._dsv41_index_full_topk(
                    layer, None, q_lora, None, batch, candidate=False
                )
            c1_layer = SimpleNamespace(
                layer_id=20,
                compress_ratio=1,
                indexer=SimpleNamespace(
                    index_head_dim=128,
                    candidate_topk_blocks=2048,
                    candidate_block_size=8,
                ),
            )
            backend._dsv41_index_full_topk(
                c1_layer, None, q_lora, None, batch, candidate=True
            )

        self.assertEqual(len(indexer_calls), 4)
        for call in indexer_calls[:3]:
            self.assertIs(call.get("metadata"), meta_tensor)
        self.assertNotIn("metadata", indexer_calls[3])

    def test_a3_li_metadata_skips_decode_cp_and_graph_capture(self):
        backend = self._a3_backend()
        meta_calls = []
        fake_ops = SimpleNamespace(
            indexer_metadata=lambda **kwargs: meta_calls.append(kwargs)
        )
        with (
            patch.object(dsv4_backend, "is_npu_arch35", return_value=False),
            patch.object(dsv4_backend, "_dsv41_a3_ops", return_value=fake_ops),
        ):
            decode_batch = SimpleNamespace(
                forward_mode=dsv4_backend.ForwardMode.DECODE,
                batch_size=2,
                seq_lens=torch.tensor([4096, 4096], dtype=torch.int32),
            )
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=False
            ):
                self.assertEqual(backend._dsv41_index_kernel_metadata(decode_batch), {})

            extend_batch = SimpleNamespace(
                forward_mode=dsv4_backend.ForwardMode.EXTEND,
                batch_size=2,
                seq_lens=torch.tensor([4096, 4096], dtype=torch.int32),
            )
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                self.assertEqual(backend._dsv41_index_kernel_metadata(extend_batch), {})

            backend.forward_metadata.dsv41_cp_kv_lens = torch.tensor(
                [4096, 4096], dtype=torch.int32
            )
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=False
            ):
                self.assertEqual(backend._dsv41_index_kernel_metadata(extend_batch), {})

            # Below C2 length floor (4095 < 4096) skips metadata launch.
            backend.forward_metadata.dsv41_cp_kv_lens = None
            short_kv_batch = SimpleNamespace(
                forward_mode=dsv4_backend.ForwardMode.EXTEND,
                batch_size=2,
                seq_lens=torch.tensor([4095, 4096], dtype=torch.int32),
                seq_lens_cpu=torch.tensor([4095, 4096], dtype=torch.int32),
            )
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=False
            ):
                self.assertEqual(
                    backend._dsv41_index_kernel_metadata(short_kv_batch), {}
                )

            # All query lengths <= 2 skips metadata launch.
            backend.forward_metadata.actual_seq_lengths_q_pa_cpu = [0, 2, 4]
            short_q_batch = SimpleNamespace(
                forward_mode=dsv4_backend.ForwardMode.EXTEND,
                batch_size=2,
                seq_lens=torch.tensor([8192, 8192], dtype=torch.int32),
                seq_lens_cpu=torch.tensor([8192, 8192], dtype=torch.int32),
            )
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=False
            ):
                self.assertEqual(
                    backend._dsv41_index_kernel_metadata(short_q_batch), {}
                )
        self.assertEqual(meta_calls, [])

    def test_a3_attention_skips_masked_fill_on_all_live_eager_prefill(self):
        backend = self._a3_backend()
        raw_out = torch.arange(7 * 2 * 4, dtype=torch.float32).view(7, 2, 4) + 1.0
        fake_ops = SimpleNamespace(attention=lambda *args, **kwargs: (raw_out, None))
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=lambda layer_id: torch.zeros((4, 128, 1, 512))
        )
        layer = SimpleNamespace(layer_id=0, scaling=1.0)
        batch = SimpleNamespace(
            forward_mode=dsv4_backend.ForwardMode.EXTEND,
            batch_size=2,
            seq_lens=torch.tensor([3, 4], dtype=torch.int32),
            extend_num_tokens=7,
            out_cache_loc=torch.arange(128, 135, dtype=torch.int64),
        )
        q = torch.zeros((7, 2, 512))
        with (
            patch.object(dsv4_backend, "is_npu_arch35", return_value=False),
            patch.object(dsv4_backend, "_dsv41_a3_ops", return_value=fake_ops),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        ):
            out = backend._forward_low_ratio_attention(q, layer, batch, None, 0)
            # Skipping masked_fill returns the kernel output directly without copy.
            self.assertIs(out, raw_out)

            # With TP tail padding on q, masked_fill is still skipped and tail is zero-padded.
            q_padded = torch.zeros((9, 2, 512))
            out_padded = backend._forward_low_ratio_attention(
                q_padded, layer, batch, None, 0
            )
            self.assertEqual(out_padded.shape, (9, 2, 4))
            self.assertTrue(torch.equal(out_padded[:7], raw_out))
            self.assertTrue(torch.equal(out_padded[7:], torch.zeros((2, 2, 4))))

    def test_a3_attention_masks_invalid_rows_and_caches_live_mask_on_decode(self):
        backend = self._a3_backend()
        raw_out = torch.ones((2, 2, 4), dtype=torch.float32)
        fake_ops = SimpleNamespace(attention=lambda *args, **kwargs: (raw_out, None))
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=lambda layer_id: torch.zeros((4, 128, 1, 512))
        )
        layer = SimpleNamespace(layer_id=0, scaling=1.0)
        batch = SimpleNamespace(
            forward_mode=dsv4_backend.ForwardMode.DECODE,
            batch_size=2,
            seq_lens=torch.tensor([3, 1], dtype=torch.int32),
            out_cache_loc=torch.tensor([128, 0], dtype=torch.int64),
        )
        q = torch.zeros((2, 2, 512))
        with (
            patch.object(dsv4_backend, "is_npu_arch35", return_value=False),
            patch.object(dsv4_backend, "_dsv41_a3_ops", return_value=fake_ops),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        ):
            out = backend._forward_low_ratio_attention(q, layer, batch, None, 0)
            self.assertTrue(torch.equal(out[0], torch.ones((2, 4))))
            self.assertTrue(torch.equal(out[1], torch.zeros((2, 4))))
            cached = backend.forward_metadata._dsv41_a3_live_mask
            self.assertEqual(cached.tolist(), [True, False])
            # Second layer reuses the cached live mask.
            backend._forward_low_ratio_attention(q, layer, batch, None, 0)
            self.assertIs(backend.forward_metadata._dsv41_a3_live_mask, cached)


if __name__ == "__main__":
    unittest.main()
