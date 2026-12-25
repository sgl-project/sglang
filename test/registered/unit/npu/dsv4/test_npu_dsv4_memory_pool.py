"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool."""

import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=12, suite="extra-a-test-npu")

_QUANT_PATH = SimpleNamespace(packed_dim=MagicMock(return_value=608))
_MEM_CACHE = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
_MEM_CACHE.kv_compress_epilog = MagicMock()
_MEM_CACHE.kv_compress_epilog_v2 = MagicMock()
_MEM_CACHE.scatter_nd_update_ = MagicMock()
_MEM_CACHE.get_npu_kv_quant_path = MagicMock(return_value=_QUANT_PATH)

maybe_stub_modules(
    "torch_npu",
    "sgl_kernel_npu",
    modules={"sgl_kernel_npu.operators.mem_cache": _MEM_CACHE},
)

from sglang.srt.hardware_backend.npu.dsv4 import (  # noqa: E402
    dsv4_memory_pool as pool_mod,
)
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope  # noqa: E402
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (  # noqa: E402
    NPUDSV4IndexerLayout,
    NPUDSV4KVLayout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (  # noqa: E402
    DSV4NPUTokenToKVPool,
    DSV41NPUIndexerPool,
    DSV41NPUSingleKVPool,
    NPUCompressStatePool,
    NPUDeepSeekV4IndexerPool,
    NPUDeepSeekV4SingleKVPool,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (  # noqa: E402
    DeepSeekV4SingleKVPool,
    DeepSeekV4TokenToKVPool,
)

_SINGLE_KV_ARGS = dict(
    size=256,
    page_size=128,
    dtype=torch.bfloat16,
    qk_nope_head_dim=512,
    qk_rope_head_dim=64,
    layer_num=2,
    device="cpu",
    enable_memory_saver=False,
)


def _make_single(layout, **overrides):
    kwargs = dict(_SINGLE_KV_ARGS)
    kwargs.update(overrides)
    return NPUDeepSeekV4SingleKVPool(**kwargs, layout=layout, kernel_page_size=128)


def _make_v41_single(layout, **overrides):
    kwargs = dict(_SINGLE_KV_ARGS)
    kwargs.update(overrides)
    return DSV41NPUSingleKVPool(**kwargs, layout=layout, kernel_page_size=128)


class TestNPUSingleKVPool(CustomTestCase):
    def test_bf16_buffer_is_pa_nd(self):
        pool = _make_single(NPUDSV4KVLayout.V4_BF16)
        # (size + kps + 1) // kps pages, packed K_nope + RoPE row.
        self.assertEqual(pool.kv_buffer[0].shape, (3, 128, 1, 576))
        self.assertEqual(pool.kv_buffer[0].dtype, torch.bfloat16)
        self.assertEqual(pool.bytes_per_page_padded, 128 * 576 * 2)
        info = pool.paged_buffer_info()
        self.assertEqual(info.page_slots, 128)
        self.assertEqual(info.layout, "pa_nd")

    def test_v4_shared_packed_store_keeps_its_own_page_descriptor(self):
        pool = _make_single(
            NPUDSV4KVLayout.V4_BF16,
            dtype=torch.uint8,
            qk_nope_head_dim=448,
        )
        info = pool.paged_buffer_info()
        self.assertEqual(info.layout, pool.kv_layout.value)
        self.assertEqual(info.page_slots, pool.page_size)
        self.assertEqual(info.page_bytes, pool.kv_buffer[0][0].nbytes)
        self.assertEqual(pool.kv_buffer[0].ndim, 2)

    def test_fp8_layout_uses_quant_path_width(self):
        pool = _make_single(NPUDSV4KVLayout.V4_FP8)
        self.assertEqual(pool.kv_buffer[0].shape[-1], 608)
        self.assertEqual(pool.kv_buffer[0].dtype, torch.float8_e4m3fn)

    def test_arch35_packed_kv_dim(self):
        pool = _make_single(NPUDSV4KVLayout.V4_BF16)
        self.assertEqual(pool.dsv4_arch35_packed_kv_dim, 608)


class TestDSV41NPUSingleKVPool(CustomTestCase):
    def test_swa_fp8_row(self):
        pool = _make_v41_single(NPUDSV4KVLayout.V41_SWA_FP8)
        # 576 data + 2 * 18 bf16 scales, aligned to 32 -> 640 bytes.
        self.assertEqual(pool.kv_buffer[0].shape[-1], 640)
        self.assertEqual(pool.kv_buffer[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(pool.dsv41_row_bytes, 640)

    def test_cmp_fp4_row(self):
        pool = _make_v41_single(NPUDSV4KVLayout.V41_CMP_FP4)
        # Packed fp4 data (576 // 2) + 2 * 18 bf16 scales, aligned to 32.
        self.assertEqual(pool.kv_buffer[0].shape[-1], 384)
        self.assertEqual(pool.kv_buffer[0].dtype, torch.uint8)
        self.assertEqual(pool.dsv41_row_bytes, 384)

    def test_c8_row_keeps_pa_nd_layout_for_int8_store(self):
        """BUG REGRESSION: an INT8 C8 pool must not fall back to the shared
        non-PA_ND layout, which mis-sizes the 608-byte rows."""
        pool = _make_v41_single(
            NPUDSV4KVLayout.V41_C8,
            dtype=torch.int8,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
        )
        self.assertEqual(pool.kv_buffer[0].shape, (3, 128, 1, 608))
        self.assertEqual(pool.kv_buffer[0].dtype, torch.int8)
        self.assertEqual(pool.dsv41_row_bytes, 608)
        self.assertEqual(pool.get_bytes_per_token(), pool.kv_buffer[0][0, 0].nbytes)
        self.assertEqual(pool.bytes_per_page_padded, 128 * 608)
        info = pool.paged_buffer_info()
        self.assertEqual(info.page_slots, 128)
        self.assertEqual(info.layout, "pa_nd")
        self.assertEqual(info.page_bytes, 128 * 608)

    def test_rejects_v4_layout(self):
        with self.assertRaises(AssertionError):
            _make_v41_single(NPUDSV4KVLayout.V4_BF16)


class TestNPUKVLayoutBudget(CustomTestCase):
    def _planner(self, *, main, index=None, stages=0, arch35=False, full_bf16=False):
        from sglang.srt.arg_groups.model_override_base import resolved_view
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_pool_configurator import (
            DSV4NPUPoolConfigurator,
        )
        from sglang.srt.runtime_context import get_server_args
        from sglang.test.pool_configurator_fixtures import (
            make_model_runner,
            publish_config,
        )

        ratios = [4, 128] if full_bf16 else [0, 1, 2]
        runner = make_model_runner(
            self,
            num_layers=len(ratios),
            page_size=128,
            is_hybrid_swa=True,
            sliding_window_size=128,
            max_running_requests=2,
        )
        publish_config(
            self,
            dsv4_attn_backend="flashmla",
            page_size=128,
            enable_encoder_swa_bounded_replay=False,
            max_running_requests=2,
            speculative_algorithm="DSPARK" if stages else None,
            speculative_num_draft_tokens=5 if stages else None,
            speculative_dspark_block_size=5 if stages else None,
            indexer_kv_cache_dtype=index,
        )
        runner.server_args = resolved_view(get_server_args())
        runner.kv_cache_dtype = main
        runner.kv_cache_dtype_str = "int8" if main == torch.int8 else "bfloat16"
        cfg = runner.model_config
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim = 448, 64
        cfg.index_head_dim, cfg.window_size = 128, 128
        cfg.compress_ratios = ratios
        cfg.hf_config.kv_source_layer_ids = [] if full_bf16 else [1, 2]
        if full_bf16:
            cfg.hf_config._npu_v4_layout = NPUDSV4KVLayout.V4_FULL_BF16
        runner.spec_algorithm.is_dspark.return_value = bool(stages)
        runner.spec_algorithm.is_none.return_value = not stages
        runner.spec_aux_config.dspark_num_stages = stages
        with patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=arch35
        ):
            return DSV4NPUPoolConfigurator(runner)

    def test_a3_main_and_index_rows_are_priced_independently(self):
        with patch(
            "sglang.srt.mem_cache.deepseek_v4_memory_pool.DSV41_INDEX_PAGE_SIZE", 64
        ):
            for main, row in ((torch.bfloat16, 1024), (torch.int8, 608)):
                for index, key in ((None, 256), ("int8", 130)):
                    for stages in (0, 3):
                        with self.subTest(main=main, index=index, stages=stages):
                            planner = self._planner(
                                main=main, index=index, stages=stages
                            )
                            swa = 3 * row + stages * 1024
                            self.assertEqual(planner.bytes_per_swa_token, swa)
                            planner.swa_cap_tokens = 384
                            self.assertEqual(planner._get_swa_fixed_bytes(), 384 * swa)
                            self.assertEqual(
                                planner._get_bytes_per_full_token(), 1.5 * (row + key)
                            )
                            # For 256 full tokens C1/C2 reserve 128+64 main and 192+128 index rows.
                            self.assertEqual(
                                planner._get_low_ratio_kv_padding_bytes(256),
                                128 * swa + 192 * row + 320 * key,
                            )

    def test_a5_v4_full_bf16_keeps_unscaled_index_keys(self):
        planner = self._planner(main=torch.bfloat16, arch35=True, full_bf16=True)
        self.assertEqual(planner.indexer_bytes_per_token, 128 * 2)
        self.assertEqual(planner.kv_bytes, 512 * 2)
        with self.assertRaisesRegex(ValueError, "A3"):
            self._planner(main=torch.int8, arch35=True)


class TestNPUCompressStatePool(CustomTestCase):
    def _make(self, ratio, **overrides: Any):
        kwargs: dict[str, Any] = dict(
            size=16,
            overlap=ratio == 4,
            head_dim=64,
            dtype=torch.float32,
            device="cpu",
            enable_memory_saver=False,
            ratio=ratio,
            ring_size=4,
            request_scoped=ratio == 128,
            swa_page_size=128,
        )
        kwargs.update(overrides)
        return NPUCompressStatePool(**kwargs)

    def test_ratio4_layout(self):
        pool = self._make(4)
        # dummy loc is the last physical row of the ring-extended pool.
        self.assertEqual(pool.dummy_state_loc, pool._size - 1)
        self.assertEqual(pool.state_cache_3d.shape[1:], (4, 256))

    def test_ratio128_clears_score_buffer(self):
        pool = self._make(128)
        self.assertEqual(pool.dummy_state_loc, pool._size - 1)
        # Cold request banks are cleared: KV zeroed, scores -inf.
        self.assertFalse(torch.any(pool.kv_score_buffer.kv))
        self.assertTrue(torch.all(torch.isneginf(pool.kv_score_buffer.score)))

    def test_ratio_and_dtype_guards(self):
        for case, overrides in (
            ("invalid_ratio", {"ratio": 2}),
            ("invalid_dtype", {"dtype": torch.bfloat16}),
            ("invalid_ring_size", {"ring_size": 0}),
        ):
            with self.subTest(case=case):
                ratio = overrides.pop("ratio", 4)
                with self.assertRaises(AssertionError):
                    self._make(ratio, **overrides)

    def test_invalid_locations_map_to_dummy(self):
        pool = self._make(4)
        out = pool._replace_invalid_with_dummy(torch.tensor([-1, 5]))
        self.assertTrue(torch.equal(out, torch.tensor([pool.dummy_state_loc, 5])))

    def test_translate_from_swa_loc_replaces_negative(self):
        pool = self._make(4)
        out = pool.translate_from_swa_loc_to_state_loc(torch.tensor([-1, 0, 129]))
        self.assertTrue(torch.equal(out, torch.tensor([pool.dummy_state_loc, 0, 5])))

    def test_translate_from_req_position_replaces_negative(self):
        pool = self._make(128)
        out = pool.translate_from_req_position_to_state_loc(
            torch.tensor([0, 1]), torch.tensor([-1, 1])
        )
        self.assertTrue(torch.equal(out, torch.tensor([pool.dummy_state_loc, 5])))


class TestNPUIndexerPool(CustomTestCase):
    def _make(self, cls=NPUDeepSeekV4IndexerPool, **overrides):
        kwargs = dict(
            size=16,
            page_size=128,
            dtype=torch.bfloat16,
            index_head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        if cls is NPUDeepSeekV4IndexerPool:
            kwargs["use_fp4_indexer"] = False
        kwargs.update(overrides)
        return cls(**kwargs, kernel_page_size=128)

    def test_arch35_fp8_rows(self):
        with patch.object(pool_mod, "is_npu_arch35", return_value=True):
            pool = self._make()
        self.assertIsNone(pool.index_k_with_scale_buffer)
        self.assertEqual(pool.index_k_buffer[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(pool.index_scale_buffer[0].dtype, torch.float32)
        self.assertEqual(pool.index_k_buffer[0].shape, (1, 128, 1, 128))

    def test_pre_arch35_int8_rows(self):
        with patch.object(pool_mod, "is_npu_arch35", return_value=False):
            pool = self._make()
        self.assertEqual(pool.index_k_buffer[0].dtype, torch.int8)
        self.assertEqual(pool.index_scale_buffer[0].dtype, torch.float16)

    def test_v41_fp4_rows(self):
        pool = self._make(DSV41NPUIndexerPool, layout=NPUDSV4IndexerLayout.FP4)
        # Packed fp4: 128 // 2 data bytes and 128 // 32 e8m0 scales.
        self.assertEqual(pool.index_k_buffer[0][0, 0].nbytes, 64)
        self.assertEqual(pool.index_scale_buffer[0][0, 0].nbytes, 4)
        self.assertEqual(pool.index_k_buffer[0].shape[-1], 64)
        self.assertEqual(pool.index_scale_buffer[0].shape[-1], 4)
        self.assertEqual(pool.index_k_buffer[0].dtype, torch.uint8)

    def test_v41_int8_index_and_scale_share_page_slots(self):
        pool = self._make(
            DSV41NPUIndexerPool, layout=NPUDSV4IndexerLayout.INT8, size=256
        )
        key = torch.arange(-64, 64, dtype=torch.int8).repeat(4, 1)
        scale = torch.tensor([0.5, 0.25, 1.5, 2.0], dtype=torch.float16)
        pool.set_index_k_scale(0, torch.tensor([128, 257, 0, -1]), key, scale)
        keys, scales = pool.get_index_k(0), pool.get_index_scale(0)
        self.assertEqual(pool.get_bytes_per_token(), 130)
        self.assertEqual(keys.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float16)
        self.assertTrue(torch.equal(keys[1, 0, 0], key[0]))
        self.assertEqual(scales[2, 1, 0, 0].item(), 0.25)
        self.assertFalse(keys[0].any())
        self.assertFalse(scales[0].any())
        info = pool.indexer_buffer_info()
        self.assertEqual(info.key.page_bytes + info.scale.page_bytes, 128 * 130)
        self.assertEqual(
            [row.shape[-1] for row in pool.contiguous_page_row_buffers()],
            [16384, 16384, 256, 256],
        )
        with self.assertRaises(AssertionError):
            pool.set_index_k_scale(0, torch.tensor([128]), key[:1], None)

    def test_v41_rejects_zero_head_dim(self):
        with self.assertRaises(AssertionError):
            self._make(
                DSV41NPUIndexerPool, index_head_dim=0, layout=NPUDSV4IndexerLayout.FP4
            )

    def test_accessors_and_info(self):
        pool = self._make()
        self.assertTrue(pool.has_npu_storage)
        self.assertEqual(
            pool.get_index_k(1).data_ptr(), pool.index_k_buffer[1].data_ptr()
        )
        self.assertEqual(
            pool.get_index_scale(0).data_ptr(),
            pool.index_scale_buffer[0].data_ptr(),
        )
        info = pool.indexer_buffer_info()
        self.assertEqual(info.key.page_slots, 128)
        self.assertIsNotNone(info.scale)
        self.assertEqual(info.scale.page_slots, 128)
        with self.assertRaises(NotImplementedError):
            pool.get_index_k_with_scale_buffer(0)

    def test_contiguous_page_row_buffers(self):
        pool = self._make()
        rows = pool.contiguous_page_row_buffers()
        self.assertEqual(len(rows), 2 * pool.layer_num)
        self.assertTrue(all(row.dtype == torch.uint8 for row in rows))
        self.assertEqual(rows[0].dim(), 2)

    def test_set_index_k_scale(self):
        pool = self._make()
        with self.subTest(has_scale=True):
            with patch.object(pool_mod, "scatter_nd_update_") as scatter:
                pool.set_index_k_scale(
                    0,
                    torch.tensor([0, 1]),
                    torch.zeros(2, 128),
                    torch.zeros(2, 1, dtype=torch.float32),
                )
            self.assertEqual(scatter.call_count, 2)
            k_call, scale_call = scatter.call_args_list
            self.assertEqual(
                (k_call.args[1].shape, k_call.args[1].dtype), ((2, 1), torch.int64)
            )
            self.assertEqual(k_call.args[2].shape, (2, 1, 128))
            self.assertEqual(scale_call.args[1].shape, (2, 1))
            self.assertEqual(scale_call.args[2].shape, (2, 1, 1))
        with self.subTest(has_scale=False):
            with patch.object(pool_mod, "scatter_nd_update_") as scatter:
                pool.set_index_k_scale(0, torch.tensor([0]), torch.zeros(1, 128), None)
            scatter.assert_called_once()
            self.assertEqual(
                (scatter.call_args.args[1].shape, scatter.call_args.args[1].dtype),
                ((1, 1), torch.int64),
            )
            self.assertEqual(scatter.call_args.args[2].shape, (1, 1, 128))

    def test_v41_a3_bf16_write_and_scale_guard(self):
        with patch.object(pool_mod, "is_npu_arch35", return_value=False):
            pool = self._make(DSV41NPUIndexerPool, layout=NPUDSV4IndexerLayout.BF16)
            self.assertEqual(pool.index_k_buffer[0][0, 0].nbytes, 256)
            self.assertEqual(pool.index_scale_buffer[0][0, 0].nbytes, 0)
            # Slot <= 0 stays zeroed (padding page) while slot > 0 receives BF16 rows.
            pool.set_index_k_scale(
                0,
                torch.tensor([-1, 0, 2]),
                torch.ones(3, 128, dtype=torch.bfloat16),
                None,
            )
            flat = pool.index_k_buffer[0].flatten(0, 1)
            self.assertTrue(torch.all(flat[0] == 0.0))
            self.assertTrue(torch.all(flat[2] == 1.0))
            with self.assertRaises(AssertionError):
                pool.set_index_k_scale(
                    0,
                    torch.tensor([1]),
                    torch.ones(1, 128, dtype=torch.bfloat16),
                    torch.ones(1, 1),
                )


def _make_pool(**overrides) -> Any:
    """Build a DSV4NPUTokenToKVPool without running base __init__."""
    pool = object.__new__(DSV4NPUTokenToKVPool)
    pool.qk_nope_head_dim = 512
    pool.qk_rope_head_dim = 64
    pool.device = "cpu"
    pool.swa_page_size = 128
    pool.c128_page_size = 32
    pool.page_size = 128
    pool.num_req_slots = 8
    pool.compression_ratios = []
    pool._npu_window_generation = None
    pool.indexer_kv_cache_dtype = None
    pool.layer_mapping = {}
    pool.kv_pools = {}
    pool.c4_kv_pool = None
    pool.c128_kv_pool = None
    pool.swa_kv_pool = SimpleNamespace(kv_buffer=[torch.zeros(3, 4, 1, 576)])
    pool.compress_state_pools = []
    pool.indexer_compress_state_pools = []
    pool.wait_layer_transfer = MagicMock()
    pool._swa_local_layer_id = MagicMock(side_effect=lambda layer_id: layer_id)
    pool.get_attention_compress_states = MagicMock(return_value="attn_state")
    pool.get_indexer_compress_states = MagicMock(return_value="indexer_state")
    pool._indexer_pool = MagicMock()
    for key, value in overrides.items():
        setattr(pool, key, value)
    return pool


def _v41_single_pool(buf, layout):
    """A DSV41NPUSingleKVPool instance without running its allocator."""
    inner = object.__new__(DSV41NPUSingleKVPool)
    inner.kv_buffer = [buf]
    inner.layout = layout
    return inner


def _layer_item(ratio, pool=None):
    return SimpleNamespace(
        compress_ratio=ratio, compress_layer_id=0, compress_kv_pool=pool
    )


class TestInitValidation(CustomTestCase):
    def _build(self, schedule, **kwargs):
        with (
            patch.object(pool_mod, "get_schedule", return_value=schedule),
            patch.object(DeepSeekV4TokenToKVPool, "__init__", MagicMock()) as base,
        ):
            pool = DSV4NPUTokenToKVPool(**kwargs)
        return pool, base

    def test_accepts_valid_config(self):
        pool, base = self._build(
            SimpleNamespace(c128_page_size=32), npu_window_generation="v41"
        )
        self.assertEqual(pool.c128_page_size, 32)
        self.assertEqual(pool._npu_window_generation, "v41")
        base.assert_called_once()

    def test_rejects_bad_c128_page_size(self):
        for page in (0, -16, 24):
            with self.subTest(page=page), self.assertRaises(ValueError):
                self._build(SimpleNamespace(c128_page_size=page))

    def test_rejects_unknown_generation(self):
        with self.assertRaises(ValueError):
            self._build(SimpleNamespace(c128_page_size=32), npu_window_generation="v5")


class TestPoolFactories(CustomTestCase):
    def setUp(self):
        self.pool = _make_pool()

    def test_get_state_pool_routing(self):
        self.assertEqual(self.pool._get_state_pool(0, True), "indexer_state")
        self.assertEqual(self.pool._get_state_pool(0, False), "attn_state")

    def test_make_compress_state_pool_by_ratio(self):
        self.pool.compressed_pool_configs = {
            r: SimpleNamespace(state_size=16, state_dtype=torch.float32)
            for r in (4, 128)
        }
        self.pool.get_ring_size = MagicMock(return_value=4)
        for ratio, exp_overlap, exp_req_scoped in (
            (4, True, False),
            (128, False, True),
        ):
            with (
                self.subTest(ratio=ratio),
                patch.object(
                    pool_mod, "NPUCompressStatePool", MagicMock(return_value="pool")
                ) as ctor,
            ):
                out = self.pool._make_compress_state_pool(
                    ratio, head_dim=64, enable_memory_saver=False
                )
            self.assertEqual(out, "pool")
            kwargs = ctor.call_args.kwargs
            self.assertEqual(kwargs["overlap"], exp_overlap)
            self.assertEqual(kwargs["request_scoped"], exp_req_scoped)
            self.assertEqual(kwargs["swa_page_size"], 128)

    def test_make_compress_state_pool_rejects_online_c128(self):
        self.pool.compressed_pool_configs = {
            128: SimpleNamespace(state_size=16, state_dtype=torch.float32)
        }
        self.pool.get_ring_size = MagicMock(return_value=1)
        with (
            patch.object(pool_mod, "ONLINE_C128", True),
            self.assertRaises(AssertionError),
        ):
            self.pool._make_compress_state_pool(
                128, head_dim=64, enable_memory_saver=False
            )

    @staticmethod
    def _indexer_kwargs(**overrides):
        kwargs = dict(
            size=16,
            page_size=128,
            dtype=torch.bfloat16,
            index_head_dim=128,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        kwargs.update(overrides)
        return kwargs

    def test_make_indexer_pool_default(self):
        with patch.object(
            pool_mod, "NPUDeepSeekV4IndexerPool", MagicMock(return_value="pool")
        ) as ctor:
            out = self.pool._make_indexer_pool(**self._indexer_kwargs())
        self.assertEqual(out, "pool")
        self.assertEqual(ctor.call_args.kwargs["kernel_page_size"], 128)

    def test_make_indexer_pool_guards(self):
        self.pool._npu_window_generation = "v4"
        for name, kw in (
            ("force_fp4_on_v4", {"force_fp4": True}),
            ("index_k_page8", {"index_k_page8": True}),
        ):
            with self.subTest(case=name), self.assertRaises(AssertionError):
                self.pool._make_indexer_pool(**self._indexer_kwargs(**kw))

    def test_make_indexer_pool_force_fp4_selects_v41_pool(self):
        self.pool._npu_window_generation = "v41"
        fake_pool = SimpleNamespace(index_k_rne=False, use_fp4_indexer=True)
        with (
            patch.object(
                pool_mod,
                "DSV41NPUIndexerPool",
                MagicMock(return_value=fake_pool),
            ) as ctor,
            # force_fp4 sets the arch35-gated reference-rounding marker.
            patch.object(pool_mod, "is_npu_arch35", return_value=True),
        ):
            out = self.pool._make_indexer_pool(**self._indexer_kwargs(force_fp4=True))
        self.assertIs(out, fake_pool)
        self.assertTrue(out.index_k_rne)
        self.assertIs(ctor.call_args.kwargs["layout"], NPUDSV4IndexerLayout.FP4)

    def _make_kv(self, cls, kv_layout, page_size, global_page_size):
        kwargs = dict(
            size=16,
            page_size=page_size,
            dtype=torch.bfloat16,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            global_page_size=global_page_size,
            cls=cls,
            kv_layout=kv_layout,
        )
        with (
            patch.object(
                pool_mod, "NPUDeepSeekV4SingleKVPool", MagicMock(return_value="v4")
            ) as v4,
            patch.object(
                pool_mod, "DSV41NPUSingleKVPool", MagicMock(return_value="v41")
            ) as v41,
        ):
            out = self.pool._make_kv_pool(**kwargs)
        return out, v4, v41

    def test_make_kv_pool_rejects_invalid_inputs(self):
        for name, cls, layout in (
            ("other_class", SimpleNamespace, NPUDSV4KVLayout.V4_BF16),
            ("shared_layout", DeepSeekV4SingleKVPool, "v4"),
        ):
            with self.subTest(case=name), self.assertRaises(AssertionError):
                self._make_kv(cls, layout, 128, 128)

    def test_make_kv_pool_v41_uses_page_as_kernel_page(self):
        out, v4, v41 = self._make_kv(
            DeepSeekV4SingleKVPool, NPUDSV4KVLayout.V41_CMP_FP4, 32, 128
        )
        self.assertEqual(out, "v41")
        self.assertEqual(v41.call_args.kwargs["kernel_page_size"], 32)
        v4.assert_not_called()

    def test_make_pair_state_pool(self):
        self.pool.get_ring_size = MagicMock(return_value=4)
        with (
            patch.object(
                pool_mod, "CompressStatePool", MagicMock(return_value="pair")
            ) as ctor,
            patch.object(pool_mod, "is_npu_arch35", return_value=False),
            patch.object(pool_mod, "get_a3_c2_state_bank_count", lambda n: n + 4),
        ):
            out = self.pool._make_pair_state_pool(False)
        self.assertEqual(out, "pair")
        kwargs = ctor.call_args.kwargs
        self.assertEqual(kwargs["ratio"], 2)
        self.assertTrue(kwargs["request_scoped"])
        self.assertEqual(kwargs["state_cache_page_size"], 4)
        self.assertEqual(kwargs["size"], (self.pool.num_req_slots + 4) * 4)


class TestAccessors(CustomTestCase):
    def setUp(self):
        self.pool = _make_pool()
        self.buf0 = torch.arange(16, dtype=torch.float32).reshape(2, 2, 1, 4)
        self.buf4 = torch.zeros(2, 2, 1, 4) + 4
        self.buf128 = torch.zeros(2, 2, 1, 4) + 128
        self.pool.swa_kv_pool = SimpleNamespace(kv_buffer=[self.buf0])
        self.c4_pool = SimpleNamespace(kv_buffer=[self.buf4])
        self.c128_pool = SimpleNamespace(kv_buffer=[self.buf128])
        self.pool.c4_kv_pool = self.c4_pool
        self.pool.c128_kv_pool = self.c128_pool
        self.pool.layer_mapping = {
            0: _layer_item(0),
            1: _layer_item(4, self.c4_pool),
            2: _layer_item(128, self.c128_pool),
            3: _layer_item(7),
        }

    def test_get_state_cache(self):
        self.pool.get_indexer_compress_states = MagicMock(
            return_value=SimpleNamespace(state_cache_3d="cache")
        )
        self.assertEqual(self.pool.get_state_cache(0, True), "cache")
        self.pool.get_indexer_compress_states.assert_called_once_with(0)

    def test_get_key_value_buffer_routing(self):
        self.assertIs(self.pool.get_key_buffer(0), self.buf0)
        self.assertIs(self.pool.get_key_buffer(1), self.buf4)
        self.assertIs(self.pool.get_value_buffer(1), self.buf4)
        k, v = self.pool.get_kv_buffer(2)
        self.assertIs(k, self.buf128)
        self.assertIs(v, self.buf128)
        with self.assertRaises(ValueError):
            self.pool.get_key_buffer(3)

    def test_get_swa_buffer_plain_and_gathered(self):
        self.assertIs(self.pool.get_swa_buffer(0), self.buf0)
        loc = torch.tensor([0, 3])
        gathered = self.pool.get_swa_buffer(0, loc=loc)
        self.assertTrue(torch.equal(gathered, self.buf0.flatten(0, 1)[loc]))

    def test_index_accessors(self):
        indexer = SimpleNamespace(
            get_index_k=MagicMock(return_value="k"),
            get_index_scale=MagicMock(return_value="scale"),
        )
        self.pool._indexer_pool = MagicMock(return_value=indexer)
        self.assertEqual(self.pool.get_index_k(1), "k")
        self.assertEqual(self.pool.get_index_scale(1), "scale")
        self.pool._indexer_pool.assert_called_with(4)

    def test_get_compress_buffer(self):
        self.assertIsNone(self.pool.get_compress_buffer(0))
        self.assertIs(self.pool.get_compress_buffer(1), self.buf4)
        indexer = SimpleNamespace(get_index_k=MagicMock(return_value="index_k"))
        self.pool._indexer_pool = MagicMock(return_value=indexer)
        self.assertEqual(self.pool.get_compress_buffer(1, from_indexer=True), "index_k")
        gathered = self.pool.get_compress_buffer(1, loc=torch.tensor([0, 1]))
        self.assertEqual(gathered.shape, (2, 1, 4))

    def test_compress_dequant_scale_requires_indexer(self):
        with self.assertRaises(AssertionError):
            self.pool.get_compress_dequant_scale_buffer(1, False)
        indexer = SimpleNamespace(get_index_scale=MagicMock(return_value="scale"))
        self.pool._indexer_pool = MagicMock(return_value=indexer)
        self.assertEqual(self.pool.get_compress_dequant_scale_buffer(1, True), "scale")


class TestBufferInfos(CustomTestCase):
    def setUp(self):
        self.pool = _make_pool()

    def _indexer(self, page_size=128):
        return SimpleNamespace(
            page_size=page_size,
            index_k_buffer=[torch.zeros(1, page_size, 1, 8)],
            index_scale_buffer=[torch.zeros(1, page_size, 1, 1)],
        )

    def test_contiguous_infos_with_c4(self):
        self.pool.c4_kv_pool = SimpleNamespace(kv_buffer=[torch.zeros(2, 4, 1, 8)])
        self.pool.kv_pools = {}
        self.pool._indexer_pool = MagicMock(return_value=self._indexer())
        ptrs, lens, items = self.pool.get_contiguous_buf_infos()
        # c4 KV + index K + index scale.
        self.assertEqual(len(ptrs), 3)
        self.assertTrue(all(length > 0 for length in lens))

    def test_contiguous_infos_with_low_ratio_kv(self):
        self.pool.c4_kv_pool = None
        self.pool.kv_pools = {
            1: SimpleNamespace(kv_buffer=[torch.zeros(2, 4, 1, 8)]),
            2: SimpleNamespace(kv_buffer=[torch.zeros(2, 4, 1, 8)]),
        }
        # Ratio r indexes one page per page_size // r slots.
        indexers = {1: self._indexer(128), 2: self._indexer(64)}
        self.pool._indexer_pool = MagicMock(side_effect=lambda ratio: indexers[ratio])
        ptrs, lens, items = self.pool.get_contiguous_buf_infos()
        # Each ratio contributes KV + index K + index scale.
        self.assertEqual(len(ptrs), 6)
        # Ratio 1: one full page tiles exactly one index page.
        self.assertEqual(items[1], indexers[1].index_k_buffer[0][0].nbytes)
        # Ratio 2: a 64-slot full page holds one 64-slot index page.
        self.assertEqual(items[4], indexers[2].index_k_buffer[0][0].nbytes)

    def test_contiguous_infos_rejects_untiled_index_pages(self):
        self.pool.c4_kv_pool = None
        self.pool.kv_pools = {2: SimpleNamespace(kv_buffer=[torch.zeros(2, 4, 1, 8)])}
        # Ratio 2 pages 64 slots, so a 48-slot index page cannot tile it.
        self.pool._indexer_pool = MagicMock(return_value=self._indexer(page_size=48))
        with self.assertRaises(AssertionError):
            self.pool.get_contiguous_buf_infos()

    def test_state_buf_infos_cover_swa(self):
        self.pool.swa_kv_pool = SimpleNamespace(kv_buffer=[torch.zeros(2, 4, 1, 8)])
        ptrs, lens, items = self.pool.get_state_buf_infos()
        self.assertEqual(len(ptrs), 1)
        self.assertEqual(items[0], self.pool.swa_kv_pool.kv_buffer[0][0].nbytes)

    def test_c4_state_buf_infos_filters_ratio(self):
        state = torch.zeros(4, 8)
        ratio4 = SimpleNamespace(
            ratio=4, ring_size=1, kv_score_buffer=SimpleNamespace(kv_score=state)
        )
        ratio128 = SimpleNamespace(
            ratio=128, ring_size=1, kv_score_buffer=SimpleNamespace(kv_score=state)
        )
        self.pool.swa_kv_pool = SimpleNamespace(kv_buffer=[])
        self.pool.compress_state_pools = [ratio4, None, ratio128]
        self.pool.indexer_compress_state_pools = [ratio4]
        ptrs, lens, items = self.pool.get_state_buf_infos()
        # Only ratio-4 states are registered (attention + indexer).
        self.assertEqual(len(ptrs), 2)
        self.assertEqual(items[0], state[0].nbytes)

    def test_c128_kv_buf_infos(self):
        self.assertEqual(self.pool.get_c128_kv_buf_infos(), ([], [], []))
        self.pool.c128_kv_pool = SimpleNamespace(kv_buffer=[torch.zeros(2, 4, 1, 8)])
        ptrs, lens, items = self.pool.get_c128_kv_buf_infos()
        self.assertEqual(len(ptrs), 1)
        self.assertEqual(items[0], self.pool.c128_kv_pool.kv_buffer[0][0].nbytes)


class TestSwaWrites(CustomTestCase):
    def setUp(self):
        self.pool = _make_pool()
        self.buf = torch.zeros(3, 4, 1, 576)
        self.swa_pool = SimpleNamespace(
            kv_buffer=[self.buf], layout=NPUDSV4KVLayout.V4_BF16
        )
        self.pool.swa_kv_pool = self.swa_pool

    def test_plain_bf16_write_shapes(self):
        for cache, expected_zero_slot in (
            (torch.ones(2, 576), 1),
            (torch.ones(2, 1, 576), 3),
        ):
            with self.subTest(shape=tuple(cache.shape)):
                self.buf.zero_()
                self.pool.set_swa_buffer(0, torch.tensor([0, 2]), cache)
                flat = self.buf.flatten(0, 1)
                self.assertTrue(torch.all(flat[0] == 1.0))
                self.assertTrue(torch.all(flat[2] == 1.0))
                self.assertTrue(torch.all(flat[expected_zero_slot] == 0.0))

    def test_v41_write_arch35_and_a3(self):
        self.pool.swa_kv_pool = _v41_single_pool(self.buf, NPUDSV4KVLayout.V41_SWA_FP8)
        with patch.object(pool_mod, "kv_compress_epilog_v2") as epilog:
            self.pool.set_swa_buffer(0, torch.tensor([0]), torch.zeros(1, 576))
        epilog.assert_called_once()
        self.assertEqual(epilog.call_args.kwargs["quant_mode"], "mxfp8_bf16")
        self.assertEqual(epilog.call_args.kwargs["quant_group_size"], 32)
        self.pool.swa_kv_pool = _v41_single_pool(self.buf, NPUDSV4KVLayout.V41_BF16)
        self.pool.set_swa_buffer(0, torch.tensor([0, 2]), torch.ones(2, 576))
        flat = self.buf.flatten(0, 1)
        self.assertTrue(torch.all(flat[0] == 0.0))
        self.assertTrue(torch.all(flat[2] == 1.0))


class TestPackedWrites(CustomTestCase):
    def setUp(self):
        self.pool = _make_pool()
        self.buf = torch.zeros(3, 128, 1, 608)

    def test_packed_write_rejects_shape_mismatches(self):
        cases = (
            ("arch35_dim", False, torch.tensor([0]), torch.zeros(1, 100)),
            ("arch35_slot", False, torch.tensor([0, 1]), torch.zeros(1, 576)),
            ("dsv41_dim", True, torch.tensor([0]), torch.zeros(1, 100)),
            ("dsv41_slot", True, torch.tensor([0, 1]), torch.zeros(1, 576)),
        )
        for name, is_v41, loc, cache in cases:
            with self.subTest(case=name), self.assertRaises(RuntimeError):
                if is_v41:
                    self.pool._write_dsv41_packed_kv(
                        buf=self.buf,
                        loc=loc,
                        cache=cache,
                        layout=NPUDSV4KVLayout.V41_SWA_FP8,
                    )
                else:
                    self.pool._write_arch35_packed_kv(
                        buf=self.buf, loc=loc, cache=cache
                    )

    def test_dsv41_write_passes_quant_contract(self):
        with patch.object(pool_mod, "kv_compress_epilog_v2") as epilog:
            self.pool._write_dsv41_packed_kv(
                buf=self.buf,
                loc=torch.tensor([0]),
                cache=torch.zeros(1, 576),
                layout=NPUDSV4KVLayout.V41_CMP_FP4,
            )
        kwargs = epilog.call_args.kwargs
        self.assertEqual(kwargs["quant_mode"], "mxfp4_bf16")
        self.assertEqual(kwargs["quant_group_size"], 16)
        self.assertTrue(kwargs["round_scale"])


class TestC8Writes(CustomTestCase):
    def _pool(self, buf):
        return _make_pool(
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            swa_kv_pool=_v41_single_pool(buf, NPUDSV4KVLayout.V41_C8),
        )

    def test_c8_epilog_skips_padding_for_both_window_and_compressed_pages(self):
        buf = torch.full((3, 4, 1, 608), 17, dtype=torch.int8)
        pool = self._pool(buf)
        cmp = torch.full((3, 2, 1, 608), 17, dtype=torch.int8)
        pool.layer_mapping = {
            0: _layer_item(2, _v41_single_pool(cmp, NPUDSV4KVLayout.V41_C8))
        }

        def write(cache, x, slots, *, quant_group_size, quant_mode, impl):
            self.assertEqual(x.dtype, torch.bfloat16)
            self.assertEqual((quant_group_size, quant_mode), (64, "int8_bf16"))
            self.assertEqual(impl, "cann_ops_transformer_a3_int8")
            self.assertEqual(cache.ndim, 4)
            self.assertEqual(slots.tolist()[1:], [-1, -1])
            active = slots != -1
            cache.view(-1, 608)[slots[active].long(), 0] = x[active, 0].to(torch.int8)

        rows = torch.arange(3 * 512, dtype=torch.float32).view(512, 3).T
        with patch.object(pool_mod, "kv_compress_epilog", write):
            pool.set_swa_buffer(0, torch.tensor([5, 0, -1]), rows)
            pool.set_compress_buffer(0, torch.tensor([2, -1, 0]), rows, None, False)
        self.assertEqual(buf[1, 1, 0, 0].item(), 0)
        self.assertEqual(cmp[1, 0, 0, 0].item(), 0)
        self.assertTrue(torch.all(buf[0] == 17))
        self.assertTrue(torch.all(cmp[0] == 17))

    def test_c8_write_rejects_wrong_input_shape(self):
        pool = self._pool(torch.zeros(3, 4, 1, 608, dtype=torch.int8))
        with self.assertRaisesRegex(RuntimeError, "last dim 512"):
            pool.set_swa_buffer(0, torch.tensor([4]), torch.ones(1, 511))
        with self.assertRaisesRegex(RuntimeError, "one slot per token"):
            pool.set_swa_buffer(0, torch.tensor([4, 5]), torch.ones(1, 512))

    def test_empty_c8_write_skips_quantization(self):
        buf = torch.full((3, 4, 1, 608), 17, dtype=torch.int8)
        pool = self._pool(buf)
        with patch.object(pool_mod, "kv_compress_epilog", side_effect=AssertionError):
            pool.set_swa_buffer(
                0, torch.empty(0, dtype=torch.long), torch.empty(0, 512)
            )
        self.assertTrue(torch.all(buf == 17))


class TestRadixNormRopeWrite(CustomTestCase):
    def test_fused_norm_rope_then_store(self):
        for storage, sink in (("paged", None), ("draft_ring", 8), ("workspace", 11)):
            with self.subTest(storage=storage):
                buf = torch.full((3, 4, 1, 576), 7, dtype=torch.bfloat16)
                rows = buf.view(12, 576)
                pool = _make_pool(
                    swa_kv_pool=SimpleNamespace(
                        kv_buffer=[buf], size=8, layout=NPUDSV4KVLayout.V4_BF16
                    ),
                    swa_req_ring_size=4 if storage == "draft_ring" else None,
                    request_window=None,
                )
                if storage == "workspace":
                    pool.swa_kv_pool = None
                    pool.request_window = SimpleNamespace(
                        buffer=MagicMock(return_value=rows)
                    )
                    pool._window_kv_layout = lambda: NPUDSV4KVLayout.V41_BF16

                self._store(pool)
                expected = torch.full_like(rows, 7)
                expected[3] = 9
                if sink is None:
                    expected[0] = 3
                else:
                    expected[sink] = 0
                torch.testing.assert_close(rows, expected)

    def _store(self, pool):
        kv = torch.zeros(2, 576, dtype=torch.bfloat16)
        normalized = torch.tensor([[3] * 576, [9] * 576], dtype=kv.dtype)
        cos = torch.ones(1, 2, 1, 32)
        sin = torch.zeros(1, 2, 1, 32)
        builder = SimpleNamespace(get_cos_sin=MagicMock(return_value=(cos, sin)))
        with (
            patch.object(pool_mod, "rms_norm", return_value=(normalized, None)) as norm,
            patch.object(
                dsv4_rope.Dsv4NpuRoPE, "for_freqs", MagicMock(return_value=builder)
            ),
            patch.object(
                dsv4_rope.Dsv4NpuRoPE,
                "apply_rotary_mul_inplace",
            ) as rope,
        ):
            pool.set_swa_key_buffer_radix_fused_norm_rope(
                layer_id=0,
                swa_loc=torch.tensor([-1, 3]),
                kv=kv,
                kv_weight=torch.ones(576),
                eps=1e-6,
                freqs_cis=torch.ones(16),
                positions=torch.tensor([0, 1]),
            )
        norm.assert_called_once()
        rope.assert_called_once()


class TestSetCompressBuffer(CustomTestCase):
    def _pool(self, ratio, compress_pool=None):
        return _make_pool(layer_mapping={0: _layer_item(ratio, compress_pool)})

    @staticmethod
    def _npu_kv(rows=1, dim=576, fill=0.0):
        t = torch.full((rows, dim), fill)
        return SimpleNamespace(
            device=SimpleNamespace(type="npu"),
            shape=t.shape,
            reshape=t.reshape,
            to=t.to,
        )

    def test_indexer_npu_path(self):
        pool, loc, kv = self._pool(4), torch.tensor([0]), self._npu_kv()
        with self.subTest(has_storage=False):
            pool._indexer_pool = MagicMock(
                return_value=SimpleNamespace(has_npu_storage=False)
            )
            with self.assertRaises(AssertionError):
                pool.set_compress_buffer(0, loc, kv, None, True)
        with self.subTest(has_storage=True):
            indexer = SimpleNamespace(
                has_npu_storage=True, set_index_k_scale=MagicMock()
            )
            pool._indexer_pool = MagicMock(return_value=indexer)
            pool.set_compress_buffer(0, loc, kv, None, True)
            indexer.set_index_k_scale.assert_called_once()

    def test_compressed_pool_required(self):
        pool = self._pool(4, compress_pool=None)
        with self.assertRaises(AssertionError):
            pool.set_compress_buffer(
                0, torch.tensor([0]), torch.zeros(1, 64), None, False
            )

    def test_plain_bf16_npu_write_shapes(self):
        for slot, kv_tensor in ((2, torch.ones(1, 8)), (3, torch.ones(1, 1, 8))):
            with self.subTest(shape=tuple(kv_tensor.shape)):
                buf = torch.zeros(4, 4, 1, 8)
                pool = self._pool(
                    4, SimpleNamespace(kv_buffer=[buf], layout=NPUDSV4KVLayout.V4_BF16)
                )
                kv = SimpleNamespace(
                    device=SimpleNamespace(type="npu"), to=kv_tensor.to
                )
                pool.set_compress_buffer(0, torch.tensor([slot]), kv, None, False)
                self.assertTrue(torch.all(buf.flatten(0, 1)[slot] == 1.0))


class TestDSV4PoolHelpers(CustomTestCase):
    def test_dsv41_indexer_pool_contiguous_page_row_buffers(self):
        pool = object.__new__(DSV41NPUIndexerPool)
        buf = torch.zeros((4, 2, 8), dtype=torch.bfloat16)
        pool.index_k_buffer = [buf]

        pool.layout = NPUDSV4IndexerLayout.BF16
        rows = pool.contiguous_page_row_buffers()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].dtype, torch.uint8)
        self.assertEqual(tuple(rows[0].shape), (4, 32))
        self.assertEqual(rows[0].data_ptr(), buf.data_ptr())

        sentinel = [torch.empty((4, 16), dtype=torch.uint8)]
        pool.layout = NPUDSV4IndexerLayout.FP4
        with patch.object(
            NPUDeepSeekV4IndexerPool,
            "contiguous_page_row_buffers",
            return_value=sentinel,
        ) as super_fn:
            arch35_rows = pool.contiguous_page_row_buffers()
        self.assertIs(arch35_rows, sentinel)
        super_fn.assert_called_once()

    def test_dsv4_kv_pool_get_kv_layer_ids(self):
        pool = object.__new__(DSV4NPUTokenToKVPool)
        pool.c4_kv_pool = None
        self.assertEqual(pool.get_kv_layer_ids(), [])

        pool.c4_kv_pool = SimpleNamespace(kv_buffer=["b0", "b1"])
        pool.sources_by_ratio = {4: [10, 20]}
        pool._indexer_pool = lambda ratio: SimpleNamespace(
            index_k_buffer=["k0", "k1"],
            index_scale_buffer=["s0", "s1"],
        )
        self.assertEqual(pool.get_kv_layer_ids(), [10, 20, 10, 20, 10, 20])


if __name__ == "__main__":
    unittest.main()
