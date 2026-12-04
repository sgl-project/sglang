import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.kvcache import hicache
from sglang.kernels.ops.kvcache.hicache import (
    DEFAULT_BLOCK_QUOTA,
    TMA_BLOCK_QUOTA,
    HiCacheJitKernel,
    select_hicache_jit_kernel,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.mem_cache.device_pool_info import IndexKeyBufferInfo, IndexKeyLayout
from sglang.srt.mem_cache.pool_host import jit_kernels
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SM90 = dict(sm90=True, hip=False)
TMA = HiCacheJitKernel("tma", block_quota=TMA_BLOCK_QUOTA)


def _register(row, unroll):
    return HiCacheJitKernel("register", row, unroll, DEFAULT_BLOCK_QUOTA)


def _staged(row, unroll):
    return HiCacheJitKernel("staged", row, unroll, DEFAULT_BLOCK_QUOTA)


class TestSelectHicacheJitKernel(unittest.TestCase):
    def test_load_tma_when_pages_tile_the_chunk(self):
        # 576 B MLA rows: 32 rows per TMA stage, so page 64 tiles it.
        self.assertEqual(
            select_hicache_jit_kernel(
                kind="load", element_size=576, page_size=64, **SM90
            ),
            TMA,
        )

    def test_load_plain_when_tma_does_not_apply(self):
        for name, args in (
            ("non-sm90", dict(page_size=64, sm90=False, hip=False)),
            ("page does not tile", dict(page_size=16, **SM90)),  # 32-row chunk
            ("hip", dict(page_size=64, sm90=True, hip=True)),
        ):
            with self.subTest(name):
                self.assertEqual(
                    select_hicache_jit_kernel(kind="load", element_size=1024, **args),
                    _register(1024, 2),
                )

    def test_load_unsupported_row(self):
        # No register kernel tiles 576 B rows, so only sm90+ has a JIT load kernel.
        for row, arch in ((6, SM90), (576, dict(sm90=False, hip=False))):
            with self.subTest(row=row):
                self.assertIsNone(
                    select_hicache_jit_kernel(
                        kind="load", element_size=row, page_size=64, **arch
                    )
                )

    def test_staged_write_back(self):
        self.assertEqual(
            select_hicache_jit_kernel(kind="write_back", element_size=2048, **SM90),
            _staged(2048, 1),
        )
        self.assertIsNone(
            select_hicache_jit_kernel(kind="write_back", element_size=24, **SM90)
        )

    def test_page_unified(self):
        load = dict(kind="page_unified_load", element_size=576)
        self.assertEqual(select_hicache_jit_kernel(**load, **SM90), TMA)
        self.assertEqual(
            select_hicache_jit_kernel(**load, sm90=False, hip=False),
            HiCacheJitKernel("page_unified", 576, block_quota=DEFAULT_BLOCK_QUOTA),
        )
        self.assertEqual(
            select_hicache_jit_kernel(
                kind="page_unified_write_back", element_size=576, is_mla=True, **SM90
            ),
            HiCacheJitKernel("page_unified_write_back", 576, is_mla=True),
        )

    def test_can_use_falls_back_to_plain_when_tma_does_not_load(self):
        with (
            mock.patch.object(hicache, "_is_hip", False),
            mock.patch.object(hicache, "current_arch") as arch,
            mock.patch.object(hicache, "use_hicache_tma_kernel", return_value=False),
            mock.patch.object(hicache, "build_hicache_jit_kernel") as build,
        ):
            arch.return_value.is_sm_at_least.return_value = True
            self.assertTrue(
                hicache.can_use_hicache_jit_kernel(element_size=1024, page_size=64)
            )
        build.assert_called_once_with(_register(1024, 2))

    def test_prewarm_builds_each_key_once_and_survives_failures(self):
        keys = (TMA, _staged(576, 2), TMA)
        with mock.patch.object(
            hicache, "build_hicache_jit_kernel", side_effect=[RuntimeError, None]
        ) as build:
            hicache.prewarm_hicache_jit_kernels(keys)
        self.assertEqual(
            build.call_args_list, [mock.call(TMA), mock.call(_staged(576, 2))]
        )


def _pool_keys(*, load, write_back=(), page_unified=None):
    """The keys the host pool constructors build, through the real can_use_* probes."""
    built = []

    def tma(**kwargs):
        built.append(HiCacheJitKernel("tma", block_quota=kwargs["block_quota"]))
        return True

    with (
        mock.patch.object(hicache, "_is_hip", False),
        mock.patch.object(hicache, "current_arch") as arch,
        mock.patch.object(hicache, "use_hicache_tma_kernel", side_effect=tma),
        mock.patch.object(
            hicache, "build_hicache_jit_kernel", side_effect=built.append
        ),
    ):
        arch.return_value.is_sm_at_least.return_value = True
        hicache.can_use_hicache_jit_kernel(**load)
        for row in write_back:
            hicache.can_use_write_back_jit_kernel(element_size=row)
        if page_unified is not None:
            hicache.can_use_page_unified_write_back_jit_kernel(
                group_bytes=page_unified.group_bytes, is_mla=page_unified.is_mla
            )
            if page_unified.group_bytes <= hicache.TMA_STAGE_BYTES:
                built.append(TMA)  # _use_page_unified_tma_kernel takes the TMA path
            else:
                hicache.can_use_page_unified_load_back_jit_kernel(
                    group_bytes=page_unified.group_bytes
                )
    return tuple(dict.fromkeys(built))


def _mla_config(dsa=False):
    return SimpleNamespace(
        attention_arch=AttentionArch.MLA,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        hf_config=SimpleNamespace(dsa=dsa),
    )


def _mha_config(head_dim=128):
    return SimpleNamespace(
        attention_arch=AttentionArch.MHA,
        head_dim=head_dim,
        v_head_dim=head_dim,
        hf_config=SimpleNamespace(dsa=False),
    )


class TestPrewarmKeysMatchPools(unittest.TestCase):
    def setUp(self):
        mcfg = "sglang.srt.configs.model_config"
        for target, kwargs in (
            (f"{mcfg}.is_deepseek_dsa", dict(side_effect=lambda c: c.dsa)),
            (f"{mcfg}.get_dsa_index_head_dim", dict(return_value=128)),
            (f"{mcfg}.get_dsa_index_kpool", dict(return_value=1)),
            (
                "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
                # The device pool's dim: 656 B fp8_ds_mla rows for DSA, else 576.
                dict(
                    side_effect=lambda model_config, kv_cache_dtype: (
                        656 if model_config.hf_config.dsa else 576
                    )
                ),
            ),
        ):
            patcher = mock.patch(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _prewarm(self, model_config, **kwargs):
        args = dict(kv_dtype=torch.float8_e4m3fn, page_size=64, layout="page_first")
        args.update(kwargs)
        return jit_kernels.hicache_prewarm_jit_kernels(
            model_config, kv_head_num=args.pop("kv_head_num", None), **args, **SM90
        )

    def _mla_pool_keys(self, model_config, *, itemsize, page_size, layout):
        kv_cache_dim = kv_cache_configurator.calculate_mla_kv_cache_dim(
            model_config=model_config, kv_cache_dtype=None
        )
        rows = jit_kernels.mla_host_jit_rows(
            kv_cache_dim=kv_cache_dim, itemsize=itemsize, page_size=page_size
        )
        page_unified = None
        if layout == "page_unified":
            page_unified = PageUnifiedLayout(
                page_size=page_size,
                layer_num=2,
                head_num=1,
                head_group_num=1,
                head_dim=kv_cache_dim,
                itemsize=itemsize,
                is_mla=True,
            )
        return _pool_keys(
            load=dict(page_size=rows.page_size, element_size=rows.row_bytes),
            write_back=rows.write_back_row_bytes if layout == "page_first" else (),
            page_unified=page_unified,
        )

    def _mha_pool_keys(self, *, head_num, head_dim, itemsize, page_size, layout):
        rows = jit_kernels.mha_host_jit_rows(
            head_num=head_num,
            head_dim=head_dim,
            v_head_dim=head_dim,
            itemsize=itemsize,
            page_size=page_size,
        )
        page_unified = None
        if layout == "page_unified":
            page_unified = PageUnifiedLayout(
                page_size=page_size,
                layer_num=2,
                head_num=head_num,
                head_group_num=1,
                head_dim=head_dim,
                itemsize=itemsize,
                is_mla=False,
            )
        return _pool_keys(
            load=dict(page_size=rows.page_size, element_size=rows.row_bytes),
            write_back=rows.write_back_row_bytes if layout == "page_first" else (),
            page_unified=page_unified,
        )

    def _dsa_indexer_pool_keys(
        self,
        *,
        page_size,
        key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
        index_kpool=1,
    ):
        # The buffer info the device pool publishes, and the stride the host
        # pool derives from it (DSAIndexerPoolHost.indexer_page_stride_size).
        info = IndexKeyBufferInfo(
            page_size=page_size,
            buffers=(),
            compress_ratio=index_kpool,
            kernel_page_size=page_size // index_kpool,
            key_layout=key_layout,
        )
        stride = info.kernel_page_bytes // info.page_size * page_size
        rows = jit_kernels.dsa_indexer_host_jit_rows(page_stride_bytes=stride)
        return _pool_keys(
            load=dict(page_size=rows.page_size, element_size=rows.row_bytes),
            write_back=rows.write_back_row_bytes,
        )

    def test_mla_fp8(self):
        for layout in ("page_first", "layer_first", "page_unified"):
            with self.subTest(layout):
                config = _mla_config()
                keys = self._prewarm(config, layout=layout)
                self.assertEqual(
                    keys,
                    self._mla_pool_keys(
                        config, itemsize=1, page_size=64, layout=layout
                    ),
                )
                self.assertEqual(keys[0], TMA)

    def test_mha_bf16(self):
        for layout in ("page_first", "layer_first", "page_unified"):
            with self.subTest(layout):
                keys = self._prewarm(
                    _mha_config(),
                    kv_dtype=torch.bfloat16,
                    kv_head_num=8,
                    layout=layout,
                )
                self.assertEqual(
                    keys,
                    self._mha_pool_keys(
                        head_num=8,
                        head_dim=128,
                        itemsize=2,
                        page_size=64,
                        layout=layout,
                    ),
                )
        self.assertIn(
            _staged(2048, 1),
            self._prewarm(_mha_config(), kv_dtype=torch.bfloat16, kv_head_num=8),
        )

    def test_dsa_kv_and_indexer(self):
        config = _mla_config(dsa=True)
        keys = self._prewarm(config)
        kv = self._mla_pool_keys(config, itemsize=1, page_size=64, layout="page_first")
        indexer = self._dsa_indexer_pool_keys(page_size=64)
        self.assertEqual(keys, tuple(dict.fromkeys(kv + indexer)))
        self.assertEqual(kv, (TMA, _staged(656, 2)))
        self.assertEqual(indexer, (TMA, _staged(132 * 64, 1)))

    def test_dsa_fp4_indexer(self):
        config = _mla_config(dsa=True)
        keys = self._prewarm(config, use_fp4_indexer=True)
        kv = self._mla_pool_keys(config, itemsize=1, page_size=64, layout="page_first")
        indexer = self._dsa_indexer_pool_keys(
            page_size=64, key_layout=IndexKeyLayout.PAGED_FP4_KEYS_WITH_SCALES
        )
        self.assertEqual(keys, tuple(dict.fromkeys(kv + indexer)))
        # 64 B of packed e2m1 keys plus a 4 B ue8m0 scale per token.
        self.assertEqual(indexer, (TMA, _staged(68 * 64, 1)))

    def test_dsa_index_kpool(self):
        config = _mla_config(dsa=True)
        for index_kpool in (2, 4):
            with self.subTest(index_kpool=index_kpool):
                # The DSA override sets the page size to 64 * index_kpool.
                page_size = 64 * index_kpool
                with mock.patch(
                    "sglang.srt.configs.model_config.get_dsa_index_kpool",
                    return_value=index_kpool,
                ):
                    keys = self._prewarm(config, page_size=page_size)
                kv = self._mla_pool_keys(
                    config, itemsize=1, page_size=page_size, layout="page_first"
                )
                indexer = self._dsa_indexer_pool_keys(
                    page_size=page_size, index_kpool=index_kpool
                )
                self.assertEqual(keys, tuple(dict.fromkeys(kv + indexer)))
                # One pooled key per index_kpool tokens: the row stays 64 keys.
                self.assertEqual(indexer, (TMA, _staged(132 * 64, 1)))

    def test_small_row_small_page(self):
        # 16 B rows at page 1: TMA needs 128-row pages and no register kernel
        # tiles 16 B rows, so only the staged write-back kernel builds.
        keys = self._prewarm(
            _mha_config(head_dim=8),
            kv_dtype=torch.bfloat16,
            kv_head_num=1,
            page_size=1,
        )
        self.assertEqual(
            keys,
            self._mha_pool_keys(
                head_num=1, head_dim=8, itemsize=2, page_size=1, layout="page_first"
            ),
        )
        self.assertEqual(keys, (_staged(16, 4),))

    def test_mha_without_head_count_raises(self):
        with self.assertRaises(ValueError):
            self._prewarm(_mha_config(), kv_dtype=torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
