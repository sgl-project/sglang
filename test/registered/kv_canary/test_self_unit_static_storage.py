from __future__ import annotations

import dataclasses
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.srt.kv_canary.storage.api import CanaryCarriage, PoolKind
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MHATokenToKVPoolMXFP8,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    make_base_config,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=16, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


def attach_bands(**kwargs):
    return StaticCanaryStorage.attach(**kwargs).bands()


class PoolPatcherHelper:
    def setUp(self):
        self.device = DEFAULT_DEVICE
        self.config = make_base_config()


class TestStaticStorageOverRealPools(PoolPatcherHelper, CustomTestCase):
    def test_bands_follow_the_layer_router(self):
        """One band per token sub-pool the layer router lists, in its order:
        label rows per slot of that sub-pool, a fingerprint over the whole of
        its first layer's K rows (an MLA sub-pool's latent rows, K and V in one),
        the window band translating through the pool's table. PD carries every
        band, the retraction backup all but a window's over MLA; a hybrid's state
        is not labelled."""
        config = dataclasses.replace(self.config, real_kv_hash_mode=RealKvHashMode.ALL)
        for name, pool in _served_pools(self.device):
            with self.subTest(pool=name):
                storage = StaticCanaryStorage.attach(
                    pool=pool,
                    config=config,
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                router = pool.layer_router
                sub_pools = router.sub_pools()
                self.assertEqual(len(storage.bands()), len(sub_pools))
                for band, sub_pool in zip(storage.bands(), sub_pools, strict=True):
                    rows = _first_layer_rows(router.view(sub_pool.name))
                    window = sub_pool.name == IdSpaceKind.SLIDING_WINDOW
                    self.assertIs(band.kind, PoolKind.SWA if window else PoolKind.FULL)
                    self.assertEqual(band.labels.shape[0], rows.shape[0])
                    (source,) = band.real_kv_sources
                    self.assertEqual(source.tensor.data_ptr(), rows.data_ptr())
                    self.assertEqual(source.read_bytes, rows[0].nbytes)
                    if window:
                        self.assertIs(
                            band.id_translation.table, pool.full_to_swa_index_mapping
                        )
                        self.assertEqual(band.id_translation.unit_tokens, 1)
                    else:
                        self.assertIsNone(band.id_translation)
                # A window restore would index an MLA chunk, one tensor, as rows.
                self.assertEqual(
                    storage.carriage(),
                    CanaryCarriage(pd=True, retraction=name != "window over mla"),
                )

    def test_deepseek_v4_window_labels_cover_the_reserved_logical_page(self):
        """The window allocator reserves one more logical page, so its highest
        slot is size + logical page size - 1 whatever the physical page size:
        slots 128 to 191, that page's first and last, need label rows."""
        pool = mock.Mock(spec=DeepSeekV4TokenToKVPool)
        self.enterContext(
            mock.patch.object(StaticCanaryStorage, "serves", return_value=True)
        )
        pool.swa_kv_pool = SimpleNamespace(size=128, page_size=32, global_page_size=64)
        pool.full_to_swa_index_mapping = torch.zeros(
            8, dtype=torch.int64, device=self.device
        )
        (band,) = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        self.assertGreaterEqual(band.labels.shape[0], 128 + 64)


def _mla_pool(device) -> MLATokenToKVPool:
    return MLATokenToKVPool(
        size=32,
        page_size=1,
        dtype=torch.bfloat16,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
    )


def _mha_pool(device, pool_class: type = MHATokenToKVPool, dtype=torch.bfloat16):
    return pool_class(
        size=32,
        page_size=1,
        head_num=2,
        head_dim=64,
        dtype=dtype,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
    )


def _window_pool(device, *, mla: bool) -> SWAKVPool:
    if mla:
        common = {"page_size": 1, "device": device, "enable_memory_saver": False}
        mla_kwargs = {**common, "kv_lora_rank": 64, "qk_rope_head_dim": 32}
        kwargs = dict(
            full_kv_pool_class=MLATokenToKVPool,
            swa_kv_pool_class=MLATokenToKVPool,
            full_kv_pool_kwargs=mla_kwargs,
            swa_kv_pool_kwargs=mla_kwargs,
        )
    else:
        kwargs = {}
    pool = SWAKVPool(
        size=32,
        size_swa=16,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=0 if mla else 2,
        head_dim=0 if mla else 64,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device=device,
        **kwargs,
    )
    pool.register_mapping(torch.zeros(33, dtype=torch.int64, device=device))
    return pool


def _hybrid_linear_pool(device, *, mla: bool) -> HybridLinearKVPool:
    mla_kwargs = {"use_mla": True, "kv_lora_rank": 64, "qk_rope_head_dim": 32}
    return HybridLinearKVPool(
        size=32,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=2,
        head_dim=64,
        full_attention_layer_ids=[1, 3],
        device=device,
        mamba_pool=None,
        **(mla_kwargs if mla else {}),
    )


def _served_pools(device) -> tuple[tuple[str, object], ...]:
    return (
        ("mha", _mha_pool(device)),
        (
            "mxfp8",
            _mha_pool(device, MHATokenToKVPoolMXFP8, dtype=torch.float8_e4m3fn),
        ),
        ("mla", _mla_pool(device)),
        ("window", _window_pool(device, mla=False)),
        ("window over mla", _window_pool(device, mla=True)),
        ("hybrid linear", _hybrid_linear_pool(device, mla=False)),
        ("hybrid linear over mla", _hybrid_linear_pool(device, mla=True)),
    )


def _first_layer_rows(view) -> torch.Tensor:
    return view.kv_buffer[0] if isinstance(view, MLATokenToKVPool) else view.k_buffer[0]


if __name__ == "__main__":
    unittest.main()
