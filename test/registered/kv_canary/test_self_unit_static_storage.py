from __future__ import annotations

import dataclasses
import unittest
from types import SimpleNamespace
from typing import Callable, NamedTuple, Optional
from unittest import mock

import torch

from sglang.kernels.ops.kv_canary.consts import (
    VIOLATION_FIELD_SLOT_IDX,
    RealKvHashMode,
    splitmix64,
)
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    VerifyOrWriteContext,
    launch_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.write import launch_canary_write_kernel
from sglang.srt.environ import envs
from sglang.srt.kv_canary.api import install_canary
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv.memory.views import LabelViewSpec, MHAKVView, MLAKVView
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MHATokenToKVPoolMXFP8,
    MLATokenToKVPool,
    MLATokenToKVPoolFP4,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.kv_canary._canary_helpers import (
    FakeViolationLog,
    make_verify_plan,
    make_write_plan,
    read_slot_fields,
    to_signed_int64,
)
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    make_base_config,
    make_real_mha_pool,
    make_real_mla_pool,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=23, stage="extra-a", runner_config="1-gpu-small")
# backend-specific: exercise the HIP Triton writer for AITER vectorized K.
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


def attach_bands(**kwargs):
    return StaticCanaryStorage.attach(**kwargs).bands()


class PoolPatcherHelper:
    def setUp(self):
        self.device = DEFAULT_DEVICE
        self.config = make_base_config()


class TestStaticStorageOverRealPools(PoolPatcherHelper, CustomTestCase):
    def test_install_rejects_unsupported_pools_before_attachment(self):
        self.enterContext(get_context().override_server_args(page_size=256))
        pools = [
            make_real_mha_pool(
                self.device, MHATokenToKVPoolMXFP8, dtype=torch.float8_e4m3fn
            ),
            make_real_mla_pool(self.device),
            _hybrid_linear_pool(self.device, mla=False),
            DeepSeekV4TokenToKVPool(
                max_num_reqs=1,
                swa_size=256,
                c4_size=0,
                c128_size=0,
                c4_state_pool_size=0,
                c128_state_pool_size=0,
                page_size=256,
                swa_page_size=256,
                dtype=torch.float8_e4m3fn,
                c4_state_dtype=torch.float32,
                c128_state_dtype=torch.float32,
                qk_nope_head_dim=448,
                qk_rope_head_dim=64,
                indexer_head_dim=128,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
                compression_ratios=[0],
            ),
        ]
        if not is_hip():
            pools.append(_dsa_pool(self.device))
        for pool in pools:
            pool_type = type(pool)
            runner = SimpleNamespace(owns_kv_pool=True, token_to_kv_pool=pool)
            with (
                self.subTest(pool=pool_type.__name__),
                mock.patch.object(CanaryConfig, "from_env") as config,
            ):
                config.return_value = self.config
                with self.assertRaisesRegex(NotImplementedError, pool_type.__name__):
                    install_canary(model_runner=runner)
                config.return_value = dataclasses.replace(
                    self.config, mode=CanaryMode.NONE
                )
                self.assertIsNone(install_canary(model_runner=runner))

    def test_bands_follow_the_layer_router(self):
        """Labels count token slots even when the buffer's leading axis counts
        pages. Each source must alias the live pool, including DSA index keys."""
        config = dataclasses.replace(self.config, real_kv_hash_mode=RealKvHashMode.ALL)
        for name, pool in _served_pools(self.device):
            with self.subTest(pool=name):
                router = pool.layer_router
                if isinstance(pool, HybridLinearKVPool):
                    # Bind recurrent layers alongside the attention layers 1 and 3.
                    router.bind_part(
                        sub_pool="state",
                        part=STATE_PART,
                        view=object(),
                        indices={0: 0, 2: 1},
                    )
                self.assertEqual(
                    StaticCanaryStorage.retraction_carried(pool),
                    name in _RETRACTION_CARRIED,
                )
                storage = StaticCanaryStorage.attach(
                    pool=pool,
                    config=config,
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                if isinstance(pool, HybridLinearKVPool):
                    self.assertEqual(
                        [band.sub_pool for band in storage.bands()], [IdSpaceKind.FULL]
                    )
                sub_pools = router.sub_pools()
                self.assertEqual(len(storage.bands()), len(sub_pools))
                for band, sub_pool in zip(storage.bands(), sub_pools, strict=True):
                    view = router.view(sub_pool.name)
                    window = sub_pool.name == IdSpaceKind.SLIDING_WINDOW
                    self.assertIs(band.kind, PoolKind.SWA if window else PoolKind.FULL)
                    self.assertEqual(band.labels.shape[0], view.size + view.page_size)
                    buffers = _first_layer_buffers(view)
                    self.assertEqual(
                        [src.tensor.data_ptr() for src in band.real_kv_sources],
                        [buffer.data_ptr() for buffer in buffers],
                    )
                    source = band.real_kv_sources[0]
                    self.assertEqual(
                        source.read_bytes_per_segment * source.num_segments,
                        buffers[0][0].nbytes // source.page_size,
                    )
                    if window:
                        lut = pool.full_to_swa_index_mapping
                        self.assertEqual(band.swa_index_lut.data_ptr(), lut.data_ptr())
                        self.assertEqual(band.swa_index_lut.numel(), lut.numel())
                    else:
                        self.assertIsNone(band.swa_index_lut)

    def test_retraction_checks_inactive_routes_before_patching(self):
        pool = _window_pool(self.device, mla=False, window_only=True)
        pool.full_kv_pool.native_k_scale_buffer = object()
        self.assertTrue(StaticCanaryStorage.serves(pool))
        self.assertFalse(StaticCanaryStorage.retraction_carried(pool))

    def test_bad_window_source_leaves_full_copy_unpatched(self):
        pool = _window_pool(self.device, mla=False)
        original = pool.full_kv_pool.get_cpu_copy
        pool.swa_kv_pool.k_buffer[0] = torch.empty(
            (17, 7), dtype=torch.uint8, device=self.device
        )
        with self.assertRaisesRegex(ValueError, "token_stride_bytes"):
            self._attach(pool, RealKvHashMode.ALL)
        self.assertEqual(pool.full_kv_pool.get_cpu_copy, original)

    def test_retraction_relocates_full_and_window_labels(self):
        """Move full and window labels to different slots, dropping an evicted row."""
        pool = _window_pool(self.device, mla=False)
        full, window = attach_bands(
            pool=pool,
            config=dataclasses.replace(
                self.config,
                real_kv_hash_mode=RealKvHashMode.ALL,
                fold_v_into_fingerprint=True,
            ),
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        for band, view in ((full, pool.full_kv_pool), (window, pool.swa_kv_pool)):
            k, v = band.real_kv_sources
            self.assertEqual(k.tensor.data_ptr(), view.k_buffer[0].data_ptr())
            self.assertEqual(v.tensor.data_ptr(), view.v_buffer[0].data_ptr())

        old = torch.tensor([1, 2], device=self.device)
        new = torch.tensor([21, 22], device=self.device)
        mapping = pool.full_to_swa_index_mapping
        mapping[old] = torch.tensor([4, 5], device=self.device)
        self.assertEqual(window.resolve_rows(old).tolist(), [4, 5])
        full.labels[1].fill_(11)
        full.labels[2].fill_(12)
        window.labels[4].fill_(14)
        window.labels[5].fill_(15)
        backup = pool.get_cpu_copy(old)
        full.labels.zero_()
        window.labels.zero_()
        mapping.zero_()
        mapping[22] = 9
        pool.load_cpu_copy(backup, new)
        self.assertEqual(full.labels[new, 0].tolist(), [11, 12])
        self.assertEqual(window.labels[[0, 9], 0].tolist(), [0, 15])

    def test_unsupported_window_copy_keeps_native_payload(self):
        """A window over MLA cannot filter a latent chunk as a list of tensors."""
        pool = _window_pool(self.device, mla=True)
        pool.full_to_swa_index_mapping[1] = 3
        attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        with _dcp():
            backup = pool.get_cpu_copy(torch.tensor([1], device=self.device))
        self.assertEqual(len(backup["full"]), pool.full_kv_pool.layer_num)
        self.assertEqual(len(backup["swa"]), pool.swa_kv_pool.layer_num)

    def test_composite_pool_rejects_unserved_sub_pool_leaf(self):
        """HybridLinearKVPool wrapping an unserved MLA subclass must not be served."""
        pool = _hybrid_linear_pool(self.device, mla=True)
        fp4_leaf = MLATokenToKVPoolFP4(
            size=32,
            page_size=1,
            dtype=torch.uint8,
            kv_lora_rank=64,
            qk_rope_head_dim=32,
            layer_num=2,
            device=self.device,
            enable_memory_saver=False,
        )
        pool.full_kv_pool = fp4_leaf
        pool.layer_router = KVLayerRouter.from_layer_maps(
            pool, [(IdSpaceKind.FULL, fp4_leaf, {1: 0, 3: 1})]
        )
        self._assert_unsupported(fp4_leaf)
        self._assert_unsupported(pool)
        window = _window_pool(self.device, mla=False)
        full = window.layer_router.view(IdSpaceKind.FULL)
        swa = window.layer_router.view(IdSpaceKind.SLIDING_WINDOW)
        for full_view, window_view in ((fp4_leaf, swa), (full, fp4_leaf)):
            window.layer_router = KVLayerRouter.from_layer_maps(
                window,
                [
                    (IdSpaceKind.FULL, full_view, {}),
                    (IdSpaceKind.SLIDING_WINDOW, window_view, {0: 0}),
                ],
            )
            self._assert_unsupported(window)

    def _assert_unsupported(self, pool):
        self.assertFalse(StaticCanaryStorage.serves(pool))
        self.assertFalse(StaticCanaryStorage.retraction_carried(pool))
        with self.assertRaises(NotImplementedError):
            self._attach(pool, RealKvHashMode.NONE)

    def test_label_support_requires_an_explicit_compatible_view(self):
        class Separate(MHAKVView):
            kv_label_view = LabelViewSpec("separate_kv")
            kv_cache_layout = "nhd"
            size, page_size = 32, 1

        class Repacked(Separate):
            pass

        class WrongLayout(Separate):
            kv_label_view = LabelViewSpec("latent")

        view = Separate()
        view.k_buffer = [torch.zeros((33, 64), device=self.device)]
        view.v_buffer = [torch.empty_like(view.k_buffer[0])]
        view.layer_router = KVLayerRouter.from_layer_maps(
            view, [(IdSpaceKind.FULL, view, {0: 0})]
        )
        self.assertFalse(StaticCanaryStorage.retraction_carried(view))
        (band,) = self._attach(view, RealKvHashMode.ALL)
        self.assertEqual(
            band.real_kv_sources[0].tensor.data_ptr(), view.k_buffer[0].data_ptr()
        )
        repacked = Repacked()
        repacked.kv_label_view = Separate.kv_label_view
        self._assert_unsupported(repacked)
        self._assert_unsupported(WrongLayout())

    def test_wrapper_requires_exact_routes_even_without_local_layers(self):
        class Window:
            kv_label_routing = "full_and_window"

        class Undeclared(Window):
            pass

        pool = Window()
        leaf = make_real_mha_pool(self.device)
        full = (IdSpaceKind.FULL, leaf, {})
        swa = (IdSpaceKind.SLIDING_WINDOW, leaf, {})
        self._assert_unsupported(pool)
        for parts in (
            [],
            [full],
            [full, full],
            [full, swa, ("extra", leaf, {})],
            [full, (IdSpaceKind.SLIDING_WINDOW, None, {})],
        ):
            pool.layer_router = KVLayerRouter.from_layer_maps(pool, parts)
            self._assert_unsupported(pool)
        pool.layer_router = KVLayerRouter.from_layer_maps(pool, [full, swa])
        self.assertEqual(self._attach(pool, RealKvHashMode.NONE), ())
        unmarked = Undeclared()
        unmarked.layer_router = pool.layer_router
        self._assert_unsupported(unmarked)

    def test_window_only_draft_keeps_the_live_slot_mapping(self):
        pool = _window_pool(self.device, mla=False, window_only=True)
        self.assertTrue(StaticCanaryStorage.retraction_carried(pool))
        (band,) = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=1,
        )
        self.assertIs(band.kind, PoolKind.SWA)
        self.assertEqual(band.kv_token_id_vs_position_offset, 1)
        ids = torch.tensor([22], device=self.device)
        for slot in (5, 6):
            pool.full_to_swa_index_mapping[22] = slot
            self.assertEqual(band.resolve_rows(ids).item(), slot)

    def test_mha_fp4_fingerprints_packed_bytes_without_scales(self):
        for mode in (RealKvHashMode.ALL, RealKvHashMode.PARTIAL):
            for fold_v in (False, True):
                with self.subTest(mode=mode, fold_v=fold_v):
                    pool = make_real_mha_pool(
                        self.device, MHATokenToKVPoolFP4, dtype=torch.uint8
                    )
                    self.assertTrue(StaticCanaryStorage.retraction_carried(pool))
                    rows = [pool.k_buffer[0][1], pool.v_buffer[0][1]]
                    for row in rows:
                        row.random_()
                    (band,) = self._attach(pool, mode, fold_v=fold_v)
                    width = 16 if mode == RealKvHashMode.PARTIAL else None
                    raw = [
                        bytes(row.flatten()[:width].tolist())
                        for row in rows[: 2 if fold_v else 1]
                    ]
                    expected = to_signed_int64(_fold_by_hand(raw))
                    for scale in (0, 1):
                        pool.k_scale_buffer[0][1].fill_(scale)
                        pool.v_scale_buffer[0][1].fill_(scale)
                        _seal_chain(band, slots=[1], mode=mode)
                        self.assertEqual(
                            read_slot_fields(canary_buf=band.labels, slot_idx=1)[3],
                            expected,
                        )

    def _attach(self, pool, mode, *, fold_v=False):
        return attach_bands(
            pool=pool,
            config=dataclasses.replace(
                self.config, real_kv_hash_mode=mode, fold_v_into_fingerprint=fold_v
            ),
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )

    def test_a_label_fingerprints_its_tokens_bytes_in_row_order(self):
        """Read logical token bytes by direct indexing, independent of the
        canary's segment descriptors. Partial mode samples each source once."""
        for mode in (RealKvHashMode.ALL, RealKvHashMode.PARTIAL):
            for name, pool in _served_pools(self.device):
                with self.subTest(pool=name, mode=mode):
                    bands = self._attach(pool, mode)
                    router = pool.layer_router
                    for band in bands:
                        view = router.view(band.sub_pool)
                        _randomize_first_layer(view, seed=len(name))
                        slots = [
                            view.page_size,
                            view.page_size + 1,
                            view.size + view.page_size - 1,
                        ]
                        _seal_chain(band, slots=slots, mode=mode)
                        for slot in slots:
                            _, _, _, stored = read_slot_fields(
                                canary_buf=band.labels, slot_idx=slot
                            )
                            sources = _token_bytes(view, slot)
                            if mode == RealKvHashMode.PARTIAL:
                                sources = [raw[:16] for raw in sources]
                            self.assertEqual(
                                stored,
                                to_signed_int64(_fold_by_hand(sources)),
                                f"slot {slot}",
                            )

    def test_unknown_mha_layout_is_rejected_even_without_hashing(self):
        pool = make_real_mha_pool(self.device, layout="unknown")
        for mode in (RealKvHashMode.NONE, RealKvHashMode.ALL):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(NotImplementedError, "unknown layout"),
            ):
                self._attach(pool, mode)

    def test_vectorized_v_requires_hashing_off(self):
        pool = _vectorized_5d_pool(self.device)
        with self.assertRaisesRegex(NotImplementedError, "vectorized_5d.*V rows"):
            self._attach(pool, RealKvHashMode.ALL, fold_v=True)
        (band,) = self._attach(pool, RealKvHashMode.NONE, fold_v=True)
        self.assertEqual(band.real_kv_sources, ())

    @unittest.skipIf(is_hip(), "ROCm has its own DSA index-key layout")
    def test_index_page_mismatch_requires_hashing_off(self):
        # Both pools have 128 slots per KV page and 64 keys per index page.
        # Only replicated DCP interleaves scales between two groups of keys.
        for pool, reason in (
            (_dsa_pool(self.device, index_kpool=2), "index_kpool=2"),
            (_dsa_pool(self.device, dcp_size=2), "index_page_size=64, page_size=128"),
        ):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(NotImplementedError, reason):
                    self._attach(pool, RealKvHashMode.PARTIAL)
                (band,) = self._attach(pool, RealKvHashMode.NONE)
                self.assertEqual(band.real_kv_sources, ())

    @unittest.skipIf(is_hip(), "Exercise the AITER guard on a token-major fixture")
    def test_preshuffled_index_keys_require_hashing_off(self):
        pool = _dsa_pool(self.device)
        with mock.patch(
            "sglang.srt.layers.attention.dsa.utils.aiter_can_use_preshuffle_paged_mqa",
            return_value=True,
        ):
            with self.assertRaisesRegex(NotImplementedError, "preshuffled"):
                self._attach(pool, RealKvHashMode.ALL)
            (band,) = self._attach(pool, RealKvHashMode.NONE)
            self.assertEqual(band.real_kv_sources, ())

    @unittest.skipIf(is_hip(), "ROCm has its own DSA index-key layout")
    def test_dsa_selects_latent_and_index_layers_independently(self):
        for skip_kv, skip_topk, latent, index in [
            ([False, False], [True, False], 0, 1),
            ([True, False], [False, False], 1, 0),
            ([False, False], [True, True], 0, None),
        ]:
            with self.subTest(latent=latent, index=index):
                pool = _dsa_pool(
                    self.device, skip_kv_layers=skip_kv, skip_topk_layers=skip_topk
                )
                (band,) = self._attach(pool, RealKvHashMode.ALL)
                expected = [pool.kv_buffer[latent]]
                if index is not None:
                    expected.append(pool.index_key_cache.buffer[index])
                self.assertEqual(
                    [src.tensor.data_ptr() for src in band.real_kv_sources],
                    [buf.data_ptr() for buf in expected],
                )

    @unittest.skipIf(is_hip(), "ROCm has its own DSA index-key layout")
    def test_dsa_index_scales_are_outside_the_fingerprint(self):
        pool = _dsa_pool(self.device)
        (band,) = self._attach(pool, RealKvHashMode.ALL)
        slot = pool.page_size + 1
        _seal_chain(band, slots=[slot], mode=RealKvHashMode.ALL)
        page = pool.index_key_cache.buffer[0][1]
        page[pool.page_size * _DSA_KEY_BYTES + 4] ^= 1  # Second token's FP32 scale.
        self.assertEqual(_reported_slots(band, slots=[slot]), [])
        page[_DSA_KEY_BYTES] ^= 1  # First key byte of the same token.
        self.assertEqual(_reported_slots(band, slots=[slot]), [slot])

    @unittest.skipIf(is_hip(), "ROCm has its own DSA index-key layout")
    def test_dsa_short_index_storage_is_rejected(self):
        pool = _dsa_pool(self.device)
        pool.index_buf_size = pool.size - pool.page_size
        with self.assertRaisesRegex(NotImplementedError, "fewer slots"):
            self._attach(pool, RealKvHashMode.ALL)

    @unittest.skipIf(is_hip(), "ROCm has its own DSA index-key layout")
    def test_dsa_nvidia_fp4_indexer_excludes_trailing_scales(self):
        """PAGED_FP4_KEYS_WITH_SCALES packs 64B keys per token followed by 4B scales."""
        pool = _dsa_pool(self.device, use_fp4_indexer=True)
        (band,) = self._attach(pool, RealKvHashMode.ALL)
        slot = pool.page_size + 1
        _seal_chain(band, slots=[slot], mode=RealKvHashMode.ALL)
        page = pool.index_key_cache.buffer[0][1]
        key_bytes = pool.index_key_bytes_per_token
        self.assertEqual(key_bytes, 64)
        page[pool.page_size * key_bytes + 4] ^= 1  # Second token's UE8M0 scales.
        self.assertEqual(_reported_slots(band, slots=[slot]), [])
        page[key_bytes] ^= 1  # First packed key byte of the same token.
        self.assertEqual(_reported_slots(band, slots=[slot]), [slot])


class TestFingerprintsThroughThePoolsWriters(PoolPatcherHelper, CustomTestCase):
    """Real pools written through their own writers. A change confined to a
    later head (HND), a later 16-byte chunk (vectorized_5d) or the index key
    (DSA) of one token is reported for that token only, and rewriting its
    neighbours leaves its fingerprint unchanged."""

    def test_a_change_in_a_later_segment_is_reported_for_its_token_only(self):
        for case in _segmented_cases(self.device):
            with self.subTest(case=case.name):
                (band,) = attach_bands(
                    pool=case.pool,
                    config=dataclasses.replace(
                        self.config,
                        real_kv_hash_mode=RealKvHashMode.ALL,
                        fold_v_into_fingerprint=case.fold_v,
                    ),
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                # Three neighbours inside one page.
                slots = [case.pool.page_size + i for i in (1, 2, 3)]
                rows = case.new_rows(len(slots))
                case.write(slots, rows)
                _seal_chain(band, slots=slots, mode=RealKvHashMode.ALL)
                self.assertEqual(_reported_slots(band, slots=slots), [])

                rows[[0, 2]] = case.new_rows(2)
                case.write(slots, rows)
                self.assertEqual(
                    _reported_slots(band, slots=slots), [slots[0], slots[2]]
                )

                _seal_chain(band, slots=slots, mode=RealKvHashMode.ALL)
                case.change_later_segment(rows[1])
                case.write(slots, rows)
                self.assertEqual(_reported_slots(band, slots=slots), [slots[1]])


def _vectorized_5d_pool(device) -> MHATokenToKVPool:
    """Use the AITER allocation and Triton writer with eight tokens per page."""
    with (
        mock.patch.object(memory_pool, "_use_aiter", True),
        envs.SGLANG_AITER_KV_CACHE_LAYOUT.override("vectorized_5d"),
    ):
        return make_real_mha_pool(device, page_size=8)


_DSA_KWARGS = {"index_head_dim": 128, "kv_cache_dim": 96}
# This fixture uses FP8 keys, one byte per element. Scales follow all keys.
_DSA_KEY_BYTES = _DSA_KWARGS["index_head_dim"]
_DSA_PAGE_SIZE = 64


def _dcp(size: int = 1):
    # A DSA pool sizes its index keys by the decode context-parallel width.
    return get_parallel().override(attn_dcp_size=size, attn_dcp_rank=0)


def _dsa_pool(
    device,
    *,
    index_kpool: int = 1,
    dcp_size: int = 1,
    use_fp4_indexer: bool = False,
    skip_kv_layers: Optional[list[bool]] = None,
    skip_topk_layers: Optional[list[bool]] = None,
) -> DSATokenToKVPool:
    # Keep the physical index page at 64 keys for both pooling and replication.
    page_size = _DSA_PAGE_SIZE * index_kpool * dcp_size
    with _dcp(dcp_size):
        return DSATokenToKVPool(
            size=2 * page_size,
            page_size=page_size,
            index_kpool=index_kpool,
            dcp_replicated=dcp_size > 1,
            use_fp4_indexer=use_fp4_indexer,
            skip_kv_layers=skip_kv_layers,
            skip_topk_layers=skip_topk_layers,
            kv_lora_rank=64,
            dtype=torch.bfloat16,
            qk_rope_head_dim=32,
            layer_num=2,
            device=device,
            enable_memory_saver=False,
            **_DSA_KWARGS,
        )


def _window_pool(
    device, *, mla: bool, dsa: bool = False, window_only: bool = False
) -> SWAKVPool:
    page_size = _DSA_PAGE_SIZE if dsa else 1
    size = 2 * page_size if dsa else 32
    if mla:
        common = {
            "page_size": page_size,
            "device": device,
            "enable_memory_saver": False,
        }
        mla_kwargs = {**common, "kv_lora_rank": 64, "qk_rope_head_dim": 32}
        kwargs = dict(
            full_kv_pool_class=DSATokenToKVPool if dsa else MLATokenToKVPool,
            swa_kv_pool_class=MLATokenToKVPool,
            full_kv_pool_kwargs={**mla_kwargs, **(_DSA_KWARGS if dsa else {})},
            swa_kv_pool_kwargs=mla_kwargs,
        )
    else:
        kwargs = {}
    pool = SWAKVPool(
        size=size,
        size_swa=size // 2,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=0 if mla else 2,
        head_dim=0 if mla else 64,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[] if window_only else [1],
        device=device,
        **kwargs,
    )
    pool.register_mapping(
        torch.zeros(size + page_size, dtype=torch.int64, device=device)
    )
    return pool


def _hybrid_linear_pool(device, *, mla: bool, dsa: bool = False) -> HybridLinearKVPool:
    mla_kwargs = {"use_mla": True, "kv_lora_rank": 64, "qk_rope_head_dim": 32}
    dsa_kwargs = {"use_dsa": True, **_DSA_KWARGS}
    page_size = _DSA_PAGE_SIZE if dsa else 1
    return HybridLinearKVPool(
        size=2 * page_size if dsa else 32,
        dtype=torch.bfloat16,
        page_size=page_size,
        head_num=2,
        head_dim=64,
        full_attention_layer_ids=[1, 3],
        device=device,
        mamba_pool=None,
        **(mla_kwargs if mla else {}),
        **(dsa_kwargs if dsa else {}),
    )


# The pools whose CPU copy carries their labels: an HND pool refuses its copy,
# a vectorized_5d one indexes its pages by slot, DSA's is a dict, and a window
# restore would index an MLA chunk, one tensor, as rows.
_RETRACTION_CARRIED = frozenset(
    ("mha", "mxfp8", "mla", "window", "hybrid linear", "hybrid linear over mla")
)


def _served_pools(device) -> tuple[tuple[str, object], ...]:
    pools = (
        ("mha", make_real_mha_pool(device)),
        (
            "mxfp8",
            make_real_mha_pool(
                device, MHATokenToKVPoolMXFP8, dtype=torch.float8_e4m3fn
            ),
        ),
        ("hnd", make_real_mha_pool(device, page_size=4, layout="hnd")),
        ("vectorized_5d", _vectorized_5d_pool(device)),
        ("mla", make_real_mla_pool(device)),
        ("window", _window_pool(device, mla=False)),
        ("window over mla", _window_pool(device, mla=True)),
        ("hybrid linear", _hybrid_linear_pool(device, mla=False)),
        ("hybrid linear over mla", _hybrid_linear_pool(device, mla=True)),
    )
    if is_hip():
        # The gate refuses byte hashing over DSA on ROCm, whose index keys AITER lays out.
        return pools
    with _dcp():
        return (
            *pools,
            ("dsa", _dsa_pool(device)),
            ("window over dsa", _window_pool(device, mla=True, dsa=True)),
            (
                "hybrid linear over dsa",
                _hybrid_linear_pool(device, mla=True, dsa=True),
            ),
        )


def _first_layer_buffers(view) -> list[torch.Tensor]:
    if isinstance(view, DSATokenToKVPool):
        return [view.kv_buffer[0], view.index_key_cache.buffer[0]]
    if isinstance(view, MLAKVView):
        return [view.kv_buffer[0]]
    return [view.k_buffer[0]]


def _randomize_first_layer(view, *, seed: int) -> None:
    generator = torch.Generator(device=DEFAULT_DEVICE).manual_seed(seed)
    for buffer in _first_layer_buffers(view):
        buffer.view(torch.uint8).random_(generator=generator)


def _token_bytes(view, slot: int) -> list[bytes]:
    """What a token keeps in a sub-pool's first layer, read by plain indexing
    on each layout, in the order of its NHD row: its K, or its latent row and
    then its index key (a DSA page keeps its tokens' keys before their scales)."""
    page, offset = divmod(slot, view.page_size)
    if isinstance(view, MLAKVView):
        rows = [view.kv_buffer[0][slot]]
        if isinstance(view, DSATokenToKVPool):
            key_bytes = view.page_size * _DSA_KEY_BYTES
            keys = view.index_key_cache.buffer[0][page, :key_bytes]
            rows.append(keys.view(view.page_size, _DSA_KEY_BYTES)[offset])
    elif view.kv_cache_layout == "hnd":
        rows = [view.k_buffer[0][page, :, offset]]
    elif view.kv_cache_layout == "vectorized_5d":
        rows = [view.k_buffer[0][page, :, :, offset]]
    else:
        rows = [view.k_buffer[0][slot]]
    return [
        bytes(row.contiguous().view(torch.uint8).flatten().tolist()) for row in rows
    ]


def _fold_by_hand(sources: list[bytes]) -> int:
    """The fingerprint's definition: each source's bytes as little-endian 8-byte
    words folded with splitmix64, then the sources folded in order."""
    acc = 0
    for raw in sources:
        source_hash = 0
        for start in range(0, len(raw), 8):
            word = int.from_bytes(raw[start : start + 8], "little")
            source_hash = splitmix64(source_hash ^ word)
        acc = splitmix64(acc ^ source_hash)
    return acc


def _context(
    band, *, log: FakeViolationLog, mode: RealKvHashMode
) -> VerifyOrWriteContext:
    return VerifyOrWriteContext(
        canary_buf=band.labels,
        kernel_kind=CanaryLaunchTag.HEAD_FULL,
        violation_ring=log.ring,
        violation_write_index=log.write_index,
        slot_run_counter=log.slot_run_counter,
        kernel_run_counter=log.kernel_run_counter,
        real_kv_sources=band.real_kv_sources,
        real_kv_hash_mode=mode,
        enable_chain_position_assert=log.enable_chain_position_assert,
    )


def _seal_chain(band, *, slots: list[int], mode: RealKvHashMode) -> None:
    """Writes whole labels for ``slots`` as one request's chain, fingerprints
    included, with the band's sources."""
    device = band.labels.device
    log = FakeViolationLog.allocate(device=device)
    launch_canary_write_kernel(
        context=_context(band, log=log, mode=mode),
        plan=make_write_plan(
            write_offsets=[0, len(slots)],
            seed_slot_indices=[-1],
            num_valid_reqs=1,
            device=device,
        ),
        input_ids=torch.arange(100, 100 + len(slots), device=device),
        positions=torch.arange(len(slots), device=device),
        out_cache_loc=torch.tensor(slots, dtype=torch.int64, device=device),
        enable_write_input_assert=False,
        expected_input_tokens=None,
        expected_input_positions=None,
    )
    assert int(log.write_index[0].item()) == 0


def _reported_slots(band, *, slots: list[int]) -> list[int]:
    """The slots of the chain ``_seal_chain`` wrote whose verify reports a
    violation, in byte-hashing mode."""
    device = band.labels.device
    log = FakeViolationLog.allocate(device=device)
    launch_canary_verify_kernel(
        context=_context(band, log=log, mode=RealKvHashMode.ALL),
        plan=make_verify_plan(
            slot_indices=slots,
            positions=list(range(len(slots))),
            prev_slot_indices=[-1, *slots[:-1]],
            device=device,
        ),
        check_verify_expected_token=False,
    )
    num_violations = int(log.write_index[0].item())
    return sorted(log.ring[:num_violations, VIOLATION_FIELD_SLOT_IDX].tolist())


class _SegmentedCase(NamedTuple):
    name: str
    pool: object
    fold_v: bool
    # Rows to write for n tokens, and how the pool's own writer stores them.
    new_rows: Callable[[int], torch.Tensor]
    write: Callable[[list[int], torch.Tensor], None]
    # Changes one token's row in a segment after its first.
    change_later_segment: Callable[[torch.Tensor], None]


def _segmented_cases(device) -> list[_SegmentedCase]:
    def kv_rows(n: int) -> torch.Tensor:
        # [tokens, K or V, heads, head_dim]
        return torch.randn(n, 2, 2, 64, dtype=torch.bfloat16, device=device)

    def kv_writer(pool):
        def write(slots: list[int], rows: torch.Tensor) -> None:
            pool.set_kv_buffer(
                SimpleNamespace(layer_id=0),
                torch.tensor(slots, dtype=torch.int64, device=device),
                rows[:, 0].contiguous(),
                rows[:, 1].contiguous(),
            )

        return write

    def change_last_head(k_or_v: int):
        def change(row: torch.Tensor) -> None:
            row[k_or_v, -1] = torch.randn_like(row[k_or_v, -1])

        return change

    def change_last_chunk(row: torch.Tensor) -> None:
        # The last 16-byte chunk of K's last head: 8 bf16 elements.
        row[0, -1, -8:] = torch.randn_like(row[0, -1, -8:])

    hnd = make_real_mha_pool(device, page_size=4, layout="hnd")
    hnd_v = make_real_mha_pool(device, page_size=4, layout="hnd")
    vectorized_5d = _vectorized_5d_pool(device)
    cases = [
        _SegmentedCase(
            name="hnd, a later head of K",
            pool=hnd,
            fold_v=False,
            new_rows=kv_rows,
            write=kv_writer(hnd),
            change_later_segment=change_last_head(0),
        ),
        _SegmentedCase(
            name="hnd, a later head of V folded in",
            pool=hnd_v,
            fold_v=True,
            new_rows=kv_rows,
            write=kv_writer(hnd_v),
            change_later_segment=change_last_head(1),
        ),
        _SegmentedCase(
            name="vectorized_5d, a later 16-byte chunk of K",
            pool=vectorized_5d,
            fold_v=False,
            new_rows=kv_rows,
            write=kv_writer(vectorized_5d),
            change_later_segment=change_last_chunk,
        ),
    ]
    if is_hip():
        return cases
    dsa = _dsa_pool(device)

    def index_key_rows(n: int) -> torch.Tensor:
        return torch.randint(
            0, 256, (n, _DSA_KEY_BYTES), dtype=torch.uint8, device=device
        )

    def write_index_keys(slots: list[int], rows: torch.Tensor) -> None:
        dsa.set_index_k_scale_buffer(
            layer_id=0,
            loc=torch.tensor(slots, dtype=torch.int64, device=device),
            index_k=rows.view(torch.float8_e4m3fn),
            index_k_scale=torch.ones(len(slots), 1, device=device),
        )

    def change_key_tail(row: torch.Tensor) -> None:
        row[-1] ^= 0xFF

    return [
        *cases,
        _SegmentedCase(
            name="dsa, the index key",
            pool=dsa,
            fold_v=False,
            new_rows=index_key_rows,
            write=write_index_keys,
            change_later_segment=change_key_tail,
        ),
    ]


if __name__ == "__main__":
    unittest.main()
