from __future__ import annotations

import dataclasses
import unittest
from types import SimpleNamespace
from typing import Callable, NamedTuple, Optional
from unittest import mock

import torch

from sglang.kernels.ops.kv_canary.consts import (
    MAX_REAL_KV_SOURCES,
    VIOLATION_FIELD_SLOT_IDX,
    RealKvHashMode,
    splitmix64,
)
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    RealKvSource,
    VerifyOrWriteContext,
    VerifyPlan,
    launch_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.write import launch_canary_write_kernel
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.utils import check_state_wire
from sglang.srt.environ import envs
from sglang.srt.kv_canary.pd_labels import (
    label_state_entries,
    label_wire_key,
    with_draft_labels,
)
from sglang.srt.kv_canary.pool_patcher.cpu_copy import patch_cpu_copy_methods
from sglang.srt.kv_canary.storage.api import CanaryCarriage, PoolKind
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MHATokenToKVPool,
    MHATokenToKVPoolMXFP8,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_parallel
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
    make_mha_pool,
    make_swa_pool,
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


class TestAttachCanaryBuffers(PoolPatcherHelper, CustomTestCase):
    def test_an_mha_pool_gets_one_label_per_slot_over_its_k_or_kv_rows(self):
        """One label row per slot; its fingerprint covers the first layer's K
        rows, and its V rows too when they are folded in."""
        config = dataclasses.replace(self.config, real_kv_hash_mode=RealKvHashMode.ALL)
        for fold_v in (False, True):
            with self.subTest(fold_v=fold_v):
                pool = make_mha_pool(self.device, num_slots=16, dim=8, layer_num=2)
                (group,) = attach_bands(
                    pool=pool,
                    config=dataclasses.replace(config, fold_v_into_fingerprint=fold_v),
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                self.assertIs(group.kind, PoolKind.FULL)
                self.assertEqual(group.labels.shape, (16, CANARY_SLOT_BYTES))
                rows = [pool.k_buffer[0]] + ([pool.v_buffer[0]] if fold_v else [])
                self.assertEqual(
                    [source.tensor.data_ptr() for source in group.real_kv_sources],
                    [buffer.data_ptr() for buffer in rows],
                )

    def test_a_window_pool_gets_a_full_band_and_a_window_band(self):
        """Verify SWA pools allocate full and SWA label buffers."""
        pool = make_swa_pool(self.device, full_slots=16, swa_slots=8)
        groups_tuple = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        groups = {g.kind: g for g in groups_tuple}
        self.assertEqual(set(groups.keys()), {PoolKind.FULL, PoolKind.SWA})
        self.assertEqual(groups[PoolKind.FULL].labels.shape[0], 16)
        self.assertEqual(groups[PoolKind.SWA].labels.shape[0], 8)
        self.assertIsNotNone(groups[PoolKind.SWA].id_translation)
        self.assertIsNone(groups[PoolKind.FULL].id_translation)


class TestStaticStorageOverRealPools(PoolPatcherHelper, CustomTestCase):
    def test_bands_follow_the_layer_router(self):
        """One band per token sub-pool the layer router lists, in its order,
        with a label row per slot of that sub-pool: an HND or vectorized_5d
        buffer's leading dim counts pages, and labels sized by it would be
        written past their end. The window band translates through the pool's
        table. PD carries every band; the retraction backup only a CPU copy the
        label wrapper handles. A hybrid's state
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
                    view = router.view(sub_pool.name)
                    window = sub_pool.name == IdSpaceKind.SLIDING_WINDOW
                    self.assertIs(band.kind, PoolKind.SWA if window else PoolKind.FULL)
                    self.assertEqual(band.labels.shape[0], view.size + view.page_size)
                    if window:
                        self.assertIs(
                            band.id_translation.table, pool.full_to_swa_index_mapping
                        )
                        self.assertEqual(band.id_translation.unit_tokens, 1)
                    else:
                        self.assertIsNone(band.id_translation)
                self.assertEqual(
                    storage.carriage(),
                    CanaryCarriage(pd=True, retraction=name in _RETRACTION_CARRIED),
                )

    def test_deepseek_v4_window_labels_cover_the_reserved_logical_page(self):
        """The window allocator reserves one more logical page, so its highest
        slot is size + logical page size - 1 whatever the physical page size:
        slots 128 to 191, that page's first and last, need label rows."""
        pool = DeepSeekV4TokenToKVPool.__new__(DeepSeekV4TokenToKVPool)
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

    def test_a_label_fingerprints_its_tokens_bytes_in_row_order(self):
        """The fingerprint the write kernel stores for a slot folds every byte
        its token keeps in the band's first layer, in the order of the token's
        NHD row: its K in any layout, its latent row, and a DSA token's index
        key after it. So it equals the fingerprint of the same K stored NHD."""
        config = dataclasses.replace(self.config, real_kv_hash_mode=RealKvHashMode.ALL)
        for name, pool in _served_pools(self.device):
            with self.subTest(pool=name):
                bands = attach_bands(
                    pool=pool,
                    config=config,
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                router = pool.layer_router
                for band, sub_pool in zip(bands, router.sub_pools(), strict=True):
                    view = router.view(sub_pool.name)
                    _randomize_first_layer(view, seed=len(name))
                    # Two tokens of the first real page, one of the last page.
                    slots = [
                        view.page_size,
                        view.page_size + 1,
                        view.size + view.page_size - 1,
                    ]
                    _seal_chain(band, slots=slots, mode=RealKvHashMode.ALL)
                    for slot in slots:
                        _, _, _, stored = read_slot_fields(
                            canary_buf=band.labels, slot_idx=slot
                        )
                        self.assertEqual(
                            stored,
                            to_signed_int64(_fold_by_hand(_token_bytes(view, slot))),
                            f"slot {slot}",
                        )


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


class TestRealKvSources(PoolPatcherHelper, CustomTestCase):
    def test_real_kv_sources_above_4_raises(self):
        """Verify too many real KV sources are rejected."""
        tensor = torch.zeros(4, 16, dtype=torch.uint8, device=self.device)
        sources = tuple(
            RealKvSource(
                tensor=tensor, page_size=1, num_bytes_per_token=16, read_bytes=16
            )
            for _ in range(MAX_REAL_KV_SOURCES + 1)
        )
        canary_buf = torch.zeros(
            4, CANARY_SLOT_BYTES, dtype=torch.uint8, device=self.device
        )
        plan = VerifyPlan.allocate(verify_capacity=1, device=self.device)
        violation_ring = torch.zeros(2, 8, dtype=torch.int64, device=self.device)
        violation_write_index = torch.zeros(1, dtype=torch.int32, device=self.device)
        slot_run_counter = torch.zeros(1, dtype=torch.int64, device=self.device)
        kernel_run_counter = torch.zeros(1, dtype=torch.int64, device=self.device)

        enable_chain_position_assert = torch.ones(
            1, dtype=torch.int32, device=self.device
        )

        with self.assertRaises(ValueError):
            launch_canary_verify_kernel(
                context=VerifyOrWriteContext(
                    canary_buf=canary_buf,
                    kernel_kind=CanaryLaunchTag.HEAD_FULL,
                    violation_ring=violation_ring,
                    violation_write_index=violation_write_index,
                    slot_run_counter=slot_run_counter,
                    kernel_run_counter=kernel_run_counter,
                    real_kv_sources=sources,
                    real_kv_hash_mode=RealKvHashMode.NONE,
                    enable_chain_position_assert=enable_chain_position_assert,
                ),
                plan=plan,
                check_verify_expected_token=True,
            )


class TestPdLabelEntries(PoolPatcherHelper, CustomTestCase):
    """PD carries a band's labels as one state entry of their own, read at the
    pages of the KV they label; the KV and window lists peers pair by position
    stay as the pools register them."""

    def _attach(self, pool):
        return attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )

    def test_attach_leaves_the_kv_and_window_lists_alone(self):
        pool = make_swa_pool(self.device, full_slots=16, swa_slots=8)
        before = (pool.get_contiguous_buf_infos(), pool.get_state_buf_infos())
        self._attach(pool)
        self.assertEqual(
            (pool.get_contiguous_buf_infos(), pool.get_state_buf_infos()), before
        )

    def test_each_band_registers_its_labels_at_its_own_pages(self):
        groups = self._attach(make_swa_pool(self.device, full_slots=16, swa_slots=8))
        entries = label_state_entries(groups, page_size=4, wire_key="fmt")
        by_type = {entry.state_type: entry for entry in entries}
        self.assertEqual(set(by_type), {StateType.KV_CANARY, StateType.KV_CANARY_SWA})
        for group in groups:
            entry = by_type[
                StateType.KV_CANARY
                if group.kind is PoolKind.FULL
                else StateType.KV_CANARY_SWA
            ]
            buffers = _label_buffers(group)
            self.assertEqual(entry.region.ptrs, tuple(b.data_ptr() for b in buffers))
            # An item is one page of label rows, as a payload names pages.
            self.assertEqual(entry.region.item_lens, (4 * CANARY_SLOT_BYTES,))
            self.assertEqual(entry.wire_key, "fmt")

    def test_the_storage_registers_them_and_keeps_them_across_tables(self):
        pool = make_mha_pool(self.device, num_slots=16, dim=8, layer_num=2)
        entries = label_state_entries(
            self._attach(pool), page_size=1, wire_key=label_wire_key(self.config)
        )
        allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
        kv_storage_of(_request_table(), allocator).bind_label_entries(entries)
        # The scheduler's storage over another request table adopts the binding.
        storage = kv_storage_of(_request_table(), allocator)
        (wire_entry,) = storage.wire_entries()
        self.assertEqual(wire_entry.state_type, StateType.KV_CANARY)
        self.assertEqual(storage.regions(wire_entry.sub_pool), entries[0].region)
        self.assertEqual(
            storage.entry_wire_key(wire_entry), label_wire_key(self.config)
        )

    def test_a_draft_s_labels_follow_the_target_s_in_one_component(self):
        """A draft's rows are indexed by the target's token ids, so its labels
        ride after the target's full band, where the peer registers its own
        draft's; a draft's window band has no such place and is refused."""
        target = self._attach(make_swa_pool(self.device, full_slots=16, swa_slots=8))
        (draft,) = self._attach(make_mha_pool(self.device, num_slots=16, dim=8))
        merged = with_draft_labels(
            label_state_entries(target, page_size=4, wire_key="fmt"),
            label_state_entries((draft,), page_size=4, wire_key="fmt"),
        )
        bands = {band.kind: band for band in target}
        regions = {entry.state_type: entry.region for entry in merged}
        self.assertEqual(
            regions[StateType.KV_CANARY].ptrs,
            (bands[PoolKind.FULL].labels.data_ptr(), draft.labels.data_ptr()),
        )
        self.assertEqual(
            regions[StateType.KV_CANARY].item_lens, (4 * CANARY_SLOT_BYTES,) * 2
        )
        self.assertEqual(
            regions[StateType.KV_CANARY_SWA].ptrs,
            (bands[PoolKind.SWA].labels.data_ptr(),),
        )
        with self.assertRaisesRegex(ValueError, "window labels"):
            with_draft_labels(
                merged, label_state_entries(target, page_size=4, wire_key="fmt")
            )

    def test_the_wire_key_names_the_fingerprint_recipe(self):
        """Peers that fingerprint other bytes would report every row they
        receive; their keys differ, so the handshake refuses the pair.
        Identity-only labels fingerprint no bytes, so peers that differ only in
        SGLANG_KV_CANARY_ENABLE_MHA_V pair."""

        def wire(mode, fold_v):
            config = dataclasses.replace(
                self.config, real_kv_hash_mode=mode, fold_v_into_fingerprint=fold_v
            )
            return [["swa", None], ["kv_canary", label_wire_key(config)]]

        hashed = [mode for mode in RealKvHashMode if mode is not RealKvHashMode.NONE]
        keys = {wire(mode, v)[1][1] for mode in hashed for v in (False, True)}
        self.assertEqual(len(keys), len(hashed) * 2)
        self.assertNotIn(wire(RealKvHashMode.NONE, False)[1][1], keys)
        check_state_wire(
            wire(RealKvHashMode.NONE, False), wire(RealKvHashMode.NONE, True)
        )
        with self.assertRaisesRegex(RuntimeError, "KV canary labels"):
            check_state_wire(
                wire(RealKvHashMode.PARTIAL, False), wire(RealKvHashMode.PARTIAL, True)
            )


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


def _mha_pool(
    device,
    pool_class: type = MHATokenToKVPool,
    dtype=torch.bfloat16,
    page_size: int = 1,
    layout: Optional[str] = None,
):
    return pool_class(
        size=32,
        page_size=page_size,
        head_num=2,
        head_dim=64,
        dtype=dtype,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
        kv_cache_layout=layout,
    )


def _vectorized_5d_pool(device) -> MHATokenToKVPool:
    """ROCm's AITER layout, built as AITER would build it: its buffers and its
    writer are plain torch and Triton. A page is 8 bf16 chunks of 16 bytes."""
    with (
        mock.patch.object(memory_pool, "_use_aiter", True),
        envs.SGLANG_AITER_KV_CACHE_LAYOUT.override("vectorized_5d"),
    ):
        return _mha_pool(device, page_size=8)


# Index keys of 128 fp8 bytes per token; DSA pages hold 64 tokens on CUDA.
_DSA_KWARGS = {"index_head_dim": 128, "kv_cache_dim": 96}
_DSA_PAGE_SIZE = 64


def _no_dcp():
    # A DSA pool sizes its index keys by the decode context-parallel width.
    return get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0)


def _dsa_pool(device) -> DSATokenToKVPool:
    with _no_dcp():
        return DSATokenToKVPool(
            size=2 * _DSA_PAGE_SIZE,
            page_size=_DSA_PAGE_SIZE,
            kv_lora_rank=64,
            dtype=torch.bfloat16,
            qk_rope_head_dim=32,
            layer_num=2,
            device=device,
            enable_memory_saver=False,
            **_DSA_KWARGS,
        )


def _window_pool(device, *, mla: bool, dsa: bool = False) -> SWAKVPool:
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
        full_attention_layer_ids=[1],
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
        ("mha", _mha_pool(device)),
        (
            "mxfp8",
            _mha_pool(device, MHATokenToKVPoolMXFP8, dtype=torch.float8_e4m3fn),
        ),
        ("hnd", _mha_pool(device, page_size=4, layout="hnd")),
        ("vectorized_5d", _vectorized_5d_pool(device)),
        ("mla", _mla_pool(device)),
        ("window", _window_pool(device, mla=False)),
        ("window over mla", _window_pool(device, mla=True)),
        ("hybrid linear", _hybrid_linear_pool(device, mla=False)),
        ("hybrid linear over mla", _hybrid_linear_pool(device, mla=True)),
    )
    if is_hip():
        # The gate refuses byte hashing over DSA on ROCm, whose index keys AITER lays out.
        return pools
    with _no_dcp():
        return (
            *pools,
            ("dsa", _dsa_pool(device)),
            ("window over dsa", _window_pool(device, mla=True, dsa=True)),
            (
                "hybrid linear over dsa",
                _hybrid_linear_pool(device, mla=True, dsa=True),
            ),
        )


def _randomize_first_layer(view, *, seed: int) -> None:
    generator = torch.Generator(device=DEFAULT_DEVICE).manual_seed(seed)
    if isinstance(view, MLATokenToKVPool):
        buffers = [view.kv_buffer[0]]
        if isinstance(view, DSATokenToKVPool):
            buffers.append(view.index_key_cache.buffer[0])
    else:
        buffers = [view.k_buffer[0], view.v_buffer[0]]
    for buffer in buffers:
        buffer.view(torch.uint8).random_(generator=generator)


def _token_bytes(view, slot: int) -> list[bytes]:
    """What a token keeps in a sub-pool's first layer, read by plain indexing
    on each layout, in the order of its NHD row: its K, or its latent row and
    then its index key (a DSA page keeps its tokens' keys before their scales)."""
    page, offset = divmod(slot, view.page_size)
    if isinstance(view, MLATokenToKVPool):
        rows = [view.kv_buffer[0][slot]]
        if isinstance(view, DSATokenToKVPool):
            keys = view.index_key_cache.buffer[0][page, : view.page_size * 128]
            rows.append(keys.view(view.page_size, 128)[offset])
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

    hnd = _mha_pool(device, page_size=4, layout="hnd")
    hnd_v = _mha_pool(device, page_size=4, layout="hnd")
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
        return torch.randint(0, 256, (n, 128), dtype=torch.uint8, device=device)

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


def _request_table():
    return ReqToTokenPool(size=4, row_width=8, device="cpu", enable_memory_saver=False)


def _label_buffers(group) -> tuple[torch.Tensor, ...]:
    return (group.labels,)


def _fill_labels(group, slots: torch.Tensor, *, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device=slots.device).manual_seed(seed)
    written = []
    for buffer in _label_buffers(group):
        rows = torch.randint(
            0,
            256,
            (len(slots), buffer.shape[1]),
            dtype=torch.uint8,
            device=slots.device,
            generator=generator,
        )
        buffer[slots] = rows
        written.append(rows)
    return written


class TestRetractionCpuCopyCarriesLabels(PoolPatcherHelper, CustomTestCase):
    """A ``cpu_tensor`` retraction backup restores KV into new slots; the labels
    of those slots must come along, or the next forward reports the prefix."""

    def test_mha_restore_moves_labels_and_kv_to_the_new_slots(self):
        """Also through a hybrid linear pool, whose copy wraps its KV sub-pool's
        copy and the state's."""
        mha = _mha_pool(self.device)
        hybrid = _hybrid_linear_pool(self.device, mla=False)
        for name, pool, kv_pool in (
            ("mha", mha, mha),
            ("hybrid linear", hybrid, hybrid.full_kv_pool),
        ):
            with self.subTest(pool=name):
                (group,) = attach_bands(
                    pool=pool,
                    config=self.config,
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                old = torch.tensor([3, 4, 5], device=self.device)
                new = torch.tensor([20, 21, 22], device=self.device)
                labels = _fill_labels(group, old, seed=1)
                kv_buffers = (*kv_pool.k_buffer, *kv_pool.v_buffer)
                for buffer in kv_buffers:
                    buffer[old] = torch.randn_like(buffer[old])
                kv = [buffer[old].clone() for buffer in kv_buffers]

                backup = pool.get_cpu_copy(old)
                for buffer in _label_buffers(group):
                    buffer.zero_()
                pool.load_cpu_copy(backup, new)

                for buffer, expected in zip(_label_buffers(group), labels, strict=True):
                    self.assertTrue(torch.equal(buffer[new], expected))
                for buffer, expected in zip(kv_buffers, kv, strict=True):
                    self.assertTrue(torch.equal(buffer[new], expected))

    def test_mla_restore_moves_labels_and_latent_rows_to_the_new_slots(self):
        pool = _mla_pool(self.device)
        (band,) = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        old = torch.tensor([3, 4, 5], device=self.device)
        new = torch.tensor([20, 21, 22], device=self.device)
        labels = _fill_labels(band, old, seed=4)
        for buffer in pool.kv_buffer:
            buffer[old] = torch.randn_like(buffer[old])
        latent = [buffer[old].clone() for buffer in pool.kv_buffer]

        # The MLA pool's copies read the DCP layout.
        with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
            backup = pool.get_cpu_copy(old)
            for buffer in _label_buffers(band):
                buffer.zero_()
            pool.load_cpu_copy(backup, new)

        for buffer, expected in zip(_label_buffers(band), labels, strict=True):
            self.assertTrue(torch.equal(buffer[new], expected))
        for buffer, expected in zip(pool.kv_buffer, latent, strict=True):
            self.assertTrue(torch.equal(buffer[new], expected))

    def test_window_restore_drops_the_same_rows_from_labels_as_from_kv(self):
        """A restore whose window keeps fewer rows than the backup filters the
        window's copy; its labels must stay aligned with the rows kept."""
        pool = SWAKVPool(
            size=32,
            size_swa=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device=self.device,
        )
        full_to_swa = torch.zeros(33, dtype=torch.int64)
        # Before retraction the window holds the last three of six tokens; after
        # the restore only the last two.
        full_to_swa[[4, 5, 6]] = torch.tensor([2, 3, 4])
        full_to_swa[[25, 26]] = torch.tensor([9, 10])
        pool.register_mapping(full_to_swa.to(self.device))
        groups = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        full_group = {g.kind: g for g in groups}[PoolKind.FULL]
        swa_group = {g.kind: g for g in groups}[PoolKind.SWA]
        old = torch.arange(1, 7, device=self.device)
        new = torch.arange(21, 27, device=self.device)
        full_labels = _fill_labels(full_group, old, seed=2)
        swa_labels = _fill_labels(
            swa_group, torch.tensor([2, 3, 4], device=self.device), seed=3
        )

        backup = pool.get_cpu_copy(old)
        for group in (full_group, swa_group):
            for buffer in _label_buffers(group):
                buffer.zero_()
        pool.load_cpu_copy(backup, new)

        for buffer, expected in zip(_label_buffers(full_group), full_labels):
            self.assertTrue(torch.equal(buffer[new], expected))
        kept = torch.tensor([9, 10], device=self.device)
        for buffer, expected in zip(_label_buffers(swa_group), swa_labels):
            self.assertTrue(torch.equal(buffer[kept], expected[1:]))

    def test_restore_lands_each_chunk_in_its_slots_one_chunk_at_a_time(self):
        """A backup of several chunks restores each chunk's labels into its own
        new slots, and holds at most one chunk of them on the device at a time:
        the restore runs while the pool is short of memory."""
        pool = _mha_pool(self.device)
        pool.cpu_offloading_chunk_size = 2
        (group,) = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        old = torch.tensor([3, 9, 4, 12, 5], device=self.device)
        new = torch.tensor([20, 7, 21, 30, 22], device=self.device)
        labels = _fill_labels(group, old, seed=4)

        backup = pool.get_cpu_copy(old)
        for buffer in _label_buffers(group):
            buffer.zero_()
        moved_rows = []
        to = torch.Tensor.to

        def recording_to(tensor, *args, **kwargs):
            if tensor.dtype == torch.uint8:
                moved_rows.append(tensor.shape[0])
            return to(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", recording_to):
            pool.load_cpu_copy(backup, new)

        for buffer, expected in zip(_label_buffers(group), labels, strict=True):
            self.assertTrue(torch.equal(buffer[new], expected))
        self.assertLessEqual(max(moved_rows, default=0), 2)

    def test_a_copy_that_is_not_a_layer_list_is_refused(self):
        """A pool whose CPU copy is not a list of per-layer entries (DSA's is a
        dict) has no place for the labels: unpacking it would keep its keys."""
        (group,) = attach_bands(
            pool=_mha_pool(self.device),
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )

        class DictCopyPool:
            cpu_offloading_chunk_size = 8192

            def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
                return {"kv": [], "index_k": []}

            def load_cpu_copy(
                self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
            ):
                pass

        pool = DictCopyPool()
        patch_cpu_copy_methods(pool, band=group)
        slots = torch.tensor([1, 2], device=self.device)
        with self.assertRaisesRegex(NotImplementedError, "not a list of per-layer"):
            pool.get_cpu_copy(slots)
        with self.assertRaisesRegex(NotImplementedError, "not a list of per-layer"):
            pool.load_cpu_copy({"kv": [], "index_k": []}, slots)


class TestFp4BackupCarriesItsScales(PoolPatcherHelper, CustomTestCase):
    """An FP4 KV cache keeps per-slot block scales beside its packed K and V,
    and its CPU copy, the MHA one, moves them with K and V: rows restored into
    reused slots dequantize to the values backed up. The canary claims
    retraction carriage for such a pool, so a PD decode takes it."""

    def test_restored_rows_bring_their_scales(self):
        from sglang.srt.kv_canary.gate import (
            CanaryGateConfig,
            refuse_unsupported_at_install,
        )
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4MXBlock16KVCacheMethod,
        )
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            head_num=2,
            head_dim=32,
            dtype=torch.float4_e2m1fn_x2,
            layer_num=2,
            device=self.device,
            enable_memory_saver=False,
            quant_method=FP4MXBlock16KVCacheMethod(),
        )
        src = torch.tensor([3, 4], device=self.device)
        dst = torch.tensor([9, 10], device=self.device)
        # Source rows (K, V, K scales, V scales) = (1, 3, 5, 7); the reused
        # destination slots hold old scales 6 and 8, which the restore replaces.
        for layer in range(pool.layer_num):
            pool.k_buffer[layer][src] = 1
            pool.v_buffer[layer][src] = 3
            pool.k_scale_buffer[layer][src] = 5
            pool.v_scale_buffer[layer][src] = 7
            pool.k_scale_buffer[layer][dst] = 6
            pool.v_scale_buffer[layer][dst] = 8
        backed_up = [
            FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                pool.k_buffer[layer][src], pool.k_scale_buffer[layer][src]
            )
            for layer in range(pool.layer_num)
        ]
        pool.load_cpu_copy(pool.get_cpu_copy(src), dst)
        for layer in range(pool.layer_num):
            self.assertTrue(bool((pool.k_buffer[layer][dst] == 1).all()))
            self.assertTrue(bool((pool.v_buffer[layer][dst] == 3).all()))
            self.assertTrue(bool((pool.k_scale_buffer[layer][dst] == 5).all()))
            self.assertTrue(bool((pool.v_scale_buffer[layer][dst] == 7).all()))
            restored = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                pool.k_buffer[layer][dst], pool.k_scale_buffer[layer][dst]
            )
            self.assertTrue(torch.equal(restored, backed_up[layer]))
        self.assertEqual(
            StaticCanaryStorage.carriage_of(pool),
            CanaryCarriage(pd=True, retraction=True),
        )
        refuse_unsupported_at_install(
            pool=pool, config=CanaryGateConfig(disaggregation_mode="decode")
        )


class TestCanaryBufferBudget(PoolPatcherHelper, CustomTestCase):
    def test_canary_buf_per_token_bytes_within_budget(self):
        """Verify canary per-token storage stays below the real KV budget."""
        pool = make_mha_pool(self.device, num_slots=16, dim=64, layer_num=2)
        groups_tuple = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        group = {g.kind: g for g in groups_tuple}[PoolKind.FULL]

        slot_stride_bytes = group.labels.stride(0) * group.labels.element_size()
        self.assertLessEqual(slot_stride_bytes, CANARY_SLOT_BYTES)

        real_kv_per_token_bytes = (
            pool.k_buffer[0].stride(0) * pool.k_buffer[0].element_size()
        )
        self.assertLess(slot_stride_bytes, real_kv_per_token_bytes)


if __name__ == "__main__":
    unittest.main()
