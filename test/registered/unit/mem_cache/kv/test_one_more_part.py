"""One more part: a 32 B row per token that no view reads (a label), kept in
every token sub-pool beside the target's rows and, in the sub-pools a fused
draft writes, beside each draft runner's rows, in each page layout a part may
take:

- token-major: a full and a window sub-pool, two draft runners' K/V rows in
  the full one;
- replicated: an MLA target with state and its MLA draft over two DCP
  replicas, the one shape DCP serves (DCP-widened ids are not modelled);
- layer-major: the pinned DSA page, with two distinct target parts; a draft's
  part is refused there.

Every part's rows keep distinct patterns through each move of a unit: a page
move, a hand-out (which zeroes them), a partial request's retraction (whole
pages when layer-major), the region a PD peer registers and a host envelope
round trip. Both identities change, a PD decode keeping them needs its
prefill's identity, sizing counts the bytes, and each unit's size and each
label's place in it are stated.
"""

import unittest
from types import SimpleNamespace
from typing import FrozenSet, Optional, Tuple

import msgspec
import torch

from sglang.srt.disaggregation.base.conn import KVArgs
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    FullLayerParts,
    FullLifetime,
    IndexKeyGeometry,
    KVLayerDecl,
    MHAGeometry,
    MLAGeometry,
    MLARowFormat,
    PartDecl,
    RowFamily,
    RowGeometry,
    StateGeometry,
    WindowLifetime,
    kv_layer_decls,
    target_lifetimes,
    token_parts,
)
from sglang.srt.mem_cache.kv.layout.base import HostPoolOptions
from sglang.srt.mem_cache.kv.layout.mha import MHAHostLayout
from sglang.srt.mem_cache.kv.layout.page import PageEnvelopeHostLayout
from sglang.srt.mem_cache.kv.layout.unit import LAYER_MAJOR, place
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    LAYER_FULL,
    LAYER_STATE,
    LAYER_WINDOW,
    DraftKVGeometry,
    DraftKVProfile,
    DraftLayerSet,
    DraftMLAGeometry,
    FusedDraftPlacement,
    PlacementContext,
    place_fused_draft,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_declared_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_BF16 = torch.bfloat16
_LABEL = RowGeometry(family=RowFamily(name="label", row_shape=(32,), dtype=torch.uint8))


def _mha(head_dim, v_head_dim=None):
    return MHAGeometry(
        head_num=1,
        head_dim=head_dim,
        v_head_dim=head_dim if v_head_dim is None else v_head_dim,
        kv_cache_dtype=_BF16,
    )


class _Case(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    decls: Tuple[KVLayerDecl, ...]
    page_size: int
    placement: Optional[FusedDraftPlacement] = None
    layer_major: FrozenSet[str] = frozenset()
    # The target's parts beside its layers, by name: each a label in every
    # token sub-pool.
    target_labels: Tuple[str, ...] = ("label",)
    # Further target parts, each in every token sub-pool: (name, geometry).
    target_parts: Tuple[Tuple[str, RowGeometry], ...] = ()
    # Whether each draft runner keeps a label where it writes lanes.
    draft_labels: bool = True
    windows: bool = True
    state_layers: Tuple[int, ...] = ()
    # Rows of an arithmetic shape no writer fills: built for placement and
    # carriage alone, its writers unchecked (`check_writers`).
    layout_only: bool = False

    def parts(self):
        """The labels: the target's in each token sub-pool it declares, each
        draft runner's in the token sub-pools it writes lanes in."""
        target = tuple(
            part
            for name, geometry in (
                *((name, _LABEL) for name in self.target_labels),
                *self.target_parts,
            )
            for part in token_parts(self.decls, name=name, geometry=geometry)
        )
        if self.placement is None or not self.draft_labels:
            return target
        return target + self.placement.token_parts(name="label", geometry=_LABEL)

    def plan(self, *, labels=True):
        return plan_kv_storage(
            self.decls,
            page_size=self.page_size,
            fused_draft=self.placement,
            layer_major=self.layer_major,
            parts=self.parts() if labels else (),
        )

    def sizing(self):
        return KVSizingInputs(
            full_tokens=8 * self.page_size,
            window_tokens=8 * self.page_size if self.windows else None,
            state_slots=4 if self.state_layers else 0,
            max_running_requests=2,
            context_len=64,
            req_to_token_row_width=65,
            alignment=1,
        )

    def build(self):
        setup_allocator_context()
        return build_declared_bundle(
            self.decls,
            page_size=self.page_size,
            full_tokens=8 * self.page_size,
            window_tokens=8 * self.page_size if self.windows else None,
            state_slots=4 if self.state_layers else 0,
            state_cache_params=(
                SimpleNamespace(layers=self.state_layers) if self.state_layers else None
            ),
            fused_draft=self.placement,
            layer_major=self.layer_major,
            context_len=64,
            parts=self.parts(),
            layout_only=self.layout_only,
        ).storage


def _token_major():
    """Full and window K/V rows of 16 B each; two draft runners' K/V rows of
    16 B each in the full sub-pool."""
    return _Case(
        name="token_major",
        decls=kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=_mha(8),
            window_layer_ids=(1,),
            window_geometry=_mha(8),
            window=16,
        ),
        page_size=4,
        placement=FusedDraftPlacement.from_counts(
            counts={"full": [1, 1]},
            geometries={
                "full": MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=_BF16
                )
            },
        ),
    )


_STATE = StateGeometry(
    conv_state_shapes=((3, 16), (3, 16), (3, 16)),
    conv_dtype=_BF16,
    temporal_state_shape=(2, 8, 8),
    temporal_dtype=torch.float32,
)

# An MLA target: one layer of 64 B latent rows, one state layer.
_MLA_DECLS = kv_layer_decls(
    full_layer_ids=(0,),
    full_geometry=MLAGeometry(
        kv_lora_rank=16, qk_rope_head_dim=16, kv_cache_dtype=_BF16
    ),
    state_layer_ids=(1,),
    state_geometry=_STATE,
)


def _replicated(*, draft_label=True):
    """The replicated strategy as production serves it, DCP being for MLA
    hosts without windows only: the MLA target (`_MLA_DECLS`) and its MLA
    draft over two DCP replicas, as `place_fused_draft` admits it. A token's
    entry holds a prefix per replica, the target's 64 B latent in the first,
    and after each the draft's 64 B latent. The fixtures' allocator pages are
    the target's own: DCP-widened ids are not modelled."""
    case = _Case(
        name="replicated",
        decls=_MLA_DECLS,
        page_size=4,
        placement=place_fused_draft(
            profile=DraftKVProfile(
                num_layers=1,
                kinds={
                    LAYER_FULL: DraftLayerSet(
                        layer_ids=(0,),
                        geometry=DraftMLAGeometry(kv_lora_rank=16, qk_rope_head_dim=16),
                    )
                },
            ),
            num_runners=1,
            ctx=PlacementContext(
                target_lifetimes=target_lifetimes(_MLA_DECLS), dcp_size=2
            ),
            store_dtype=_BF16,
        ).placement,
        windows=False,
        state_layers=(1,),
    )
    if draft_label:
        return case
    # The target's labels alone: the draft keeps none.
    return msgspec.structs.replace(case, draft_labels=False, name="replicated_target")


_DSA_DECLS = kv_layer_decls(
    full_layer_ids=(1, 3),
    full_geometry=MLAGeometry(
        kv_lora_rank=128,
        qk_rope_head_dim=8,
        kv_cache_dtype=torch.float8_e4m3fn,
        row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=160, scale_ue8m0=True),
    ),
    full_layer_parts=(
        FullLayerParts(layer_ids=(1, 3), geometry=IndexKeyGeometry(index_head_dim=128)),
    ),
    state_layer_ids=(0, 2),
    state_geometry=_STATE,
)


def _layer_major(labels=("tag_a", "tag_b")):
    """The pinned DSA page (`plain_dsa`): two layers' 16 rows of 160 B
    latents, then per indexer layer 16 key rows of 128 B and 16 scale rows
    of 4 B, 9,344 B rounded to the latents' 160 B grid: 9,440 B. Its rows
    (128 latent and 8 RoPE values) are arithmetic, no writer's: built
    `layout_only`."""
    return _Case(
        name="layer_major",
        decls=_DSA_DECLS,
        page_size=16,
        layer_major=frozenset({"full"}),
        target_labels=labels,
        windows=False,
        state_layers=(0, 2),
        layout_only=True,
    )


def _cases():
    return (_token_major(), _replicated(), _layer_major())


def _labels(plan):
    """(sub-pool, part, owner) of every part of byte rows the plan keeps."""
    return tuple(
        (s.name, part.name, part.owner)
        for s in plan.sub_pools
        for part in s.parts
        if isinstance(part.geometry, RowGeometry)
    )


def _pattern(k: int, units: torch.Tensor, rows: int) -> torch.Tensor:
    """Distinct nonzero bytes for label ``k``, one value per unit and row:
    ``(units, rows, 32)``."""
    u = units.view(-1, 1)
    r = torch.arange(rows).view(1, -1)
    values = (k * 61 + u * 13 + r * 3) % 251 + 1
    return values.to(torch.uint8).unsqueeze(-1).expand(-1, -1, 32)


def _band(allocator, sub_pool):
    return next(b for b in allocator.members if b.sub_pool_name == sub_pool)


def _units(storage, sub_pool, ids, page_size):
    """The physical units of ``sub_pool`` holding owner token ids ``ids``, in
    the order of the tokens."""
    physical = _band(storage.allocator, sub_pool).ids.translate(ids.to(torch.int64))
    return torch.unique_consecutive(physical // page_size)


class TestUnitSizesAndIdentities(CustomTestCase):
    """Each fixture's units with and without the labels, and what the labels
    change: both identities, the L3 namespace and the sizing."""

    def test_each_unit_grows_by_the_bytes_its_layout_gives_the_labels(self):
        """Token-major: the full entry of target K/V (32 B) and two runners'
        K/V (64 B) takes the target's label and each runner's, 96 to 192 B a
        token; the window entry is a plain target's, 32 to 64 B a token, the
        one fixture where a label adds 32 B a slot. Replicated: the target's
        64 B latent fills the first replica's prefix and its label the
        second's, which stays shorter, so the label takes no bytes; each
        replica's stride after the 64 B prefix takes the draft's latent and
        the draft's label, 128 to 160 B, so the token's entry grows from 256
        to 320 B. Layer-major: two regions of 16
        rows of 32 B take the regions from 9,344 B to 10,368 B, a page of
        10,400 B on the 160 B grid."""
        for case, pages in (
            (_token_major(), {"full": (384, 768), "window_16": (128, 256)}),
            (_replicated(), {"full": (1024, 1280)}),
            (_replicated(draft_label=False), {"full": (1024, 1024)}),
            (_layer_major(), {"full": (9440, 10400)}),
        ):
            with self.subTest(case.name):
                plain, labeled = case.plan(labels=False), case.plan()
                for name, (before, after) in pages.items():
                    self.assertEqual(
                        (
                            plain.unit_layout(name).page_bytes,
                            labeled.unit_layout(name).page_bytes,
                        ),
                        (before, after),
                        name,
                    )

    def test_each_label_follows_its_owners_rows(self):
        """Where the labels land, by owner, part and family: (layer offsets,
        row stride). Token-major: the target's label after its K/V rows, each
        runner's after both runners' K/V rows, every row 192 B (an entry) from
        the next. Replicated: the target's label at the start of the second
        replica's prefix (160 B); the draft's label after its latent, a
        stride (160 B) apart, two rows a token. Layer-major: the two labels'
        regions after the index keys and their scales, a row (32 B) apart."""
        expected = {
            "token_major": {
                ("target", "kv", "k"): ((0,), 192),
                ("target", "kv", "v"): ((16,), 192),
                ("target", "label", "label"): ((32,), 192),
                ("draft.0", "kv", "k"): ((64,), 192),
                ("draft.0", "kv", "v"): ((80,), 192),
                ("draft.1", "kv", "k"): ((96,), 192),
                ("draft.1", "kv", "v"): ((112,), 192),
                ("draft.0", "label", "label"): ((128,), 192),
                ("draft.1", "label", "label"): ((160,), 192),
            },
            "replicated": {
                ("target", "kv", "kv"): ((0,), 320),
                ("target", "label", "label"): ((160,), 320),
                ("draft.0", "kv", "kv"): ((64,), 160),
                ("draft.0", "label", "label"): ((128,), 160),
            },
            "layer_major": {
                ("target", "kv", "kv"): ((0, 2560), 160),
                ("target", "index_k", "index_k"): ((5120, 7232), 128),
                ("target", "index_k", "index_k_scale"): ((7168, 9280), 4),
                ("target", "tag_a", "label"): ((9344,), 32),
                ("target", "tag_b", "label"): ((9856,), 32),
            },
        }
        for case in _cases():
            with self.subTest(case.name):
                layout = case.plan().unit_layout("full")
                self.assertEqual(
                    {
                        (rows.owner, rows.part, rows.family): (
                            rows.layer_offsets,
                            rows.row_stride,
                        )
                        for rows in layout.types
                    },
                    expected[case.name],
                )

    def test_one_label_takes_the_pinned_dsa_page_from_9440_to_9920_bytes(self):
        """16 rows of 32 B take the regions from 9,344 to 9,856 B, rounded to
        the 160 B grid: 9,920 B, 480 B more a page, not 512."""
        case = _layer_major(labels=("tag_a",))
        self.assertEqual(case.plan(labels=False).unit_layout("full").page_bytes, 9440)
        self.assertEqual(case.plan().unit_layout("full").page_bytes, 9920)

    def test_both_identities_change_and_sizing_counts_the_bytes(self):
        """With the labels a plan uses a new feature: a peer or a host store
        must state its identity. Its PD identity and its L3 namespace both
        change: a target-only plan, filed under the host pools' own tags
        without them, files its pages under its layouts' (`ul1-`) with them.
        For the same tokens the buffer grows by exactly the units' new bytes
        (the sink takes the largest unit)."""
        target_only = msgspec.structs.replace(
            _token_major(), name="target_only", placement=None, draft_labels=False
        )
        for case in (*_cases(), target_only):
            with self.subTest(case.name):
                plain, labeled = case.plan(labels=False), case.plan()
                self.assertEqual(plain.uses_new_features(), bool(case.layer_major))
                self.assertTrue(labeled.uses_new_features())
                self.assertNotEqual(plain.layout_identity(), labeled.layout_identity())
                self.assertEqual(
                    plain.storage_format_tag() is None,
                    case.placement is None and not case.layer_major,
                )
                self.assertNotEqual(
                    plain.storage_format_tag(), labeled.storage_format_tag()
                )
                self.assertTrue(labeled.storage_format_tag().startswith("ul1-"))
                inputs = case.sizing()
                before, after = size_plan(plain, inputs), size_plan(labeled, inputs)
                grown = labeled.sink_bytes() - plain.sink_bytes()
                for s in labeled.sub_pools:
                    if s.spec is not None:
                        continue
                    tokens = (
                        after.full_tokens if s.name == "full" else after.window_tokens
                    )
                    grown += (
                        tokens
                        // case.page_size
                        * (s.layout.page_bytes - plain.unit_layout(s.name).page_bytes)
                    )
                self.assertEqual(
                    (after.full_tokens, after.window_tokens),
                    (before.full_tokens, before.window_tokens),
                )
                self.assertEqual(after.total_bytes - before.total_bytes, grown)

    def test_a_pd_decode_keeping_labels_needs_its_prefills_identity(self):
        """The PD old-peer rule reads the storage's new features: a decode
        whose pages keep labels pairs only with a prefill that states its
        layout identity; the same pages without them (a fused draft is no new
        feature) still pair with one that predates identities."""
        case = _token_major()
        for labels, required in ((False, False), (True, True)):
            with self.subTest(labels=labels):
                storage = (
                    case
                    if labels
                    else msgspec.structs.replace(
                        case, target_labels=(), draft_labels=False
                    )
                ).build()
                kv_args = KVArgs()
                setup_state_kv_args(kv_args, storage)
                self.assertEqual(kv_args.requires_layout_identity, required)
                self.assertEqual(kv_args.layout_identity, storage.layout_identity())


class TestLabelsRideEveryMove(CustomTestCase):
    """Distinct patterns in every label's rows survive each move of a unit."""

    def _stamp(self, storage, labels, units_of):
        """Write label k's pattern into its rows of the units ``units_of``
        gives its sub-pool; the patterns, by label."""
        written = {}
        for k, (sub_pool, part, owner) in enumerate(labels):
            rows = storage.part_rows(sub_pool, part, owner)
            units = units_of(sub_pool)
            pattern = _pattern(k, units, rows.shape[1])
            rows[units] = pattern
            written[sub_pool, part, owner] = pattern
        return written

    def test_a_page_move_carries_every_label(self):
        for case in _cases():
            with self.subTest(case.name):
                storage = case.build()
                allocator = storage.allocator
                labels = _labels(storage.plan)
                ids = allocator.alloc(2 * case.page_size)
                other = allocator.alloc(2 * case.page_size)
                src = {s: _units(storage, s, ids, case.page_size) for s, _, _ in labels}
                dst = {
                    s: _units(storage, s, other, case.page_size) for s, _, _ in labels
                }
                written = self._stamp(storage, labels, src.__getitem__)
                for sub_pool in {s for s, _, _ in labels}:
                    allocator.arena.move_units(sub_pool, dst[sub_pool], src[sub_pool])
                for (sub_pool, part, owner), pattern in written.items():
                    rows = storage.part_rows(sub_pool, part, owner)
                    self.assertTrue(
                        torch.equal(rows[dst[sub_pool]], pattern),
                        (sub_pool, part, owner),
                    )

    def test_a_hand_out_zeroes_every_label(self):
        for case in _cases():
            with self.subTest(case.name):
                storage = case.build()
                allocator = storage.allocator
                allocator.arena.raw.fill_(0xA5)
                ids = allocator.alloc(2 * case.page_size)
                for sub_pool, part, owner in _labels(storage.plan):
                    units = _units(storage, sub_pool, ids, case.page_size)
                    rows = storage.part_rows(sub_pool, part, owner)
                    self.assertTrue(bool((rows[units] == 0).all()), (sub_pool, owner))

    def test_a_partial_retraction_carries_the_requests_labels(self):
        """A request of a page and a half, on two pages, is copied out and
        restored onto two other pages: its labels come back. A token-major
        page is copied by token, so the restored partial page keeps what its
        other rows held; a layer-major page is copied whole, its other rows
        included."""
        for case in _cases():
            with self.subTest(case.name):
                storage = case.build()
                allocator = storage.allocator
                page = case.page_size
                labels = _labels(storage.plan)
                tokens = page + page // 2
                source = allocator.alloc(2 * page)
                src = {s: _units(storage, s, source, page) for s, _, _ in labels}
                # Every row of the request's pages, its own and the rest.
                written = self._stamp(storage, labels, src.__getitem__)
                saved = allocator.get_cpu_copy(source[:tokens])
                destination = allocator.alloc(2 * page)
                dst = {s: _units(storage, s, destination, page) for s, _, _ in labels}
                before = {
                    key: storage.part_rows(*key)[dst[key[0]]].clone() for key in written
                }
                allocator.load_cpu_copy(saved, destination[:tokens])
                whole = storage.plan.unit_layout("full").whole_pages
                for key, pattern in written.items():
                    restored = storage.part_rows(*key)[dst[key[0]]]
                    if whole:
                        self.assertTrue(torch.equal(restored, pattern), key)
                        continue
                    # The first page whole; of the second, the request's rows.
                    per_token = restored.shape[1] // page
                    held = (page // 2) * per_token
                    self.assertTrue(torch.equal(restored[0], pattern[0]), key)
                    self.assertTrue(
                        torch.equal(restored[1, :held], pattern[1, :held]), key
                    )
                    self.assertTrue(
                        torch.equal(restored[1, held:], before[key][1, held:]), key
                    )

    def test_the_pd_region_carries_every_label(self):
        """A PD peer registers each token sub-pool's pages as whole envelopes:
        the item it sends for a unit is the unit, labels included."""
        for case in _cases():
            with self.subTest(case.name):
                storage = case.build()
                allocator = storage.allocator
                raw = allocator.arena.raw
                labels = _labels(storage.plan)
                ids = allocator.alloc(2 * case.page_size)
                units = {
                    s: _units(storage, s, ids, case.page_size) for s, _, _ in labels
                }
                written = self._stamp(storage, labels, units.__getitem__)
                regions = {storage.owner: storage.regions(storage.owner)}
                for entry in storage.wire_entries():
                    if entry.sub_pool in units:
                        regions[entry.sub_pool] = storage.regions(
                            entry.sub_pool, part=entry.part
                        )
                self.assertEqual(set(regions), {s for s, _, _ in labels})
                for (sub_pool, part, owner), pattern in written.items():
                    layout = storage.plan.unit_layout(sub_pool)
                    region = regions[sub_pool]
                    self.assertEqual(region.item_lens, (layout.page_bytes,))
                    self.assertEqual(region.ptrs, (raw.data_ptr(),))
                    family = storage.plan.sub_pool(sub_pool).part(part, owner=owner)
                    rows = layout.rows(
                        part=part, family=family.geometry.family.name, owner=owner
                    )
                    for i, unit in enumerate(units[sub_pool].tolist()):
                        # The item the region sends for the unit.
                        item = unit * region.item_lens[0]
                        for r in range(rows.rows_per_page):
                            start = item + rows.layer_offsets[0] + r * rows.row_stride
                            self.assertTrue(
                                torch.equal(raw[start : start + 32], pattern[i, r])
                            )

    def _host_round_trip(self, case):
        """Stamp every byte-row part of two pages, back the pages up to a
        host pool, clear the parts' rows and restore them: the patterns come
        back, through whole page envelopes."""
        storage = case.build()
        allocator = storage.allocator
        labels = _labels(storage.plan)
        ids = allocator.alloc(2 * case.page_size)
        units = {s: _units(storage, s, ids, case.page_size) for s, _, _ in labels}
        written = self._stamp(storage, labels, units.__getitem__)
        for sub_pool in sorted(units):
            layout = storage.host_layout(sub_pool)
            self.assertIsInstance(layout, PageEnvelopeHostLayout)
            host = layout.build(
                HostPoolOptions(
                    ratio=1,
                    size=0,
                    page_size=case.page_size,
                    layout="page_first_direct",
                    allocator_type="default",
                    pool_label=sub_pool,
                    pin_memory=False,
                )
            )
            try:
                physical = _band(allocator, sub_pool).ids.translate(ids.to(torch.int64))
                host_ids = host.alloc(len(ids))
                view = storage.view(sub_pool)
                host.backup_from_device_all_layer(view, host_ids, physical, "direct")
                for key in written:
                    if key[0] == sub_pool:
                        storage.part_rows(*key)[units[sub_pool]] = 0
                host.load_to_device_per_layer(view, host_ids, physical, 0, "direct")
                for key, pattern in written.items():
                    if key[0] == sub_pool:
                        restored = storage.part_rows(*key)[units[sub_pool]]
                        self.assertTrue(torch.equal(restored, pattern), key)
                host.free(host_ids)
            finally:
                host.destroy()

    def test_a_host_envelope_round_trip_restores_every_label(self):
        for case in _cases():
            with self.subTest(case.name):
                self._host_round_trip(case)

    def test_host_copies_keep_parts_named_like_projected_rows(self):
        """A target-only MHA plan whose parts collide by name with the rows
        the per-layer host projection copies: part `audit` of a 32 B family
        `k`, and a part named `state` of family `label`. The projection copies
        the K and V rows of the target's KV part alone, so the host copies
        whole envelopes, and a backup, a clear and a restore bring both parts
        back. The same plan without them keeps the native projection."""
        audit = RowGeometry(
            family=RowFamily(name="k", row_shape=(32,), dtype=torch.uint8)
        )
        colliding = msgspec.structs.replace(
            _token_major(),
            name="colliding",
            placement=None,
            target_labels=("state",),
            target_parts=(("audit", audit),),
        )
        self.assertEqual(
            sorted(_labels(colliding.plan())),
            [
                ("full", "audit", "target"),
                ("full", "state", "target"),
                ("window_16", "audit", "target"),
                ("window_16", "state", "target"),
            ],
        )
        self._host_round_trip(colliding)
        plain = msgspec.structs.replace(
            colliding, target_labels=(), target_parts=()
        ).build()
        for sub_pool in ("full", "window_16"):
            self.assertIsInstance(plain.host_layout(sub_pool), MHAHostLayout)


class TestWhatAPartBesideTheLayersIs(CustomTestCase):
    def test_a_part_beyond_the_layers_is_rows_no_view_reads(self):
        """A view finds its rows under its part's canonical name: an extra
        part of K/V rows (`shadow`, on a target layer) would be read through
        the primary K/V. The planner refuses it; byte rows are the form a
        part beyond the target's layers takes."""
        case = _token_major()
        shadow = PartDecl(
            name="shadow",
            lifetime=FullLifetime(),
            geometry=_mha(8),
            layer_ids=(0,),
        )
        with self.assertRaisesRegex(
            ValueError, "'shadow' declares MHAGeometry rows.*RowGeometry"
        ):
            plan_kv_storage(case.decls, page_size=case.page_size, parts=(shadow,))

    def test_a_part_beyond_the_layers_keeps_one_row_a_token(self):
        """Nothing reads a part beyond the target's layers by layer: a label
        naming layers is refused."""
        case = _token_major()
        layered = msgspec.structs.replace(case.parts()[0], layer_ids=(0,))
        with self.assertRaisesRegex(ValueError, "'label' names layers \\[0\\]"):
            plan_kv_storage(
                case.decls,
                page_size=case.page_size,
                fused_draft=case.placement,
                parts=(layered,),
            )

    def test_a_part_beyond_the_layers_takes_no_name_views_read(self):
        """Views, host copies and rank replication take rows named `kv` and
        `index_k` for the KV's and the indexer's keys: a label of either name
        is refused, here beside an MLA host's latents, where no part of
        either name is declared."""
        for name in ("kv", "index_k"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    ValueError, f"part {name!r} takes the name of rows views read"
                ),
            ):
                msgspec.structs.replace(_mla(), target_labels=(name,)).plan()

    def test_a_part_beside_the_kv_keeps_its_own_alignment(self):
        """The 16 B rule for K, V and latent rows binds the target's KV part
        alone (round-7 review F3): an 8 B part `audit` is planned alike
        whether its family is named `stamp` or `k`, at byte 32 of a 64 B
        entry after the K and V rows; the target's own K and V rows of 8 B
        are refused."""
        case = msgspec.structs.replace(_token_major(), placement=None, target_labels=())
        layouts = []
        for family in ("stamp", "k"):
            audit = RowGeometry(
                family=RowFamily(name=family, row_shape=(8,), dtype=torch.uint8)
            )
            layout = (
                msgspec.structs.replace(case, target_parts=(("audit", audit),))
                .plan()
                .unit_layout("full")
            )
            layouts.append(
                (
                    layout.page_bytes,
                    [
                        (rows.part, rows.layer_offsets, rows.row_stride)
                        for rows in layout.types
                    ],
                )
            )
        self.assertEqual(layouts[0], layouts[1])
        self.assertEqual(
            layouts[1],
            (256, [("kv", (0,), 64), ("kv", (16,), 64), ("audit", (32,), 64)]),
        )
        narrow = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=_mha(4),
            window_layer_ids=(1,),
            window_geometry=_mha(8),
            window=16,
        )
        with self.assertRaisesRegex(
            ValueError, "multiple of 16 bytes; sub-pool 'full' has a 8-byte k row"
        ):
            plan_kv_storage(narrow, page_size=4)


def _mla():
    """A token-major MLA host (`_MLA_DECLS`) without a draft."""
    return _Case(
        name="mla",
        decls=_MLA_DECLS,
        page_size=4,
        target_labels=(),
        windows=False,
        state_layers=(1,),
    )


class TestRankReplication(CustomTestCase):
    def test_an_mla_host_trusts_its_latents_alone_to_match_on_every_rank(self):
        """An MLA host's pages are the same on every rank, so one rank may
        store them for all, only while every row is a latent of its KV part.
        A part beside the latents, even one whose family is named like
        theirs (`audit`, family `kv`), makes each rank keep its own."""
        audit = RowGeometry(
            family=RowFamily(name="kv", row_shape=(32,), dtype=torch.uint8)
        )
        for parts, replicated in (((("audit", audit),), False), ((), True)):
            with self.subTest(parts=bool(parts)):
                storage = msgspec.structs.replace(_mla(), target_parts=parts).build()
                self.assertEqual(
                    storage.view("full").storage_rank_replicated, replicated
                )

    def test_a_label_turns_off_a_replicated_hosts_rank_replication(self):
        """The replicated strategy's MLA host holds latents alone, the
        target's and its draft's, so one rank may store its pages for all; a
        label beside them makes each rank keep its own. Its host copies take
        whole envelopes either way: the projection copies the target's
        latents alone."""
        plain = msgspec.structs.replace(
            _replicated(), target_labels=(), draft_labels=False
        )
        for case, replicated in ((_replicated(), False), (plain, True)):
            with self.subTest(case.target_labels):
                storage = case.build()
                self.assertEqual(
                    storage.view("full").storage_rank_replicated, replicated
                )
                self.assertIsInstance(
                    storage.host_layout("full"), PageEnvelopeHostLayout
                )

    def test_a_layer_major_page_trusts_its_latents_and_index_keys_alone(self):
        """The rule of every row, on a layer-major page: the pinned DSA page
        holds latents and its indexer's keys, which every rank computes from
        replicated weights, so one rank may store it for all; with a target
        label beside them each rank keeps its own (round-7 review, part E)."""
        for labels, replicated in ((("tag_a",), False), ((), True)):
            with self.subTest(labels=labels):
                storage = _layer_major(labels=labels).build()
                self.assertEqual(
                    storage.view("full").storage_rank_replicated, replicated
                )


class TestThePlannersKey(CustomTestCase):
    """A sub-pool keeps one part of an owner and name. A part of one row per
    token may go by one name in every sub-pool (`test_composite_sub_pool`:
    a part with layers names one part in the whole plan)."""

    def test_a_sub_pool_keeps_one_part_of_an_owner_and_name(self):
        case = _token_major()
        parts = case.parts()
        with self.assertRaisesRegex(
            ValueError, "'full' keeps two parts of one owner and name"
        ):
            plan_kv_storage(
                case.decls,
                page_size=case.page_size,
                fused_draft=case.placement,
                parts=(*parts, parts[0]),
            )

    def test_a_part_needs_a_token_sub_pool_of_its_lifetime(self):
        case = _token_major()
        stray = msgspec.structs.replace(
            case.parts()[0], lifetime=WindowLifetime(window=64)
        )
        with self.assertRaisesRegex(ValueError, "has no token sub-pool"):
            plan_kv_storage(case.decls, page_size=case.page_size, parts=(stray,))

    def test_part_rows_reads_byte_rows_alone(self):
        """`part_rows` reads a part of byte rows no view reads: a label, not
        the K/V rows `MHAView` reads nor a state slot's typed parts."""
        storage = _token_major().build()
        self.assertEqual(
            tuple(storage.part_rows("full", "label", "draft.1").shape[1:]), (4, 32)
        )
        with self.assertRaisesRegex(
            ValueError, "'kv' of sub-pool 'full' holds MHAGeometry rows"
        ):
            storage.part_rows("full", "kv")
        with self.assertRaisesRegex(
            ValueError, "'state' of sub-pool 'mamba' holds StateGeometry rows"
        ):
            _layer_major().build().part_rows("mamba", "state")


class TestWhereDraftLabelsGo(CustomTestCase):
    def test_a_runner_keeps_its_label_where_it_writes_lanes_only(self):
        """The token-major draft writes the full sub-pool only: its runners'
        labels go there, none to the window; one there is refused."""
        case = _token_major()
        drafts = case.placement.token_parts(name="label", geometry=_LABEL)
        self.assertEqual(
            [(p.lifetime, p.owner, p.layer_ids) for p in drafts],
            [(FullLifetime(), "draft.0", ()), (FullLifetime(), "draft.1", ())],
        )
        stray = msgspec.structs.replace(drafts[0], lifetime=WindowLifetime(window=16))
        with self.assertRaisesRegex(
            ValueError, "draft.0 writes no lanes in sub-pool 'window_16'"
        ):
            plan_kv_storage(
                case.decls,
                page_size=case.page_size,
                fused_draft=case.placement,
                parts=(*case.parts(), stray),
            )

    def test_a_window_drafts_label_stays_in_the_window(self):
        """#50742's shape: a DFlash draft attending over the target's window
        shares the target's window sub-pool. The admitted placement keeps the
        runner's label at the window's lifetime, and the plan keeps it in
        `window_16` alone."""
        decls = _token_major().decls
        placement = place_fused_draft(
            profile=DraftKVProfile(
                num_layers=1,
                kinds={
                    LAYER_WINDOW: DraftLayerSet(
                        layer_ids=(0,),
                        geometry=DraftKVGeometry(head_num=1, head_dim=8, v_head_dim=8),
                        window=16,
                    )
                },
            ),
            num_runners=1,
            ctx=PlacementContext(target_lifetimes=target_lifetimes(decls)),
            store_dtype=_BF16,
        ).placement
        (label,) = placement.token_parts(name="label", geometry=_LABEL)
        self.assertEqual(
            (label.lifetime, label.owner), (WindowLifetime(window=16), "draft.0")
        )
        plan = msgspec.structs.replace(_token_major(), placement=placement).plan()
        self.assertEqual(
            [key for key in _labels(plan) if key[2] != "target"],
            [("window_16", "label", "draft.0")],
        )

    def test_a_state_draft_keeps_no_label_beside_its_state(self):
        """A draft's recurrent state rides in the target's state slots, which
        hold no token rows: its runner keeps a label where it writes token
        rows (`full`), and none in `mamba`."""
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=_mha(8),
            state_layer_ids=(1,),
            state_geometry=_STATE,
        )
        placement = place_fused_draft(
            profile=DraftKVProfile(
                num_layers=1,
                kinds={
                    LAYER_FULL: DraftLayerSet(
                        layer_ids=(0,),
                        geometry=DraftKVGeometry(head_num=1, head_dim=8, v_head_dim=8),
                    ),
                    LAYER_STATE: DraftLayerSet(layer_ids=(0,), geometry=_STATE),
                },
            ),
            num_runners=1,
            ctx=PlacementContext(target_lifetimes=target_lifetimes(decls)),
            store_dtype=_BF16,
        ).placement
        self.assertEqual(sorted(placement.hosts()), ["full", "mamba"])
        labels = placement.token_parts(name="label", geometry=_LABEL)
        self.assertEqual(
            [(p.lifetime, p.owner) for p in labels], [(FullLifetime(), "draft.0")]
        )
        plan_kv_storage(
            decls,
            page_size=4,
            fused_draft=placement,
            parts=token_parts(decls, name="label", geometry=_LABEL) + labels,
        )

    def test_a_layer_major_page_refuses_a_drafts_part(self):
        """Draft views read token entries: a draft's part, its rows or its
        label, has no place in a layer-major page, by plan or by strategy."""
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1]},
            geometries={
                "full": MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=_BF16
                )
            },
        )
        refused = "a layer-major page holds no draft's rows; draft.0"
        with self.assertRaisesRegex(ValueError, refused):
            plan_kv_storage(
                _DSA_DECLS,
                page_size=16,
                fused_draft=placement,
                layer_major=frozenset({"full"}),
                parts=placement.token_parts(name="label", geometry=_LABEL),
            )
        target = _layer_major(labels=()).plan().sub_pool("full").parts
        (label,) = placement.token_parts(name="label", geometry=_LABEL)
        with self.assertRaisesRegex(ValueError, refused):
            place((*target, label), page_size=16, strategy=LAYER_MAJOR)

    def test_two_runners_write_one_token_apart(self):
        """An admitted placement: a two-depth draft head, one runner per
        depth, each with a lane in the full sub-pool. The two runners' labels
        of one token are rows of their own: patterns written to both survive
        each other's writes and a relocation of the page, independently."""
        decls = _token_major().decls
        placement = place_fused_draft(
            profile=DraftKVProfile(
                num_layers=2,
                num_depths=2,
                kinds={
                    LAYER_FULL: DraftLayerSet(
                        layer_ids=(0, 1),
                        geometry=DraftKVGeometry(head_num=1, head_dim=8, v_head_dim=8),
                    )
                },
            ),
            num_runners=2,
            ctx=PlacementContext(target_lifetimes=target_lifetimes(decls)),
            store_dtype=_BF16,
        ).placement
        self.assertEqual(
            [p.owner for p in placement.runner_parts("full")], ["draft.0", "draft.1"]
        )
        case = msgspec.structs.replace(
            _token_major(), placement=placement, target_labels=()
        )
        storage = case.build()
        allocator = storage.allocator
        ids = allocator.alloc(case.page_size)
        (unit,) = _units(storage, "full", ids, case.page_size).tolist()
        token = int(_band(allocator, "full").ids.translate(ids[2:3].to(torch.int64)))
        a, b = (storage.part_rows("full", "label", f"draft.{r}") for r in (0, 1))
        a[unit, token % case.page_size] = 0x11
        b[unit, token % case.page_size] = 0x22
        a[unit, token % case.page_size] = 0x33
        moved = allocator.alloc(case.page_size)
        (target,) = _units(storage, "full", moved, case.page_size).tolist()
        allocator.arena.move_units("full", torch.tensor([target]), torch.tensor([unit]))
        for rows, value in ((a, 0x33), (b, 0x22)):
            self.assertTrue(bool((rows[target, token % case.page_size] == value).all()))


if __name__ == "__main__":
    unittest.main()
