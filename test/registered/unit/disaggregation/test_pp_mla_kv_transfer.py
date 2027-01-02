"""Unit tests for NIXL KV transfer from a prefill with pp_size > 1 to a decode
peer that is not pipelined, on plain-MLA models (MLATokenToKVPool)."""

import unittest
from types import SimpleNamespace

import msgspec

from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import nixl_peer_layout
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_LAYERS = 78
ITEM_LEN = 576


def _pp_layer_split(total: int, pp: int) -> list:
    """(start_layer, num_layers) per PP rank, remainder to the last ranks."""
    base, rem = divmod(total, pp)
    out, start = [], 0
    for rank in range(pp):
        num = base + (1 if rank >= pp - rem else 0)
        out.append((start, num))
        start += num
    return out


class _StubKVManager:
    """Carries the real span primitive, so the cases exercise the shared mapping
    rather than a reimplementation of it."""

    _mla_kv_entry_span_with_pp = CommonKVManager._mla_kv_entry_span_with_pp
    get_mla_kv_ptrs_with_pp = CommonKVManager.get_mla_kv_ptrs_with_pp

    def __init__(
        self,
        *,
        pp_size: int,
        prefill_start_layer: int,
        n_src: int,
        is_mla_backend: bool = True,
        is_hybrid_mla_backend: bool = False,
        kv_layer_ids: list = (),
        mla_compression_ratios=None,
        item_len: int = ITEM_LEN,
    ):
        self.pp_size = pp_size
        self.is_mla_backend = is_mla_backend
        self.is_hybrid_mla_backend = is_hybrid_mla_backend
        self.kv_args = SimpleNamespace(
            prefill_start_layer=prefill_start_layer,
            kv_layer_ids=list(kv_layer_ids),
            kv_item_lens=[item_len] * n_src,
            mla_compression_ratios=mla_compression_ratios,
        )


def _peer(*, n_dst: int, kv_layer_ids: list = (), item_len: int = ITEM_LEN):
    return nixl_peer_layout(
        kv_layer_ids=list(kv_layer_ids),
        kv_item_lens=[item_len] * n_dst,
    )


def _resolve(manager, layout, n_src, n_dst):
    return NixlKVManager._build_transfer_dst_indices(
        manager, layout=layout, n_src=n_src, n_dst=n_dst
    )


def _resolve_stage(start, num, n_dst, *, peer_options=None, **source_options):
    return _resolve(
        _StubKVManager(
            pp_size=4, prefill_start_layer=start, n_src=num, **source_options
        ),
        _peer(n_dst=n_dst, **(peer_options or {})),
        num,
        n_dst,
    )


class TestPpPrefillToUnpipelinedDecode(CustomTestCase):
    """Bug regression: a pp>1 prefill paired with a pp=1 decode never transferred
    KV on NIXL, and failed after /health was green so the request hung rather
    than the launch failing. Each stage must write into its own layer range of
    the peer's pool."""

    def test_stages_tile_the_decode_pool_exactly_once(self):
        covered = []
        for start, num in _pp_layer_split(NUM_LAYERS, 4):
            with self.subTest(start_layer=start):
                indices = _resolve_stage(start, num, NUM_LAYERS)
                self.assertEqual(indices, list(range(start, start + num)))
                covered += indices
        self.assertEqual(sorted(covered), list(range(NUM_LAYERS)))
        self.assertEqual(len(covered), len(set(covered)))

    def test_decode_side_draft_regions_are_never_targeted(self):
        """Decode-only speculative decoding appends draft buffers after the
        target's, so the span must stay inside the target layer range."""
        start, num = _pp_layer_split(NUM_LAYERS, 4)[3]
        indices = _resolve_stage(start, num, NUM_LAYERS + 1)
        self.assertEqual(indices, list(range(start, start + num)))
        self.assertNotIn(NUM_LAYERS, indices)

    def test_cell_geometry_disagreement_raises(self):
        """A per-layer item_len mismatch means the peers did not build the same
        KV geometry, which must fail loudly instead of corrupting the pool."""
        start, num = _pp_layer_split(NUM_LAYERS, 4)[3]
        with self.assertRaisesRegex(RuntimeError, "geometry differs"):
            _resolve_stage(
                start, num, NUM_LAYERS, peer_options={"item_len": ITEM_LEN + 80}
            )


class TestExistingPairingIsUnchanged(CustomTestCase):
    """All layouts outside heterogeneous plain MLA retain existing pairing."""

    def test_one_sided_layer_ids_are_rejected(self):
        start, num = _pp_layer_split(NUM_LAYERS, 4)[2]
        with self.assertRaisesRegex(RuntimeError, "both PD peers or neither"):
            _resolve_stage(
                start, num, NUM_LAYERS, kv_layer_ids=range(start, start + num)
            )
        with self.assertRaisesRegex(RuntimeError, "both PD peers or neither"):
            _resolve_stage(
                start,
                num,
                NUM_LAYERS,
                peer_options={"kv_layer_ids": range(NUM_LAYERS)},
            )

    def test_heterogeneous_non_plain_mla_requires_layer_ids(self):
        start, num = _pp_layer_split(NUM_LAYERS, 4)[2]
        for label, kwargs, n_dst in (
            ("mha", {"is_mla_backend": False}, 2 * NUM_LAYERS),
            ("hybrid_mla", {"is_hybrid_mla_backend": True}, NUM_LAYERS),
            (
                "compressed_mla",
                {"mla_compression_ratios": [4] * NUM_LAYERS},
                2 * NUM_LAYERS,
            ),
        ):
            with self.subTest(pool=label):
                with self.assertRaisesRegex(
                    RuntimeError, "PP-heterogeneous transfer requires layer ids"
                ):
                    _resolve_stage(start, num, n_dst, **kwargs)


class _StubPeer(msgspec.Struct):
    layout: object
    layout_rejection: str = ""
    dcp_dst_region_indices: list = None
    dst_homogeneous_mem_kind: str = None
    dcp_token_item_lens: list = None


class TestDcpRelayoutKeepsPpSpan(CustomTestCase):
    """Under DCP relayout each prefill PP stage still writes its own layers,
    not decode layers [0, n_src)."""

    def test_each_stage_writes_its_own_layers(self):
        for start, num in _pp_layer_split(NUM_LAYERS, 4):
            with self.subTest(start_layer=start):
                manager = _StubKVManager(
                    pp_size=4, prefill_start_layer=start, n_src=num
                )
                manager.requires_dcp_relayout = lambda size, rank: True
                manager.prepare_dcp_token_item_lens = lambda lens, size, **_: lens
                manager._build_transfer_dst_indices = (
                    NixlKVManager._build_transfer_dst_indices.__get__(manager)
                )
                layout = _peer(n_dst=NUM_LAYERS)
                layout = msgspec.structs.replace(
                    layout, kv_mem_kinds=["VRAM"] * NUM_LAYERS
                )
                peer = NixlKVManager._prepare_payload_xfer(manager, _StubPeer(layout))
                self.assertEqual(
                    peer.dcp_dst_region_indices, list(range(start, start + num))
                )


class TestDcpRelayoutWithDraftEntry(CustomTestCase):
    """With speculative decoding under DCP, decode's draft entry holds every
    rank's rows, so it is dcp_size times longer than prefill's."""

    def test_longer_draft_entry_is_accepted(self):
        dcp_size, page_size = 2, 16
        start, num = _pp_layer_split(NUM_LAYERS, 4)[1]
        manager = _StubKVManager(pp_size=4, prefill_start_layer=start, n_src=num + 1)
        manager.kv_args.num_draft_entries = 1
        manager.kv_args.page_size = page_size
        manager.requires_dcp_relayout = lambda size, rank: True
        manager.prepare_dcp_token_item_lens = (
            CommonKVManager.prepare_dcp_token_item_lens.__get__(manager)
        )
        manager._build_transfer_dst_indices = (
            NixlKVManager._build_transfer_dst_indices.__get__(manager)
        )
        layout = msgspec.structs.replace(
            _peer(n_dst=NUM_LAYERS + 1),
            dcp_size=dcp_size,
            kv_item_lens=[ITEM_LEN] * NUM_LAYERS + [ITEM_LEN * dcp_size],
            kv_mem_kinds=["VRAM"] * (NUM_LAYERS + 1),
        )
        peer = NixlKVManager._prepare_payload_xfer(manager, _StubPeer(layout))
        self.assertEqual(
            peer.dcp_dst_region_indices,
            list(range(start, start + num)) + [NUM_LAYERS],
        )
        self.assertEqual(peer.dcp_token_item_lens, [ITEM_LEN // page_size] * (num + 1))


class TestMatchedPpWithDraftRegions(CustomTestCase):
    """Derived property: bootstrap admits a peer at our pp or at 1, so under
    matched pp a decode-side draft buffer makes n_src != n_dst and reaches the
    span. Stage 0 degenerates to the identity and stays correct; every stage
    above it must be rejected by the bound rather than writing at an offset the
    peer does not have."""

    def test_later_ranks_are_rejected(self):
        for start, num in _pp_layer_split(NUM_LAYERS, 4)[1:]:
            with self.subTest(start_layer=start):
                with self.assertRaisesRegex(
                    RuntimeError, "PP-heterogeneous transfer requires layer ids"
                ):
                    _resolve_stage(start, num, num + 1)


class TestPointerAndIndexViewsAgree(CustomTestCase):
    """Derived property: get_mla_kv_ptrs_with_pp (pointer view) and
    _build_transfer_dst_indices (index view) read the same span, so a change to
    one must not silently diverge from the other."""

    def test_views_select_the_same_destination_entries(self):
        dst_ptrs = [9000 + i for i in range(NUM_LAYERS)]
        for start, num in _pp_layer_split(NUM_LAYERS, 4):
            with self.subTest(start_layer=start):
                manager = _StubKVManager(
                    pp_size=4, prefill_start_layer=start, n_src=num
                )
                src_ptrs = [1000 + i for i in range(num)]

                _, sliced_dst, count = manager.get_mla_kv_ptrs_with_pp(
                    src_ptrs, dst_ptrs
                )
                indices = _resolve(manager, _peer(n_dst=NUM_LAYERS), num, NUM_LAYERS)

                self.assertEqual(count, num)
                self.assertEqual(sliced_dst, [dst_ptrs[j] for j in indices])

    def test_cp_layer_split_tiles_target_and_draft_at_pp_one(self):
        # Without the CP offset, later ranks overwrite decode's first layers.
        # Only the last rank owns draft KV, which follows all target layers.
        with get_parallel().override(enable_dsa_cache_layer_split=True):
            for num_draft in (0, 1):
                covered = []
                n_dst = NUM_LAYERS + num_draft
                for rank, (start, num) in enumerate(_pp_layer_split(NUM_LAYERS, 4)):
                    local_draft = num_draft if rank == 3 else 0
                    n_src = num + local_draft
                    manager = _StubKVManager(
                        pp_size=1, prefill_start_layer=start, n_src=n_src
                    )
                    manager.kv_args.num_draft_entries = local_draft
                    with self.subTest(rank=rank, num_draft=num_draft):
                        indices = _resolve(manager, _peer(n_dst=n_dst), n_src, n_dst)
                        expected = list(range(start, start + num))
                        if local_draft:
                            expected.append(NUM_LAYERS)
                        self.assertEqual(indices, expected)
                        covered += indices
                self.assertEqual(sorted(covered), list(range(n_dst)))


if __name__ == "__main__":
    unittest.main()
