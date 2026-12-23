"""GLM LoopLM hybrid-SWA unified memory over composite page units (no derived
page parts): raw latent KV rows, target index keys, and optional fused sparse
MLA draft KV + draft index keys all share the `full` sub-pool's composite page
envelope.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.kvcache.mla_buffer import (
    get_mla_kv_buffer_naive,
    set_mla_kv_buffer_naive,
)
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.utils import (
    _state_rows,
    pd_kv_is_mla,
    transfer_draft_kv_pool,
)
from sglang.srt.layers.attention.dsa.dsa_loop import (
    _flashmla_split_decode,
    forward_fused_h64_decode,
    forward_split_decode,
)
from sglang.srt.layers.attention.dsa.sparse_rows import sparse_row_cache
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    INDEX_K_PART,
    KV_PART,
    DraftPartDecl,
    FullLayerParts,
    FullLifetime,
    IndexKeyGeometry,
    MLAGeometry,
    MLARowFormat,
    WindowLifetime,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.composite import (
    DRAFT_KV_PART,
    CompositeSubPoolSpec,
)
from sglang.srt.mem_cache.kv.layout.index_key import DRAFT_INDEX_K_PART
from sglang.srt.mem_cache.kv.layout.mla import (
    DraftMLAView,
    MLASubPoolSpec,
    RawLayerMajorMLAView,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    LAYER_FULL,
    DraftKVGeometry,
    DraftKVProfile,
    DraftLayerSet,
    DraftMLAGeometry,
    PlacementContext,
    place_fused_draft,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_PAGE = 4
_WINDOW = 16


def _glm_loop_decls(kv_dtype=torch.float8_e4m3fn):
    return kv_layer_decls(
        full_layer_ids=(0, 2, 4),
        full_geometry=MLAGeometry(
            kv_lora_rank=16,
            qk_rope_head_dim=16,
            kv_cache_dtype=kv_dtype,
            layer_major=True,
        ),
        full_layer_parts=(
            FullLayerParts(
                layer_ids=(0, 4),
                geometry=IndexKeyGeometry(index_head_dim=128),
            ),
        ),
        window_layer_ids=(1, 3),
        window_geometry=MLAGeometry(
            kv_lora_rank=16,
            qk_rope_head_dim=16,
            kv_cache_dtype=kv_dtype,
        ),
        window=_WINDOW,
    )


def _draft_placement(
    *,
    store_dtype=torch.uint8,
    kv_dtype=torch.float8_e4m3fn,
    with_index_keys=True,
    num_runners=2,
):
    profile = DraftKVProfile(
        num_layers=1,
        kinds={
            LAYER_FULL: DraftLayerSet(
                layer_ids=(0,),
                geometry=DraftMLAGeometry(
                    kv_lora_rank=16,
                    qk_rope_head_dim=16,
                    index_geometry=(
                        IndexKeyGeometry(index_head_dim=128)
                        if with_index_keys
                        else None
                    ),
                ),
            )
        },
    )
    decision = place_fused_draft(
        profile=profile,
        num_runners=num_runners,
        ctx=PlacementContext(
            target_lifetimes=(FullLifetime(), WindowLifetime(window=_WINDOW))
        ),
        store_dtype=store_dtype,
        kv_dtype=kv_dtype,
    )
    assert decision.placement is not None, decision.declined
    return decision.placement


def _build(kv_dtype=torch.float8_e4m3fn, fused_draft=None):
    setup_allocator_context()
    plan = plan_kv_storage(
        _glm_loop_decls(kv_dtype=kv_dtype),
        page_size=_PAGE,
        fused_draft=fused_draft,
    )
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=64,
            window_tokens=64,
            max_running_requests=4,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=5,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=4,
        ),
    )
    return plan, storage


class TestGlmLoopUnifiedComposite(CustomTestCase):
    def test_raw_layer_major_and_fused_sparse_draft_share_composite_page(self):
        """Target KV, draft KV, target index_k, and draft index_k occupy
        disjoint byte ranges inside each `full` composite page unit, for both
        FP8 and BF16 latent caches."""
        for kv_dtype, store_dtype in (
            (torch.float8_e4m3fn, torch.uint8),
            (torch.bfloat16, torch.bfloat16),
        ):
            with self.subTest(kv_dtype=kv_dtype):
                placement = _draft_placement(
                    store_dtype=store_dtype, kv_dtype=kv_dtype, num_runners=2
                )
                plan, storage = _build(kv_dtype=kv_dtype, fused_draft=placement)
                owner = plan.owner()
                self.assertIsInstance(owner.spec, CompositeSubPoolSpec)
                self.assertEqual(
                    tuple(p.name for p in owner.spec.parts),
                    (KV_PART, DRAFT_KV_PART, INDEX_K_PART, DRAFT_INDEX_K_PART),
                )
                self.assertIsInstance(storage.view("full"), RawLayerMajorMLAView)
                self.assertEqual(storage.draft_hosting_sub_pools(), ("full",))

                pool = storage.allocator.get_kvcache()
                arena = storage.allocator.arena
                draft_r0 = routed_draft_pool(
                    arena=arena,
                    plan=plan,
                    owner="full",
                    page_size=_PAGE,
                    lanes_by_host={"full": {0: 0}},
                )
                draft_r1 = routed_draft_pool(
                    arena=arena,
                    plan=plan,
                    owner="full",
                    page_size=_PAGE,
                    lanes_by_host={"full": {0: 1}},
                )
                self.assertIsInstance(
                    draft_r0.layer_router.layer(0, KV_PART).view, DraftMLAView
                )
                self.assertEqual(draft_r0.size, arena.num_entries("full") - 1)

                # Verify disjoint writes across target KV, draft KV, target index_k, draft index_k.
                ids = storage.allocator.alloc(8)
                phys = storage.allocator.full_attn_allocator.ids.translate(ids).long()
                pages = phys[::_PAGE] // _PAGE
                target_val = torch.full((8, 1, 32), 1.0, dtype=kv_dtype)
                d0_val = torch.full((8, 1, 32), 2.0, dtype=kv_dtype)
                d1_val = torch.full((8, 1, 32), 3.0, dtype=kv_dtype)
                pool.set_kv_buffer(
                    SimpleNamespace(layer_id=0),
                    KVWriteLoc(phys, physical=True),
                    target_val,
                    None,
                )
                draft_r0.set_kv_buffer(
                    SimpleNamespace(layer_id=0),
                    KVWriteLoc(phys, physical=True),
                    d0_val,
                    None,
                )
                draft_r1.set_kv_buffer(
                    SimpleNamespace(layer_id=0),
                    KVWriteLoc(phys, physical=True),
                    d1_val,
                    None,
                )
                pool.get_index_k_with_scale_buffer(0)[pages] = 41
                pool.get_index_k_with_scale_buffer(4)[pages] = 42
                draft_r0.get_index_k_with_scale_buffer(0)[pages] = 51
                draft_r1.get_index_k_with_scale_buffer(0)[pages] = 52

                # Check every buffer kept its exact written values without clobbering.
                t_buf = pool.get_key_buffer(0)
                d0_buf = draft_r0.get_key_buffer(0)
                d1_buf = draft_r1.get_key_buffer(0)
                self.assertEqual(t_buf.dim(), 4)
                self.assertEqual(d0_buf.dim(), 4)
                torch.testing.assert_close(
                    t_buf[phys // _PAGE, phys % _PAGE].float(), target_val.float()
                )
                torch.testing.assert_close(
                    d0_buf[phys // _PAGE, phys % _PAGE].float(), d0_val.float()
                )
                torch.testing.assert_close(
                    d1_buf[phys // _PAGE, phys % _PAGE].float(), d1_val.float()
                )
                self.assertTrue(
                    (pool.get_index_k_with_scale_buffer(0)[pages] == 41).all()
                )
                self.assertTrue(
                    (pool.get_index_k_with_scale_buffer(4)[pages] == 42).all()
                )
                self.assertTrue(
                    (draft_r0.get_index_k_with_scale_buffer(0)[pages] == 51).all()
                )
                self.assertTrue(
                    (draft_r1.get_index_k_with_scale_buffer(0)[pages] == 52).all()
                )

                # Verify paged naive set/get MLA KV roundtrip.
                nope_in = torch.full((8, 1, 16), 4.0, dtype=kv_dtype)
                rope_in = torch.full((8, 1, 16), 5.0, dtype=kv_dtype)
                set_mla_kv_buffer_naive(
                    t_buf.view(store_dtype),
                    phys,
                    nope_in.view(store_dtype),
                    rope_in.view(store_dtype),
                    reserved_skip_index=0,
                    dcp_world_size=1,
                    dcp_rank=0,
                )
                nope_out = torch.empty_like(nope_in)
                rope_out = torch.empty_like(rope_in)
                get_mla_kv_buffer_naive(t_buf, phys, nope_out, rope_out)
                torch.testing.assert_close(nope_out.float(), nope_in.float())
                torch.testing.assert_close(rope_out.float(), rope_in.float())

                storage.allocator.free(ids)
                self.assertEqual(storage.allocator.verify_byte_accounting(), [])

    def test_retraction_snapshot_preserves_composite_target_and_draft_parts(self):
        placement = _draft_placement(num_runners=1)
        plan, storage = _build(fused_draft=placement)
        alloc = storage.allocator
        pool = alloc.get_kvcache()
        draft = routed_draft_pool(
            arena=alloc.arena,
            plan=plan,
            owner="full",
            page_size=_PAGE,
            lanes_by_host={"full": {0: 0}},
        )

        ids = alloc.alloc(8)
        phys = alloc.full_attn_allocator.ids.translate(ids).long()
        pages = phys[::_PAGE] // _PAGE
        t_data = torch.arange(8 * 32, dtype=torch.uint8).view(8, 1, 32)
        d_data = (torch.arange(8 * 32, dtype=torch.uint8) + 99).view(8, 1, 32)
        pool.set_kv_buffer(
            SimpleNamespace(layer_id=0),
            KVWriteLoc(phys, physical=True),
            t_data.view(torch.float8_e4m3fn),
            None,
        )
        draft.set_kv_buffer(
            SimpleNamespace(layer_id=0),
            KVWriteLoc(phys, physical=True),
            d_data.view(torch.float8_e4m3fn),
            None,
        )
        pool.get_index_k_with_scale_buffer(0)[pages] = 77
        draft.get_index_k_with_scale_buffer(0)[pages] = 88

        saved = alloc.get_cpu_copy(ids)
        alloc.free(ids)
        # Allocate fresh pages elsewhere and restore.
        noise = alloc.alloc(4)
        new_ids = alloc.alloc(8)
        alloc.load_cpu_copy(saved, new_ids)
        new_phys = alloc.full_attn_allocator.ids.translate(new_ids).long()
        new_pages = new_phys[::_PAGE] // _PAGE

        t_buf = pool.get_key_buffer(0).view(torch.uint8)
        d_buf = draft.get_key_buffer(0).view(torch.uint8)
        self.assertTrue(torch.equal(t_buf[new_phys // _PAGE, new_phys % _PAGE], t_data))
        self.assertTrue(torch.equal(d_buf[new_phys // _PAGE, new_phys % _PAGE], d_data))
        self.assertTrue((pool.get_index_k_with_scale_buffer(0)[new_pages] == 77).all())
        self.assertTrue((draft.get_index_k_with_scale_buffer(0)[new_pages] == 88).all())
        alloc.free(noise)
        alloc.free(new_ids)
        self.assertEqual(alloc.verify_byte_accounting(), [])

    def test_pd_wire_carries_index_keys_in_full_envelope_without_dsa_entry(self):
        placement = _draft_placement(num_runners=1)
        plan, storage = _build(fused_draft=placement)
        wire = storage.wire_entries()
        self.assertEqual([e.state_type for e in wire], ["swa"])
        self.assertTrue(pd_kv_is_mla(storage.allocator.get_kvcache(), storage))
        self.assertIsNone(transfer_draft_kv_pool(storage, object()))
        ptrs, lens, item_lens = storage.view("full").get_contiguous_buf_infos()
        self.assertEqual(len(ptrs), 1)
        self.assertEqual(item_lens, [plan.owner().spec.page_bytes()])
        rows = list(_state_rows(storage, [StateType.SWA], [torch.tensor([3, 4])]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], f"window_{_WINDOW}")
        self.assertEqual(rows[0][1].tolist(), [3, 4])

    def test_draft_kv_profile_populates_index_geometry_for_dsa_draft(self):
        """A sparse DSA MLA draft declares its indexer geometry on
        `DraftMLAGeometry` so `place_fused_draft` carries it into the composite
        sub-pool without any derived page part."""
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.mem_cache.layout.fused_draft import draft_kv_profile

        draft_mc = SimpleNamespace(
            attention_arch=AttentionArch.MLA,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_nextn_predict_layers=1,
            is_hybrid_swa=False,
            swa_attention_layer_ids=[],
            hf_config=SimpleNamespace(
                architectures=["GlmLoopForConditionalGenerationNextN"],
                index_head_dim=128,
                index_topk=2048,
            ),
            hf_text_config=SimpleNamespace(),
        )
        with patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None):
            profile = draft_kv_profile(draft_mc, num_layers=1, attn_tp_size=1)
        full_geom = profile.kinds[LAYER_FULL].geometry
        self.assertIsInstance(full_geom, DraftMLAGeometry)
        self.assertEqual(full_geom.index_geometry, IndexKeyGeometry(index_head_dim=128))
        placement = place_fused_draft(
            profile=profile,
            num_runners=1,
            ctx=PlacementContext(
                target_lifetimes=(FullLifetime(), WindowLifetime(window=_WINDOW))
            ),
            store_dtype=torch.uint8,
            kv_dtype=torch.float8_e4m3fn,
        ).placement
        self.assertIsNotNone(placement)
        part = placement.parts["full"]
        self.assertIsInstance(part.geometry, MLAGeometry)
        self.assertEqual(part.index_geometry, IndexKeyGeometry(index_head_dim=128))

    def test_rejects_unsupported_draft_and_row_format_combinations(self):
        plan, _ = _build()
        spec = plan.owner().spec
        with self.assertRaisesRegex(ValueError, "cannot carry a row_format"):
            RawLayerMajorMLAView(
                arena=None,
                spec=spec,
                geometry=MLAGeometry(
                    kv_lora_rank=16,
                    qk_rope_head_dim=16,
                    kv_cache_dtype=torch.float8_e4m3fn,
                    row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=32),
                    layer_major=True,
                ),
                page_size=_PAGE,
                model_layer_ids=(0, 2, 4),
            )
        # Non-MLA draft cannot ride in a composite sub-pool.
        mha_profile = DraftKVProfile(
            num_layers=1,
            kinds={
                LAYER_FULL: DraftLayerSet(
                    layer_ids=(0,),
                    geometry=DraftKVGeometry(head_num=2, head_dim=16, v_head_dim=16),
                )
            },
        )
        mha_placement = place_fused_draft(
            profile=mha_profile,
            num_runners=1,
            ctx=PlacementContext(
                target_lifetimes=(FullLifetime(), WindowLifetime(window=_WINDOW))
            ),
            store_dtype=torch.bfloat16,
        ).placement
        with self.assertRaisesRegex(ValueError, "cannot ride in composite"):
            plan_kv_storage(
                _glm_loop_decls(), page_size=_PAGE, fused_draft=mha_placement
            )
        # Sparse MLA draft with index keys cannot sit on a plain MLASubPoolSpec.
        with self.assertRaisesRegex(ValueError, "requires a composite sub-pool"):
            MLASubPoolSpec(
                name="full",
                layer_num=2,
                kv_lora_rank=16,
                qk_rope_head_dim=16,
                store_dtype=torch.uint8,
                grow_direction="down",
                draft_part=DraftPartDecl(
                    name="draft.full",
                    lifetime=FullLifetime(),
                    geometry=MLAGeometry(
                        kv_lora_rank=16,
                        qk_rope_head_dim=16,
                        kv_cache_dtype=torch.float8_e4m3fn,
                    ),
                    runner_layers=((0,),),
                    index_geometry=IndexKeyGeometry(index_head_dim=128),
                ),
            )

    def test_loop_decode_paths_translate_4d_paged_and_3d_strided_banks(self):
        """`forward_fused_h64_decode`, `forward_split_decode`, and
        `_flashmla_split_decode` translate 4D composite full-bank KV and 3D
        strided window-bank KV through `SparseRowCache`."""
        plan, storage = _build()
        pool = storage.allocator.get_kvcache()
        kv_full = pool.get_key_buffer(0)
        kv_win = pool.get_key_buffer(1)
        self.assertEqual(kv_full.dim(), 4)
        self.assertEqual(kv_win.dim(), 3)

        cache_dict = {}
        backend = SimpleNamespace(
            device_capability=(10, 0),
            device_sm_major=10,
            kv_cache_dim=32,
            kv_layers=SimpleNamespace(
                read=lambda lid: SimpleNamespace(
                    key=lambda: kv_full if lid == 0 else kv_win
                )
            ),
            sparse_rows=lambda t, memoize=True: sparse_row_cache(
                t, page_size=_PAGE, cached=cache_dict if memoize else None
            ),
            loop_split_decode_workspace=None,
            loop_fused_fp8_decode=False,
            loop_fused_fp4_decode=False,
            dsa_kv_cache_store_fp8=False,
        )
        layer = SimpleNamespace(
            layer_id=1,
            loop_prefix_layer_id=0,
            tp_q_head_num=64,
            v_head_dim=16,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        prefix_slots = torch.tensor([[-1, 0, 5]], dtype=torch.int32)
        win_slots = torch.tensor([[2, -1]], dtype=torch.int32)
        valid_rows = torch.tensor([True])

        captured = {}

        def fake_h64(**kwargs):
            captured.update(kwargs)
            return torch.zeros(1, 64, 16, dtype=torch.bfloat16)

        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_loop._current_bank_window",
                return_value=(win_slots, valid_rows, None),
            ),
            patch(
                "sglang.kernels.ops.attention.glm_loop_fp8_dual_bank_decode_h64."
                "sparse_mla_dual_bank_decode_fp8_h64",
                side_effect=fake_h64,
            ),
        ):
            forward_fused_h64_decode(
                backend,
                layer=layer,
                forward_batch=batch,
                query=torch.zeros(1, 1, 64, 32, dtype=torch.float8_e4m3fn),
                kv_cache=kv_full,
                prefix_slots=prefix_slots,
                sm_scale=1.0,
            )
        self.assertEqual(captured["kv_a"].dim(), 2)
        self.assertEqual(captured["kv_a"].stride(), (32, 1))
        self.assertEqual(captured["kv_b"].dim(), 2)
        self.assertEqual(captured["kv_b"].stride(), (32, 1))
        rows_per_page = plan.owner().spec.page_bytes() // 32
        self.assertEqual(captured["idx_a"].tolist(), [[-1, 0, rows_per_page + 1]])
        win_rows_per_slot = kv_win.stride(0) // 32
        self.assertEqual(captured["idx_b"].tolist(), [[2 * win_rows_per_slot, -1]])

        captured_split = {}

        def fake_split(**kwargs):
            captured_split.update(kwargs)
            return torch.zeros(1, 8, 16, dtype=torch.bfloat16)

        layer_h8 = SimpleNamespace(
            layer_id=1, loop_prefix_layer_id=0, tp_q_head_num=8, v_head_dim=16
        )
        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_loop._current_bank_window",
                return_value=(win_slots, valid_rows, None),
            ),
            patch(
                "sglang.srt.layers.attention.dsa.dsa_loop.flashmla_decode_applies",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.dsa_loop._sm90_packed_fp8_workspace",
                return_value=None,
            ),
            patch(
                "sglang.kernels.ops.attention.glm_loop_sparse_decode.sparse_mla_decode",
                side_effect=fake_split,
            ),
        ):
            forward_split_decode(
                backend,
                layer=layer_h8,
                forward_batch=batch,
                q=torch.zeros(1, 8, 16, dtype=torch.bfloat16),
                q_rope=torch.zeros(1, 8, 16, dtype=torch.bfloat16),
                prefix_slots=prefix_slots,
                sm_scale=1.0,
            )
        self.assertEqual(captured_split["kv_a"].dim(), 2)
        self.assertEqual(captured_split["idx_a"].tolist(), [[-1, 0, rows_per_page + 1]])

        captured_fmla = {}

        def fake_fmla(**kwargs):
            captured_fmla.update(kwargs)
            return torch.zeros(1, 1, 64, 16, dtype=torch.bfloat16), None

        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_loop._flashmla_schedule",
                return_value=SimpleNamespace(tile_scheduler_metadata=None),
            ),
            patch.dict(
                sys.modules,
                {
                    "sglang.kernels.ops.attention.flash_mla_interface": SimpleNamespace(
                        flash_mla_with_kvcache=fake_fmla
                    )
                },
            ),
        ):
            _flashmla_split_decode(
                backend,
                layer=layer,
                forward_batch=batch,
                q=torch.zeros(1, 64, 32, dtype=torch.bfloat16),
                kv=kv_full,
                slots=prefix_slots,
                extra_kv=kv_win,
                extra_slots=win_slots,
                valid_rows=valid_rows,
                sm_scale=1.0,
            )
        self.assertEqual(captured_fmla["k_cache"].shape[-1], 32)
        self.assertEqual(
            captured_fmla["indices"].tolist(), [[[-1, 0, rows_per_page + 1]]]
        )
        self.assertEqual(
            captured_fmla["extra_indices_in_kvcache"].tolist(),
            [[[2 * win_rows_per_slot, -1]]],
        )

    def test_flashmla_split_decode_fp4_expanded_native_and_fallback_no_cache_leak(self):
        from sglang.srt.layers.attention.dsa.dsa_loop import _flashmla_split_decode
        from sglang.srt.layers.attention.dsa.sparse_rows import sparse_row_cache

        class _Backend:
            def __init__(self):
                self.page_size = 64
                self.loop_fused_fp4_decode = None
                self._cache = {}

            def sparse_rows(self, per_layer_kv, *, memoize=True):
                return sparse_row_cache(
                    per_layer_kv,
                    page_size=self.page_size,
                    cached=self._cache if memoize else None,
                )

        backend = _Backend()
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=64, v_head_dim=512)
        batch = SimpleNamespace()
        q = torch.zeros(6, 64, 576, dtype=torch.bfloat16)
        fp4_kv = torch.zeros(64, 1, 320, dtype=torch.uint8)
        slots = torch.zeros(6, 2048, dtype=torch.int32)
        sched = SimpleNamespace(tile_scheduler_metadata=object(), num_splits=1)

        seen_shapes = []

        def fake_fmla(**kwargs):
            seen_shapes.append(tuple(kwargs["k_cache"].shape))
            return torch.zeros(6, 1, 64, 512, dtype=torch.bfloat16), None

        # Native gather returns (slots.numel() + 1, 1, 576) = (12289, 1, 576),
        # which is not divisible by page_size=64.
        def fake_native_gather(_kv, s):
            return (
                torch.zeros(s.numel() + 1, 1, 576, dtype=torch.bfloat16),
                torch.zeros_like(s),
            )

        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_loop._flashmla_schedule",
                return_value=sched,
            ),
            patch(
                "sglang.kernels.ops.kvcache.dsa_fp4.gather_unique_dsa_fp4",
                side_effect=fake_native_gather,
            ),
            patch.dict(
                sys.modules,
                {
                    "sglang.kernels.ops.attention.flash_mla_interface": SimpleNamespace(
                        flash_mla_with_kvcache=fake_fmla
                    )
                },
            ),
        ):
            _flashmla_split_decode(
                backend,
                layer=layer,
                forward_batch=batch,
                q=q,
                kv=fp4_kv,
                slots=slots,
                extra_kv=None,
                extra_slots=None,
                valid_rows=None,
                sm_scale=1.0,
            )
        self.assertEqual(seen_shapes[-1], (12289, 1, 1, 576))
        self.assertEqual(len(backend._cache), 0)

        # Fallback gather returns fresh (slots.numel(), 1, 576) BF16 banks each
        # call; repeated invocations must never accumulate entries in _cache.
        def fake_fallback_gather(_kv, s):
            return (
                torch.zeros(s.numel(), 1, 576, dtype=torch.bfloat16),
                torch.zeros_like(s),
            )

        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_loop._flashmla_schedule",
                return_value=sched,
            ),
            patch(
                "sglang.kernels.ops.kvcache.dsa_fp4.gather_unique_dsa_fp4",
                side_effect=fake_fallback_gather,
            ),
            patch.dict(
                sys.modules,
                {
                    "sglang.kernels.ops.attention.flash_mla_interface": SimpleNamespace(
                        flash_mla_with_kvcache=fake_fmla
                    )
                },
            ),
        ):
            for _ in range(3):
                _flashmla_split_decode(
                    backend,
                    layer=layer,
                    forward_batch=batch,
                    q=q,
                    kv=fp4_kv,
                    slots=slots,
                    extra_kv=None,
                    extra_slots=None,
                    valid_rows=None,
                    sm_scale=1.0,
                )
        self.assertEqual(len(backend._cache), 0)

    def test_single_full_layer_packed_4d_raw_view_addressing_and_roundtrip(self):
        from sglang.kernels.ops.kvcache.mla_buffer import _row_addressing
        from sglang.kernels.ops.kvcache.set_mla_kv_buffer import set_mla_kv_buffer

        setup_allocator_context()
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=MLAGeometry(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                kv_cache_dtype=torch.bfloat16,
                layer_major=True,
            ),
            window_layer_ids=(1,),
            window_geometry=MLAGeometry(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                kv_cache_dtype=torch.bfloat16,
            ),
            window=128,
        )
        plan = plan_kv_storage(decls, page_size=64)
        spec = plan.owner().spec
        self.assertIsInstance(spec, CompositeSubPoolSpec)
        self.assertEqual(tuple(p.name for p in spec.parts), (KV_PART,))

        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=192,
                window_tokens=192,
                max_running_requests=4,
                context_len=192,
                req_to_token_row_width=192,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cpu",
                start_layer=0,
                end_layer=2,
                enable_memory_saver=False,
                need_sort=False,
            ),
        )
        pool = storage.allocator.get_kvcache()
        kv_buf = pool.get_key_buffer(0)
        self.assertGreaterEqual(kv_buf.shape[0], 4)
        self.assertEqual(tuple(kv_buf.shape[1:]), (64, 1, 576))
        self.assertEqual(tuple(kv_buf.stride()), (36864, 576, 576, 1))

        row_stride, page_kwargs = _row_addressing(kv_buf, 1)
        self.assertEqual(row_stride, 576)
        self.assertEqual(page_kwargs, {"PAGE_SIZE": 1, "PAGE_STRIDE": 0})

        locs = torch.tensor([1, 64, 129, 255], dtype=torch.int32)
        nope_in = torch.arange(4 * 512, dtype=torch.bfloat16).view(4, 1, 512)
        rope_in = torch.arange(4 * 64, dtype=torch.bfloat16).view(4, 1, 64)
        set_mla_kv_buffer_naive(
            kv_buf,
            locs,
            nope_in,
            rope_in,
            reserved_skip_index=0,
            dcp_world_size=1,
            dcp_rank=0,
        )
        nope_out = torch.empty_like(nope_in)
        rope_out = torch.empty_like(rope_in)
        get_mla_kv_buffer_naive(kv_buf, locs, nope_out, rope_out)
        torch.testing.assert_close(nope_out, nope_in)
        torch.testing.assert_close(rope_out, rope_in)

        captured_jit = {}

        class _FakeModule:
            def set_mla_kv_buffer(self, buf, loc, sn, sr, nw, skip, ps, rs):
                captured_jit["buf_shape"] = tuple(buf.shape)
                captured_jit["buf_stride"] = tuple(buf.stride())
                captured_jit["buf_offset"] = buf.storage_offset()
                captured_jit["page_size"] = ps
                captured_jit["row_stride"] = rs

        with (
            patch(
                "sglang.kernels.ops.kvcache.set_mla_kv_buffer.set_mla_kv_buffer_module",
                return_value=_FakeModule(),
            ),
            patch(
                "sglang.kernels.ops.kvcache.set_mla_kv_buffer.is_arch_support_pdl",
                return_value=False,
            ),
        ):
            set_mla_kv_buffer(kv_buf, locs, nope_in, rope_in)
        self.assertEqual(captured_jit["buf_shape"], (kv_buf.shape[0] * 64, 576))
        self.assertEqual(captured_jit["buf_stride"], (576, 1))
        self.assertEqual(captured_jit["buf_offset"], kv_buf.storage_offset())
        self.assertEqual(captured_jit["page_size"], 1)
        self.assertEqual(captured_jit["row_stride"], 0)


if __name__ == "__main__":
    unittest.main()
