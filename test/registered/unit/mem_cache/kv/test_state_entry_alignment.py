"""State consumers keep aligned temporal rows as entry payloads compose."""

import dataclasses
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    StateGeometry,
    StateReplay,
    TensorPartDecl,
    kv_layer_decls,
    with_state_replay,
)
from sglang.srt.mem_cache.kv.layout.parts import (
    ADDRESS_GRANULE_BYTES,
    TensorEntryLayout,
)
from sglang.srt.mem_cache.kv.layout.request import RequestSubPoolSpec
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec, StateView
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import FusedDraftPlacement
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import arena_of, setup_allocator_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def replay_plan(dtype=torch.float32):
    geometry = with_state_replay(
        StateGeometry(
            conv_state_shapes=((3, 3072),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(8, 128, 128),
            temporal_dtype=dtype,
        ),
        StateReplay(
            decode=True, speculative=False, is_kda=True, cache_len=16, key_heads=8
        ),
        layer_ids=(1, 2),
        speculative_num_draft_tokens=None,
    )
    return plan_kv_storage(
        kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=MHAGeometry(
                head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
            ),
            state_layer_ids=(1, 2),
            state_geometry=geometry,
            checkpoint_interval=64,
        ),
        page_size=1,
    )


class TestStateEntryAlignment(CustomTestCase):
    def setUp(self):
        setup_allocator_context()
        self.addCleanup(reset_context)

    def assert_temporal_alignment(self, temporal):
        alignment = max(32, 16 * temporal.element_size())
        self.assertEqual(temporal.data_ptr() % alignment, 0)
        self.assertEqual(temporal.stride(0) * temporal.element_size() % alignment, 0)
        self.assertEqual(temporal.stride(1) * temporal.element_size() % alignment, 0)

    def test_replay_pitch_is_the_sized_state_pitch(self):
        setup_allocator_context()
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                plan = replay_plan(dtype)
                spec = plan.sub_pool("mamba").spec
                sized = size_plan(
                    plan,
                    KVSizingInputs(
                        full_tokens=32,
                        state_slots=8,
                        max_running_requests=1,
                        context_len=16,
                        req_to_token_row_width=16,
                        alignment=1,
                    ),
                )
                expected = (
                    32 * plan.owner().layout.entry_bytes
                    + 8 * spec.entry_bytes()
                    + plan.sink_bytes()
                )
                self.assertEqual(sized.total_bytes, expected)
                arena = arena_of(
                    plan.owner_first(),
                    total_bytes=sized.total_bytes,
                    device="cpu",
                    enable_memory_saver=False,
                )
                parts = spec.part_views(arena)
                temporal = parts["temporal"]
                self.assert_temporal_alignment(temporal)
                self.assertEqual(
                    temporal.stride(1) * temporal.element_size(), spec.entry_bytes()
                )
                self.assertTrue(
                    all(stride % 16 == 0 for stride in temporal[1].stride()[:-1])
                )
                if dtype == torch.float32:
                    self.assertEqual(spec.entry_bytes(), 1_478_720)
                for slot in (1, 2):
                    temporal[:, slot].fill_(slot)
                    parts["replayssm_write_pos"][slot] = slot + 10
                self.assertTrue(torch.all(temporal[:, 1] == 1))
                self.assertTrue(torch.all(temporal[:, 2] == 2))
                self.assertEqual(parts["replayssm_write_pos"][1].item(), 11)

    def test_odd_layer_rows_and_fused_draft_keep_independent_alignment(self):
        for target_dtype, draft_dtype in (
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.bfloat16),
        ):
            with self.subTest(target=target_dtype, draft=draft_dtype):
                placement = FusedDraftPlacement.from_counts(
                    counts={"mamba": [3]},
                    geometries={
                        "mamba": StateGeometry(
                            conv_state_shapes=((1, 3),),
                            conv_dtype=torch.bfloat16,
                            temporal_state_shape=(3,),
                            temporal_dtype=draft_dtype,
                        )
                    },
                )
                spec = MambaSubPoolSpec(
                    name="mamba",
                    layer_num=3,
                    grow_direction="up",
                    conv_state_shapes=((1, 1),),
                    conv_dtype=torch.bfloat16,
                    temporal_state_shape=(3,),
                    temporal_dtype=target_dtype,
                    extra_parts=(
                        TensorPartDecl(name="cursor", shape=(), dtype=torch.int32),
                    ),
                    draft=placement.parts["mamba"],
                )
                full = replay_plan().owner()
                arena = arena_of(
                    [full, spec],
                    total_bytes=8 * spec.entry_bytes() + 8 * full.layout.entry_bytes,
                    device="cpu",
                    enable_memory_saver=False,
                    fused_draft=placement,
                )
                target_conv, target = spec.views(arena)
                draft_conv, drafted = spec.draft_views(arena)
                for temporal in (target, drafted):
                    self.assert_temporal_alignment(temporal)
                parts = spec.part_views(arena)
                target[:, 2].fill_(3)
                drafted[:, 2].fill_(7)
                parts["cursor"][2] = 11
                target_conv[0][:, 2].fill_(13)
                draft_conv[0][:, 2].fill_(17)
                state = StateView(arena=arena, spec=spec, mamba_layer_ids=[1, 2, 3])
                state.copy_from(torch.tensor([2]), torch.tensor([3]))
                for tensor, value in (
                    (target, 3),
                    (drafted, 7),
                    (target_conv[0], 13),
                    (draft_conv[0], 17),
                ):
                    self.assertTrue(torch.all(tensor[:, 3] == value))
                self.assertEqual(parts["cursor"][3].item(), 11)

    def test_zero_temporal_and_generic_entries_keep_dtype_alignment(self):
        generic = TensorEntryLayout(
            (
                TensorPartDecl(name="value", shape=(1,), dtype=torch.bfloat16),
                TensorPartDecl(name="cursor", shape=(), dtype=torch.int32),
            )
        )
        self.assertEqual(generic.entry_bytes, 8)
        spec = MambaSubPoolSpec(
            name="mamba",
            layer_num=2,
            grow_direction="up",
            conv_state_shapes=((3, 3),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(0, 0, 0),
            temporal_dtype=torch.float32,
        )
        self.assertEqual(spec.entry_bytes(), 36)

    def test_embedding_cannot_weaken_declared_alignment(self):
        layout = TensorEntryLayout(
            (
                TensorPartDecl(
                    name="value", shape=(3,), dtype=torch.float32, layer_ids=(0, 1)
                ),
            ),
            row_alignments={"value": 64},
        )
        raw = torch.empty(1024, dtype=torch.uint8)
        for kwargs in ({"entry_bytes": 132}, {"offset_bytes": 4}):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, "row alignment"),
            ):
                layout.views(raw, 2, **kwargs)
        with self.assertRaisesRegex(ValueError, "row alignment"):
            layout.views(raw[4:], 2)
        raw.zero_()
        aligned = layout.views(raw[64:], 2)["value"]
        aligned.fill_(5)
        self.assertEqual(aligned.data_ptr(), raw.data_ptr() + 64)
        self.assertTrue(torch.all(raw[:64] == 0))

    def test_pitch_multiple_is_not_a_base_alignment(self):
        # A 1.5 MiB fp32 state step: a multiple of 32 bytes, not a power of two.
        state = (24, 128, 128)
        step_bytes = 4 * 24 * 128 * 128
        parts = (
            TensorPartDecl(
                name="ssm", shape=(4, *state), dtype=torch.float32, layer_ids=(0, 1, 2)
            ),
            TensorPartDecl(
                name="conv", shape=(4, 8, 3), dtype=torch.bfloat16, layer_ids=(0, 1, 2)
            ),
            TensorPartDecl(name="cursor", shape=(), dtype=torch.int32),
        )
        spec = RequestSubPoolSpec(
            name="request",
            layer_num=3,
            grow_direction="float",
            parts=parts,
            pitch_multiple=step_bytes,
        )
        self.assertEqual(spec.entry_bytes() % step_bytes, 0)
        self.assertEqual(spec.entry_bytes() % 32, 0)
        unpadded = TensorEntryLayout(parts)
        self.assertNotEqual(unpadded.entry_bytes % step_bytes, 0)

        layout = spec.entry_layout()
        units = 3
        raw = torch.empty(256 + units * spec.entry_bytes(), dtype=torch.uint8)
        # The base is 256-byte aligned, far below the step.
        base = raw[(-raw.data_ptr()) % 256 :]
        self.assertNotEqual(base.data_ptr() % step_bytes, 0)
        ssm = layout.views(base, units, entry_bytes=spec.entry_bytes())["ssm"]
        state_numel = 24 * 128 * 128
        for layer in range(3):
            self.assertEqual(ssm[layer].stride(0) % state_numel, 0)
            self.assertEqual(ssm[layer].stride()[1:], (state_numel, 128 * 128, 128, 1))
        with self.assertRaisesRegex(ValueError, "multiple of its pitch"):
            layout.views(base, units - 1, entry_bytes=spec.entry_bytes() + 32)

    def test_address_granule_aligns_every_temporal_and_scratch_row(self):
        granule = ADDRESS_GRANULE_BYTES

        def on_granule(view, base):
            # Granules count from the storage's first byte, not from address 0.
            self.assertEqual(view.untyped_storage().data_ptr(), base.data_ptr())
            offset = view.storage_offset() * view.element_size()
            self.assertEqual(offset % granule, 0)
            for stride in view.stride()[:2]:
                self.assertEqual(stride * view.element_size() % granule, 0)

        def backing(entry_bytes, rows):
            # A storage that starts 64 bytes past a granule boundary: physically
            # aligned for every consumer, but not to the granule.
            n = rows * entry_bytes
            host = np.zeros(n + 2 * granule, dtype=np.uint8)
            start = (64 - host.ctypes.data) % granule
            raw = torch.from_numpy(host[start : start + n])
            self.assertEqual(raw.data_ptr() % granule, 64)
            self.assertEqual(raw.storage_offset(), 0)
            return SimpleNamespace(raw=raw, extent_entries=lambda name: rows)

        for target_dtype, draft_dtype in (
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.bfloat16),
        ):
            draft = FusedDraftPlacement.from_counts(
                counts={"mamba": [3]},
                geometries={
                    "mamba": StateGeometry(
                        conv_state_shapes=((1, 3),),
                        conv_dtype=torch.bfloat16,
                        temporal_state_shape=(3,),
                        temporal_dtype=draft_dtype,
                    )
                },
            ).parts["mamba"]
            common = dict(
                name="mamba",
                layer_num=3,
                grow_direction="up",
                conv_state_shapes=((1, 1),),
                conv_dtype=torch.bfloat16,
                temporal_state_shape=(3,),
                temporal_dtype=target_dtype,
            )
            cursor = TensorPartDecl(name="cursor", shape=(), dtype=torch.int32)
            for kind, spec in (
                ("plain", MambaSubPoolSpec(**common, address_granule=granule)),
                (
                    "extra part",
                    MambaSubPoolSpec(
                        **common, extra_parts=(cursor,), address_granule=granule
                    ),
                ),
                (
                    "fused draft",
                    MambaSubPoolSpec(
                        **common,
                        extra_parts=(cursor,),
                        draft=draft,
                        address_granule=granule,
                    ),
                ),
            ):
                with self.subTest(kind=kind, target=target_dtype, draft=draft_dtype):
                    # Off by default: the knob alone moves rows to the granule.
                    unaligned = MambaSubPoolSpec(
                        **{
                            **common,
                            "extra_parts": spec.extra_parts,
                            "draft": spec.draft,
                        }
                    )
                    self.assertLess(unaligned.entry_bytes(), granule)
                    self.assertEqual(spec.entry_bytes() % granule, 0)
                    arena = backing(spec.entry_bytes(), 4)
                    _, target = spec.views(arena)
                    on_granule(target, arena.raw)
                    if spec.draft is not None:
                        _, drafted = spec.draft_views(arena)
                        on_granule(drafted, arena.raw)
                        self.assertGreater(drafted.data_ptr(), target.data_ptr())
                    target[:, 2].fill_(3)
                    self.assertTrue(torch.all(target[:, 2] == 3))
                    self.assertTrue(torch.all(target[:, 1] == 0))
                    if spec.extra_parts:
                        parts = spec.part_views(arena)
                        parts["cursor"][2] = 11
                        self.assertEqual(parts["cursor"][2].item(), 11)
                        self.assertTrue(torch.all(target[:, 2] == 3))

        # A request entry's per-step scratch rows, beside unaligned parts.
        state = (4, 16, 16)  # one float32 state is one granule
        spec = RequestSubPoolSpec(
            name="request",
            layer_num=2,
            grow_direction="float",
            parts=(
                TensorPartDecl(
                    name="cursor", shape=(), dtype=torch.int32, layer_ids=(0, 1)
                ),
                TensorPartDecl(
                    name="ssm", shape=(4, *state), dtype=torch.float32, layer_ids=(0, 1)
                ),
            ),
            row_alignments=(("ssm", 32),),
            offset_alignments=(("ssm", granule),),
        )
        self.assertEqual(spec.entry_bytes() % granule, 0)
        arena = backing(spec.entry_bytes(), 3)
        ssm = spec.part_views(arena)["ssm"]
        for layer in range(2):
            on_granule(ssm[layer], arena.raw)
        self.assertEqual(ssm.stride(0) * ssm.element_size() % granule, 0)
        # A backing whose address breaks a physical row alignment is refused.
        misaligned = SimpleNamespace(raw=arena.raw[16:], extent_entries=lambda name: 1)
        with self.assertRaisesRegex(ValueError, "row alignment"):
            spec.part_views(misaligned)

    def test_a_draft_state_block_from_its_part_keeps_the_granule_whole(self):
        """Under speculative decoding a state slot's temporal rows sit on the
        address granule, a fused draft's block included (#57182,
        `tri_spec_p16_draft_state`): the block derived from the draft's
        state part puts each lane's temporal row on the granule, and the
        bytes a state checkpoint takes of the draft are that whole block,
        not the size it would have unaligned."""
        granule = ADDRESS_GRANULE_BYTES
        state = StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"mamba": [1, 1]}, geometries={"mamba": state}
        )
        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
                ),
                state_layer_ids=(1, 2),
                state_geometry=state,
                checkpoint_interval=64,
            ),
            page_size=16,
            fused_draft=placement,
            speculative_num_draft_tokens=3,
        )
        spec = plan.sub_pool("mamba").spec
        self.assertIs(spec.draft, placement.parts["mamba"])
        begin, end = spec.draft_block()
        unaligned = dataclasses.replace(spec, address_granule=1)
        self.assertEqual(begin % granule, 0)
        self.assertGreater(end - begin, granule)
        self.assertLess(
            unaligned.draft_block()[1] - unaligned.draft_block()[0], end - begin
        )
        arena = arena_of(
            [plan.owner(), plan.sub_pool("mamba")],
            total_bytes=4 * spec.entry_bytes() + 64 * plan.owner().layout.entry_bytes,
            device="cpu",
            page_size=16,
            fused_draft=placement,
        )
        raw = arena.raw
        _, temporal = spec.draft_views(arena)
        for lane in range(2):
            row = temporal[lane, 1]
            offset = row.data_ptr() - raw.data_ptr() - spec.entry_bytes()
            self.assertEqual(offset % granule, 0)
            self.assertTrue(begin <= offset and offset + row.nbytes <= end)
        view = StateView(arena=arena, spec=spec, mamba_layer_ids=[1, 2])
        info = view.get_device_pool_infos()[0].buffer_info
        block = info.extra_checkpoint_buffers[-1]
        self.assertEqual(block.data_ptr() - raw.data_ptr(), begin)
        self.assertEqual(tuple(block.shape[1:]), (end - begin,))


if __name__ == "__main__":
    unittest.main()
