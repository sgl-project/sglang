# SPDX-License-Identifier: Apache-2.0
"""Resharding cached weights between TP and TP x EP layouts.

What matters is numerical: after a reshard, every target fragment must equal
the shard that layout is defined to hold, taken independently from the full
tensor. A plan that moves the right *number* of bytes to the wrong offsets
passes a byte count and fails that comparison, which is why every test here
ends in an exact tensor equality rather than a size assertion.

Values are small integers in bfloat16 and float32, so equality is exact and a
difference means a misplaced region rather than rounding.

Needs Mooncake's reshard planner (``mooncake.reshard.weight``), which is an
optional dependency; these skip without it.
"""

import unittest

import torch

from sglang.srt.weight_cache.reshard import (
    ReshardError,
    TensorSpec,
    allocate_target_fragments,
    build_placement,
    execute_reshard,
    fragment_key,
    fragments_by_rank,
    plan_reshard,
    require_reshard_planner,
    shard_reference,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

try:
    require_reshard_planner()
    _PLANNER_REASON = None
except Exception as exc:  # noqa: BLE001
    _PLANNER_REASON = str(exc)

requires_planner = unittest.skipIf(
    _PLANNER_REASON is not None,
    f"Mooncake reshard planner unavailable: {_PLANNER_REASON}",
)

CPU = torch.device("cpu")
RESOURCE = "test/dense-bf16"


def _full(spec: TensorSpec) -> torch.Tensor:
    """A deterministic full tensor whose every element is distinguishable.

    Element i is i % 101, so two different rows cannot be confused and a
    swapped or shifted region shows up immediately.
    """
    count = 1
    for extent in spec.global_shape:
        count *= extent
    flat = torch.arange(count, dtype=torch.float32) % 101
    return flat.reshape(spec.global_shape).to(spec.dtype)


def _source_fragments(specs, fulls, tp_size):
    return {
        (spec.name, rank): shard_reference(
            spec, fulls[spec.name], rank=rank, tp_size=tp_size
        )
        for spec in specs
        for rank in range(tp_size)
    }


@requires_planner
class TestDenseTpReshard(CustomTestCase):
    """The smallest complete case first: dense, BF16, no layout conversion."""

    def _reshard(self, specs, source_tp, target_tp):
        fulls = {spec.name: _full(spec) for spec in specs}
        sources = _source_fragments(specs, fulls, source_tp)
        plan = plan_reshard(
            specs=specs,
            source_tp=source_tp,
            target_tp=target_tp,
            resource_id=RESOURCE,
        )
        targets = allocate_target_fragments(specs, tp_size=target_tp, device=CPU)
        # Fill with a value the data cannot contain, so an untouched byte is
        # not mistaken for a correctly transferred one.
        for tensor in targets.values():
            tensor.fill_(-1)
        summary = execute_reshard(
            plan,
            source_of=fragments_by_rank(plan.source, sources),
            target_of=fragments_by_rank(plan.target, targets),
        )
        return plan, targets, fulls, summary

    def _assert_targets_match(self, specs, targets, fulls, target_tp):
        for spec in specs:
            for rank in range(target_tp):
                expected = shard_reference(
                    spec, fulls[spec.name], rank=rank, tp_size=target_tp
                )
                got = targets[(spec.name, rank)]
                with self.subTest(tensor=spec.name, rank=rank):
                    self.assertEqual(tuple(got.shape), tuple(expected.shape))
                    self.assertTrue(
                        torch.equal(got, expected),
                        f"{spec.name} rank {rank} does not match its shard",
                    )

    def test_tp2_to_tp4_reconstructs_every_target_shard(self):
        specs = [TensorSpec("mlp.gate_proj.weight", (1024, 512), torch.bfloat16, 0)]
        plan, targets, fulls, summary = self._reshard(specs, 2, 4)
        self._assert_targets_match(specs, targets, fulls, 4)
        # The whole tensor had to move, once.
        self.assertEqual(summary["bytes"], 1024 * 512 * 2)
        self.assertEqual(len(plan.operations), 4)

    def test_tp4_to_tp2_reconstructs_every_target_shard(self):
        specs = [TensorSpec("mlp.up_proj.weight", (1024, 256), torch.bfloat16, 0)]
        _, targets, fulls, summary = self._reshard(specs, 4, 2)
        self._assert_targets_match(specs, targets, fulls, 2)
        self.assertEqual(summary["bytes"], 1024 * 256 * 2)

    def test_tp2_to_tp8_and_back_round_trips(self):
        """Fanning out and back in must return the original shards."""
        specs = [TensorSpec("w", (512, 128), torch.bfloat16, 0)]
        fulls = {"w": _full(specs[0])}
        wide = allocate_target_fragments(specs, tp_size=8, device=CPU)
        out = plan_reshard(specs=specs, source_tp=2, target_tp=8, resource_id=RESOURCE)
        execute_reshard(
            out,
            source_of=fragments_by_rank(out.source, _source_fragments(specs, fulls, 2)),
            target_of=fragments_by_rank(out.target, wide),
        )
        back = allocate_target_fragments(specs, tp_size=2, device=CPU)
        home = plan_reshard(specs=specs, source_tp=8, target_tp=2, resource_id=RESOURCE)
        execute_reshard(
            home,
            source_of=fragments_by_rank(home.source, wide),
            target_of=fragments_by_rank(home.target, back),
        )
        for rank in range(2):
            expected = shard_reference(specs[0], fulls["w"], rank=rank, tp_size=2)
            self.assertTrue(torch.equal(back[("w", rank)], expected))

    def test_an_uneven_split_places_the_remainder_rows(self):
        """1000 rows over TP=3 is 334/333/333, so no target shard is a clean
        multiple of a source shard and the regions have to straddle."""
        specs = [TensorSpec("w", (1000, 64), torch.bfloat16, 0)]
        _, targets, fulls, summary = self._reshard(specs, 2, 3)
        self._assert_targets_match(specs, targets, fulls, 3)
        self.assertEqual(summary["bytes"], 1000 * 64 * 2)
        self.assertEqual(tuple(targets[("w", 0)].shape), (334, 64))
        self.assertEqual(tuple(targets[("w", 2)].shape), (333, 64))

    def test_a_column_parallel_tensor_reshards_on_its_own_dimension(self):
        """Splitting dim 1 makes every row contribute a strided run, so this is
        the case where a contiguous-copy shortcut would be wrong."""
        specs = [TensorSpec("attn.o_proj.weight", (256, 512), torch.bfloat16, 1)]
        plan, targets, fulls, summary = self._reshard(specs, 2, 4)
        self._assert_targets_match(specs, targets, fulls, 4)
        self.assertEqual(summary["bytes"], 256 * 512 * 2)
        self.assertEqual(tuple(targets[("attn.o_proj.weight", 0)].shape), (256, 128))
        # Every row contributes its own run, so a column split cannot be one
        # contiguous copy per region the way a row split is.
        self.assertGreater(summary["segments"], len(plan.operations))

    def test_a_replicated_tensor_is_copied_to_every_target_rank(self):
        specs = [TensorSpec("input_layernorm.weight", (512,), torch.bfloat16, None)]
        _, targets, fulls, _summary = self._reshard(specs, 2, 4)
        self._assert_targets_match(specs, targets, fulls, 4)
        for rank in range(4):
            self.assertTrue(
                torch.equal(
                    targets[("input_layernorm.weight", rank)],
                    fulls["input_layernorm.weight"],
                )
            )

    def test_several_tensors_reshard_together(self):
        specs = [
            TensorSpec("mlp.gate_proj.weight", (512, 128), torch.bfloat16, 0),
            TensorSpec("attn.o_proj.weight", (128, 512), torch.bfloat16, 1),
            TensorSpec("input_layernorm.weight", (128,), torch.bfloat16, None),
            TensorSpec("lm_head.weight", (300, 64), torch.float32, 0),
        ]
        _, targets, fulls, summary = self._reshard(specs, 2, 4)
        self._assert_targets_match(specs, targets, fulls, 4)
        # A replicated tensor goes to every target rank, so it accounts for
        # tp_size copies of itself rather than one.
        expected_bytes = 0
        for spec in specs:
            count = 1
            for extent in spec.global_shape:
                count *= extent
            whole = count * torch.empty(0, dtype=spec.dtype).element_size()
            expected_bytes += whole * (4 if spec.shard_dim is None else 1)
        self.assertEqual(summary["bytes"], expected_bytes)

    def test_the_same_degree_is_a_no_op_that_still_copies_correctly(self):
        specs = [TensorSpec("w", (256, 64), torch.bfloat16, 0)]
        _, targets, fulls, summary = self._reshard(specs, 4, 4)
        self._assert_targets_match(specs, targets, fulls, 4)
        self.assertEqual(summary["bytes"], 256 * 64 * 2)


@requires_planner
class TestReshardRefusals(CustomTestCase):
    """What must be refused rather than resharded into wrong weights."""

    def _plan(self, specs, source_tp=2, target_tp=4):
        return plan_reshard(
            specs=specs,
            source_tp=source_tp,
            target_tp=target_tp,
            resource_id=RESOURCE,
        )

    def test_a_dtype_change_is_refused(self):
        """Resharding moves bytes; converting dtype is a different operation
        and doing it implicitly would silently change the weights."""
        spec = TensorSpec("w", (256, 64), torch.bfloat16, 0)
        plan = self._plan([spec])
        sources = _source_fragments([spec], {"w": _full(spec)}, 2)
        # float16 is the same width as bfloat16, so the fragment size check
        # cannot catch this and the dtype check is the only thing that can.
        targets = {
            key: value.to(torch.float16)
            for key, value in allocate_target_fragments(
                [spec], tp_size=4, device=CPU
            ).items()
        }
        with self.assertRaisesRegex(ReshardError, "does not convert dtypes"):
            execute_reshard(
                plan,
                source_of=fragments_by_rank(plan.source, sources),
                target_of=fragments_by_rank(plan.target, targets),
            )

    def test_a_missing_source_fragment_is_named(self):
        spec = TensorSpec("w", (256, 64), torch.bfloat16, 0)
        plan = self._plan([spec])
        targets = allocate_target_fragments([spec], tp_size=4, device=CPU)
        with self.assertRaisesRegex(ReshardError, "no tensor was given"):
            execute_reshard(
                plan,
                source_of=fragments_by_rank(plan.source, {}),
                target_of=fragments_by_rank(plan.target, targets),
            )

    def test_a_fragment_of_the_wrong_size_is_refused(self):
        spec = TensorSpec("w", (256, 64), torch.bfloat16, 0)
        plan = self._plan([spec])
        sources = _source_fragments([spec], {"w": _full(spec)}, 2)
        sources[("w", 0)] = torch.zeros(8, dtype=torch.bfloat16)
        targets = allocate_target_fragments([spec], tp_size=4, device=CPU)
        with self.assertRaisesRegex(ReshardError, "bytes where the placement says"):
            execute_reshard(
                plan,
                source_of=fragments_by_rank(plan.source, sources),
                target_of=fragments_by_rank(plan.target, targets),
            )

    def test_a_non_contiguous_fragment_is_refused(self):
        """The planner's offsets describe a contiguous fragment, so a strided
        one would send every region to the wrong place."""
        spec = TensorSpec("w", (256, 64), torch.bfloat16, 0)
        plan = self._plan([spec])
        sources = _source_fragments([spec], {"w": _full(spec)}, 2)
        targets = allocate_target_fragments([spec], tp_size=4, device=CPU)
        # Right dtype and right byte count, wrong layout: 64x64 taken out of a
        # 64x128 buffer is 8192 bytes like the target shard, but strided.
        strided = torch.zeros(64, 128, dtype=torch.bfloat16)[:, :64]
        self.assertFalse(strided.is_contiguous())
        self.assertEqual(strided.numel() * strided.element_size(), 64 * 64 * 2)
        targets[("w", 0)] = strided
        with self.assertRaisesRegex(ReshardError, "not contiguous"):
            execute_reshard(
                plan,
                source_of=fragments_by_rank(plan.source, sources),
                target_of=fragments_by_rank(plan.target, targets),
            )

    def test_a_spec_with_a_shard_dim_outside_its_shape_is_refused(self):
        with self.assertRaisesRegex(ReshardError, "outside a 2-dimensional"):
            TensorSpec("w", (16, 16), torch.bfloat16, 5)

    def test_an_empty_shape_is_refused(self):
        with self.assertRaisesRegex(ReshardError, "is empty"):
            TensorSpec("w", (), torch.bfloat16, None)

    def test_a_zero_tp_degree_is_refused(self):
        with self.assertRaisesRegex(ReshardError, "tp_size must be positive"):
            build_placement(
                specs=[TensorSpec("w", (8, 8), torch.bfloat16, 0)],
                tp_size=0,
                resource_id=RESOURCE,
                revision="",
                placement_set_id="x",
            )


@requires_planner
class TestPlanShape(CustomTestCase):
    def test_the_plan_reports_the_bytes_it_will_move(self):
        spec = TensorSpec("w", (512, 128), torch.bfloat16, 0)
        plan = plan_reshard(
            specs=[spec], source_tp=2, target_tp=4, resource_id=RESOURCE
        )
        self.assertEqual(plan.total_bytes(), 512 * 128 * 2)
        self.assertIn("TP2 -> TP4", plan.describe())

    def test_a_target_placement_differs_from_its_source(self):
        spec = TensorSpec("w", (512, 128), torch.bfloat16, 0)
        plan = plan_reshard(
            specs=[spec], source_tp=2, target_tp=4, resource_id=RESOURCE
        )
        self.assertNotEqual(
            plan.source.topology.topology_id, plan.target.topology.topology_id
        )
        self.assertEqual(plan.source.topology.tp_size, 2)
        self.assertEqual(plan.target.topology.tp_size, 4)


@requires_planner
class TestExpertParallelReshard(CustomTestCase):
    """Expert-parallel resharding, where a tensor's leading dimension is experts.

    The interesting cases are the ones where both axes move at once: an expert
    that stays on the same EP rank can still have its rows redistributed across
    a different TP degree, and an expert that moves EP rank carries whatever TP
    split it had. Regions then straddle both dimensions, so a plan that treats
    the expert dimension as ordinary rows produces shards of the right size
    holding the wrong experts -- which the equality below catches and a byte
    count does not.
    """

    def _reshard(self, specs, *, source, target):
        """Reshard between two ``(tp, ep)`` degrees, returning what it produced."""
        source_tp, source_ep = source
        target_tp, target_ep = target
        fulls = {spec.name: _full(spec) for spec in specs}
        sources = {
            fragment_key(
                spec.name, tp_rank=tp_rank, ep_rank=ep_rank, ep_size=source_ep
            ): shard_reference(
                spec,
                fulls[spec.name],
                rank=tp_rank,
                tp_size=source_tp,
                ep_rank=ep_rank,
                ep_size=source_ep,
            )
            for spec in specs
            for ep_rank in range(source_ep)
            for tp_rank in range(source_tp)
        }
        plan = plan_reshard(
            specs=specs,
            source_tp=source_tp,
            target_tp=target_tp,
            source_ep=source_ep,
            target_ep=target_ep,
            resource_id=RESOURCE,
        )
        targets = allocate_target_fragments(
            specs, tp_size=target_tp, ep_size=target_ep, device=CPU
        )
        for tensor in targets.values():
            tensor.fill_(-1)
        summary = execute_reshard(
            plan,
            source_of=fragments_by_rank(plan.source, sources),
            target_of=fragments_by_rank(plan.target, targets),
        )
        return plan, targets, fulls, summary

    def _assert_targets_match(self, specs, targets, fulls, *, target):
        target_tp, target_ep = target
        for spec in specs:
            for ep_rank in range(target_ep):
                for tp_rank in range(target_tp):
                    expected = shard_reference(
                        spec,
                        fulls[spec.name],
                        rank=tp_rank,
                        tp_size=target_tp,
                        ep_rank=ep_rank,
                        ep_size=target_ep,
                    )
                    key = fragment_key(
                        spec.name,
                        tp_rank=tp_rank,
                        ep_rank=ep_rank,
                        ep_size=target_ep,
                    )
                    got = targets[key]
                    with self.subTest(fragment=key):
                        self.assertEqual(tuple(got.shape), tuple(expected.shape))
                        self.assertTrue(
                            torch.equal(got, expected),
                            f"{key} is not the shard that layout holds",
                        )

    def test_ep2_to_ep4_redistributes_the_experts(self):
        specs = [TensorSpec("experts.w13", (8, 64, 16), torch.bfloat16, 1, 0)]
        _, targets, fulls, summary = self._reshard(specs, source=(1, 2), target=(1, 4))
        self._assert_targets_match(specs, targets, fulls, target=(1, 4))
        self.assertEqual(summary["bytes"], 8 * 64 * 16 * 2)
        self.assertEqual(tuple(targets[("experts.w13", 0, 0)].shape), (2, 64, 16))

    def test_ep4_to_ep2_with_tp_growing_moves_both_axes(self):
        """The hard case: experts merge while their rows split."""
        specs = [TensorSpec("experts.w2", (8, 64, 16), torch.bfloat16, 1, 0)]
        plan, targets, fulls, summary = self._reshard(
            specs, source=(1, 4), target=(2, 2)
        )
        self._assert_targets_match(specs, targets, fulls, target=(2, 2))
        self.assertEqual(summary["bytes"], 8 * 64 * 16 * 2)
        self.assertEqual(tuple(targets[("experts.w2", 0, 0)].shape), (4, 32, 16))
        self.assertIn("TP1xEP4 -> TP2xEP2", plan.describe())

    def test_ep_collapsing_to_one_group_keys_targets_by_tp_alone(self):
        """EP=1 is a real target, and its keys lose the rank it no longer has."""
        specs = [TensorSpec("experts.w13", (8, 64, 16), torch.bfloat16, 1, 0)]
        _, targets, fulls, _summary = self._reshard(specs, source=(2, 2), target=(4, 1))
        self._assert_targets_match(specs, targets, fulls, target=(4, 1))
        self.assertEqual(set(targets), {("experts.w13", rank) for rank in range(4)})
        self.assertEqual(tuple(targets[("experts.w13", 0)].shape), (8, 16, 16))

    def test_an_uneven_expert_split_places_the_remainder_experts(self):
        """6 experts over EP=4 is 2/2/1/1, so no target group is a clean
        multiple of a source group and the expert ranges have to straddle."""
        specs = [TensorSpec("experts.w2", (6, 32, 8), torch.bfloat16, 1, 0)]
        _, targets, fulls, summary = self._reshard(specs, source=(1, 4), target=(2, 2))
        self._assert_targets_match(specs, targets, fulls, target=(2, 2))
        self.assertEqual(summary["bytes"], 6 * 32 * 8 * 2)

    def test_an_expert_count_that_divides_no_degree_still_reshards(self):
        """7 experts: 4/3 at EP=2 and 3/2/2 at EP=3, sharing no boundary."""
        specs = [TensorSpec("experts.w13", (7, 32, 8), torch.bfloat16, 1, 0)]
        _, targets, fulls, summary = self._reshard(specs, source=(1, 2), target=(1, 3))
        self._assert_targets_match(specs, targets, fulls, target=(1, 3))
        self.assertEqual(summary["bytes"], 7 * 32 * 8 * 2)
        self.assertEqual(tuple(targets[("experts.w13", 0, 0)].shape), (3, 32, 8))
        self.assertEqual(tuple(targets[("experts.w13", 2, 0)].shape), (2, 32, 8))

    def test_a_dense_tensor_rides_along_replicated_across_ep_groups(self):
        """An MoE checkpoint is not only experts. A tensor with no expert
        dimension is replicated across EP groups, so every group gets its own
        TP shard of it -- and the byte count has to account for the copies."""
        experts = TensorSpec("experts.w13", (4, 32, 8), torch.bfloat16, 1, 0)
        dense = TensorSpec("mlp.gate_proj.weight", (64, 16), torch.bfloat16, 0)
        specs = [experts, dense]
        _, targets, fulls, summary = self._reshard(specs, source=(2, 2), target=(2, 2))
        self._assert_targets_match(specs, targets, fulls, target=(2, 2))
        self.assertEqual(
            summary["bytes"],
            4 * 32 * 8 * 2 + 64 * 16 * 2 * 2,
            "the dense tensor moves once per EP group",
        )

    def test_an_expert_tensor_not_split_by_tp_reshards_on_the_expert_axis(self):
        """A per-expert vector -- a bias or a router scale -- is split by EP and
        replicated across TP, so EP is the only axis that moves it."""
        specs = [TensorSpec("experts.w13_bias", (8, 32), torch.bfloat16, None, 0)]
        _, targets, fulls, summary = self._reshard(specs, source=(1, 2), target=(2, 4))
        self._assert_targets_match(specs, targets, fulls, target=(2, 4))
        # Replicated across TP, so each expert group's slice moves per TP rank.
        self.assertEqual(summary["bytes"], 8 * 32 * 2 * 2)
        self.assertEqual(tuple(targets[("experts.w13_bias", 0, 0)].shape), (2, 32))

    def test_experts_and_dense_tensors_reshard_together_across_a_grid_change(self):
        """The realistic plan: both kinds of tensor, both degrees changing."""
        specs = [
            TensorSpec("experts.w13", (8, 32, 8), torch.bfloat16, 1, 0),
            TensorSpec("experts.w2", (8, 8, 32), torch.bfloat16, 2, 0),
            TensorSpec("mlp.gate_proj.weight", (64, 16), torch.bfloat16, 0),
            TensorSpec("input_layernorm.weight", (16,), torch.bfloat16, None),
        ]
        _, targets, fulls, summary = self._reshard(specs, source=(2, 2), target=(4, 4))
        self._assert_targets_match(specs, targets, fulls, target=(4, 4))
        # Each expert tensor moves once; each tensor without an expert
        # dimension moves once per target EP group, and a TP-replicated one
        # also once per target TP rank.
        self.assertEqual(
            summary["bytes"],
            8 * 32 * 8 * 2 + 8 * 8 * 32 * 2 + 64 * 16 * 2 * 4 + 16 * 2 * 4 * 4,
        )

    def test_a_round_trip_through_a_different_grid_returns_the_original(self):
        specs = [TensorSpec("experts.w2", (8, 64, 16), torch.bfloat16, 1, 0)]
        fulls = {specs[0].name: _full(specs[0])}
        wide = allocate_target_fragments(specs, tp_size=1, ep_size=8, device=CPU)
        out = plan_reshard(
            specs=specs,
            source_tp=2,
            target_tp=1,
            source_ep=2,
            target_ep=8,
            resource_id=RESOURCE,
        )
        sources = {
            fragment_key("experts.w2", tp_rank=tp, ep_rank=ep, ep_size=2): (
                shard_reference(
                    specs[0],
                    fulls["experts.w2"],
                    rank=tp,
                    tp_size=2,
                    ep_rank=ep,
                    ep_size=2,
                )
            )
            for ep in range(2)
            for tp in range(2)
        }
        execute_reshard(
            out,
            source_of=fragments_by_rank(out.source, sources),
            target_of=fragments_by_rank(out.target, wide),
        )
        back = allocate_target_fragments(specs, tp_size=2, ep_size=2, device=CPU)
        home = plan_reshard(
            specs=specs,
            source_tp=1,
            target_tp=2,
            source_ep=8,
            target_ep=2,
            resource_id=RESOURCE,
        )
        execute_reshard(
            home,
            source_of=fragments_by_rank(home.source, wide),
            target_of=fragments_by_rank(home.target, back),
        )
        for key, expected in sources.items():
            with self.subTest(fragment=key):
                self.assertTrue(torch.equal(back[key], expected))


@requires_planner
class TestExpertParallelRefusals(CustomTestCase):
    """An expert axis that cannot mean what it says must be refused."""

    def test_an_expert_dim_other_than_the_leading_one_is_refused(self):
        with self.assertRaisesRegex(ReshardError, "expert_dim must be 0"):
            TensorSpec("experts.w", (4, 32, 8), torch.bfloat16, 0, 1)

    def test_tp_splitting_the_expert_dimension_is_refused(self):
        with self.assertRaisesRegex(ReshardError, "is the expert dimension"):
            TensorSpec("experts.w", (4, 32, 8), torch.bfloat16, 0, 0)

    def test_an_expert_tensor_with_no_dimension_after_the_experts_is_refused(self):
        with self.assertRaisesRegex(ReshardError, "needs a dimension after"):
            TensorSpec("experts.bias", (4,), torch.bfloat16, None, 0)

    def test_more_ep_ranks_than_experts_is_refused_by_name(self):
        """The planner would report an uncovered placement, which does not say
        which number was impossible."""
        spec = TensorSpec("experts.w", (4, 32, 8), torch.bfloat16, 1, 0)
        with self.assertRaisesRegex(ReshardError, "exceeds its 4 experts"):
            plan_reshard(
                specs=[spec],
                source_tp=1,
                target_tp=1,
                source_ep=4,
                target_ep=8,
                resource_id=RESOURCE,
            )

    def test_more_tp_ranks_than_rows_is_refused_by_name(self):
        """The same cryptic planner error, for the axis that existed first."""
        spec = TensorSpec("w", (4, 32), torch.bfloat16, 0)
        with self.assertRaisesRegex(ReshardError, "exceeds dimension 0's extent 4"):
            plan_reshard(specs=[spec], source_tp=2, target_tp=8, resource_id=RESOURCE)

    def test_a_tp_replicated_tensor_may_have_more_ranks_than_rows(self):
        """Replication is not a split, so no rank is left owning nothing."""
        spec = TensorSpec("norm.weight", (4,), torch.bfloat16, None)
        plan = plan_reshard(
            specs=[spec], source_tp=2, target_tp=8, resource_id=RESOURCE
        )
        self.assertEqual(plan.total_bytes(), 4 * 2 * 8)

    def test_a_negative_ep_degree_is_refused(self):
        with self.assertRaisesRegex(ReshardError, "ep_size must be positive"):
            build_placement(
                specs=[TensorSpec("w", (8, 8), torch.bfloat16, 1, 0)],
                tp_size=1,
                ep_size=0,
                resource_id=RESOURCE,
                revision="",
                placement_set_id="x",
            )


class TestPlannerAvailability(CustomTestCase):
    """The planner is optional and its absence has to say so clearly."""

    @unittest.skipIf(_PLANNER_REASON is None, "the planner is installed here")
    def test_the_error_names_what_is_missing(self):
        self.assertIn("mooncake.reshard.weight", _PLANNER_REASON)


if __name__ == "__main__":
    unittest.main()
