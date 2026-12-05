"""Independent stages use adjacent declarations without a decoder-layer plan."""

import itertools
import unittest
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers.layer_boundary import (
    ExitRows,
    ProducerReduction,
    StageKind,
    append_stages,
    declare_attn,
    declare_ffn,
    factories,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.facts import facts_of
from sglang.srt.layers.layer_boundary.output import OutputTransform
from sglang.srt.layers.layer_boundary.residual import batch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.boundary_fixtures import build_stages
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=19, suite="base-a-test-cpu")


def next_layer():
    """The next layer's attention, which a stack that does not end the
    model hands its output to."""
    return (declare_attn(),)


class TestIndependentStageConstruction(CustomTestCase):
    def test_line_connections_carry_the_stack_decisions(self):
        # Dense FFNs on this rank's rows (attention DP, dense TP 1): one before
        # a trailing attention that always leaves its sum, one ending the line.
        with fixture.planning(
            fixture.parallel_of(attn_dp=2, attn_tp=2, moe_dense_tp_size=1)
        ):
            for trailing, following in itertools.product(
                (True, False), (None, facts_of(declare_attn()))
            ):
                with self.subTest(trailing=trailing, handoff=following is not None):
                    line = [declare_attn(), declare_ffn()]
                    if trailing:
                        line.append(declare_attn())
                    given = [replace(declaration) for declaration in line]
                    connections = factories.connect_layer_line(
                        line,
                        ["append 0"] * len(line),
                        previous=None,
                        following=following,
                    )
                    # The decisions reach the connections, not the declarations.
                    self.assertEqual(line, given)
                    self.assertEqual(len(connections), len(line) + 1)
                    self.assertIsNone(connections[0].producer)
                    self.assertIs(connections[-1].consumer, following)
                    stages = [c.consumer for c in connections[:-1]]
                    for stage, outgoing in zip(stages, connections[1:]):
                        self.assertIs(outgoing.producer, stage)
                    self.assertIsNone(stages[0].previous)
                    for before, stage in zip(stages, stages[1:]):
                        self.assertEqual(stage.previous, facts_of(before))
                    self.assertEqual(stages[-1].terminal, following is None)
                    if trailing or following is not None:
                        self.assertEqual(stages[1].exit_rows, ExitRows.ATTENTION)
                    if not trailing and following is not None:
                        self.assertTrue(stages[1].writes_at_handoff)

    def test_line_connections_leave_what_no_decision_applies_to(self):
        with fixture.planning(fixture.parallel_of(attn_dp=1, attn_tp=2)):
            # A dense FFN on the attention-TP rows: a trailing attention moves
            # nothing.
            line = [declare_attn(), declare_ffn(), declare_attn()]
            connections = factories.connect_layer_line(
                line, ["append 0"] * len(line), previous=None, following=None
            )
            self.assertEqual(connections[1].consumer.exit_rows, line[1].exit_rows)
            # A terminal FFN leaves its output on the attention-TP slice only
            # for a final read that reads the slices.
            line = [declare_attn(), declare_ffn()]
            for reads_slices in (False, True):
                with self.subTest(reads_slices=reads_slices):
                    connections = factories.connect_layer_line(
                        line,
                        ["append 0"] * len(line),
                        previous=None,
                        following=None,
                        final_read=SimpleNamespace(reads_attn_tp_slices=reads_slices),
                    )
                    self.assertEqual(
                        connections[1].consumer.exit_rows,
                        ExitRows.SLICE if reads_slices else line[1].exit_rows,
                    )

    def test_branch_connections_start_from_the_bound_source(self):
        with fixture.planning(
            fixture.parallel_of(attn_dp=2, attn_tp=2, moe_dense_tp_size=1)
        ):
            line = [declare_attn(), declare_ffn(sparse=True)]
            source = factories.connect_layer_line(
                line, ["append 0"] * len(line), previous=None, following=None
            )[1]
            branch = [declare_ffn(), declare_attn()]
            given = [replace(declaration) for declaration in branch]
            prepared = factories.connect_prepared_line(
                branch, ["append 1"] * len(branch), source_incoming=source
            )
        self.assertEqual(branch, given)
        self.assertEqual(len(prepared), len(branch) + 1)
        first, last = (c.consumer for c in prepared[:-1])
        self.assertIs(prepared[0].producer, source.consumer)
        self.assertIs(prepared[1].producer, first)
        self.assertEqual(first.prepared_from, facts_of(source.consumer))
        self.assertIsNone(first.previous)
        self.assertEqual(last.previous, facts_of(first))
        # A branch neither hands off nor ends the stack.
        self.assertIsNone(prepared[-1].consumer)
        self.assertFalse(last.terminal)

    def test_a_branch_that_cannot_fork_names_its_append(self):
        with fixture.planning(
            fixture.parallel_of(
                attn_dp=1, attn_tp=2, enable_attn_tp_input_scattered=True
            )
        ):
            line = [declare_attn(), declare_ffn(sparse=True)]
            source = factories.connect_layer_line(
                line, ["append 0"] * len(line), previous=None, following=None
            )[1]
            with self.assertRaisesRegex(
                NotImplementedError, "ordinary token rows"
            ) as caught:
                factories.connect_prepared_line(
                    [declare_ffn()], ["append 1"], source_incoming=source
                )
        self.assertIn(
            "while binding the stages appended at append 1",
            caught.exception.__notes__,
        )

    def test_a_stack_ending_on_a_partial_attention_binds_no_sliced_rows(self):
        # On these batches that attention keeps the residual on this rank's
        # attention-TP slice, and no stage after it on this rank brings it
        # back: such a batch fails at the first stage instead.
        cases = {
            BatchVariant.INPUT_SCATTERED: (
                fixture.parallel_of(
                    attn_dp=1, attn_tp=2, enable_attn_tp_input_scattered=True
                ),
                {},
                SimpleNamespace(sp_active=False),
                SimpleNamespace(input_scattered=True),
            ),
            BatchVariant.SEQUENCE_PARALLEL: (
                fixture.parallel_of(attn_dp=1, attn_tp=2),
                dict(sp=True),
                SimpleNamespace(sp_active=True),
                SimpleNamespace(input_scattered=False),
            ),
        }
        for (variant, case), ends_on_attention, handoff in itertools.product(
            cases.items(), (True, False), (False, True)
        ):
            parallel, options, forward, context = case
            with (
                self.subTest(
                    variant=variant.name,
                    ends_on_attention=ends_on_attention,
                    handoff=handoff,
                ),
                fixture.planning(parallel, **options),
            ):
                with layer_stack(next_layers=[next_layer] if handoff else []):
                    stages = append_stages(
                        (declare_attn(), fixture.Norm()),
                        (declare_ffn(), fixture.Norm()),
                    )
                    if ends_on_attention:
                        stages += append_stages((declare_attn(), fixture.Norm()))
                for stage in stages:
                    self.assertIn(BatchVariant.ORDINARY, stage.plan.paths)
                    self.assertEqual(variant in stage.plan.paths, not ends_on_attention)
                if not ends_on_attention:
                    continue
                with (
                    patch_communicator("get_forward", lambda: forward),
                    patch_communicator("get_attn_tp_context", lambda: context),
                    self.assertRaisesRegex(
                        NotImplementedError,
                        f"no stage boundary path for the active {variant.name} batch",
                    ),
                ):
                    stages[0].plan.path_for(
                        SimpleNamespace(forward_mode=ForwardMode.EXTEND)
                    )

    def test_cp_transport_accepts_only_the_declared_kda_source_sum(self):
        from sglang.srt.layers.cp.moe_fp8_transport import cp_moe_row_transport

        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=4,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        )
        with fixture.planning(parallel, dsa_cp=True):
            variant = BatchVariant.CONTEXT_PARALLEL
            attention = declare_attn(tp_group=factories.SumGroup.TP)
            ffn = declare_ffn(sparse=True, row_transport=cp_moe_row_transport())
            attn_flow = factories._resolve_stage(
                attention, variant, factories._stack_arrival(variant), following=ffn
            )
            arrival = factories._arrival(attention, attn_flow, variant)
            flow = factories._resolve_stage(ffn, variant, arrival)
            self.assertEqual(flow.contract.input.layout, arrival.residual)
            self.assertNotEqual(arrival.produced.layout, arrival.residual)
            self.assertIs(arrival.produced.group, factories.SumGroup.ATTN_CP)
            # Also compile entry/exit moves, not only the row facts. The entry
            # must reduce-scatter the KDA partial before binding local rows.
            build_stages(
                (attention, fixture.Norm()),
                (
                    replace(
                        ffn, row_transport=cp_moe_row_transport(lambda *args: None)
                    ),
                    fixture.Norm(),
                ),
                terminal=True,
            )
            # Do not admit a row transition whose required sum is absent or
            # names a different communicator.
            for group in (None, factories.SumGroup.ATTN_TP):
                invalid = arrival._replace(
                    produced=msgspec.structs.replace(arrival.produced, group=group)
                )
                with self.assertRaisesRegex(NotImplementedError, "source rows"):
                    factories._resolve_stage(ffn, variant, invalid)

    def test_compute_owned_cp_gather_preserves_output_sum(self):
        from sglang.srt.layers.cp.moe_fp8_transport import cp_moe_row_transport

        # The boundary selects the variant; the transport declares the full
        # compute rows while keeping residual and returned output on source rows.
        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=4,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        )
        with fixture.planning(parallel, dsa_cp=True):
            baseline = declare_ffn(sparse=True, exit_rows=factories.ExitRows.ATTENTION)
            deferred = replace(baseline, row_transport=cp_moe_row_transport())
            for variant in (BatchVariant.ORDINARY, BatchVariant.CONTEXT_PARALLEL):
                normal = factories._resolve_stage(baseline, variant, None)
                rows = deferred.row_transport.rows[variant]
                arrival = factories._stack_arrival(variant)
                actual = factories._resolve_stage(deferred, variant, arrival)
                self.assertEqual(
                    actual.contract.output.group, normal.contract.output.group
                )
                self.assertEqual(actual.during, rows.source)
                self.assertEqual(actual.returned, normal.returned)
                self.assertEqual(actual.contract.input.layout, rows.source)
                self.assertFalse(actual.contract.input.gathered_by_compute)
                self.assertEqual(rows.compute, normal.contract.input.layout)
                if variant is BatchVariant.CONTEXT_PARALLEL:
                    self.assertIn(
                        factories.TokenAxis.ATTN_CP,
                        rows.source.sharded,
                    )
                    self.assertNotIn(factories.TokenAxis.ATTN_CP, rows.compute.sharded)
                    self.assertIsNotNone(actual.contract.output.group)
                else:
                    self.assertEqual(rows.source, rows.compute)
            # Neighbour facts retain contracts, not live model bindings.
            self.assertEqual(
                facts_of(deferred).row_transport.rows, deferred.row_transport.rows
            )
            self.assertIsNone(facts_of(deferred).row_transport.bind)

    def test_cp_fp8_bindings_do_not_share_layer_ids(self):
        from sglang.srt.layers.cp.moe_fp8_transport import CpMoeFp8Binding

        first = SimpleNamespace(
            layer_id=0, _compute_cp_moe_fp8_transport_enabled=lambda: (True, "ok")
        )
        second = SimpleNamespace(
            layer_id=0,
            _compute_cp_moe_fp8_transport_enabled=lambda: (False, "fallback"),
        )
        a, b = CpMoeFp8Binding(first), CpMoeFp8Binding(second)
        self.assertIs(a.layer, first)
        self.assertIs(b.layer, second)
        self.assertTrue(a.eligibility[0])
        self.assertFalse(b.eligibility[0])
        first._compute_cp_moe_fp8_transport_enabled = lambda: (False, "changed")
        self.assertTrue(a.eligibility[0])

    def test_active_variant_without_a_bound_path_never_falls_back(self):
        from sglang.srt.layers.layer_boundary import construction
        from sglang.test.boundary_fixtures import stub_plan

        for variant in BatchVariant:
            plan = stub_plan()
            plan._unpadded_attn_tp_size = 2
            ordinary = object()
            plan.paths[BatchVariant.ORDINARY] = ordinary
            with (
                self.subTest(variant=variant),
                patch.object(
                    construction,
                    "get_forward",
                    return_value=SimpleNamespace(
                        sp_active=variant is BatchVariant.SEQUENCE_PARALLEL
                    ),
                ),
                patch.object(
                    construction,
                    "get_attn_tp_context",
                    return_value=SimpleNamespace(
                        input_scattered=variant is BatchVariant.INPUT_SCATTERED
                    ),
                ),
                patch.object(
                    construction,
                    "_batch_shards_over_cp",
                    return_value=variant is BatchVariant.CONTEXT_PARALLEL,
                ),
                patch.object(
                    construction,
                    "_rows_indivisible_over_attn_tp",
                    return_value=variant is BatchVariant.UNPADDED,
                ),
            ):
                if variant is BatchVariant.ORDINARY:
                    self.assertIs(plan.path_for(None), ordinary)
                else:
                    with self.assertRaisesRegex(NotImplementedError, variant.name):
                        plan.path_for(None)
                    selected = object()
                    plan.paths[variant] = selected
                    self.assertIs(plan.path_for(None), selected)

    def test_sequences_of_one_to_four_stages(self):
        for count in range(1, 5):
            for kinds in itertools.product(StageKind, repeat=count):
                with (
                    self.subTest(kinds=kinds),
                    fixture.planning(fixture.parallel_of(attn_dp=1, attn_tp=1)),
                ):
                    declarations = [
                        declare_attn() if kind is StageKind.ATTENTION else declare_ffn()
                        for kind in kinds
                    ]
                    boundaries = build_stages(
                        *((d, fixture.Norm()) for d in declarations), terminal=True
                    )
                    self.assertEqual(len(boundaries), count)
                    fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
                    batch.start(fb)
                    hidden = torch.ones(2, 4)

                    for boundary in boundaries:
                        hidden = boundary.prepare(hidden, fb)
                        if boundary.kind is StageKind.ATTENTION:
                            hidden = boundary.finish(hidden, fb)
                        else:
                            with boundary.exit(fb) as output:
                                pass
                            hidden = output.finish(hidden)
                    # Norm doubles its input, each later stage adds the prior
                    # residual. Snapshot adds the final contribution.
                    torch.testing.assert_close(
                        batch.snapshot(hidden, fb), torch.full((2, 4), float(3**count))
                    )


# The kinds of stage a stack is cut between.
CUT_STAGES = {
    # Always leaves its sum to the next stage's input, and has no exit.
    "attention": declare_attn,
    # A mixer, whose exit completes its sum or leaves it to an FFN's input.
    "mixer": partial(
        declare_attn,
        reduction=ProducerReduction.EXIT_SCOPED,
        gathers_attn_tp_input=False,
    ),
    "dense": declare_ffn,
    "sparse": partial(declare_ffn, sparse=True),
}

# (parallel state, a2a MoE backend)
CUT_CONFIGS = {
    "attention TP2": (fixture.parallel_of(attn_dp=1, attn_tp=2, pp_size=2), False),
    "attention TP2, a2a MoE": (
        fixture.parallel_of(attn_dp=1, attn_tp=2, pp_size=2),
        True,
    ),
    "attention DP2 x TP2, dense FFN fully DP": (
        fixture.parallel_of(attn_dp=2, attn_tp=2, moe_dense_tp_size=1, pp_size=2),
        False,
    ),
    "attention TP4, input-scattered": (
        fixture.parallel_of(
            attn_dp=1, attn_tp=4, enable_attn_tp_input_scattered=True, pp_size=2
        ),
        False,
    ),
}


def cut_stages(kinds):
    return [(CUT_STAGES[kind](), fixture.Norm()) for kind in kinds]


def held_by_another_rank(kinds):
    """The layers another pipeline rank holds, declaring ``kinds``: the
    neighbours of a stack cut next to them."""
    return [lambda: tuple(CUT_STAGES[kind]() for kind in kinds)] if kinds else []


def bind_rank(kinds, *, before=(), after=()):
    """Bind ``kinds`` as one pipeline rank's stack, with ``before`` and
    ``after`` on the ranks next to it. Returns the stages, or the error that
    rejects them."""
    try:
        with layer_stack(
            previous_layers=held_by_another_rank(before),
            next_layers=held_by_another_rank(after),
        ):
            return append_stages(*cut_stages(kinds)), None
    except (NotImplementedError, ValueError) as error:
        return None, f"{type(error).__name__}: {error}"


def described(value):
    """``value`` as data that compares by value. A plan holds partials, which
    compare by identity: each is described as its function's name and its
    arguments, described in turn."""
    if isinstance(value, partial):
        return (described(value.func), described(value.args), described(value.keywords))
    if isinstance(value, msgspec.Struct):
        return (
            type(value).__name__,
            *(described(getattr(value, name)) for name in value.__struct_fields__),
        )
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            *(described(getattr(value, field.name)) for field in fields(value)),
        )
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                ((repr(key), described(item)) for key, item in value.items()),
                key=lambda pair: pair[0],
            )
        )
    if isinstance(value, (tuple, list)):
        return tuple(described(item) for item in value)
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    return value


def binding(stage):
    """What binding gave ``stage``: its declaration, without the stages it is
    chained to, and its plan's edges and paths."""
    plan = stage.plan
    return described(
        (
            replace(stage.declaration, previous=None, prepared_from=None),
            plan.terminal,
            plan.enters_stack,
            plan.edges,
            plan.paths,
        )
    )


def attention_rows(variant):
    return factories._row_layouts(variant)[1]


class TestPipelineCuts(CustomTestCase):
    """A stack cut between two pipeline ranks: each rank binds its stages with
    the stage next to them on the other rank as their neighbour. Each rank's
    stages agree on the rows the residual is on, the handoff carries it on the
    attention's rows, and the stages away from the cut bind as they do uncut.

    The receiving stage may still bind for a sum its producer leaves, next to
    the path for one already completed: which one runs is decided per batch
    (see test_append_stages.TestValuesAcrossAPipelineCut)."""

    def test_both_ranks_bind_the_rows_the_handoff_carries(self):
        for (name, (parallel, a2a)), reduction in itertools.product(
            CUT_CONFIGS.items(), ("ar", "rs")
        ):
            bound = rejected_cuts = 0
            with fixture.planning(parallel, a2a=a2a, boundary_reduction=reduction):
                for count in range(2, 5):
                    for kinds in itertools.product(CUT_STAGES, repeat=count):
                        uncut, rejected = bind_rank(kinds)
                        for cut in range(1, count):
                            # Input-scattered attention runs only in models
                            # whose layers end with an FFN, so there a rank's
                            # stages and the whole stack end on an FFN. An
                            # attention-ended stack has no sliced-residual path
                            # to compare with a cut that still supports it.
                            if parallel.enable_attn_tp_input_scattered and (
                                kinds[cut - 1] not in ("dense", "sparse")
                                or kinds[-1] == "attention"
                            ):
                                continue
                            with self.subTest(
                                config=name,
                                boundary_reduction=reduction,
                                sender=kinds[:cut],
                                receiver=kinds[cut:],
                            ):
                                if self.check_cut(kinds, cut, uncut, rejected):
                                    bound += 1
                                else:
                                    rejected_cuts += 1
            # Most cuts bind: what they are checked for is not vacuous.
            self.assertGreater(bound, rejected_cuts, (name, reduction))

    def check_cut(self, kinds, cut, uncut, rejected):
        """Check one cut; returns whether both of its ranks bind."""
        sender, sender_error = bind_rank(kinds[:cut], after=kinds[cut:])
        receiver, receiver_error = bind_rank(kinds[cut:], before=kinds[:cut])
        if sender_error or receiver_error:
            # A cut rejects only what the stack rejects uncut, and alike.
            for error in (sender_error, receiver_error):
                if error is not None:
                    self.assertEqual(error, rejected)
            return False
        self.assert_rows_follow(sender, "sender")
        self.assert_rows_follow(receiver, "receiver")
        last = sender[-1]
        for variant, edges in last.plan.edges.items():
            # An attention that always leaves its sum has no exit: the
            # residual stays on the rows it ran with.
            handed_on = (
                edges.incoming.residual_to
                if last.plan.finishes_directly
                else edges.outgoing.residual_to
            )
            self.assertEqual(
                handed_on, attention_rows(variant), f"sender's last, {variant.name}"
            )
        for variant, edges in receiver[0].plan.edges.items():
            self.assertEqual(
                edges.incoming.residual,
                attention_rows(variant),
                f"receiver's first, {variant.name}",
            )
        if rejected is not None:
            # An FFN that hands off returns its output on the attention's
            # rows, so a cut may bind a stack that is rejected uncut, where
            # the next stage cannot read the FFN's own rows.
            return True
        # Up to the sender's last FFN, which returns the residual for the
        # handoff, and after the receiver's first, which reads it, the stages
        # bind as they do uncut.
        ffns = [i for i, stage in enumerate(sender) if stage.kind is StageKind.FFN]
        for index in range(ffns[-1] if ffns else 0):
            self.assertEqual(
                binding(sender[index]), binding(uncut[index]), f"sender's {index}"
            )
        ffns = [i for i, stage in enumerate(receiver) if stage.kind is StageKind.FFN]
        for index in range(ffns[0] + 1 if ffns else len(receiver), len(receiver)):
            self.assertEqual(
                binding(receiver[index]),
                binding(uncut[cut + index]),
                f"receiver's {index}",
            )
        return True

    def test_a_rank_after_an_attention_that_transforms_its_output_is_rejected(self):
        # The attention leaves its sum, and its transform runs at the next
        # stage's input: on the receiving rank, which does not hold it.
        transformed = partial(declare_attn, output_transform=OutputTransform(abs))
        for (name, (parallel, a2a)), kind in itertools.product(
            CUT_CONFIGS.items(), CUT_STAGES
        ):
            with (
                self.subTest(config=name, receiver=kind),
                fixture.planning(parallel, a2a=a2a),
            ):
                # Without the transform, the same rank binds.
                self.assertIsNone(bind_rank((kind,), before=("attention",))[1])
                with (
                    self.assertRaisesRegex(
                        NotImplementedError,
                        "a pipeline rank that ends on an attention transforming "
                        "the output whose sum it leaves",
                    ),
                    layer_stack(previous_layers=[lambda: (transformed(),)]),
                ):
                    append_stages(*cut_stages((kind,)))

    def assert_rows_follow(self, stages, rank):
        """Within one rank's stages, each side of a boundary takes the
        residual on the rows the other side leaves it on."""
        for index, stage in enumerate(stages):
            for variant, edges in stage.plan.edges.items():
                # The exit starts from where the entry left the residual.
                self.assertEqual(
                    edges.incoming.residual_to,
                    edges.outgoing.residual,
                    f"{rank}'s {index}, {variant.name}",
                )
        for index, (producer, consumer) in enumerate(zip(stages, stages[1:])):
            for variant, edges in producer.plan.edges.items():
                incoming = consumer.plan.edges[variant].incoming
                where = f"{rank}'s {index} to {index + 1}, {variant.name}"
                if producer.plan.finishes_directly:
                    # No exit: the attention and its consumer bind one edge.
                    self.assertEqual(
                        (edges.outgoing.residual, edges.outgoing.residual_to),
                        (incoming.residual, incoming.residual_to),
                        where,
                    )
                else:
                    self.assertEqual(
                        edges.outgoing.residual_to, incoming.residual, where
                    )


if __name__ == "__main__":
    unittest.main()
