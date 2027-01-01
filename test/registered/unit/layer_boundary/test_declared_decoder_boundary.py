"""The boundaries of an attention and an FFN, chosen from both sides'
declarations. The FFN runs on the TP group (a dense MLP, or a MoE not
dispatched per DP shard) or on each attention-TP rank's slice of its DP shard's
rows (a MoE dispatched per DP shard).

The numeric checks run every rank of a DP x attention-TP world as a thread over
fake collectives that wait for all members of their group, build the layers'
boundaries through the production factories.
"""

import itertools
import threading
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers import layer_boundary as comm
from sglang.srt.layers.layer_boundary import (
    SumGroup,
    TokenAxis,
    append_stages,
)
from sglang.srt.layers.layer_boundary import boundary as comm_boundary
from sglang.srt.layers.layer_boundary import (
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary import layout as comm_layout
from sglang.srt.layers.layer_boundary import prepare as comm_ops
from sglang.srt.layers.layer_boundary.residual import mhc as mhc_module
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    NORM_READOUT,
    REPLACE_AT_EXIT,
    NormQuantReadout,
)
from sglang.srt.layers.layer_boundary.residual.ihc import IHCState
from sglang.srt.layers.layer_boundary.residual.stream import OwedOutput, ResidualStream
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import ForwardFlags
from sglang.test.boundary_fixtures import (
    Norm,
    finish_exit,
    make_test_stages,
    parallel_of,
    planning,
    postprocess_output,
    prepare_input,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import COMMUNICATOR_MODULES, patch_communicator
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

HIDDEN = 4


class FusableNorm(Norm):
    """A norm with the fused all-reduce + add + norm method."""

    def forward_with_allreduce_fusion(self, *args, **kwargs):
        raise AssertionError("not run here")


def layer_case(
    layer_id,
    num_layers,
    *,
    sparse=False,
    previous_sparse=False,
    next_layer_sparse=False,
):
    return dict(
        sparse=sparse,
        first=layer_id == 0,
        last=layer_id == num_layers - 1,
        previous_sparse=previous_sparse,
        next_layer_sparse=next_layer_sparse,
    )


def build(
    facts,
    parallel,
    *,
    sp=False,
    a2a=False,
    dsa_cp=False,
    **kwargs,
):
    with planning(
        parallel,
        sp=sp,
        a2a=a2a,
        dsa_cp=dsa_cp,
        boundary_reduction=kwargs.pop("boundary_reduction", "rs+rsv"),
    ):
        return make_test_stages(
            **facts,
            attention_norm=Norm(),
            ffn_norm=Norm(),
            **kwargs,
        )


def build_mhc(
    facts,
    parallel,
    *,
    sp=False,
    a2a=False,
    dsa_cp=False,
    two_batch_overlap=False,
    **kwargs,
):
    overlap = SimpleNamespace(
        comm=SimpleNamespace(
            boundary_reduction=kwargs.pop("boundary_reduction", "rs+rsv")
        ),
        overlap=SimpleNamespace(enable_two_batch_overlap=two_batch_overlap),
    )
    with (
        planning(parallel, sp=sp, a2a=a2a, dsa_cp=dsa_cp),
        patch_communicator("get_exec", lambda: overlap),
    ):
        mhc = mhc_module.MHCState(
            is_last_layer=facts["last"],
            hc_mult=2,
            hc_attn_pre=lambda *a: None,
            hc_ffn_pre=lambda *a: None,
            **{"hc_post": lambda *a: None, **kwargs},
        )
        stages = make_test_stages(
            **facts,
            attention_norm=Norm(),
            ffn_norm=Norm(),
            residual=mhc.residual_ops(),
        )
        stages.mhc = mhc
        return stages


class TestMhcOnTheDeclarations(CustomTestCase):
    """An MHC layer takes the same declarations and runs the same steps as any
    other layer; only the residual operations the steps run are MHC's."""

    def assert_step(self, step, func, communicator, **keywords):
        if step.func is comm_ops._run_entry:
            step = step.keywords["step"]
        self.assertIs(step.func, func)
        declaration = communicator.ffn.declaration
        if "read" in step.keywords:
            # The FFN input: the attention output's hc_post, then the FFN's read.
            self.assertIs(step.keywords["read"], declaration.read)
            self.assertNotIn("update", step.keywords)
        else:
            # The FFN output's move: its hc_post.
            self.assertIs(step.keywords["update"], declaration.update)
        for key, value in keywords.items():
            self.assertEqual(step.keywords[key], value, key)

    def test_the_postprocess_writes_the_output_into_the_streams(self):
        # The last layer also contracts the streams into the hidden states.
        parallel = parallel_of(attn_dp=1, attn_tp=1)
        for layer_id, contracted in ((1, False), (2, True)):
            with self.subTest(layer_id=layer_id):
                communicator = build_mhc(
                    layer_case(layer_id, 3),
                    parallel,
                    hc_post=lambda h, r, h_res, h_post: h + r,
                )
                communicator.mhc.h_res = communicator.mhc.h_post = torch.zeros(2)
                with (
                    planning(parallel),
                    patch_communicator(
                        "get_forward",
                        lambda: SimpleNamespace(
                            sp_active=False, attn_input_scattered=False
                        ),
                    ),
                    patch.object(
                        mhc_module, "hc_contract", lambda h, hc_mult: h.sum(-1)
                    ),
                ):
                    hidden, residual = postprocess_output(
                        communicator.ffn.plan.output,
                        torch.ones(2, 4),
                        torch.full((2, 4), 2.0),
                        SimpleNamespace(forward_mode=ForwardMode.DECODE),
                    )
                self.assertIsNone(residual)
                expected = torch.full((2, 4), 3.0)
                torch.testing.assert_close(
                    hidden, expected.sum(-1) if contracted else expected
                )
                # The write-back consumes this layer's coefficients.
                self.assertIsNone(communicator.mhc.h_res)

    def test_mhc_can_keep_its_residual_on_attention_cp_shards(self):
        # A MoE on the TP group under DSA prefill CP gathers its input over
        # attention CP while MHC retains its residual and coefficients locally.
        parallel = parallel_of(
            attn_dp=1, attn_tp=1, attn_cp=2, enable_prefill_cp=True, moe_dense_tp_size=1
        )
        facts = layer_case(1, 3, sparse=True, previous_sparse=False)
        build_mhc(facts, parallel, dsa_cp=True)
        # A dense layer on every rank computes on its own shard: nothing moves.
        facts = layer_case(1, 3, sparse=False, previous_sparse=False)
        build_mhc(facts, parallel, dsa_cp=True)

    def test_input_scattered_attention_under_attention_cp_is_rejected(self):
        scattered = dict(enable_attn_tp_input_scattered=True)
        parallel = parallel_of(attn_dp=1, attn_tp=2, attn_cp=2, **scattered)
        with self.assertRaisesRegex(NotImplementedError, "input-scattered"):
            build_mhc(
                layer_case(1, 3, sparse=False, previous_sparse=False),
                parallel,
            )
        parallel = parallel_of(attn_dp=1, attn_tp=2, **scattered)
        build_mhc(
            layer_case(1, 3, sparse=False, previous_sparse=False),
            parallel,
        )

    def test_a_moe_gathered_over_moe_cp_is_rejected(self):
        # A MoE-CP gather (MoE DP narrower than CP), which MHC has not been run with.
        for prefill_cp in (True, False):
            with self.subTest(prefill_cp=prefill_cp):
                parallel = parallel_of(
                    attn_dp=1, attn_tp=2, attn_cp=2, enable_prefill_cp=prefill_cp
                )
                facts = layer_case(1, 3, sparse=True, previous_sparse=True)
                with self.assertRaisesRegex(NotImplementedError, "MoE-CP group"):
                    build_mhc(facts, parallel)
        # A dense layer builds, and so does a MoE on its own CP shard (MoE DP = CP).
        parallel = parallel_of(attn_dp=1, attn_tp=2, attn_cp=2)
        build_mhc(
            layer_case(1, 3, sparse=False, previous_sparse=False),
            parallel,
        )
        parallel = parallel_of(
            attn_dp=1, attn_tp=2, attn_cp=2, moe_dp_size=2, moe_tp_size=2
        )
        build_mhc(
            layer_case(1, 3, sparse=True, previous_sparse=True),
            parallel,
        )
        # CP-TP group sharing (Qwen4-Exp) runs MHC on the MoE-CP gather.
        parallel = parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=2,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        )
        build_mhc(
            layer_case(1, 3, sparse=True, previous_sparse=True),
            parallel,
        )


class TestTheAttentionOutputDecidesItsSum(CustomTestCase):
    """prepare_mlp completes the attention-TP sum exactly when the attention
    output's declaration says it is owed, whatever the attention-TP size."""

    def run_steps(self, produced, *, force=False):
        sizes = {
            TokenAxis.ATTN_DP: 2,
            TokenAxis.ATTN_CP: 1,
            TokenAxis.ATTN_TP: 2,
        }
        steps, *_ = comm_boundary._select_entry_step(
            produced,
            residual=comm.Layout.sharded_over(TokenAxis.ATTN_DP, axis_sizes=sizes),
            residual_to=comm.Layout.sharded_over(TokenAxis.ATTN_DP, axis_sizes=sizes),
            need=comm.InputContract(
                comm.Layout(frozenset()),
                read=replace(NORM_READOUT, reads_before_dp_gather=force),
            ),
            is_plain_add=True,
            fusions=(),
            residual_joins_sum=False,
            cp_policy=None,
            enters_stack=False,
        )
        reduced = []
        with (
            patch_communicator(
                "attention_tensor_model_parallel_all_reduce",
                lambda x: reduced.append(x) or 2 * x,
            ),
            patch_communicator(
                "dp_gather",
                lambda h, fb, cp_shard_counts=None, *, attn_tp_replicated=False: h,
            ),
            patch_communicator(
                "get_parallel", lambda: parallel_of(attn_dp=2, attn_tp=2)
            ),
            patch_communicator(
                "use_symmetric_memory", lambda g, disabled=False: nullcontext()
            ),
            patch_communicator("is_allocation_symmetric", lambda: False),
        ):
            hidden, residual = steps(
                torch.full((1, HIDDEN), 7.0),
                torch.full((1, HIDDEN), 3.0),
                None,
                Norm(),
            )
        return len(reduced), hidden, residual

    def test_a_complete_output_is_not_summed_again(self):
        layout = comm.Layout(frozenset({TokenAxis.ATTN_DP}))
        complete = comm.OutputContract(layout)
        for force in (False, True):
            with self.subTest(force=force):
                reductions, hidden, residual = self.run_steps(complete, force=force)
                self.assertEqual(reductions, 0)
                torch.testing.assert_close(residual, torch.full((1, HIDDEN), 10.0))
                torch.testing.assert_close(hidden, torch.full((1, HIDDEN), 20.0))

    def test_an_owed_output_is_summed_once(self):
        layout = comm.Layout(frozenset({TokenAxis.ATTN_DP}))
        owed = comm.OutputContract(layout, group=SumGroup.ATTN_TP, always_partial=True)
        reductions, hidden, residual = self.run_steps(owed, force=True)
        self.assertEqual(reductions, 1)
        # The stand-in all-reduce doubles the one rank's value.
        torch.testing.assert_close(residual, torch.full((1, HIDDEN), 17.0))

    def test_a_sum_left_only_for_some_batches_comes_with_the_value(self):
        # Like a mixer exit: the steps take the output as complete, and a value
        # that carries the sum is completed before them.
        layout = comm.Layout(frozenset({TokenAxis.ATTN_DP}))
        asked = comm.OutputContract(layout, group=SumGroup.ATTN_TP)
        reductions, hidden, residual = self.run_steps(asked)
        self.assertEqual(reductions, 0)
        torch.testing.assert_close(residual, torch.full((1, HIDDEN), 10.0))


class TestInputScatteredAttention(CustomTestCase):
    """On a batch whose attention input is scattered over attention TP, a layer
    runs the steps that batch's declarations choose: its input arrives as a TP
    partial that a reduce-scatter completes onto each rank's slice, and the
    residual comes back to every row inside the attention output's sum."""

    SIZES = {TokenAxis.ATTN_DP: 1, TokenAxis.ATTN_CP: 1, TokenAxis.ATTN_TP: 2}

    def test_a_complete_value_is_sliced_onto_each_rank(self):
        # An FFN on each rank's slice after an FFN, or at the start of the
        # layer stack, takes a complete input.
        sizes = self.SIZES
        attention = comm.Layout.sharded_over(axis_sizes=sizes)
        local = comm.Layout(frozenset({TokenAxis.ATTN_TP}))
        step, *_ = comm_boundary._select_entry_step(
            comm.OutputContract(attention),
            residual=attention,
            residual_to=local,
            need=comm.InputContract(local),
            is_plain_add=True,
            fusions=(),
            residual_joins_sum=False,
            cp_policy=None,
            enters_stack=False,
        )
        self.assertIs(step.func, comm_ops._attn_tp_slice_update_read)
        hidden = torch.arange(4.0)[:, None].expand(4, HIDDEN).clone()
        residual = torch.ones(4, HIDDEN)
        context = SimpleNamespace(attn_tp_size=2, attn_tp_rank=1)
        with patch_communicator("get_parallel", lambda: context):
            out, out_residual = step(hidden, residual, None, Norm())
        torch.testing.assert_close(out_residual, hidden[2:] + 1)
        torch.testing.assert_close(out, 2 * (hidden[2:] + 1))
        # At the start of the layer stack the input is the residual.
        with patch_communicator("get_parallel", lambda: context):
            out, out_residual = step(hidden, None, None, Norm())
        torch.testing.assert_close(out_residual, hidden[2:])
        torch.testing.assert_close(out, 2 * hidden[2:])

    def test_prepare_attn_completes_the_scattered_input(self):
        scattered = []
        group = SimpleNamespace(
            name="tp",
            reduce_scatter_tensor=lambda out, x: (
                scattered.append(x.shape[0]) or out.copy_(x[: out.shape[0]] * 2)
            ),
        )
        parallel = parallel_of(
            attn_dp=1, attn_tp=2, enable_attn_tp_input_scattered=True, tp_group=group
        )
        communicator = build(layer_case(1, 3), parallel)
        with (
            patch_communicator("get_parallel", lambda: parallel),
            patch_communicator(
                "get_attn_tp_context",
                lambda: SimpleNamespace(input_scattered=True, is_dsa=False),
            ),
            patch_communicator(
                "get_forward",
                lambda: SimpleNamespace(sp_active=False, attn_input_scattered=False),
            ),
            # This attention has no QKV hook, so it takes every row of its
            # input: the slice is gathered after the read.
            patch_communicator("tp_gather", lambda h, fb: torch.cat([h, h])),
        ):
            hidden, residual = prepare_input(
                communicator.attn,
                torch.ones(4, HIDDEN),
                torch.full((4, HIDDEN), 3.0),
                None,
            )
        self.assertEqual(scattered, [4])
        # Norm: (2 * (h + r), h + r) on the slice, with h the completed sum.
        torch.testing.assert_close(residual.residual, torch.full((2, HIDDEN), 5.0))
        torch.testing.assert_close(hidden, torch.full((4, HIDDEN), 10.0))


class TestBranchRows(CustomTestCase):
    """Two FFNs that branch from one input and merge again (LongCat's MoE and
    dense branch): each layer's communicator gives the rows of its FFN input,
    of its residual while the FFN runs and of what it hands on, and a complete
    value moves between them."""

    local = comm.Layout(frozenset({TokenAxis.ATTN_DP, TokenAxis.ATTN_TP}))
    attention = comm.Layout(frozenset({TokenAxis.ATTN_DP}))
    full = comm.Layout(frozenset())

    def test_a_value_is_gathered_then_cut_in_order(self):
        # Stand-ins that change the rows distinctly, so the order of the moves shows.
        def tp_gather(h):
            return torch.cat([h, h])

        def dp_gather(h):
            return torch.cat([h, h + 100])

        def gather_rows(h, fb, *, attn_tp_replicated=False):
            self.assertEqual(attn_tp_replicated, rows == self.local)
            return dp_gather(h)

        def dp_scatter(h):
            return h[: len(h) // 2]

        def tp_cut(h):
            return h[len(h) // 2 :]

        value = torch.arange(4.0).view(4, 1)
        with (
            patch_communicator("attn_tp_gather", tp_gather),
            patch_communicator("dp_gather", gather_rows),
            patch_communicator("to_dp_local", lambda step, fb, h: dp_scatter(h)),
            patch_communicator(
                "get_parallel",
                lambda: SimpleNamespace(attn_tp_size=2, attn_tp_rank=1),
            ),
        ):
            for rows, to, expected in (
                (self.local, self.full, dp_gather(tp_gather(value))),
                (self.attention, self.full, dp_gather(value)),
                (self.local, self.attention, tp_gather(value)),
                (self.attention, self.local, tp_cut(value)),
                (self.full, self.attention, dp_scatter(value)),
                (self.full, self.local, tp_cut(dp_scatter(value))),
                (self.attention, self.attention, value),
            ):
                with self.subTest(rows=rows, to=to):
                    self.assertTrue(
                        torch.equal(comm.move_rows(value, rows, to, None), expected)
                    )
            cp = comm.Layout(frozenset({TokenAxis.ATTN_CP}))
            for rows, to in (
                (comm.Layout(frozenset({TokenAxis.ATTN_TP})), self.attention),
                (cp, self.full),
            ):
                with (
                    self.subTest(rows=rows, to=to),
                    self.assertRaises(NotImplementedError),
                ):
                    comm.move_rows(value, rows, to, None)


# ---------------------------------------------------------------------------
# Two consecutive layers, rank by rank.


class World:
    def __init__(self, size):
        self.size = size
        self.local = threading.local()
        self.groups = []

    def state(self):
        return self.local.state

    def run(self, states, fn):
        results, errors = [None] * self.size, [None] * self.size

        def body(rank):
            self.local.state = states[rank]
            try:
                results[rank] = fn(rank)
            except BaseException as error:  # noqa: BLE001
                errors[rank] = error
                for group in self.groups:
                    group.barrier.abort()

        threads = [threading.Thread(target=body, args=(r,)) for r in range(self.size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return results, errors


class Group:
    """A process group whose collectives wait for every member thread."""

    def __init__(self, world, name, ranks):
        self.world, self.name, self.ranks = world, name, list(ranks)
        self.barrier = threading.Barrier(len(self.ranks), timeout=30)
        self.slots = {}
        world.groups.append(self)

    @property
    def world_size(self):
        return len(self.ranks)

    @property
    def rank_in_group(self):
        return self.ranks.index(self.world.state().rank)

    def _exchange(self, x):
        self.world.state().calls.append(self.name)
        self.slots[self.world.state().rank] = x.clone()
        self.barrier.wait()
        values = [self.slots[r] for r in self.ranks]
        self.barrier.wait()
        return values

    def all_reduce(self, x):
        return torch.stack(self._exchange(x)).sum(0)

    def reduce_scatter_tensor(self, output, input):
        full = torch.stack(self._exchange(input)).sum(0)
        output.copy_(full.tensor_split(self.world_size)[self.rank_in_group])

    def all_gather_into_tensor(self, output, input):
        output.copy_(torch.cat(self._exchange(input)))

    def reduce_scatterv(self, input, output=None, sizes=None):
        full = torch.stack(self._exchange(input)).sum(0)
        output.copy_(full.split(list(sizes))[self.rank_in_group])
        return output


def fake_dp_gather(
    global_tokens,
    local_tokens,
    forward_batch,
    cp_shard_counts=None,
    *,
    is_partial,
    attn_tp_replicated=False,
):
    state = WORLD[0].state()
    global_tokens.zero_()
    if is_partial or state.parallel.attn_tp_rank == 0:
        global_tokens[state.offset : state.offset + state.rows] += local_tokens[
            : state.rows
        ]
    global_tokens.copy_(state.parallel.tp_group.all_reduce(global_tokens))


def fake_dp_scatter(local_tokens, global_tokens, forward_batch, cp_shard_counts=None):
    state = WORLD[0].state()
    local_tokens.fill_(0)
    local_tokens[: state.rows] = global_tokens[state.offset : state.offset + state.rows]


def fake_dp_reduce_scatter_tensor(output, input):
    # dp_attention.dp_reduce_scatter_tensor for max-len padding.
    parallel = WORLD[0].state().parallel
    if parallel.tp_size == parallel.attn_dp_size:
        parallel.tp_group.reduce_scatter_tensor(output, input)
    else:
        chunk = input.tensor_split(parallel.tp_size)[parallel.tp_rank].clone()
        parallel.tp_group.reduce_scatter_tensor(chunk, input)
        parallel.attn_tp_group.all_gather_into_tensor(output, chunk)


WORLD = [None]


def state():
    return WORLD[0].state()


@contextmanager
def running(*, reduce_scatterv, a2a=False, use_reduce_scatter=True):
    replaced = {
        "get_forward": lambda: state().flags,
        "attention_tensor_model_parallel_all_reduce": lambda x: (
            state().parallel.attn_tp_group.all_reduce(x)
        ),
        "tensor_model_parallel_all_reduce": lambda x: (
            state().parallel.tp_group.all_reduce(x)
        ),
        "sum_post_experts_output": lambda x: (
            comm_layout.post_experts_reduction_group().all_reduce(x)
        ),
        "get_global_dp_buffer": lambda g: torch.zeros(
            state().global_rows, HIDDEN, dtype=torch.double
        ),
        "get_local_dp_buffer": lambda g, hidden_size=None: torch.zeros(
            state().local_rows, hidden_size or HIDDEN, dtype=torch.double
        ),
        "dp_gather_replicate": partial(fake_dp_gather, is_partial=False),
        "dp_gather_partial": partial(fake_dp_gather, is_partial=True),
        "dp_scatter": fake_dp_scatter,
        "dp_reduce_scatter_tensor": fake_dp_reduce_scatter_tensor,
        "attn_tp_reduce_scatter_tensor": lambda out, x: (
            state().parallel.attn_tp_group.reduce_scatter_tensor(out, x)
        ),
        "attn_tp_all_gather_into_tensor": lambda out, x: (
            state().parallel.attn_tp_group.all_gather_into_tensor(out, x)
        ),
        "get_dp_global_num_tokens": lambda: state().dp_rows,
        "should_use_dp_reduce_scatterv": lambda: reduce_scatterv,
        "can_use_dp_reduce_scatter": lambda: True,
        "is_dp_attention_enabled": lambda: state().parallel.attn_dp_size > 1,
        "flashinfer_ar_fusion_applies": lambda n: False,
        "post_experts_output_is_complete": lambda **kw: False,
        "post_experts_reduction_group": lambda: state().parallel.tp_group,
        "get_lora": lambda: SimpleNamespace(enable_lora=False),
        "get_exec": lambda: SimpleNamespace(
            comm=SimpleNamespace(
                enable_quant_communications=False,
                boundary_reduction="rs+rsv" if use_reduce_scatter else "ar",
            )
        ),
        "get_attn_tp_context": lambda: SimpleNamespace(
            input_scattered=False, set_attn_inputs=lambda x: None
        ),
        "use_symmetric_memory": lambda group, disabled=False: nullcontext(),
        "is_allocation_symmetric": lambda: False,
    }
    with ExitStack() as stack:
        stack.enter_context(planning(lambda: state().parallel, a2a=a2a))
        for name, value in replaced.items():
            if any(hasattr(m, name) for m in COMMUNICATOR_MODULES):
                stack.enter_context(patch_communicator(name, value))
        # What the MoE declares its skipped reduction leaves, read in its module.
        for name, value in (
            ("get_parallel", lambda: state().parallel),
            ("get_moe_a2a_backend", comm_layout.get_moe_a2a_backend),
            (
                "post_experts_output_is_complete",
                replaced["post_experts_output_is_complete"],
            ),
            ("post_experts_reduction_group", replaced["post_experts_reduction_group"]),
            ("get_lora", replaced["get_lora"]),
            ("get_exec", replaced["get_exec"]),
        ):
            stack.enter_context(patch.object(moe_utils, name, value))
        yield


# Binary fractions, so partial sums add back to the value exactly.
WEIGHTS = {1: [1.0], 2: [0.25, 0.75], 4: [0.125, 0.25, 0.375, 0.25]}


def attention(x, state):
    """The attention output: 3 * x, as this rank's attention-TP partial."""
    return 3 * x * WEIGHTS[state.parallel.attn_tp_size][state.parallel.attn_tp_rank]


def dense_mlp(x, state):
    """A dense MLP on the TP group: 5 * x, as this rank's partial sum; the
    stage boundary completes it."""
    return 5 * x * WEIGHTS[state.parallel.tp_size][state.parallel.tp_rank]


def moe(x, state):
    """A MoE block not dispatched per DP shard: 5 * x, as this rank's partial
    sum over the MoE output's group; the stage boundary completes it."""
    return 5 * x * WEIGHTS[state.parallel.tp_size][state.parallel.tp_rank]


def reference(x):
    """(hidden, residual) after two layers of Norm / attention / FFN."""
    residual = x
    for _ in range(2):
        hidden = 2 * residual
        residual = 3 * hidden + residual
        ffn = 5 * (2 * residual)
        residual = ffn + residual
    # The last layer hands on its FFN output and the residual before it.
    return ffn, residual - ffn


class TestTwoLayers(CustomTestCase):
    def run_world(
        self,
        *,
        attn_dp,
        attn_tp,
        rows,
        padding,
        reduce_scatterv,
        use_reduce_scatter,
        sparse=(False, False),
        a2a=False,
    ):
        tp = attn_dp * attn_tp
        world = World(tp)
        WORLD[0] = world
        tp_group = Group(world, "tp", range(tp))
        attn_tp_groups = [
            tp_group
            if attn_tp == tp
            else Group(world, f"attn_tp{d}", range(d * attn_tp, (d + 1) * attn_tp))
            for d in range(attn_dp)
        ]
        max_len = padding == "max_len"
        # Max-len padding pads every DP rank to one length that attention TP tiles.
        local_len = -(-max(rows) // attn_tp) * attn_tp if max_len else None
        offsets = (
            [d * local_len for d in range(attn_dp)]
            if max_len
            else [sum(rows[:d]) for d in range(attn_dp)]
        )
        global_rows = attn_dp * local_len if max_len else sum(rows)
        generator = torch.Generator().manual_seed(0)
        embeddings = [
            torch.randint(-4, 4, (n, HIDDEN), generator=generator).double()
            for n in rows
        ]
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_context_parallel_extend=lambda: False,
                is_decode_or_idle=lambda: True,
            ),
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: max_len),
            global_dp_buffer_len=global_rows,
            # Without attention DP the FFN exit counts this rank's tokens.
            input_ids=torch.zeros(rows[0]),
        )
        states = []
        for rank in range(tp):
            d, t = divmod(rank, attn_tp)
            states.append(
                SimpleNamespace(
                    rank=rank,
                    parallel=parallel_of(
                        attn_dp=attn_dp,
                        attn_tp=attn_tp,
                        tp_rank=rank,
                        attn_tp_rank=t,
                        tp_group=tp_group,
                        attn_tp_group=attn_tp_groups[d],
                    ),
                    flags=ForwardFlags(),
                    calls=[],
                    dp=d,
                    rows=rows[d],
                    offset=offsets[d],
                    local_rows=local_len or rows[d],
                    global_rows=global_rows,
                    dp_rows=[local_len] * attn_dp if max_len else list(rows),
                )
            )

        def forward(rank):
            s = states[rank]
            layers = [
                make_test_stages(
                    **layer_case(
                        i, 2, sparse=sparse[i], previous_sparse=i > 0 and sparse[i - 1]
                    ),
                    attention_norm=Norm(),
                    ffn_norm=Norm(),
                )
                for i in range(2)
            ]
            hidden = torch.zeros(s.local_rows, HIDDEN).double()
            hidden[: s.rows] = embeddings[s.dp]
            residual = None
            handed_on = []
            for layer_index, layer in enumerate(layers):
                hidden, residual = prepare_input(
                    layer.attn, hidden, residual, forward_batch
                )
                hidden = attention(hidden, s)
                hidden = residual.record(
                    hidden,
                    comm.PLAIN_ADD,
                    declared_sum=layer.ffn.plan.path_for(
                        forward_batch
                    ).entry.declared_sum,
                )
                hidden, residual = prepare_input(
                    layer.ffn, hidden, residual, forward_batch
                )
                with layer.ffn.plan.output.ffn_exit(
                    forward_batch, stream=ResidualStream()
                ) as ffn_exit:
                    if not sparse[layer_index]:
                        hidden = dense_mlp(hidden, s)
                    elif a2a:
                        # On this rank's slice; the combine completes the sum.
                        hidden = 5 * hidden
                    else:
                        hidden = moe(hidden, s)
                hidden, residual = finish_exit(ffn_exit, hidden, residual)
                handed_on.append(type(hidden))
            hidden, residual = residual.export(hidden)
            # The last a2a layer folds the residual into its output.
            if residual is not None:
                residual = residual[: s.rows]
            return hidden[: s.rows], residual, handed_on

        with running(
            reduce_scatterv=reduce_scatterv,
            a2a=a2a,
            use_reduce_scatter=use_reduce_scatter,
        ):
            results, errors = world.run(states, forward)
        for rank, error in enumerate(errors):
            if error is not None:
                raise AssertionError(f"rank {rank} raised") from error
        for rank, (hidden, residual, handed_on) in enumerate(results):
            want_hidden, want_residual = reference(embeddings[states[rank].dp])
            if residual is None:
                want_hidden, want_residual = want_hidden + want_residual, None
            torch.testing.assert_close(hidden, want_hidden, rtol=0, atol=0)
            self.assertIs(residual is None, want_residual is None)
            if residual is not None:
                torch.testing.assert_close(residual, want_residual, rtol=0, atol=0)
        # Every rank ran the same collectives.
        self.assertEqual(len({tuple(s.calls) for s in states if s.dp == 0}), 1)
        return results

    def test_rows_come_back_to_each_rank(self):
        for (
            attn_dp,
            attn_tp,
        ), rows, padding, use_reduce_scatter, sparse in itertools.product(
            ((2, 2), (4, 1), (2, 1), (1, 2), (1, 4)),
            ("ragged", "idle"),
            ("sum_len", "max_len"),
            (False, True),
            ((False, False), (False, True), (True, True)),
        ):
            token_rows = {
                ("ragged", 1): [3],
                ("idle", 1): [0],
                ("ragged", 2): [3, 1],
                ("idle", 2): [2, 0],
                ("ragged", 4): [2, 3, 1, 1],
                ("idle", 4): [2, 0, 3, 1],
            }[rows, attn_dp]
            for reduce_scatterv, a2a in itertools.product(
                (False, True) if attn_tp == 1 and attn_dp > 1 else (False,),
                (False, True) if any(sparse) else (False,),
            ):
                if reduce_scatterv and a2a:
                    continue
                with self.subTest(
                    attn_dp=attn_dp,
                    attn_tp=attn_tp,
                    rows=token_rows,
                    padding=padding,
                    use_reduce_scatter=use_reduce_scatter,
                    reduce_scatterv=reduce_scatterv,
                    sparse=sparse,
                    a2a=a2a,
                ):
                    results = self.run_world(
                        attn_dp=attn_dp,
                        attn_tp=attn_tp,
                        rows=token_rows,
                        padding=padding,
                        reduce_scatterv=reduce_scatterv,
                        use_reduce_scatter=use_reduce_scatter,
                        sparse=sparse,
                        a2a=a2a,
                    )
                    first_layer_hands_on = results[0][2][0]
                    # Disabling optional RS still permits an ordinary AR at
                    # the next boundary. The actual owed work travels with the value.
                    # Without attention DP an empty batch completes its own sum.
                    # A MoE dispatched per DP shard hands on a complete value.
                    # Otherwise the reduce-scatter back to this rank's tokens
                    # can be left to the next layer; the all-reduce only
                    # without an a2a backend.
                    has_tokens = attn_dp > 1 or sum(token_rows) > 0
                    reduce_scatter_left = (
                        use_reduce_scatter
                        and attn_dp > 1
                        and (padding == "max_len" or reduce_scatterv)
                    )
                    owes = (
                        has_tokens
                        and not (sparse[0] and a2a)
                        and (reduce_scatter_left or not a2a)
                    )
                    self.assertIs(
                        first_layer_hands_on,
                        OwedOutput if owes else torch.Tensor,
                    )


class RecordingGroup(Group):
    """A Group that also records which collective each call runs."""

    def all_reduce(self, x):
        state().ops.append("all_reduce")
        return super().all_reduce(x)

    def reduce_scatter_tensor(self, output, input):
        state().ops.append("reduce_scatter")
        return super().reduce_scatter_tensor(output, input)

    def all_gather_into_tensor(self, output, input):
        state().ops.append("all_gather")
        return super().all_gather_into_tensor(output, input)


class TestCompleteOutputsOnInputScatteredBatches(CustomTestCase):
    """On an input-scattered batch an FFN that hands on a complete output, one
    its compute summed or the next stream it wrote itself, gets no further
    sum, at its exit or at the next attention's entry. The next attention
    still keeps this rank's slice of the residual and takes every row of its
    input, as after an FFN whose output owes its sum."""

    ATTN_TP = 2
    ROWS = 4

    def run_ranks(self, output, *, reduction, qkv_hook):
        tp = self.ATTN_TP
        world = World(tp)
        WORLD[0] = world
        group = RecordingGroup(world, "tp", range(tp))
        x = torch.arange(1.0, self.ROWS * HIDDEN + 1, dtype=torch.double)
        x = x.reshape(self.ROWS, HIDDEN)
        # Norm doubles; the attention is 3x and the FFN 5x of its input.
        before_ffn = x + 3 * (2 * x)
        after_ffn = 5 * (2 * before_ffn) + before_ffn
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_context_parallel_extend=lambda: False,
                is_decode_or_idle=lambda: False,
                is_extend=lambda: True,
            ),
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
            global_dp_buffer_len=self.ROWS,
            input_ids=torch.zeros(self.ROWS),
        )
        ffn_declaration = {
            "summed by its compute": dict(output_complete=True),
            "written at its exit": dict(update=REPLACE_AT_EXIT),
            "owing its sum": {},
        }[output]
        states = [
            SimpleNamespace(
                rank=rank,
                parallel=parallel_of(
                    attn_dp=1,
                    attn_tp=tp,
                    tp_rank=rank,
                    attn_tp_rank=rank,
                    tp_group=group,
                    attn_tp_group=group,
                    enable_attn_tp_input_scattered=True,
                ),
                flags=ForwardFlags(),
                calls=[],
                ops=[],
                attn_inputs=[],
            )
            for rank in range(tp)
        ]
        context = SimpleNamespace(
            input_scattered=True,
            is_dsa=False,
            set_attn_inputs=lambda inputs: state().attn_inputs.append(inputs),
        )

        def ffn(hidden, s):
            if output == "owing its sum":
                return dense_mlp(hidden, s)
            if output == "summed by its compute":
                return 5 * hidden
            # It adds the residual itself and writes the next stream.
            return 5 * hidden + before_ffn

        def build():
            hook = {"qkv_latent_func": lambda h, fb: 11 * h} if qkv_hook else {}
            with layer_stack():
                attention_1, ffn_1 = append_stages(
                    (declare_attn(), Norm()),
                    (declare_ffn(**ffn_declaration), Norm()),
                )
                attention_2, _ = append_stages(
                    (declare_attn(), Norm(), hook), (declare_ffn(), Norm())
                )
            return attention_1, ffn_1, attention_2

        def forward(rank):
            s = states[rank]
            attention_1, ffn_1, attention_2 = stages[rank]
            hidden, stream = prepare_input(
                attention_1, x * WEIGHTS[tp][rank], None, forward_batch
            )
            hidden = stream.record(
                attention(hidden, s),
                comm.PLAIN_ADD,
                declared_sum=ffn_1.entry(forward_batch).declared_sum,
            )
            hidden, stream = prepare_input(ffn_1, hidden, stream, forward_batch)
            with ffn_1.plan.output.ffn_exit(
                forward_batch, stream=ResidualStream()
            ) as ffn_exit:
                hidden = ffn(hidden, s)
            computed = len(s.ops)
            hidden, stream = finish_exit(ffn_exit, hidden, stream)
            hidden, stream = prepare_input(attention_2, hidden, stream, forward_batch)
            if qkv_hook:
                hidden = s.attn_inputs[-1].fetch_qkv_latent()
            return hidden, stream.residual, s.ops[computed:]

        with (
            running(reduce_scatterv=False, use_reduce_scatter=reduction == "rs"),
            patch_communicator("get_attn_tp_context", lambda: context),
        ):
            stages = []
            for s in states:
                # Each rank binds its own stages; the stack is not shared
                # between threads.
                world.local.state = s
                stages.append(build())
            results, errors = world.run(states, forward)
        for rank, error in enumerate(errors):
            if error is not None:
                raise AssertionError(f"rank {rank} raised") from error
        rows = self.ROWS // tp
        for rank, (hidden, residual, ops) in enumerate(results):
            want = 2 * after_ffn * (11 if qkv_hook else 1)
            torch.testing.assert_close(hidden, want, rtol=0, atol=0)
            torch.testing.assert_close(
                residual, after_ffn[rank * rows : (rank + 1) * rows], rtol=0, atol=0
            )
            sums = [op for op in ops if op != "all_gather"]
            self.assertEqual(len(sums), output == "owing its sum", ops)

    def test_a_complete_output_is_summed_no_further(self):
        for output, reduction, qkv_hook in itertools.product(
            ("summed by its compute", "written at its exit", "owing its sum"),
            ("ar", "rs"),
            (False, True),
        ):
            with self.subTest(output=output, reduction=reduction, qkv_hook=qkv_hook):
                self.run_ranks(output, reduction=reduction, qkv_hook=qkv_hook)


class TestTheFfnInputReduction(CustomTestCase):
    """With quantized communications a prefill reduces the FFN input quantized
    for a plain residual; MHC sums its streams in full precision."""

    def test_only_an_update_that_allows_it_reduces_quantized(self):
        exec_ = SimpleNamespace(
            comm=SimpleNamespace(
                enable_quant_communications=True, boundary_reduction="rs+rsv"
            )
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False)
        )
        for update, reduction in (
            (SimpleNamespace(quantized_sum=True), "quant"),
            (SimpleNamespace(quantized_sum=False), "full"),
        ):
            with self.subTest(update=update):
                read = SimpleNamespace(
                    update_and_read=lambda update, h, r, norm, **read_kwargs: (h, r)
                )
                calls = []
                with (
                    patch_communicator("get_exec", lambda: exec_),
                    patch_communicator(
                        "attention_tensor_model_parallel_quant_all_reduce",
                        lambda h: calls.append("quant") or h,
                    ),
                    patch_communicator(
                        "attention_tensor_model_parallel_all_reduce",
                        lambda h: calls.append("full") or h,
                    ),
                ):
                    comm_ops._reduce_update_read(
                        torch.ones(2, HIDDEN),
                        torch.ones(2, HIDDEN),
                        batch,
                        None,
                        gathers_residual=False,
                        fusions=(),
                        read=read,
                        update=update,
                    )
                self.assertEqual(calls, [reduction])


class TestNvfp4QuantizedReadGuard(CustomTestCase):
    """NVFP4 norm+quant fusion is gated on planned EntryPath.reads_quantized,
    so DP attention and any other post-read row movement always receive a plain
    bf16 tensor, while hooks and forced fused-op backends fall back to the norm."""

    def test_dp_attention_ffn_boundary_never_hands_dp_gather_a_tuple(self):
        from sglang.srt.layers.layernorm import GemmaRMSNorm

        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            residual_stream=None,
            attn_cp_metadata=None,
        )
        consumer = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        for sparse, keep_bf16 in ((False, False), (True, True)):
            with self.subTest(sparse=sparse, keep_bf16=keep_bf16):
                ffn_read = NormQuantReadout(
                    nvfp4_consumer=consumer,
                    nvfp4_keep_bf16=keep_bf16,
                )
                norm = GemmaRMSNorm(HIDDEN).to(dtype=torch.bfloat16)
                norm._forward_method = norm.forward_cuda
                parallel = parallel_of(attn_dp=2, attn_tp=1)
                gathered_inputs = []

                def check_dp_gather(h, fb, cp_shard_counts=None):
                    self.assertIsInstance(h, torch.Tensor)
                    gathered_inputs.append(h)
                    return h

                with (
                    planning(parallel),
                    patch_communicator("get_parallel", lambda: parallel),
                    patch_communicator("dp_gather", check_dp_gather),
                    patch_communicator(
                        "use_symmetric_memory", lambda g, disabled=False: nullcontext()
                    ),
                    patch_communicator("is_allocation_symmetric", lambda: False),
                    patch(
                        "sglang.kernels.ops.layernorm.rmsnorm_nvfp4_quant.fused_gemma_rmsnorm_nvfp4_quant",
                        side_effect=AssertionError("must not run before dp_gather"),
                    ),
                ):
                    with layer_stack():
                        attn_b, ffn_b = append_stages(
                            (declare_attn(read=NormQuantReadout()), Norm()),
                            (
                                declare_ffn(
                                    read=ffn_read,
                                    sparse=sparse,
                                    next_layer_sparse=sparse,
                                ),
                                norm,
                            ),
                        )
                    self.assertFalse(ffn_b.reads_quantized(batch))

                    stream = ResidualStream(torch.ones(2, HIDDEN, dtype=torch.bfloat16))
                    hidden = stream.record(
                        torch.ones(2, HIDDEN, dtype=torch.bfloat16), comm.PLAIN_ADD
                    )
                    batch.residual_stream = stream
                    norm._forward_method = norm.forward_native
                    out = ffn_b.prepare(hidden, batch)
                    self.assertIsInstance(out, torch.Tensor)
                    self.assertEqual(len(gathered_inputs), 1)
                    stream2 = ResidualStream(
                        torch.ones(2, HIDDEN, dtype=torch.bfloat16)
                    )
                    hidden2 = stream2.record(
                        torch.ones(2, HIDDEN, dtype=torch.bfloat16), comm.PLAIN_ADD
                    )
                    batch.residual_stream = stream2
                    with self.assertRaises(NotImplementedError):
                        ffn_b.prepare(hidden2, batch, quant_format="nvfp4")

    def test_non_dp_boundary_uses_planned_default_and_respects_hooks_and_forced_backend(
        self,
    ):
        from sglang.kernels.fused_op import set_fused_op_backend
        from sglang.kernels.spec import KernelBackend
        from sglang.srt.layers.layernorm import GemmaRMSNorm

        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            residual_stream=None,
            attn_cp_metadata=None,
        )
        consumer = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        norm = GemmaRMSNorm(HIDDEN).to(dtype=torch.bfloat16)
        ffn_read = NormQuantReadout(nvfp4_consumer=consumer, nvfp4_keep_bf16=False)
        parallel = parallel_of(attn_dp=1, attn_tp=1)
        fake_fp4 = (
            torch.zeros(2, 2, dtype=torch.uint8),
            torch.zeros(128, 4, dtype=torch.uint8),
        )

        with (
            planning(parallel),
            patch_communicator("get_parallel", lambda: parallel),
            patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.can_run_nvfp4_norm_quant",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.quantization.nvfp4_norm_quant_fusion.get_nvfp4_input_scale",
                return_value=torch.ones(1, dtype=torch.float32),
            ),
            patch(
                "sglang.kernels.ops.layernorm.rmsnorm_nvfp4_quant.fused_gemma_rmsnorm_nvfp4_quant",
                return_value=(fake_fp4, None),
            ),
        ):
            with layer_stack():
                attn_b, ffn_b = append_stages(
                    (declare_attn(read=NormQuantReadout()), Norm()),
                    (declare_ffn(read=ffn_read, sparse=False), norm),
                )
            self.assertTrue(attn_b.reads_quantized(batch))
            self.assertTrue(ffn_b.reads_quantized(batch))

            # Non-DP prepare automatically requests planned default_quant_format="nvfp4"
            # and caches norm._forward_method once when fusion wins.
            norm._forward_method = None
            with patch.object(
                norm, "_resolve_forward_method", return_value=norm.forward_cuda
            ) as resolve_mock:
                for _ in range(2):
                    stream = ResidualStream(torch.ones(2, HIDDEN, dtype=torch.bfloat16))
                    hidden = stream.record(
                        torch.ones(2, HIDDEN, dtype=torch.bfloat16), comm.PLAIN_ADD
                    )
                    batch.residual_stream = stream
                    quant_out = ffn_b.prepare(hidden, batch)
                    self.assertIs(quant_out, fake_fp4)
            self.assertEqual(resolve_mock.call_count, 1)
            self.assertEqual(norm._forward_method, norm.forward_cuda)

            # Direct read with quant_format="" still returns a plain bf16 tensor.
            norm._forward_method = norm.forward_native
            x = torch.ones(2, HIDDEN, dtype=torch.bfloat16)
            res = torch.ones(2, HIDDEN, dtype=torch.bfloat16)
            plain_out, _ = ffn_read.update_and_read(
                comm.PLAIN_ADD, x.clone(), res.clone(), norm, quant_format=""
            )
            self.assertIsInstance(plain_out, torch.Tensor)

            # Forward hook on norm bypasses fused NVFP4 path and fires the hook.
            norm._forward_method = norm.forward_cuda
            hook_fired = []
            handle = norm.register_forward_hook(
                lambda m, inp, out: hook_fired.append(1)
            )
            try:
                with patch.object(norm, "_forward_impl", norm.forward_native):
                    hook_out, _ = ffn_read.update_and_read(
                        comm.PLAIN_ADD,
                        x.clone(),
                        res.clone(),
                        norm,
                        quant_format="nvfp4",
                    )
                self.assertIsInstance(hook_out, torch.Tensor)
                self.assertEqual(hook_fired, [1])
            finally:
                handle.remove()

            # Forced fused-op backend (SGLANG_FORCE_FUSED_OP_BACKEND=torch) falls back.
            set_fused_op_backend(KernelBackend.TORCH)
            try:
                with patch.object(norm, "_forward_impl", norm.forward_native):
                    forced_out, _ = ffn_read.update_and_read(
                        comm.PLAIN_ADD,
                        x.clone(),
                        res.clone(),
                        norm,
                        quant_format="nvfp4",
                    )
                self.assertIsInstance(forced_out, torch.Tensor)
            finally:
                set_fused_op_backend(None)


class TestIHCGates(CustomTestCase):
    def test_each_stage_consumes_its_own_post_gate(self):
        def update(output, streams, gate):
            return streams + gate * output

        state = IHCState(
            expand=torch.clone,
            attn_pre=lambda x, norm: (x, 2, x),
            ffn_pre=lambda x, norm: (x, 3, x),
            attn_post=update,
            ffn_post=update,
        )
        x = torch.ones(2, 4)
        _, residual = state.read_attn_input(x)
        hidden, residual = state.update_and_read_ffn_input(x, residual)
        torch.testing.assert_close(hidden, 3 * x)
        torch.testing.assert_close(state.apply_ffn_post(x, residual), 6 * x)


if __name__ == "__main__":
    unittest.main()
