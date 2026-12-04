import contextlib
import types
import unittest
from functools import partial
from unittest.mock import MagicMock, patch

import msgspec
import torch

from sglang.srt.layers import layer_boundary as comm
from sglang.srt.layers.layer_boundary import (
    Layout,
    OutputContract,
    SumGroup,
)
from sglang.srt.layers.layer_boundary import ops as transport_ops
from sglang.srt.layers.layer_boundary import prepare as comm_ops
from sglang.srt.layers.layer_boundary.contracts import BatchVariant, StageKind
from sglang.srt.layers.layer_boundary.exit import (
    _sum_deferral_allowed,
    exit_facts,
)
from sglang.srt.layers.layer_boundary.ops import keep_output
from sglang.srt.layers.moe import (
    can_merge_post_experts_all_reduce,
    deferred_post_experts_all_reduce,
    post_experts_all_reduce,
)
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.test.boundary_fixtures import identity_input, sp_region_steps, stub_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _steps(*, output=None, returns_over_dp=False, ffn_sum_is_movable=True):
    return comm.StagePath(
        entry=comm.EntryPath(
            prepare=partial(
                comm_ops._run_entry,
                step=partial(
                    comm_ops._update_read,
                    pre_move=None,
                    enters_stack=False,
                    read=comm.NORM_QUANT_READOUT,
                    update=comm.PLAIN_ADD,
                ),
                carried_fusions=(),
            ),
            input_rows=comm.Layout(frozenset()),
            input_move=identity_input,
            attn_input_adapter=comm_ops._attn_input_default,
        ),
        output=output
        or OutputContract(
            Layout(frozenset()), group=SumGroup.TP if ffn_sum_is_movable else None
        ),
        returns_over_dp=returns_over_dp,
        output_move=None if returns_over_dp else keep_output,
    )


def _fake_communicator(ffn_sum_is_movable=True):
    communicator = stub_plan()
    communicator._speculative_algo = None
    # An FFN gathered over MoE-CP or on each rank's own rows has no movable sum.
    communicator.paths[BatchVariant.ORDINARY] = _steps(
        ffn_sum_is_movable=ffn_sum_is_movable
    )
    communicator.paths[BatchVariant.SEQUENCE_PARALLEL] = None
    communicator.paths[BatchVariant.INPUT_SCATTERED] = None
    communicator.paths[BatchVariant.CONTEXT_PARALLEL] = None
    communicator.terminal = False
    return communicator


@contextlib.contextmanager
def _recorded_all_reduces(called, *, moe_ep_size, moe_tp_size, moe_dp_size):
    """Log which group each all-reduce helper reduces over, under a fixed topo."""

    def record(name):
        return lambda x: called.append(name) or x

    with (
        patch(
            "sglang.srt.distributed.communication_op.tensor_model_parallel_all_reduce",
            side_effect=record("tp"),
        ),
        patch(
            "sglang.srt.distributed.communication_op.moe_expert_parallel_all_reduce",
            side_effect=record("ep"),
        ),
        patch(
            "sglang.srt.distributed.communication_op.moe_tensor_model_parallel_all_reduce",
            side_effect=record("moe_tp"),
        ),
        get_parallel().override(
            moe_ep_size=moe_ep_size,
            moe_tp_size=moe_tp_size,
            moe_dp_size=moe_dp_size,
            tp_size=moe_ep_size * moe_tp_size * moe_dp_size,
        ),
    ):
        yield


class TestPostExpertsAllReduceMerge(CustomTestCase):
    """The two post-experts reductions collapse into one _TP reduction.

    _MOE_EP and _MOE_TP are orthogonal subgroups of _TP, so with
    moe_dp_size == 1 reducing over each in turn equals one _TP reduction --
    one collective instead of two. With moe_dp_size > 1 they cover only part of
    _TP and merging would sum across DP replicas, which hold different tokens.
    """

    def _calls(self, *, moe_ep_size, moe_tp_size, moe_dp_size=1, skip=False):
        called = []
        with (
            patch.object(
                moe_utils, "should_skip_post_experts_all_reduce", return_value=skip
            ),
            _recorded_all_reduces(
                called,
                moe_ep_size=moe_ep_size,
                moe_tp_size=moe_tp_size,
                moe_dp_size=moe_dp_size,
            ),
        ):
            post_experts_all_reduce(torch.zeros(2, 2))
        return called

    def test_hybrid_issues_one_tp_reduction(self):
        self.assertEqual(self._calls(moe_ep_size=2, moe_tp_size=2), ["tp"])

    def test_moe_dp_keeps_the_two_step_form(self):
        # Server args reject moe_ep_size > 1 together with moe_tp_size > 1 and
        # moe_dp_size > 1 (they force ep_size * moe_dp_size == tp_size), so this
        # pins the guard rather than a topology that can be launched today.
        self.assertEqual(
            self._calls(moe_ep_size=2, moe_tp_size=2, moe_dp_size=2), ["ep", "moe_tp"]
        )

    def test_single_dimension_issues_one_reduction(self):
        self.assertEqual(self._calls(moe_ep_size=1, moe_tp_size=4), ["moe_tp"])
        self.assertEqual(self._calls(moe_ep_size=4, moe_tp_size=1), ["ep"])

    def test_skipped_when_deferred_to_fusion(self):
        self.assertEqual(self._calls(moe_ep_size=2, moe_tp_size=2, skip=True), [])


class TestFp4AllgatherAbsorbsPostExpertsReductions(CustomTestCase):
    """The flashinfer cutlass FP4 path reduce-scatters expert outputs over _TP.

    Its standard dispatcher all-gathers tokens and reduce-scatters the expert
    outputs over _TP, which spans the whole EP group, so neither the EP nor the
    TP post-experts all-reduce may follow: each rank then holds its own
    DP-local tokens, whose counts differ across ranks.
    """

    def _calls(self, *, fp4_allgather, moe_ep_size, moe_tp_size):
        called = []
        # Pin the gate's other skip reasons off so only the FP4 path decides.
        no_a2a = MagicMock()
        no_a2a.is_flashinfer.return_value = False
        no_a2a.is_pplx.return_value = False
        no_a2a.is_flashinfer_megamoe.return_value = False
        no_a2a.is_mscclpp.return_value = False
        with (
            patch.object(moe_utils, "should_skip_mlp_all_reduce", return_value=False),
            patch.object(moe_utils, "get_moe_a2a_backend", return_value=no_a2a),
            patch.object(
                moe_utils,
                "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=fp4_allgather,
            ),
            _recorded_all_reduces(
                called,
                moe_ep_size=moe_ep_size,
                moe_tp_size=moe_tp_size,
                moe_dp_size=1,
            ),
            get_parallel().override(dwdp_size=1),
        ):
            post_experts_all_reduce(torch.zeros(2, 2))
        return called

    def test_pure_ep_issues_no_reduction(self):
        self.assertEqual(
            self._calls(fp4_allgather=True, moe_ep_size=4, moe_tp_size=1), []
        )
        self.assertEqual(
            self._calls(fp4_allgather=False, moe_ep_size=4, moe_tp_size=1), ["ep"]
        )

    def test_pure_tp_issues_no_reduction(self):
        self.assertEqual(
            self._calls(fp4_allgather=True, moe_ep_size=1, moe_tp_size=4), []
        )


class TestDeferredPostExpertsAllReduce(CustomTestCase):
    """The inline fallback must reduce over the same peers the fused kernel would.

    _MOE_TP holds a single rank under pure EP, so reducing over it there is a
    no-op that drops the deferred reduction instead of performing it.
    """

    def _calls(self, *, moe_ep_size, moe_tp_size, moe_dp_size=1):
        called = []

        def group(name):
            return types.SimpleNamespace(all_reduce=lambda x: called.append(name) or x)

        parallel = types.SimpleNamespace(
            moe_ep_size=moe_ep_size,
            moe_tp_size=moe_tp_size,
            moe_dp_size=moe_dp_size,
            tp_group=group("tp"),
            moe_ep_group=group("ep"),
            moe_tp_group=group("moe_tp"),
        )
        with patch.object(moe_utils, "get_parallel", return_value=parallel):
            deferred_post_experts_all_reduce(torch.zeros(2, 2))
        return called

    def test_hybrid_reduces_over_tp(self):
        self.assertEqual(self._calls(moe_ep_size=2, moe_tp_size=2), ["tp"])

    def test_pure_ep_reduces_over_ep(self):
        self.assertEqual(self._calls(moe_ep_size=4, moe_tp_size=1), ["ep"])

    def test_pure_tp_reduces_over_moe_tp(self):
        self.assertEqual(self._calls(moe_ep_size=1, moe_tp_size=4), ["moe_tp"])

    def test_moe_dp_reduces_over_moe_tp(self):
        self.assertEqual(
            self._calls(moe_ep_size=1, moe_tp_size=2, moe_dp_size=2), ["moe_tp"]
        )


class TestCanMergePostExpertsAllReduce(CustomTestCase):
    def _can_merge(self, *, moe_ep_size, moe_tp_size, moe_dp_size=1):
        with get_parallel().override(
            moe_ep_size=moe_ep_size,
            moe_tp_size=moe_tp_size,
            moe_dp_size=moe_dp_size,
            tp_size=moe_ep_size * moe_tp_size * moe_dp_size,
        ):
            return can_merge_post_experts_all_reduce()

    def test_hybrid_ep_tp_merges(self):
        self.assertTrue(self._can_merge(moe_ep_size=2, moe_tp_size=2))

    def test_single_dimension_does_not_merge(self):
        self.assertFalse(self._can_merge(moe_ep_size=1, moe_tp_size=4))
        self.assertFalse(self._can_merge(moe_ep_size=4, moe_tp_size=1))


class TestResolveFusionGroup(CustomTestCase):
    """EP2/MoE-TP2/DP1 (e.g. DeepSeek-V4-Flash with --tp-size 4 --ep-size 2) must
    resolve to the _TP group with world_size=4 and the TP rank."""

    def _resolve(self, *, moe_ep_size, moe_tp_size, moe_dp_size=1, tp_rank=0):
        from sglang.srt.layers.flashinfer_comm_fusion import (
            resolve_fusion_group,
            resolve_fusion_world_size,
        )

        tp_size = moe_ep_size * moe_tp_size * moe_dp_size
        fake_tp_group = MagicMock(
            name="tp_group", world_size=tp_size, rank_in_group=tp_rank
        )
        fake_ep_group = MagicMock(
            name="ep_group",
            world_size=moe_ep_size,
            rank_in_group=tp_rank % moe_ep_size,
        )
        fake_moe_tp_group = MagicMock(
            name="moe_tp_group",
            world_size=moe_tp_size,
            rank_in_group=tp_rank % moe_tp_size,
        )

        with get_parallel().override(
            moe_ep_size=moe_ep_size,
            moe_tp_size=moe_tp_size,
            moe_dp_size=moe_dp_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
            moe_ep_rank=tp_rank % moe_ep_size,
            moe_tp_rank=tp_rank % moe_tp_size,
            tp_group=fake_tp_group,
            moe_ep_group=fake_ep_group,
            moe_tp_group=fake_moe_tp_group,
        ):
            ws = resolve_fusion_world_size(use_attn_tp_group=False)
            group_tuple = resolve_fusion_group(use_attn_tp_group=False)
        return ws, group_tuple, (fake_tp_group, fake_ep_group, fake_moe_tp_group)

    def test_hybrid_ep2_tp2_dp1_resolves_to_tp_ws4(self):
        # EP2/MoE-TP2/DP1 (DeepSeek-V4-Flash on 4 GPUs): workspace must sit on
        # _TP (ws=4) so the fused kernel reduces over all 4 peers.
        ws, (size, rank, group), (tp_grp, ep_grp, moe_tp_grp) = self._resolve(
            moe_ep_size=2, moe_tp_size=2, moe_dp_size=1, tp_rank=3
        )
        self.assertEqual(ws, 4)
        self.assertEqual(size, 4)
        self.assertEqual(rank, 3)
        self.assertIs(group, tp_grp)

    def test_pure_ep_resolves_to_ep_group(self):
        ws, (size, rank, group), (tp_grp, ep_grp, moe_tp_grp) = self._resolve(
            moe_ep_size=4, moe_tp_size=1, moe_dp_size=1, tp_rank=2
        )
        self.assertEqual(ws, 4)
        self.assertEqual(size, 4)
        self.assertIs(group, ep_grp)

    def test_pure_tp_resolves_to_moe_tp_group(self):
        ws, (size, rank, group), (tp_grp, ep_grp, moe_tp_grp) = self._resolve(
            moe_ep_size=1, moe_tp_size=4, moe_dp_size=1, tp_rank=1
        )
        self.assertEqual(ws, 4)
        self.assertEqual(size, 4)
        self.assertIs(group, moe_tp_grp)


class TestFuseMlpAllReduceGate(CustomTestCase):
    """Fusion is allowed only when one group covers the whole reduction.

    The fused residual+LN reduces over a single group. Hybrid EP+TP produces two
    reductions over disjoint groups; merging collapses them to one _TP reduction
    that the fused kernel can absorb. When merging does not apply
    (moe_dp_size > 1) there is no such group and fusion must stay off --
    otherwise the fused reduce covers half the peers and silently under-reduces.
    """

    def _should_fuse(
        self,
        *,
        moe_ep_size,
        moe_tp_size,
        moe_dp_size=1,
        ffn_sum_is_movable=True,
    ):
        forward_batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE, input_ids=types.SimpleNamespace(shape=(8,))
        )
        with (
            patch_communicator("is_enable_moe_cp_allgather", return_value=False),
            patch_communicator("flashinfer_ar_fusion_applies", return_value=True),
            patch_communicator(
                "get_attn_tp_context",
                return_value=types.SimpleNamespace(input_scattered=False),
            ),
            get_parallel().override(
                moe_ep_size=moe_ep_size,
                moe_tp_size=moe_tp_size,
                moe_dp_size=moe_dp_size,
                tp_size=moe_ep_size * moe_tp_size * moe_dp_size,
            ),
        ):
            communicator = _fake_communicator(ffn_sum_is_movable)
            return _sum_deferral_allowed(
                communicator,
                communicator.path_for(forward_batch).output,
                scattered=False,
            )

    def test_hybrid_ep_tp_fuses_when_mergeable(self):
        self.assertTrue(self._should_fuse(moe_ep_size=2, moe_tp_size=2))

    def test_hybrid_ep_tp_does_not_fuse_when_moe_dp_blocks_the_merge(self):
        # Same caveat as test_moe_dp_keeps_the_two_step_form: unreachable today,
        # kept so a future relaxation cannot silently re-enable fusion over a
        # reduction that no single group covers.
        self.assertFalse(self._should_fuse(moe_ep_size=2, moe_tp_size=2, moe_dp_size=2))

    def test_pure_tp_still_fuses(self):
        self.assertTrue(self._should_fuse(moe_ep_size=1, moe_tp_size=4))

    def test_pure_ep_still_fuses(self):
        self.assertTrue(self._should_fuse(moe_ep_size=4, moe_tp_size=1))

    def test_a_layer_gathered_over_moe_cp_does_not_fuse(self):
        # Fusion skips the exit's completion, which holds the CP scatter; a dense
        # layer gathered over the MoE-CP group (moe_dp_size == attn_cp_size) is
        # not caught by the is_enable_moe_cp_allgather gate.
        self.assertFalse(
            self._should_fuse(moe_ep_size=1, moe_tp_size=4, ffn_sum_is_movable=False)
        )


class TestDeferFfnReduction(CustomTestCase):
    """The FFN leaves its sum to the next layer whenever the next layer runs the
    all-reduce the FFN would have: fused when the kernel takes the batch, and
    otherwise the same full-precision TP all-reduce."""

    def _should_defer(
        self,
        *,
        fused=False,
        dp_attention=False,
        a2a_none=True,
        output_complete=False,
        quant_communications=False,
        reduce_scatter=False,
        is_last_layer=False,
        batch_size=8,
        shared_expert_tp1=False,
        lora=False,
        tp_group=True,
        global_tokens=8,
        scatters_to_local_tokens=True,
        step=None,
        sp_active=False,
    ):
        tp_group_object = object()
        communicator = _fake_communicator()
        communicator.terminal = is_last_layer
        communicator.paths[BatchVariant.SEQUENCE_PARALLEL] = (
            sp_region_steps() if sp_active else None
        )
        communicator.paths[BatchVariant.INPUT_SCATTERED] = None
        communicator.paths[BatchVariant.CONTEXT_PARALLEL] = None
        communicator.paths[BatchVariant.ORDINARY] = _steps(
            output=OutputContract(
                Layout(frozenset()),
                group=SumGroup.MOE_OUTPUT,
                may_reduce_scatter=True,
                may_reduce_scatterv=True,
            ),
            returns_over_dp=scatters_to_local_tokens,
        )
        forward_batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            input_ids=types.SimpleNamespace(shape=(batch_size,)),
            global_dp_buffer_len=global_tokens,
            residual_stream=types.SimpleNamespace(residual=torch.ones(batch_size, 4)),
        )
        with (
            patch_communicator("_select_dp_reduce_scatter", return_value=step),
            get_forward().scoped(sp_active=sp_active),
            patch_communicator("is_enable_moe_cp_allgather", return_value=False),
            patch_communicator("flashinfer_ar_fusion_applies", return_value=fused),
            patch_communicator("_use_aiter", False),
            patch_communicator(
                "post_experts_reduction_group",
                return_value=tp_group_object if tp_group else object(),
            ),
            patch_communicator(
                "get_lora", return_value=types.SimpleNamespace(enable_lora=lora)
            ),
            patch_communicator(
                "get_exec",
                return_value=types.SimpleNamespace(
                    comm=types.SimpleNamespace(
                        enable_quant_communications=quant_communications
                    )
                ),
            ),
            patch_communicator(
                "get_attn_tp_context",
                return_value=types.SimpleNamespace(input_scattered=False),
            ),
            patch_communicator("is_dp_attention_enabled", return_value=dp_attention),
            patch_communicator(
                "get_moe_a2a_backend",
                return_value=types.SimpleNamespace(is_none=lambda: a2a_none),
            ),
            # What the MoE declares its skipped reduction leaves.
            patch.object(
                moe_utils,
                "get_moe_a2a_backend",
                return_value=types.SimpleNamespace(is_none=lambda: a2a_none),
            ),
            patch.object(
                moe_utils,
                "post_experts_output_is_complete",
                return_value=output_complete,
            ),
            patch.object(
                moe_utils,
                "get_exec",
                return_value=types.SimpleNamespace(
                    comm=types.SimpleNamespace(
                        enable_quant_communications=quant_communications
                    )
                ),
            ),
            patch.object(
                moe_utils.envs.SGLANG_SHARED_EXPERT_TP1,
                "get",
                return_value=shared_expert_tp1,
            ),
            patch.object(
                moe_utils,
                "get_lora",
                return_value=types.SimpleNamespace(enable_lora=lora),
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_tp_size=4,
                moe_dp_size=1,
                tp_size=4,
                tp_group=tp_group_object,
            ),
            patch.object(
                moe_utils,
                "get_parallel",
                return_value=types.SimpleNamespace(
                    moe_ep_size=1, moe_tp_size=4, tp_group=tp_group_object
                ),
            ),
            patch.object(
                moe_utils,
                "post_experts_reduction_group",
                return_value=tp_group_object if tp_group else object(),
            ),
        ):
            # What the exit decides from fixed facts is recorded on the path.
            path = communicator.paths[BatchVariant.ORDINARY]
            communicator.paths[BatchVariant.ORDINARY] = msgspec.structs.replace(
                path,
                exit=exit_facts(
                    StageKind.FFN, communicator, BatchVariant.ORDINARY, path
                ),
            )
            return communicator.output._defers_sum(
                forward_batch,
                communicator.output.plan.path_for(forward_batch),
                sum_in_reduce_scatter=reduce_scatter,
                dp_step=step,
            )

    def test_defers_whether_or_not_the_fused_kernel_takes_the_batch(self):
        self.assertTrue(self._should_defer(fused=True))
        self.assertTrue(self._should_defer(fused=False))

    def test_keeps_the_reduction_when_the_next_layer_would_run_a_different_one(
        self,
    ):
        for condition in (
            dict(a2a_none=False),
            dict(output_complete=True),
            dict(quant_communications=True),
            dict(reduce_scatter=True),
            dict(is_last_layer=True),
            dict(batch_size=0),
            dict(shared_expert_tp1=True),
            dict(lora=True),
            dict(tp_group=False),
        ):
            with self.subTest(**condition):
                self.assertFalse(self._should_defer(**condition))


class TestDeferFfnReductionUnderAttentionDp(CustomTestCase):
    """Under attention DP the next layer's input runs the all-reduce and then the
    scatter back to this rank's tokens that postprocess would have run."""

    _should_defer = TestDeferFfnReduction._should_defer

    def test_defers_when_postprocess_would_only_scatter(self):
        self.assertTrue(self._should_defer(dp_attention=True))

    def test_every_rank_decides_from_all_ranks_tokens(self):
        self.assertTrue(self._should_defer(dp_attention=True, batch_size=0))
        self.assertFalse(self._should_defer(dp_attention=True, global_tokens=0))

    def test_keeps_what_the_next_layer_input_cannot_run(self):
        for name, condition in (
            (
                "reduce-scatter",
                dict(step=transport_ops.dp_reduce_scatterv),
            ),
            (
                "MAX_LEN reduce-scatter",
                dict(step=transport_ops.dp_reduce_scatter),
            ),
            ("other postprocess", dict(scatters_to_local_tokens=False)),
            ("LayerNorm SP", dict(sp_active=True)),
        ):
            with self.subTest(name):
                self.assertFalse(self._should_defer(dp_attention=True, **condition))


class TestDeferredReductionGroup(CustomTestCase):
    """The MoE declares its skipped reduction one TP all-reduce only when it
    runs on the same group object the FFN would have reduced over; otherwise
    the FFN keeps its reduction."""

    def _runs_on_tp(
        self, *, moe_ep_size, moe_tp_size, ep_is_tp=True, moe_tp_is_tp=True
    ):
        tp_group = object()
        parallel = types.SimpleNamespace(
            moe_ep_size=moe_ep_size,
            moe_tp_size=moe_tp_size,
            moe_dp_size=1,
            tp_group=tp_group,
            moe_ep_group=tp_group if ep_is_tp else object(),
            moe_tp_group=tp_group if moe_tp_is_tp else object(),
        )
        with (
            patch.object(moe_utils, "get_parallel", return_value=parallel),
            patch.object(
                moe_utils,
                "get_moe_a2a_backend",
                return_value=types.SimpleNamespace(is_none=lambda: True),
            ),
            patch.object(
                moe_utils, "post_experts_output_is_complete", return_value=False
            ),
            patch.object(
                moe_utils,
                "get_exec",
                return_value=types.SimpleNamespace(
                    comm=types.SimpleNamespace(enable_quant_communications=False)
                ),
            ),
            patch.object(
                moe_utils,
                "get_lora",
                return_value=types.SimpleNamespace(enable_lora=False),
            ),
        ):
            return moe_utils.post_experts_sum_is_one_all_reduce()

    def test_pure_tp_and_pure_ep_reduce_over_the_tp_group(self):
        self.assertTrue(self._runs_on_tp(moe_ep_size=1, moe_tp_size=4))
        self.assertTrue(self._runs_on_tp(moe_ep_size=4, moe_tp_size=1))

    def test_a_separate_group_keeps_the_reduction_in_the_ffn(self):
        self.assertFalse(
            self._runs_on_tp(moe_ep_size=1, moe_tp_size=2, moe_tp_is_tp=False)
        )
        self.assertFalse(self._runs_on_tp(moe_ep_size=4, moe_tp_size=1, ep_is_tp=False))

    def test_hybrid_ep_tp_keeps_the_reduction_in_the_ffn(self):
        self.assertFalse(self._runs_on_tp(moe_ep_size=2, moe_tp_size=2))


if __name__ == "__main__":
    unittest.main()
