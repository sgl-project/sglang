import contextlib
import types
import unittest
from functools import partial
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.layers import layer_boundary as comm
from sglang.srt.layers.layer_boundary import (
    Layout,
    OutputContract,
    SumGroup,
)
from sglang.srt.layers.layer_boundary import prepare as comm_ops
from sglang.srt.layers.layer_boundary.contracts import BatchVariant, StageKind
from sglang.srt.layers.layer_boundary.exit import (
    exit_facts,
)
from sglang.srt.layers.layer_boundary.ops import keep_output
from sglang.srt.layers.moe import (
    post_experts_all_reduce,
)
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.test.boundary_fixtures import identity_input, sp_region_steps, stub_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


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

    def test_moe_dp_keeps_the_two_step_form(self):
        # Server args reject moe_ep_size > 1 together with moe_tp_size > 1 and
        # moe_dp_size > 1 (they force ep_size * moe_dp_size == tp_size), so this
        # pins the guard rather than a topology that can be launched today.
        self.assertEqual(
            self._calls(moe_ep_size=2, moe_tp_size=2, moe_dp_size=2), ["ep", "moe_tp"]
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
            patch_communicator("select_dp_return", return_value=step),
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


class TestDeferFfnReductionUnderAttentionDp(CustomTestCase):
    """Under attention DP the next layer's input runs the all-reduce and then the
    scatter back to this rank's tokens that postprocess would have run."""

    _should_defer = TestDeferFfnReduction._should_defer

    def test_every_rank_decides_from_all_ranks_tokens(self):
        self.assertTrue(self._should_defer(dp_attention=True, batch_size=0))
        self.assertFalse(self._should_defer(dp_attention=True, global_tokens=0))


if __name__ == "__main__":
    unittest.main()
