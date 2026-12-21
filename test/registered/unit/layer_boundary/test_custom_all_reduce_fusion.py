"""Push-plane provider selection, fallback, and terminal residual ownership."""

import sys
from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as car_v2
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.communication import ar_fusion
from sglang.srt.layers.layer_boundary import (
    NORM_QUANT_READOUT,
    PLAIN_ADD,
    Layout,
    UnreducedOutput,
)
from sglang.srt.layers.layer_boundary.fusions import custom_all_reduce_fusion as custom
from sglang.srt.layers.layer_boundary.fusions.cutedsl import CuteDSLFusion
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.layers.layer_boundary.prepare import _run_entry, _update_read
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.srt.layers.moe.moe_runner.triton import (
    is_triton_deferred_sum_enabled,
    triton_deferred_sum_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _norm(dtype=torch.bfloat16):
    return GemmaRMSNorm(8, eps=1e-6).to(dtype=dtype)


def _handoff(finish=None):
    return MoeDeferredFinalize(
        routed_output=torch.ones(4, 8, dtype=torch.bfloat16),
        expert_weights=torch.ones(2, 2),
        permuted_indices=torch.arange(4, dtype=torch.int32).view(2, 2),
        gated_shared_output=torch.ones(2, 8, dtype=torch.bfloat16),
        m=2,
        finish=finish or Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16)),
    )


@pytest.fixture
def provider(monkeypatch):
    """Real provider decisions with GPU kernels and process state replaced."""
    from sglang.srt import batch_invariant_ops

    group = SimpleNamespace(ranks=[0, 1, 2, 3])
    gates = SimpleNamespace(invariant=False, scattered=False, quant_comm=False)
    parallel = SimpleNamespace(tp_size=4, attn_tp_size=4, tp_group=group)
    monkeypatch.setattr(custom, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        custom,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_quant_communications=gates.quant_comm)
        ),
    )
    monkeypatch.setattr(
        custom,
        "get_attn_tp_context",
        lambda: SimpleNamespace(input_scattered=gates.scattered),
    )
    monkeypatch.setattr(custom, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(
        batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: gates.invariant
    )
    monkeypatch.setattr(custom, "can_fuse_all_reduce", lambda m, h: True)
    plain = Mock(return_value=(torch.ones(2, 8), torch.full((2, 8), 2.0)))
    finalize = Mock(return_value=(torch.ones(2, 8), torch.full((2, 8), 3.0)))
    monkeypatch.setattr(custom.ar_fusion, "all_reduce_residual_norm", plain)
    monkeypatch.setattr(
        custom.ar_fusion, "moe_finalize_all_reduce_residual_norm", finalize
    )
    rows = Layout(frozenset())
    plan = SimpleNamespace(
        norm=_norm(),
        terminal=False,
        incoming_residual_rows=rows,
        fused_input_rows=lambda batch: rows,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        can_run_tbo=False,
        input_ids=torch.zeros(2),
    )
    return SimpleNamespace(
        fusion=custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=True),
        plan=plan,
        batch=batch,
        group=group,
        parallel=parallel,
        gates=gates,
        plain=plain,
        finalize=finalize,
    )


# Each gate is a batch the push-plane kernel would reduce wrongly or nondeterministically.


def test_attention_dp_declines_ffn_input_fusion(provider):
    """The FFN input sum stays inside one attention-TP group; under attention DP
    the TP plane spans groups whose rows hold different requests."""
    provider.parallel.attn_tp_size = 2
    assert provider.fusion.ffn_input_fusions(provider.plan) == ()


def test_declined_sum_completes_once_before_normal_read(provider):
    p = provider
    p.batch.forward_mode = ForwardMode.EXTEND
    finish = Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16))
    owed = UnreducedOutput(
        torch.zeros(2, 8, dtype=torch.bfloat16),
        group=SimpleNamespace(all_reduce=finish, ranks=p.group.ranks),
    )
    residual = torch.full((2, 8), 2.0, dtype=torch.bfloat16)

    def read(x, residual=None, post_residual_addition=None):
        updated = x + residual
        return updated * 2, updated

    # Keep the provider and entry path, replacing only the ordinary norm.
    p.plan.norm.forward = read
    result, updated = _run_entry(
        owed,
        residual,
        p.batch,
        p.plan.norm,
        is_plain_add=True,
        step=partial(
            _update_read,
            pre_move=None,
            enters_stack=False,
            read=NORM_QUANT_READOUT,
            update=PLAIN_ADD,
        ),
        carried_fusions=p.fusion.attn_input_fusions(p.plan),
    )
    assert finish.call_count == 1
    torch.testing.assert_close(result, torch.full_like(residual, 6))
    torch.testing.assert_close(updated, torch.full_like(residual, 3))
    p.plain.assert_not_called()
    p.finalize.assert_not_called()


def test_final_norm_capture_owns_the_updated_residual(provider):
    p = provider
    p.fusion.final_norm_eps = p.plan.norm.variance_epsilon
    finish = Mock()
    stream = ResidualStream(torch.zeros(2, 8, dtype=torch.bfloat16))
    output = stream.record(_handoff(finish), PLAIN_ADD)
    p.batch.residual_stream = stream
    captures = AuxHiddenStateList()
    result = residual_batch.final_norm(
        output,
        p.batch,
        p.plan.norm,
        finalize_norm=p.fusion,
        capture=captures.capture,
    )
    normed, updated = p.finalize.return_value
    assert result is normed
    assert p.batch.residual_stream is None
    finish.assert_not_called()
    assert len(captures) == 1
    torch.testing.assert_close(captures[0], updated)
    updated.zero_()
    torch.testing.assert_close(captures[0], torch.full_like(updated, 3))


class TestCustomAllReduceFusionTopKSumAndRMSNorm(CustomTestCase):
    """RMSNorm terminal finalize, TopKSum handoffs, SM90 gating, and push-only IPC guard."""

    def _rms_norm(self, dtype=torch.bfloat16, **kwargs):
        return RMSNorm(8, eps=1e-6, **kwargs).to(dtype=dtype)

    def _make_provider_context(self, *, norm=None, hidden_size=8, can_fuse=True):
        group = SimpleNamespace(ranks=[0, 1, 2, 3])
        gates = SimpleNamespace(
            invariant=False,
            scattered=False,
            quant_comm=False,
            breakable=False,
            can_fuse=can_fuse,
        )
        parallel = SimpleNamespace(tp_size=4, attn_tp_size=4, tp_group=group)
        plain = Mock(
            return_value=(
                torch.ones(2, hidden_size, dtype=torch.bfloat16),
                torch.full((2, hidden_size), 2.0, dtype=torch.bfloat16),
            )
        )
        finalize = Mock(
            return_value=(
                torch.ones(2, hidden_size, dtype=torch.bfloat16),
                torch.full((2, hidden_size), 3.0, dtype=torch.bfloat16),
            )
        )
        topk_sum = Mock(
            return_value=(
                torch.full((2, hidden_size), 4.0, dtype=torch.bfloat16),
                torch.full((2, hidden_size), 5.0, dtype=torch.bfloat16),
            )
        )
        stack = ExitStack()
        stack.enter_context(patch.object(custom, "get_parallel", lambda: parallel))
        stack.enter_context(
            patch.object(
                custom,
                "get_exec",
                lambda: SimpleNamespace(
                    comm=SimpleNamespace(enable_quant_communications=gates.quant_comm)
                ),
            )
        )
        stack.enter_context(
            patch.object(
                custom,
                "get_attn_tp_context",
                lambda: SimpleNamespace(input_scattered=gates.scattered),
            )
        )
        stack.enter_context(
            patch.object(custom, "is_in_breakable_cuda_graph", lambda: gates.breakable)
        )
        stack.enter_context(
            patch(
                "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                lambda: gates.invariant,
            )
        )
        stack.enter_context(
            patch.object(custom, "can_fuse_all_reduce", lambda m, h: gates.can_fuse)
        )
        stack.enter_context(
            patch.object(custom.ar_fusion, "all_reduce_residual_norm", plain)
        )
        stack.enter_context(
            patch.object(
                custom.ar_fusion, "moe_finalize_all_reduce_residual_norm", finalize
            )
        )
        stack.enter_context(
            patch.object(
                custom.ar_fusion, "topk_sum_all_reduce_residual_norm", topk_sum
            )
        )
        rows = Layout(frozenset())
        plan = SimpleNamespace(
            norm=norm if norm is not None else self._rms_norm(),
            terminal=False,
            incoming_residual_rows=rows,
            fused_input_rows=lambda batch: rows,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            can_run_tbo=False,
            input_ids=torch.zeros(2),
        )
        ctx = SimpleNamespace(
            fusion=custom.CustomAllReduceFusion(
                hidden_size=hidden_size, defers_finalize=True
            ),
            plan=plan,
            batch=batch,
            group=group,
            parallel=parallel,
            gates=gates,
            plain=plain,
            finalize=finalize,
            topk_sum=topk_sum,
        )
        return stack, ctx

    def test_install_terminal_finalize_supports_bf16_rmsnorm_and_declines_invalid(self):
        fusion = custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=True)
        layer = SimpleNamespace(ffn_boundary=SimpleNamespace(fusions=fusion))

        self.assertIsNone(custom.install_terminal_finalize([], self._rms_norm()))

        # Unsupported RMSNorm variants must be declined.
        for bad_norm in (
            self._rms_norm(dtype=torch.float32),
            self._rms_norm(has_weight=False),
            self._rms_norm(fp32_residual=True),
            self._rms_norm(cast_x_before_out_mul=True),
            self._rms_norm(var_hidden_size=4),
            self._rms_norm(override_orig_dtype=torch.float32),
        ):
            self.assertIsNone(custom.install_terminal_finalize([layer], bad_norm))
            self.assertIsNone(fusion.final_norm_eps)

        good_norm = self._rms_norm(dtype=torch.bfloat16)
        installed = custom.install_terminal_finalize([layer], good_norm)
        self.assertIs(installed, fusion)
        self.assertEqual(fusion.final_norm_eps, good_norm.variance_epsilon)

    def test_topk_sum_handoff_dispatches_at_layer_boundary_and_final_norm(self):
        norm = self._rms_norm()
        stack, p = self._make_provider_context(norm=norm)
        with stack:
            partial_t = torch.randn(2, 4, 8, dtype=torch.bfloat16)
            shared = torch.randn(2, 8, dtype=torch.bfloat16)
            residual = torch.randn(2, 8, dtype=torch.bfloat16)
            reduce_fn = Mock(side_effect=lambda x: x)
            handoff = MoeDeferredFinalize.from_topk_sum(
                partial_t,
                routed_scaling_factor=2.5,
                shared_output=shared,
                reduce=reduce_fn,
            )
            self.assertTrue(handoff.is_topk_sum)
            self.assertEqual(handoff.routed_scaling_factor, 2.5)
            self.assertEqual(handoff.m, 2)

            # Layer-boundary attention input consumes TopKSum handoff via topk_sum op.
            res = p.fusion._finalize_add_norm(p.plan, handoff, residual, p.batch, None)
            self.assertEqual(res, p.topk_sum.return_value)
            p.topk_sum.assert_called_once()
            p.finalize.assert_not_called()
            call_kwargs = p.topk_sum.call_args.kwargs
            self.assertEqual(call_kwargs["world_size"], 4)
            self.assertIs(call_kwargs["partial"], partial_t)
            self.assertEqual(call_kwargs["routed_scale"], 2.5)
            self.assertIs(call_kwargs["shared_output"], shared)
            self.assertIs(call_kwargs["norm_weight"], norm.weight)
            self.assertEqual(call_kwargs["eps"], norm.variance_epsilon)
            reduce_fn.assert_not_called()

            # Terminal RMSNorm consumes TopKSum handoff through residual_batch.final_norm.
            p.topk_sum.reset_mock()
            layer = SimpleNamespace(ffn_boundary=SimpleNamespace(fusions=p.fusion))
            installed = custom.install_terminal_finalize([layer], norm)
            self.assertIs(installed, p.fusion)
            stream = ResidualStream(residual.clone())
            output = stream.record(handoff, PLAIN_ADD)
            p.batch.residual_stream = stream
            captures = AuxHiddenStateList()
            result = residual_batch.final_norm(
                output,
                p.batch,
                norm,
                finalize_norm=installed,
                capture=captures.capture,
            )
            normed, updated = p.topk_sum.return_value
            self.assertIs(result, normed)
            self.assertIsNone(p.batch.residual_stream)
            p.topk_sum.assert_called_once()
            self.assertIs(p.topk_sum.call_args.kwargs["norm_weight"], norm.weight)
            self.assertEqual(len(captures), 1)
            torch.testing.assert_close(captures[0], updated)
            reduce_fn.assert_not_called()

    def test_topk_sum_handoff_fallback_finish_accuracy(self):
        torch.manual_seed(0)
        partial_t = torch.randn(3, 8, 16, dtype=torch.bfloat16)
        shared = torch.randn(3, 16, dtype=torch.bfloat16)

        for scale in (1.0, 2.5):
            for sh in (None, shared):
                called = []

                def _reduce(x):
                    called.append(x)
                    return x * 2

                handoff = MoeDeferredFinalize.from_topk_sum(
                    partial_t,
                    routed_scaling_factor=scale,
                    shared_output=sh,
                    reduce=_reduce,
                )
                out = handoff.finish()
                self.assertEqual(len(called), 1)
                expected = (partial_t.float().sum(dim=1) * scale).to(torch.bfloat16)
                if sh is not None:
                    expected = expected + sh
                torch.testing.assert_close(called[0], expected)
                torch.testing.assert_close(out, expected * 2)

        # Empty batch fallback preserves shape and dtype.
        empty = torch.empty(0, 8, 16, dtype=torch.bfloat16)
        empty_handoff = MoeDeferredFinalize.from_topk_sum(
            empty, routed_scaling_factor=2.5, shared_output=None, reduce=lambda x: x
        )
        out_empty = empty_handoff.finish()
        self.assertEqual(out_empty.shape, (0, 16))
        self.assertEqual(out_empty.dtype, torch.bfloat16)

    def test_cutedsl_fusion_declines_topk_sum_handoff(self):
        cutedsl = CuteDSLFusion()
        handoff = MoeDeferredFinalize.from_topk_sum(
            torch.randn(2, 4, 8, dtype=torch.bfloat16),
            routed_scaling_factor=1.0,
            shared_output=None,
            reduce=lambda x: x,
        )
        plan = SimpleNamespace(norm=self._rms_norm())
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertIsNone(
            cutedsl._finalize_add_norm(
                plan, handoff, torch.zeros(2, 8, dtype=torch.bfloat16), batch, None
            )
        )

    def test_uses_push_plane_fusion_gating(self):
        base = dict(
            is_cuda=True,
            device_sm=90,
            tp_size=4,
            attn_tp_size=4,
            attn_cp_size=1,
            pp_size=1,
            enable_prefill_cp=False,
            dp_attn=False,
            dense_dp=False,
            disable_car=False,
            fi_backend=None,
            a2a_is_none=True,
            batch_invariant=False,
            deterministic=False,
            hidden_size=None,
        )

        def _eval(**overrides):
            cfg = {**base, **overrides}
            parallel = SimpleNamespace(
                tp_size=cfg["tp_size"],
                attn_tp_size=cfg["attn_tp_size"],
                attn_cp_size=cfg["attn_cp_size"],
                pp_size=cfg["pp_size"],
                enable_prefill_cp=cfg["enable_prefill_cp"],
            )
            exec_ctx = SimpleNamespace(
                comm=SimpleNamespace(
                    disable_custom_all_reduce=cfg["disable_car"],
                    flashinfer_allreduce_fusion_backend=cfg["fi_backend"],
                ),
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=cfg["deterministic"],
                ),
            )
            platform = SimpleNamespace(device_sm=cfg["device_sm"])
            a2a = SimpleNamespace(is_none=lambda: cfg["a2a_is_none"])
            with (
                patch("sglang.srt.utils.is_cuda", lambda: cfg["is_cuda"]),
                patch.object(custom, "get_platform", lambda: platform),
                patch.object(custom, "get_parallel", lambda: parallel),
                patch.object(custom, "get_exec", lambda: exec_ctx),
                patch(
                    "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                    lambda: cfg["dp_attn"],
                ),
                patch(
                    "sglang.srt.layers.layer_boundary.is_dense_ffn_fully_dp",
                    lambda: cfg["dense_dp"],
                ),
                patch(
                    "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                    lambda: a2a,
                ),
                patch(
                    "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                    lambda: cfg["batch_invariant"],
                ),
            ):
                return custom.uses_push_plane_fusion(hidden_size=cfg["hidden_size"])

        self.assertTrue(_eval())
        self.assertTrue(_eval(device_sm=100))
        self.assertTrue(_eval(hidden_size=4096))
        self.assertTrue(_eval(hidden_size=7168))
        for bad in (
            dict(is_cuda=False),
            dict(device_sm=80),
            dict(tp_size=1, attn_tp_size=1),
            dict(attn_tp_size=2),
            dict(attn_cp_size=2),
            dict(pp_size=2),
            dict(enable_prefill_cp=True),
            dict(dp_attn=True),
            dict(dense_dp=True),
            dict(disable_car=True),
            dict(fi_backend="cutedsl"),
            dict(fi_backend="auto"),
            dict(a2a_is_none=False),
            dict(batch_invariant=True),
            dict(deterministic=True),
            dict(hidden_size=0),
            dict(hidden_size=128),
            dict(hidden_size=300),
            dict(hidden_size=65536 + 256),
        ):
            with self.subTest(bad=bad):
                self.assertFalse(_eval(**bad))

    def test_eligible_runtime_guards(self):
        stack, p = self._make_provider_context()
        with stack:
            self.assertTrue(p.fusion._eligible(p.plan, p.batch, 2))

            p.batch.can_run_tbo = True
            self.assertFalse(p.fusion._eligible(p.plan, p.batch, 2))
            p.batch.can_run_tbo = False

            p.gates.invariant = True
            self.assertFalse(p.fusion._eligible(p.plan, p.batch, 2))
            p.gates.invariant = False

            p.gates.breakable = True
            self.assertFalse(p.fusion._eligible(p.plan, p.batch, 2))
            p.gates.breakable = False

            p.gates.quant_comm = True
            self.assertFalse(p.fusion._eligible(p.plan, p.batch, 2))
            p.gates.quant_comm = False

            p.gates.scattered = True
            self.assertFalse(p.fusion._eligible(p.plan, p.batch, 2))
            p.gates.scattered = False

            p.gates.can_fuse = False
            self.assertFalse(p.fusion._eligible(p.plan, p.batch, 2))
            p.gates.can_fuse = True

            p.plan.norm = self._rms_norm(fp32_residual=True)
            self.assertFalse(p.fusion._eligible(p.plan, p.batch, 2))

    def test_defer_finalize_guards_moe_dp_dwdp_and_none_input_ids(self):
        """Non-TP MoE reduction groups (moe_dp_size>1 / dwdp_size>1) and input_ids=None must be declined safely."""
        stack, p = self._make_provider_context()
        with stack:
            self.assertTrue(p.fusion.can_defer_finalize(p.plan, p.batch))

            # Multimodal / embeddings batch with input_ids=None must not raise AttributeError.
            p.batch.input_ids = None
            p.batch.positions = torch.zeros(2, dtype=torch.long)
            self.assertTrue(p.fusion.can_defer_finalize(p.plan, p.batch))

            p.batch.positions = None
            self.assertFalse(p.fusion.can_defer_finalize(p.plan, p.batch))
            p.batch.input_ids = torch.zeros(2)

            # moe_dp_size > 1 (e.g. TP8 / EP4 / MoE-DP2): push-plane TP all-reduce would
            # double-count routed experts, so both can_defer_finalize and _finalize_add_norm
            # must decline and let MoeDeferredFinalize.finish() run over moe_ep_group.
            p.parallel.moe_dp_size = 2
            self.assertFalse(p.fusion.can_defer_finalize(p.plan, p.batch))
            handoff = MoeDeferredFinalize.from_topk_sum(
                torch.randn(2, 4, 8, dtype=torch.bfloat16),
                routed_scaling_factor=1.0,
                shared_output=None,
                reduce=lambda x: x,
            )
            self.assertIsNone(
                p.fusion._finalize_add_norm(
                    p.plan,
                    handoff,
                    torch.zeros(2, 8, dtype=torch.bfloat16),
                    p.batch,
                    None,
                )
            )
            p.parallel.moe_dp_size = 1

            # dwdp_size > 1: output is already complete locally, must decline.
            p.parallel.dwdp_size = 4
            self.assertFalse(p.fusion.can_defer_finalize(p.plan, p.batch))
            self.assertIsNone(
                p.fusion._finalize_add_norm(
                    p.plan,
                    handoff,
                    torch.zeros(2, 8, dtype=torch.bfloat16),
                    p.batch,
                    None,
                )
            )
            p.parallel.dwdp_size = 1
            self.assertTrue(p.fusion.can_defer_finalize(p.plan, p.batch))

    def test_tp4_ep4_distinct_moe_ep_group_keeps_deferred_finalize_enabled(self):
        """TP4/EP4 with distinct moe_ep_group matching tp_group.ranks stays True; TP8/EP4 (moe_dp_size=2) is False."""
        from sglang.srt.layers.moe import utils as moe_utils
        from sglang.srt.layers.moe.fused_moe_triton import layer as moe_layer

        tp4_group = SimpleNamespace(ranks=[0, 1, 2, 3])
        distinct_ep4_group = SimpleNamespace(ranks=[0, 1, 2, 3])
        tp1_group = SimpleNamespace(ranks=[0])
        self.assertIsNot(distinct_ep4_group, tp4_group)

        def _check_topology(parallel_obj):
            with (
                patch.object(moe_layer, "get_parallel", lambda: parallel_obj),
                patch.object(moe_utils, "get_parallel", lambda: parallel_obj),
                patch.object(custom, "get_parallel", lambda: parallel_obj),
                patch.object(
                    moe_layer,
                    "post_experts_output_is_complete",
                    return_value=False,
                ),
                patch.object(
                    moe_utils,
                    "post_experts_output_is_complete",
                    return_value=False,
                ),
            ):
                layer_ok = moe_layer._post_experts_reduces_over_tp_group()
                fusion_ok = custom._moe_reduces_over_tp_group()
            return layer_ok, fusion_ok

        # 1. TP4 / EP4 (moe_dp_size=1, moe_tp_size=1) with distinct moe_ep_group
        # whose .ranks match tp_group.ranks -> MUST stay True in both layer & fusion.
        tp4_ep4 = SimpleNamespace(
            tp_size=4,
            moe_ep_size=4,
            moe_tp_size=1,
            moe_dp_size=1,
            dwdp_size=1,
            tp_group=tp4_group,
            moe_ep_group=distinct_ep4_group,
            moe_tp_group=tp1_group,
        )
        self.assertEqual(_check_topology(tp4_ep4), (True, True))

        # 2. TP4 / EP2 / MoE-TP2 (moe_dp_size=1) -> merged TP reduction -> True.
        tp4_ep2_tp2 = SimpleNamespace(
            tp_size=4,
            moe_ep_size=2,
            moe_tp_size=2,
            moe_dp_size=1,
            dwdp_size=1,
            tp_group=tp4_group,
            moe_ep_group=SimpleNamespace(ranks=[0, 2]),
            moe_tp_group=SimpleNamespace(ranks=[0, 1]),
        )
        self.assertEqual(_check_topology(tp4_ep2_tp2), (True, True))

        # 3. TP4 / EP1 / MoE-TP4 (moe_dp_size=1) with distinct moe_tp_group -> True.
        tp4_moetp4 = SimpleNamespace(
            tp_size=4,
            moe_ep_size=1,
            moe_tp_size=4,
            moe_dp_size=1,
            dwdp_size=1,
            tp_group=tp4_group,
            moe_ep_group=tp1_group,
            moe_tp_group=SimpleNamespace(ranks=[0, 1, 2, 3]),
        )
        self.assertEqual(_check_topology(tp4_moetp4), (True, True))

        # 4. TP8 / EP4 (moe_dp_size=2, moe_tp_size=1) -> MUST be False in both.
        tp8_ep4 = SimpleNamespace(
            tp_size=8,
            moe_ep_size=4,
            moe_tp_size=1,
            moe_dp_size=2,
            dwdp_size=1,
            tp_group=SimpleNamespace(ranks=list(range(8))),
            moe_ep_group=SimpleNamespace(ranks=[0, 1, 2, 3]),
            moe_tp_group=tp1_group,
        )
        self.assertEqual(_check_topology(tp8_ep4), (False, False))

        # 5. Distinct group objects missing .ranks metadata -> MUST be False.
        missing_ranks = SimpleNamespace(
            tp_size=4,
            moe_ep_size=4,
            moe_tp_size=1,
            moe_dp_size=1,
            dwdp_size=1,
            tp_group=SimpleNamespace(),
            moe_ep_group=SimpleNamespace(),
            moe_tp_group=tp1_group,
        )
        self.assertEqual(_check_topology(missing_ranks), (False, False))

    def test_ar_fusion_sm90_two_shot_threshold_and_hidden_size(self):
        with patch(
            "sglang.srt.runtime_context.get_platform",
            lambda: SimpleNamespace(device_sm=90),
        ):
            # 128 KB byte threshold at TP4: M>=16 @ H=4096, M>=10 @ H=7168.
            self.assertEqual(ar_fusion._two_shot_min_tokens(4, 4096), 16)
            self.assertEqual(ar_fusion._two_shot_min_tokens(4, 7168), 10)
            self.assertEqual(ar_fusion._two_shot_min_tokens(8, 4096), 8)
            self.assertEqual(ar_fusion._two_shot_min_tokens(8, 7168), 5)
            self.assertFalse(ar_fusion._two_shot(4, 15, 4096))
            self.assertTrue(ar_fusion._two_shot(4, 16, 4096))
            self.assertFalse(ar_fusion._two_shot(4, 9, 7168))
            self.assertTrue(ar_fusion._two_shot(4, 10, 7168))

        with patch(
            "sglang.srt.runtime_context.get_platform",
            lambda: SimpleNamespace(device_sm=100),
        ):
            self.assertEqual(ar_fusion._two_shot_min_tokens(4, 6144), 44)
            self.assertEqual(ar_fusion._two_shot_min_tokens(8, 6144), 17)
            self.assertFalse(ar_fusion._two_shot(4, 43, 6144))
            self.assertTrue(ar_fusion._two_shot(4, 44, 6144))

        for valid_h in (2048, 2560, 3584, 4096, 5120, 6144, 7168, 8192):
            self.assertTrue(ar_fusion.supports_hidden_size(valid_h))
            self.assertGreaterEqual(ar_fusion.get_cluster_size(valid_h), 1)
        for invalid_h in (0, -256, 128, 300, 65536 + 256):
            self.assertFalse(ar_fusion.supports_hidden_size(invalid_h))

    def test_triton_deferred_sum_context_resets_cleanly(self):
        self.assertFalse(is_triton_deferred_sum_enabled())
        with triton_deferred_sum_context():
            self.assertTrue(is_triton_deferred_sum_enabled())
        self.assertFalse(is_triton_deferred_sum_enabled())

        with self.assertRaises(RuntimeError):
            with triton_deferred_sum_context():
                self.assertTrue(is_triton_deferred_sum_enabled())
                raise RuntimeError("boom")
        self.assertFalse(is_triton_deferred_sum_enabled())

    def test_custom_all_reduce_v2_push_only_skips_ipc_manager(self):
        from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
            AllReduceConfig,
            Heuristic,
        )

        mb = 1024 * 1024
        sm90_cfg = AllReduceConfig(
            graph=Heuristic(1 * mb, 1 * mb, 16 * mb),
            eager=Heuristic(1 * mb, 1 * mb, 16 * mb),
            num_push_blocks=78,
            num_pull_blocks=36,
            num_mc_blocks=None,
        )
        fake_lease = SimpleNamespace(has_multicast=False)
        ipc_cls = Mock(name="IPCManager")
        vmm_cls = Mock(name="VmmGraphInputManager")
        group = SimpleNamespace()
        with (
            patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=True),
            patch.object(car_v2, "get_all_reduce_config", return_value=sm90_cfg),
            patch.object(car_v2.dist, "get_rank", return_value=0),
            patch.object(car_v2.dist, "get_world_size", return_value=4),
            patch.object(car_v2, "_is_hip", False),
            patch.object(car_v2, "in_the_same_node_as", return_value=[True] * 4),
            patch.object(car_v2, "is_gfx1250_supported", return_value=False),
            patch.object(car_v2, "register_v2_push_slot_bytes"),
            patch.object(car_v2, "request_symm_workspace", return_value=fake_lease),
            patch.object(car_v2, "IPCManager", ipc_cls),
            patch.object(car_v2, "VmmGraphInputManager", vmm_cls),
        ):
            push_only = car_v2.CustomAllReduceV2(
                group,
                torch.device("cpu"),
                max_pull_size=0,
                max_pull_blocks=0,
                max_push_size=4 * 1024 * 1024,
            )
            self.assertFalse(push_only.disabled)
            self.assertFalse(push_only._has_pull)
            self.assertIsNone(push_only._ipc_manager)
            ipc_cls.assert_not_called()

            with_pull = car_v2.CustomAllReduceV2(
                group,
                torch.device("cpu"),
                max_pull_size=8 * 1024 * 1024,
                max_pull_blocks=36,
                max_push_size=4 * 1024 * 1024,
            )
            self.assertFalse(with_pull.disabled)
            self.assertTrue(with_pull._has_pull)
            self.assertIsNotNone(with_pull._ipc_manager)
            ipc_cls.assert_called_once()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
