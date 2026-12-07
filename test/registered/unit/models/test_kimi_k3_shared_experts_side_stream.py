"""Kimi-K3 attention-TP shared experts on a side stream: which layers and
batches take the path (SGLANG_K3_SHARED_EXPERTS_SIDE_STREAM)."""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.communication import sp_collective
from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_sp_collective
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.models import kimi_k3
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_H = 7168
_PUSH_SLOT_BYTES = 2 * 1024 * 1024


class _RoutedExperts(torch.nn.Module):
    routing_method_type = None
    runner_backend = MoeRunnerBackend.TRITON
    should_fuse_routed_scaling_factor_in_topk = False

    def __init__(self, **kwargs):
        super().__init__()


class _Gate(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.e_score_correction_bias = None


def _build_moe(*, ep_a2a=True, mega=True, alt_stream=True, width=16):
    """A real latent KimiK3MoE with stub routed experts; its shared MLP is real.
    The EP a2a backend is MegaMoE, or DeepEP when ``mega`` is False."""
    backend = SimpleNamespace(
        is_megamoe=lambda: ep_a2a and mega,
        is_flashinfer_megamoe=lambda: False,
        is_deepep=lambda: ep_a2a and not mega,
        is_ascend_ops=lambda: False,
        is_mooncake=lambda: False,
        is_ascend_fuseep=lambda: False,
        is_mori=lambda: False,
    )
    config = SimpleNamespace(
        hidden_size=width,
        moe_intermediate_size=2 * width,
        moe_renormalize=True,
        routed_scaling_factor=1.0,
        num_shared_experts=1,
        routed_expert_hidden_size=width // 2,
        latent_moe_use_norm=True,
        rms_norm_eps=1e-6,
        num_experts=4,
        num_experts_per_token=1,
        hidden_act="situ",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        num_expert_group=1,
        topk_group=1,
        moe_router_activation_func="sigmoid",
    )
    side_stream = object()
    with (
        patch.object(kimi_k3, "MoEGate", _Gate),
        patch.object(kimi_k3, "get_moe_impl_class", return_value=_RoutedExperts),
        patch.object(kimi_k3, "get_moe_a2a_backend", return_value=backend),
        patch.object(kimi_k3.torch.cuda, "is_available", return_value=True),
        patch.object(kimi_k3, "_shared_tp_side_stream", return_value=side_stream),
    ):
        module = kimi_k3.KimiK3MoE(config, alt_stream=object() if alt_stream else None)
    return module, side_stream


class TestSideStreamLayerFlag(CustomTestCase):
    """The flag is set only for MegaMoE layers with attention-TP-sharded shared
    experts under SBO; a request the layer cannot honor is reported."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        server = ServerArgs(model_path="dummy", device="cpu", tp_size=8, attn_dp_size=2)
        publish(server, role="test", ranks=SpawnRanks(world_rank=1))
        initialize_dp_attention_flags(server)
        self.attn = SimpleNamespace(world_size=4, rank_in_group=1)
        self.shared = SimpleNamespace(world_size=2, rank_in_group=1)

    def _flag(self, *, env, requested=None, attn_tp=True, **build):
        with (
            envs.SGLANG_K3_SHARED_EXPERTS_SIDE_STREAM.override(env),
            parallel_scope(
                shared_experts_tp_size=requested,
                enable_shared_experts_attn_tp=attn_tp,
                shared_experts_tp_group=self.shared,
                attn_tp_group=self.attn,
            ),
            patch.object(kimi_k3, "_SE_LOGGED", set()),
            patch.object(kimi_k3.logger, "log") as log,
        ):
            module, side_stream = _build_moe(**build)
        if module._se_on_side_stream:
            self.assertIs(module._se_stream, side_stream)
        else:
            self.assertIsNone(module._se_stream)
        self.warnings = [
            call.args[1]
            for call in log.call_args_list
            if call.args[0] == logging.WARNING
            and "SGLANG_K3_SHARED_EXPERTS_SIDE_STREAM" in call.args[1]
        ]
        expect_warning = env and not module._se_on_side_stream
        self.assertEqual(len(self.warnings), int(expect_warning), self.warnings)
        return module._se_on_side_stream

    def test_enabled_for_attention_tp_shared_experts(self):
        self.assertTrue(self._flag(env=True))

    def test_off_by_default(self):
        self.assertFalse(self._flag(env=False))

    def test_needs_attention_tp_group(self):
        # An explicit shared-expert TP group is not the attention-TP group the
        # K3 SP collectives are bound to.
        self.assertFalse(self._flag(env=True, requested=2, attn_tp=False))

    def test_needs_sharded_shared_experts(self):
        # Replicated (TP1) shared experts have no collectives to move.
        self.assertFalse(self._flag(env=True, attn_tp=False))

    def test_needs_ep_a2a_and_sbo(self):
        self.assertFalse(self._flag(env=True, ep_a2a=False))
        self.assertFalse(self._flag(env=True, alt_stream=False))

    def test_needs_megamoe(self):
        # Under DeepEP no batch can take the path: no stream, and the request
        # is reported rather than silently ignored.
        self.assertFalse(self._flag(env=True, mega=False))
        self.assertIn("megamoe", self.warnings[0])


class TestSideStreamBatchCovers(CustomTestCase):
    """Per-batch choice: dense BF16 rows whose K3 SP collectives both push."""

    def setUp(self):
        self.group = SimpleNamespace(world_size=8)
        self.owner = SimpleNamespace(
            _se_on_side_stream=True, _shared_experts_tp_group=self.group
        )

    def _covers(self, x, *, push=True):
        with patch.object(
            k3_sp_collective, "push_covers", return_value=push
        ) as push_covers:
            covered = kimi_k3.KimiK3MoE._se_side_stream_covers(self.owner, x)
        return covered, push_covers

    def test_covered_batch(self):
        x = torch.zeros(120, _H, dtype=torch.bfloat16)
        covered, push_covers = self._covers(x)
        self.assertTrue(covered)
        # Both collectives run on the gathered row count.
        push_covers.assert_called_once_with(120 * 8, x.device, self.group)

    def test_layer_flag(self):
        self.owner._se_on_side_stream = False
        covered, push_covers = self._covers(torch.zeros(120, _H, dtype=torch.bfloat16))
        self.assertFalse(covered)
        push_covers.assert_not_called()

    def test_batch_shape_and_dtype(self):
        for x in (
            torch.zeros(0, _H, dtype=torch.bfloat16),
            torch.zeros(2, 60, _H, dtype=torch.bfloat16),
            torch.zeros(120, _H, dtype=torch.float16),
        ):
            with self.subTest(shape=tuple(x.shape), dtype=x.dtype):
                covered, _ = self._covers(x)
                self.assertFalse(covered)

    def test_collectives_must_push(self):
        covered, _ = self._covers(
            torch.zeros(128, _H, dtype=torch.bfloat16), push=False
        )
        self.assertFalse(covered)

    def test_unfused_forward_dispatch(self):
        x = torch.zeros(4, _H, dtype=torch.bfloat16)
        prefix_sum, valid = object(), object()
        owner = SimpleNamespace(
            _se_side_stream_covers=Mock(return_value=True),
            _forward_unfused_se_side_stream=Mock(return_value="side"),
        )
        out = kimi_k3.KimiK3MoE._forward_unfused(
            owner, x, prefix_sum=prefix_sum, valid_token_count=valid
        )
        self.assertEqual(out, "side")
        owner._forward_unfused_se_side_stream.assert_called_once_with(
            x, prefix_sum=prefix_sum, valid_token_count=valid
        )


class TestPushCovers(CustomTestCase):
    """k3_sp_collective.push_covers: both directions must take the push kernel."""

    def setUp(self):
        self.group = SimpleNamespace(world_size=8)
        self.state = SimpleNamespace(group=self.group, push_slot_bytes=_PUSH_SLOT_BYTES)

    def _push_covers(self, num_tokens, *, group=None, state=True, strategies=None):
        strategies = strategies or {"all_gather": "push", "reduce_scatter": "push"}
        calls = []

        def get_dispatch(kind, world_size, hidden_size, n, device, **kwargs):
            calls.append((kind, world_size, hidden_size, n, kwargs))
            strategy = strategies[kind]
            return None if strategy is None else SimpleNamespace(strategy=strategy)

        with (
            patch.object(
                k3_sp_collective,
                "_init_state",
                return_value=self.state if state else None,
            ),
            patch.object(sp_collective, "get_dispatch", side_effect=get_dispatch),
        ):
            covered = k3_sp_collective.push_covers(
                num_tokens, torch.device("cpu"), group
            )
        return covered, calls

    def test_both_push(self):
        covered, calls = self._push_covers(960, group=self.group)
        self.assertTrue(covered)
        expected = dict(element_size=2, max_push_size=_PUSH_SLOT_BYTES)
        self.assertEqual(
            calls,
            [
                ("all_gather", 8, _H, 960, expected),
                ("reduce_scatter", 8, _H, 960, expected),
            ],
        )

    def test_without_a_group_uses_the_bound_one(self):
        covered, _ = self._push_covers(960)
        self.assertTrue(covered)

    def test_refusals(self):
        cases = {
            "disabled": dict(num_tokens=960, state=False),
            "other group": dict(num_tokens=960, group=SimpleNamespace(world_size=8)),
            "no rows": dict(num_tokens=0),
            "rows not split evenly": dict(num_tokens=961),
            "pull reduce-scatter": dict(
                num_tokens=960,
                strategies={"all_gather": "push", "reduce_scatter": "pull"},
            ),
            "NCCL all-gather": dict(
                num_tokens=960,
                strategies={"all_gather": None, "reduce_scatter": "push"},
            ),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                covered, _ = self._push_covers(**kwargs)
                self.assertFalse(covered)


if __name__ == "__main__":
    unittest.main()
