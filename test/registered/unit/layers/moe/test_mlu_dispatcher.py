"""MLU EP must reject incompatible layouts and rebuild correctly sized buffers."""

import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.base import prebuild_dispatchers
from sglang.srt.layers.moe.utils import DeepEPMode, initialize_moe_config
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import (
    SpawnRanks,
    create_context,
    get_context,
    get_flags,
    get_parallel,
    get_schedule,
    override_platform,
    use_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMLUEPDispatcher(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with patch.dict("sys.modules", torch_mlu_ops=ModuleType("torch_mlu_ops")):
            from sglang.srt.layers.moe.token_dispatcher import mlu

        cls.mlu = mlu
        cls.ep_group = SimpleNamespace(
            world_size=2, rank_in_group=0, device_group=object(), cpu_group=object()
        )

    def _make_dispatcher(self, layer=None):
        with get_parallel().override(moe_ep_group=self.ep_group):
            return self.mlu.MLUEPDispatcher(
                MoeRunnerConfig(
                    num_experts=4, num_local_experts=2, top_k=2, layer=layer
                )
            )

    def _resolve_args(self, *, tp_size=2, moe_a2a_backend="mlu", **kwargs):
        with (
            tempfile.TemporaryDirectory() as model_path,
            patch.dict(os.environ),
            override_platform(is_mlu=True),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=None,
            ),
        ):
            # A dummy model path would skip MoE argument resolution.
            Path(model_path, "config.json").write_text(
                '{"model_type":"qwen3_moe","architectures":["Qwen3MoeForCausalLM"]}'
            )
            args = ServerArgs(
                model_path=model_path,
                device="mlu",
                attention_backend="mlu",
                tp_size=tp_size,
                moe_a2a_backend=moe_a2a_backend,
                **kwargs,
            )
            args.resolve_once()
            return args

    def _init_mlu_ep(self, **kwargs):
        args = self._resolve_args(**kwargs)
        ctx = create_context(args, role="scheduler", ranks=SpawnRanks(world_rank=0))
        self.enterContext(use_context(ctx))
        initialize_moe_config()

    def test_unsupported_moe_configs(self):
        """Reject incompatible target and draft backends before workers start."""
        draft = dict(moe_a2a_backend="none", speculative_algorithm="EAGLE3")
        for options, error in (
            (dict(enable_torch_compile=True), "MLU MoE A2A.*--enable-torch-compile"),
            (dict(speculative_algorithm="EAGLE3"), "MLU MoE A2A.*speculative decoding"),
            (dict(tp_size=1, deepep_mode="low_latency"), "CNCLEP requires EP > 1"),
            (
                dict(**draft, speculative_moe_runner_backend="aiter"),
                "--speculative-moe-runner-backend",
            ),
            (
                dict(**draft, speculative_moe_a2a_backend="mlu"),
                "--speculative-moe-a2a-backend",
            ),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, error),
            ):
                self._resolve_args(**options)

        with (
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(True),
            self.assertRaisesRegex(ValueError, "SGLANG_SCHEDULER_SKIP_ALL_GATHER"),
        ):
            self._resolve_args(attn_dp_size=2, deepep_mode="auto")

    def test_unreduced_shared_expert_shard(self):
        """A2A skips the final TP sum, so the shared expert must return complete rows."""
        self._init_mlu_ep()
        layer = torch.nn.Module()
        layer.experts = SimpleNamespace(dispatcher=self._make_dispatcher())
        layer.shared_experts = torch.nn.Module()
        layer.shared_experts.down_proj = RowParallelLinear(4, 4, reduce_results=False)
        with self.assertRaisesRegex(ValueError, "TP-sharded shared experts"):
            self.mlu.MLUEPDispatcher.bind_token_sharding(layer)
        layer.shared_experts.down_proj.reduce_results = True
        self.mlu.MLUEPDispatcher.bind_token_sharding(layer)

    def test_cnclep_destroy_and_rebuild(self):
        """Layers sharing a handle must release it once and rebuild together."""
        self._init_mlu_ep(max_running_requests=4)
        with (
            patch.object(torch, "mlu", create=True),
            patch.object(self.mlu, "dist"),
            patch.object(self.mlu, "torch_mlu_ops") as ops,
        ):
            released = []
            ops.moe_all2all_destroy.side_effect = lambda handle: released.append(handle)
            # Each allocation returns a handle, exchange metadata and four buffers.
            ops.moe_all2all_create.side_effect = [
                (handle, None, torch.empty(1), *(torch.empty(0) for _ in range(4)))
                for handle in (1, 2)
            ]
            model = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
            for layer in model:
                layer.w13_weight = torch.empty(2, 8, 4, dtype=torch.bfloat16)
                layer.dispatcher = self._make_dispatcher(layer)
            first, second = model[0].dispatcher, model[1].dispatcher
            self.assertEqual(prebuild_dispatchers(model), 2)
            old = first.state
            self.assertIs(second.state, old)

            self.mlu.MLUEPBuffer.destroy()
            self.mlu.MLUEPBuffer.destroy()
            self.assertEqual(released, [old.handle])
            self.assertEqual(prebuild_dispatchers(model), 2)
            self.assertIsNot(first.state.expert_input, old.expert_input)
            self.assertIs(second.state, first.state)

    def test_cnclep_default_request_limit_with_attention_dp(self):
        """The default request limit must cover a full decode batch per DP worker."""
        self._init_mlu_ep(attn_dp_size=2, cuda_graph_max_bs_decode=32)
        dispatcher = self._make_dispatcher()
        self.assertEqual(get_schedule().max_running_requests, 64)
        self.assertEqual(dispatcher._max_cnclep_tokens_per_rank(), 32)

    def test_cnclep_tokens_per_rank(self):
        """Size each TP2 shard for the largest reachable eager or graph batch."""
        with get_flags().moe.override(deepep_mode=DeepEPMode.LOW_LATENCY):
            dispatcher = self._make_dispatcher()
        dispatcher._token_shards = 2

        for role, requests, decode_bs, buckets, expected in (
            ("decode", 17, 256, [], 9),  # The larger shard needs the odd row.
            ("decode", 512, 256, [], 256),  # Larger batches still run eagerly.
            ("decode", 16, 256, [512], 256),  # Explicit BCG captures at startup.
            ("prefill", 512, None, [], 64),  # Only the eager chunk can run.
            ("null", 1, None, [512, 2048, 8192], 1024),  # One request fits 4096.
        ):
            graphs = CudaGraphConfig(
                decode=PhaseConfig(
                    backend=Backend.FULL if decode_bs else Backend.DISABLED,
                    max_bs=decode_bs,
                ),
                prefill=PhaseConfig(
                    backend=Backend.BREAKABLE if buckets else Backend.DISABLED,
                    bs=buckets,
                ),
            )
            with (
                self.subTest(role=role, requests=requests, buckets=buckets),
                get_context().override_server_args(
                    disaggregation_mode=role,
                    max_running_requests=requests,
                    chunked_prefill_size=128,
                    context_length=4096,
                    cuda_graph_config=graphs,
                ),
            ):
                self.assertEqual(dispatcher._max_cnclep_tokens_per_rank(), expected)


if __name__ == "__main__":
    unittest.main()
