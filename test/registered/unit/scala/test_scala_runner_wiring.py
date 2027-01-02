# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA's call sites in SGLang's runner path (CPU, stand-ins only).

Every helper these lines call has its own test; here SGLang's own functions
run and reach them: ``ModelRunner.forward`` and ``_forward_raw``,
``bind_memory_pool`` and ``build_kv_cache_configurator``,
``DecodeCudaGraphRunner.execute`` and ``ForwardBatch.init_new``.

Critical-path bookkeeping: each call site is one line in a file that a sync
with SGLang rewrites, and a lost one shows only on a GPU server. Two do not
raise there: without the runtime, or without a unit begun before a prefill
graph replay, the model runs on arenas that no transfer filled.
"""

import subprocess
import sys
import unittest
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.shared_experts import SharedExpertsConfig  # noqa: E402
from sglang.srt.layers.logits_processor import LogitsProcessorOutput  # noqa: E402
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402
from sglang.srt.mem_cache.kv_cache_configurator import (  # noqa: E402
    KVCacheConfigResult,
    KVCacheConfigurator,
)
from sglang.srt.mem_cache.kv_cache_configurator import (  # noqa: E402
    configurator as kv_cache_configurator,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.model_executor.model_runner import ModelRunner  # noqa: E402
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (  # noqa: E402
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.scala.engine import ScalaEngine  # noqa: E402
from sglang.srt.scala.kv_cache_configurator import (  # noqa: E402
    ScalaKVCacheConfigurator,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# A SCALA worker up to the point its model runner selects the configurator,
# in a fresh interpreter: the test modules of this process import the SCALA
# prefix cache themselves, which would register the backend for it.
_RADIX_BACKEND_PROBE = """
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.kv_cache_configurator.configurator import (
    get_kv_cache_configurator_class,
)
from sglang.srt.mem_cache.registry import get_radix_cache_factory

get_kv_cache_configurator_class(SimpleNamespace(enable_scala=True))
factory = get_radix_cache_factory("scala")
print("factory:", None if factory is None else factory.__name__)
"""


def _publish_context(test):
    override = get_context().override_server_args()
    override.install()
    test.addCleanup(override.restore)


def _batch(mode):
    return ForwardBatch(
        forward_mode=mode,
        batch_size=2,
        input_ids=torch.arange(2),
        req_pool_indices=torch.arange(2),
        seq_lens=torch.ones(2, dtype=torch.int32),
        out_cache_loc=torch.arange(2),
        seq_lens_sum=2,
        positions=torch.arange(2),
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )


class _DispatchRunner:
    """Exercise the real dispatch paths with recording executors."""

    forward = ModelRunner.forward
    _forward_raw = ModelRunner._forward_raw
    _reset_new_request_rows = ModelRunner._reset_new_request_rows
    model_context = nullcontext
    forward_pass_id = 0
    req_to_token_pool = None
    token_to_kv_pool_allocator = None
    msprobe_debugger = None
    is_draft_worker = False
    canary_manager = None
    enable_elastic_ep = False
    eplb_manager = None
    device = "cuda"
    device_timer = None
    attn_backend = None
    hisparse_coordinator = None


class TestRunnerUnitDispatch(CustomTestCase):
    """``ModelRunner.forward`` on a runner whose dispatch stages only record."""

    def setUp(self):
        _publish_context(self)
        self.events = []

    def _runtime(self, *, requires_prefill_graph=True):
        """The engine's own preflight and scope over a recording unit."""
        events = self.events
        runtime = SimpleNamespace(
            requires_prefill_graph=requires_prefill_graph,
            begin_unit=lambda batch: events.append("begin_unit"),
            finish_unit=lambda: events.append("finish_unit"),
            abort_unit=lambda: events.append("abort_unit"),
        )

        def begin_unit_checked(batch, *, decode_can_run_graph, prefill_can_run_graph):
            events.append(("preflight", decode_can_run_graph, prefill_can_run_graph))
            return ScalaEngine.begin_unit_checked(
                runtime,
                batch,
                decode_can_run_graph=decode_can_run_graph,
                prefill_can_run_graph=prefill_can_run_graph,
            )

        runtime.begin_unit_checked = begin_unit_checked
        runtime.unit_scope = lambda: ScalaEngine.unit_scope(runtime)
        return runtime

    def _runner(self, runtime, *, decode_graph, prefill_graph):
        def stage(name):
            return lambda *args, **kwargs: self.events.append(name)

        runner = _DispatchRunner()
        runner.server_args = SimpleNamespace(enable_prefill_weight_versions=False)
        runner.model = SimpleNamespace(shared_experts_config=SharedExpertsConfig())
        runner.decode_cuda_graph_runner = SimpleNamespace(
            can_run_graph=lambda batch: decode_graph, execute=stage("decode_graph")
        )
        runner.prefill_cuda_graph_runner = (
            SimpleNamespace(
                can_run_graph=lambda batch: True, execute=stage("prefill_graph")
            )
            if prefill_graph
            else None
        )
        runner.eager_runner = SimpleNamespace(execute=stage("eager"))
        runner._prepare_eager_forward_batch = stage("prepare_eager")
        runner._maybe_execute_deferred_mamba_cow_and_clear = stage("deferred_state")
        runner._extend_forward_kwargs = lambda batch, pp_proxy_tensors: {}
        runner.scala_runtime = runtime
        return runner

    def test_a_graph_replay_runs_inside_one_begun_and_finished_unit(self):
        for mode, decode_graph, prefill_graph, expected in (
            (
                ForwardMode.DECODE,
                True,
                False,
                [("preflight", True, False), "begin_unit", "decode_graph"],
            ),
            (
                ForwardMode.EXTEND,
                False,
                True,
                # The unit begins after SGLang's deferred state clear and copy.
                [
                    "prepare_eager",
                    "deferred_state",
                    ("preflight", False, True),
                    "begin_unit",
                    "prefill_graph",
                ],
            ),
        ):
            with self.subTest(mode=mode.name):
                self.events.clear()
                runner = self._runner(
                    self._runtime(),
                    decode_graph=decode_graph,
                    prefill_graph=prefill_graph,
                )
                output = runner.forward(_batch(mode))
                self.assertTrue(output.can_run_graph)
                self.assertEqual(self.events, expected + ["finish_unit"])

    def test_an_eager_fallback_is_refused_before_the_model_runs(self):
        for mode, message in (
            (ForwardMode.DECODE, "eager decode fallback is unsupported"),
            (ForwardMode.EXTEND, "eager prefill fallback is unsupported"),
        ):
            with self.subTest(mode=mode.name):
                self.events.clear()
                runner = self._runner(
                    self._runtime(), decode_graph=False, prefill_graph=False
                )
                with self.assertRaisesRegex(RuntimeError, message):
                    runner.forward(_batch(mode))
                # No unit, and the eager runner never ran on unfilled arenas.
                self.assertEqual(
                    self.events,
                    [
                        "prepare_eager",
                        "deferred_state",
                        ("preflight", False, False),
                        "abort_unit",
                    ],
                )

    def test_an_eager_prefill_the_engine_allows_runs_inside_a_unit(self):
        runner = self._runner(
            self._runtime(requires_prefill_graph=False),
            decode_graph=False,
            prefill_graph=False,
        )
        output = runner.forward(_batch(ForwardMode.EXTEND))
        self.assertFalse(output.can_run_graph)
        self.assertEqual(
            self.events,
            [
                "prepare_eager",
                "deferred_state",
                ("preflight", False, False),
                "begin_unit",
                "eager",
                "finish_unit",
            ],
        )


class TestRunnerRuntimeConstruction(CustomTestCase):
    def setUp(self):
        _publish_context(self)

    def test_the_runtime_is_built_from_the_pools_this_allocation_configured(self):
        pools = KVCacheConfigResult(
            max_total_num_tokens=8,
            full_max_total_num_tokens=None,
            swa_max_total_num_tokens=None,
            max_running_requests=2,
            req_to_token_pool=object(),
            token_to_kv_pool=object(),
            token_to_kv_pool_allocator=object(),
            memory_pool_config=object(),
            sampling_params_pool=object(),
        )
        events = []
        runner = SimpleNamespace(
            pre_model_load_memory=0,
            is_hybrid_swa=False,
            _init_post_memory_pool_components=lambda: events.append("post_pool"),
        )
        # What the engine is built from, as the runner holds it at that moment.
        runner.maybe_init_scala_runtime = lambda: events.append(
            (
                "scala_runtime",
                runner.token_to_kv_pool,
                runner.req_to_token_pool,
                runner.token_to_kv_pool_allocator,
                runner.max_running_requests,
            )
        )
        with patch.object(
            kv_cache_configurator,
            "build_kv_cache_configurator",
            return_value=SimpleNamespace(configure=lambda **kwargs: pools),
        ):
            result = kv_cache_configurator.allocate_runner_memory_pool(runner)
        ModelRunner.bind_memory_pool(runner, result)
        # The hooks must be in place before post-pool setup and graph capture.
        self.assertEqual(
            events,
            [
                (
                    "scala_runtime",
                    pools.token_to_kv_pool,
                    pools.req_to_token_pool,
                    pools.token_to_kv_pool_allocator,
                    2,
                ),
                "post_pool",
            ],
        )

    def test_the_runner_builds_the_configurator_class_scala_selects(self):
        for enable_scala, configurator_cls in (
            (True, ScalaKVCacheConfigurator),
            (False, KVCacheConfigurator),
        ):
            with self.subTest(enable_scala=enable_scala):
                runner = MagicMock(
                    is_draft_worker=False,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    model=torch.nn.Identity(),
                )
                runner.model_config.hf_config = KimiLinearConfig()
                runner.server_args = SimpleNamespace(enable_scala=enable_scala)
                with patch.object(
                    kv_cache_configurator,
                    "is_post_capture_kv_active",
                    return_value=False,
                ):
                    configurator = kv_cache_configurator.build_kv_cache_configurator(
                        runner
                    )
                self.assertIs(type(configurator), configurator_cls)
                self.assertIs(
                    configurator.mambaish_config, runner.model_config.hf_config
                )


class TestDecodeGraphPreLaunch(CustomTestCase):
    def test_pre_launch_hooks_run_between_the_batch_load_and_the_replay(self):
        events = []
        logits = torch.zeros(3, 4)
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(
                device_timer=None,
                is_draft_worker=False,
                pre_launch_hooks=[
                    lambda: events.append("first_hook"),
                    lambda: events.append("second_hook"),
                ],
            ),
            backend=SimpleNamespace(
                supports_shared_read_events=False,
                replay_session=nullcontext,
                prepare_replay=lambda batch: False,
                replay=lambda key, batch: (
                    events.append("replay")
                    or LogitsProcessorOutput(next_token_logits=logits)
                ),
            ),
            model_context=nullcontext,
            load_batch=lambda batch, pp_proxy_tensors: events.append("load_batch"),
            _replay_graph_key="key",
            _process_output_after_replay=lambda output, batch: output,
            raw_num_token=2,
            is_dllm=False,
        )

        output = DecodeCudaGraphRunner.execute(runner, _batch(ForwardMode.DECODE))

        self.assertEqual(events, ["load_batch", "first_hook", "second_hook", "replay"])
        self.assertEqual(output.next_token_logits.shape, (2, 4))


class TestForwardBatchMembership(CustomTestCase):
    def test_the_forward_batch_carries_the_units_membership_snapshot(self):
        """The engine reads the unit's snapshot from the forward batch."""
        runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=SimpleNamespace(
                requires_mm_token_modalities=False, model_is_mrope=False
            ),
            runner_ids=MagicMock(),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=MagicMock(),
            attn_tp_sequence_sharded=lambda _: False,
        )
        req = Req("r", "", array("q", range(8)), SamplingParams(max_new_tokens=16))
        req.sampling_params.normalize(None)
        req.refresh_fill_ids()
        req.extend_end = 8
        seq_lens = torch.tensor([8])
        snapshot = object()
        batch = ScheduleBatch(
            reqs=[req],
            decoding_reqs=None,
            device="cpu",
            model_config=SimpleNamespace(is_encoder_decoder=False, is_matryoshka=False),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.zeros(6, dtype=torch.int64),
            req_pool_indices=torch.arange(1),
            req_pool_indices_cpu=torch.arange(1),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            seq_lens_sum=8,
            orig_seq_lens=torch.tensor([len(req.full_untruncated_fill_ids)]),
            out_cache_loc=torch.arange(6),
            prefix_lens=[2],
            extend_lens=[6],
            extend_num_tokens=6,
            extend_logprob_start_lens=[0],
            scala_membership=snapshot,
        )
        with get_context().override_server_args(device="cpu"):
            forward_batch = ForwardBatch.init_new(
                batch,
                runner,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False,
            )
        self.assertIs(forward_batch.scala_membership, snapshot)


class TestRadixBackendRegistration(CustomTestCase):
    def test_selecting_the_scala_configurator_registers_its_radix_backend(self):
        """The scheduler builds its prefix cache by the name SCALA resolves for
        ``--radix-cache-backend``; an unregistered name stops the server."""
        probe = subprocess.run(
            [sys.executable, "-c", _RADIX_BACKEND_PROBE],
            capture_output=True,
            text=True,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertIn("factory: scala_radix_cache_factory", probe.stdout)


if __name__ == "__main__":
    unittest.main()
