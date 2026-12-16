import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import (
    DeepseekV2Config,
    GptOssConfig,
    MixtralConfig,
    Qwen2MoeConfig,
    Qwen3Config,
    Qwen3MoeConfig,
)

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.managers.scheduler_components.prefill_cost import PrefillCost
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend import cuda_graph_dedup_mixin as dedup
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# A token after 65536 context positions costs 1 + 1e-5 x 65536 = 1.65536.
COST = PrefillCost(full_context_ratio=1e-5)


def _model_config(
    hf_config,
    *,
    window_layers=(),
    window=None,
    heads=4,
    arch=AttentionArch.MHA,
    head_dim=16,
):
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        is_draft_model=False,
        linear_attn_registry_result=None,
        attention_arch=arch,
        hidden_size=64,
        num_attention_heads=heads,
        get_total_num_kv_heads=lambda: 2,
        head_dim=head_dim,
        v_head_dim=16,
        num_hidden_layers=hf_config.num_hidden_layers,
        num_attention_layers=hf_config.num_hidden_layers,
        swa_attention_layer_ids=list(window_layers) or None,
        sliding_window_size=window,
    )


def _dense(**fields):
    return Qwen3Config(num_hidden_layers=4, intermediate_size=128, **fields)


class TestPrefillCost(CustomTestCase):
    def test_experts_count_only_where_a_token_runs(self):
        """Two active experts of width 32 plus a shared expert of width 64 cost
        what a dense MLP of width 128 does, however many experts the model holds."""
        dense = PrefillCost.from_model_config(_model_config(_dense()))
        layouts = [
            Qwen3MoeConfig(
                num_hidden_layers=4,
                intermediate_size=4096,
                moe_intermediate_size=64,
                num_experts_per_tok=2,
                num_experts=256,
            ),
            # Mixtral-style: intermediate_size is the width of one expert.
            MixtralConfig(
                num_hidden_layers=4,
                intermediate_size=64,
                num_experts_per_tok=2,
                num_local_experts=8,
            ),
            # Qwen-style shared expert: its own width, not a count of experts.
            Qwen2MoeConfig(
                num_hidden_layers=4,
                moe_intermediate_size=32,
                num_experts_per_tok=2,
                shared_expert_intermediate_size=64,
            ),
        ]
        self.assertGreater(dense.full_context_ratio, 0)
        for hf_config in layouts:
            with self.subTest(type(hf_config).__name__):
                cost = PrefillCost.from_model_config(_model_config(hf_config))
                self.assertEqual(cost, dense)

    def test_a_config_class_without_a_known_mlp_layout_is_rejected(self):
        """A subclass may lay its MLP out differently from its parent, so only
        the listed config classes are priced; any other fails at startup."""

        class DerivedConfig(Qwen3Config):
            pass

        with self.assertRaisesRegex(ValueError, "DerivedConfig"):
            PrefillCost.from_model_config(
                _model_config(DerivedConfig(num_hidden_layers=4))
            )

    def test_mla_attends_with_its_nope_and_rope_widths(self):
        mha = PrefillCost.from_model_config(_model_config(_dense()))
        mla = PrefillCost.from_model_config(
            _model_config(
                DeepseekV2Config(
                    num_hidden_layers=4,
                    moe_intermediate_size=32,
                    num_experts_per_tok=2,
                    n_shared_experts=2,
                    qk_nope_head_dim=12,
                    qk_rope_head_dim=4,
                ),
                arch=AttentionArch.MLA,
                head_dim=256,
            )
        )
        self.assertEqual(mla, mha)

    def test_sliding_window_layers_stop_growing_at_the_window(self):
        full = PrefillCost.from_model_config(_model_config(_dense()))
        half = PrefillCost.from_model_config(
            _model_config(_dense(), window_layers=(1, 3), window=1000)
        )
        self.assertAlmostEqual(half.full_context_ratio, full.full_context_ratio / 2)
        self.assertAlmostEqual(half.window_context_ratio, full.full_context_ratio / 2)
        self.assertAlmostEqual(half.token(1000), full.token(1000))
        self.assertAlmostEqual(
            half.token(5000) - half.token(1000),
            (full.token(5000) - full.token(1000)) / 2,
        )
        # Models outside the hybrid-SWA split name window layers in layer_types,
        # also as an extra checkpoint field on a class that does not declare it.
        for config_class in (GptOssConfig, MixtralConfig):
            with self.subTest(config_class.__name__):
                by_type = PrefillCost.from_model_config(
                    _model_config(
                        config_class(
                            num_hidden_layers=4,
                            intermediate_size=64,
                            num_experts_per_tok=2,
                            sliding_window=1000,
                            layer_types=["full_attention", "sliding_attention"] * 2,
                        ),
                        window=1000,
                    )
                )
                self.assertEqual(by_type, half)
        # Every layer sliding: no full layer is left to grow with the context.
        all_window = PrefillCost.from_model_config(
            _model_config(
                GptOssConfig(
                    num_hidden_layers=4,
                    intermediate_size=64,
                    num_experts_per_tok=2,
                    sliding_window=1000,
                    layer_types=["sliding_attention"] * 4,
                ),
                window=1000,
            )
        )
        self.assertEqual(all_window.full_context_ratio, 0)
        self.assertAlmostEqual(all_window.window_context_ratio, full.full_context_ratio)

    def test_linear_attention_layers_do_not_attend_to_the_context(self):
        """GDN, Mamba and KDA layers keep a fixed-size state: only the
        full-attention layers of a hybrid model grow with the context."""
        full = PrefillCost.from_model_config(_model_config(_dense()))
        hybrid = PrefillCost.from_model_config(
            _model_config(
                Qwen3NextConfig(
                    num_hidden_layers=4,
                    full_attention_interval=2,
                    moe_intermediate_size=32,
                    num_experts_per_tok=2,
                    shared_expert_intermediate_size=64,
                )
            )
        )
        self.assertAlmostEqual(hybrid.full_context_ratio, full.full_context_ratio / 2)
        self.assertEqual(hybrid.window_context_ratio, 0)

    def test_without_attention_a_forward_costs_its_new_tokens(self):
        cost = PrefillCost.from_model_config(_model_config(_dense(), heads=0))
        self.assertEqual(cost, PrefillCost())
        self.assertEqual(cost.forward(extend_lens=[3, 5], seq_lens=[10_000, 20]), 8)

    def test_a_forward_charges_each_row_at_its_sequence_length(self):
        cost = PrefillCost(
            full_context_ratio=1e-3, window_context_ratio=1e-2, sliding_window=100
        )
        # 10 x (1 + 1 + 1) + 4 x (1 + 0.05 + 0.5)
        self.assertAlmostEqual(
            cost.forward(extend_lens=[10, 4], seq_lens=[1000, 50]), 36.2
        )


class _FakeCudaRuntime:
    """Graph launches and events on per-stream queues; the fake GPU finishes the
    oldest unfinished launch of every stream each time the host sleeps."""

    NOT_READY = 600
    FAILURE = 700

    def __init__(self):
        self.cudaError_t = SimpleNamespace(
            cudaSuccess=0, cudaErrorNotReady=self.NOT_READY
        )
        self.cudaEventDisableTiming = 2
        self.launches = {}
        self.in_flight_at_launch = {}
        self.done = {}
        self.event_at = {}
        self.events_created = 0
        self.events_destroyed = []
        self.event_calls = 0
        self.sleeps = 0
        self.fail_record = False
        self.fail_query = False

    def cudaGraphLaunch(self, graph_exec, stream):
        self.in_flight_at_launch.setdefault(stream, []).append(self.in_flight(stream))
        self.launches[stream] = self.launches.get(stream, 0) + 1
        return (0,)

    def cudaEventCreateWithFlags(self, flags):
        self.events_created += 1
        return (0, self.events_created)

    def cudaEventDestroy(self, event):
        self.events_destroyed.append(event)
        return (0,)

    def cudaEventRecord(self, event, stream):
        self.event_calls += 1
        if self.fail_record:
            return (self.FAILURE,)
        self.event_at[event] = (stream, self.launches.get(stream, 0))
        return (0,)

    def cudaEventQuery(self, event):
        self.event_calls += 1
        if self.fail_query:
            return (self.FAILURE,)
        stream, needed = self.event_at[event]
        return (0,) if self.done.get(stream, 0) >= needed else (self.NOT_READY,)

    def sleep(self, _seconds):
        self.sleeps += 1
        for stream, launched in self.launches.items():
            self.done[stream] = min(launched, self.done.get(stream, 0) + 1)

    def in_flight(self, stream):
        return self.launches.get(stream, 0) - self.done.get(stream, 0)


def _check(result):
    if result[0] != 0:
        raise RuntimeError(f"CUDA error {result[0]}")
    return result[1] if len(result) == 2 else None


class TestGraphLaunchPacer(CustomTestCase):
    def setUp(self):
        self.cuda = _FakeCudaRuntime()
        self.pacer = dedup.GraphLaunchPacer()
        for target, value in (
            ("cuda_rt", self.cuda),
            ("checkCudaErrors", _check),
            ("time", SimpleNamespace(sleep=self.cuda.sleep)),
        ):
            patcher = patch.object(dedup, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.registry = dedup.DedupedCudaGraphRegistry()
        group = dedup.GraphExecGroup(graph_exec=11, current_raw_graph=1, uploaded=True)
        self.graph = dedup.DedupedCudaGraph(
            raw_graph=1, original_graph=None, registry=self.registry, group=group
        )

    def _replay(self, stream, times=1, paced=True):
        for _ in range(times):
            self.graph.replay(stream, pacer=self.pacer if paced else None)

    def test_launches_in_flight_stay_bounded_per_stream(self):
        """Each launch past the sixth on a stream waits, before it is issued,
        for the oldest one to finish, and no longer; finished launches' events
        are reused, so only six per stream are created."""
        max_inflight = self.pacer.max_inflight
        self.assertEqual(max_inflight, 6)
        self._replay(stream=1, times=max_inflight)
        # Another stream has its own window.
        self._replay(stream=2, times=max_inflight)
        self.assertEqual(self.cuda.sleeps, 0)
        self._replay(stream=1, times=2 * max_inflight)
        self.assertEqual(
            self.cuda.in_flight_at_launch[1],
            list(range(max_inflight)) + [max_inflight - 1] * (2 * max_inflight),
        )
        self.assertEqual(self.cuda.events_created, 2 * max_inflight)

    def test_unpaced_launches_are_left_alone(self):
        self._replay(stream=3, times=20, paced=False)
        self.assertEqual(self.cuda.launches[3], 20)
        self.assertEqual((self.cuda.events_created, self.cuda.sleeps), (0, 0))

    def _fail_one_launch(self, failure):
        # Fill the window so the next launch queries its oldest event.
        self._replay(stream=1, times=self.pacer.max_inflight)
        setattr(self.cuda, failure, True)
        created = self.cuda.events_created
        with self.assertLogs(dedup.logger, level=logging.ERROR) as logs:
            self._replay(stream=1)
        (message,) = logs.output
        self.assertIn("pacing failed, disabled", message)
        self.assertTrue(self.pacer.failed)
        self.assertEqual(self.cuda.launches[1], self.pacer.max_inflight + 1)
        # A failed wait records no event after the launch either.
        self.assertEqual(self.cuda.events_created, created)
        # The next launches, such as the remaining segments of the same graph,
        # skip the pacer.
        calls = self.cuda.event_calls
        self._replay(stream=1, times=3)
        self.assertEqual(self.cuda.event_calls, calls)
        self.assertEqual(self.cuda.launches[1], self.pacer.max_inflight + 4)

    def test_a_failed_event_record_disables_pacing_and_still_launches(self):
        self._fail_one_launch("fail_record")

    def test_a_failed_event_query_disables_pacing_and_still_launches(self):
        self._fail_one_launch("fail_query")

    def test_close_destroys_every_event_including_one_lost_to_a_failure(self):
        self._fail_one_launch("fail_query")
        self.pacer.close()
        self.assertEqual(
            sorted(self.cuda.events_destroyed),
            list(range(1, self.cuda.events_created + 1)),
        )


def _forward(extend_lens, seq_lens, mode=ForwardMode.EXTEND):
    return SimpleNamespace(
        forward_mode=mode,
        extend_seq_lens_cpu=extend_lens,
        seq_lens_cpu=None if seq_lens is None else torch.tensor(seq_lens),
    )


class TestPrefillLaunchPacing(CustomTestCase):
    def setUp(self):
        self.pacing = dedup.PrefillLaunchPacing(
            min_forward_tokens=10000, prefill_cost=COST, pacer=dedup.GraphLaunchPacer()
        )

    def test_paces_only_forwards_of_at_least_the_threshold(self):
        """8192 new tokens after 65536 cached cost 8192 x 1.73728 = 14232 token
        equivalents; the same tokens with no context cost 8192."""
        self.assertIs(
            self.pacing.pacer_for(_forward([8192], [8192 + 65536])), self.pacing.pacer
        )
        for short in (
            _forward([8192], [8192]),
            # Decode, speculative verification, or no CPU lengths: not prefill.
            _forward([8192], [73728], mode=ForwardMode.DECODE),
            _forward([8192], [73728], mode=ForwardMode.TARGET_VERIFY),
            _forward(None, None),
        ):
            with self.subTest(short=short):
                self.assertIsNone(self.pacing.pacer_for(short))
        # Every row counts: each of these two alone is under the threshold.
        self.assertIsNotNone(
            self.pacing.pacer_for(_forward([4096, 4096], [69632, 69632]))
        )

    def test_a_forward_at_exactly_the_threshold_is_paced(self):
        pacing = dedup.PrefillLaunchPacing(
            min_forward_tokens=int(COST.forward(extend_lens=[8000], seq_lens=[100000])),
            prefill_cost=COST,
            pacer=dedup.GraphLaunchPacer(),
        )
        self.assertIsNotNone(pacing.pacer_for(_forward([8000], [100000])))


class _Segment:
    def __init__(self):
        self.calls = []

    def replay(self, **kwargs):
        self.calls.append(kwargs)


class TestBreakableGraphHandsThePacerToItsSegments(CustomTestCase):
    def setUp(self):
        device = SimpleNamespace(current_stream=lambda: None)
        patcher = patch.object(bcg, "get_device_module", lambda: device)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _replay(self, deduped, pacer):
        graph = bcg.BreakableCUDAGraph(deduped_cuda_graph=deduped)
        graph._segments = [_Segment(), _Segment()]
        graph.replay(pacer=pacer)
        return [seg.calls for seg in graph._segments]

    def test_only_deduplicated_segments_are_paced(self):
        pacer = dedup.GraphLaunchPacer()
        self.assertEqual(
            self._replay(deduped=object(), pacer=pacer), [[{"pacer": pacer}]] * 2
        )
        # Plain torch graphs take no pacer.
        self.assertEqual(self._replay(deduped=None, pacer=pacer), [[{}]] * 2)
        self.assertEqual(self._replay(deduped=object(), pacer=None), [[{}]] * 2)


if __name__ == "__main__":
    unittest.main()
