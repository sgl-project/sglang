"""FA3 picks MHA or absorbed MLA for a DeepSeek prefill by cost, not a fixed threshold.

A prefill with P cached and E new tokens pays, under MHA, one kv_b_proj
up-projection per cached token, and under absorbed MLA, wider attention on each
of its E * (P + (E + 1) / 2) causal query-key pairs. The old rule took MHA only
for P == 0 or P >= SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD (8192), so a one-token
radix hit sent an 8K prompt through absorbed attention and a 16-token turn on a
32K context through MHA. Inside the breakable prefill graph every prefill stays
absorbed, so the FA3 backend leaves the batches that MHA wins by more than the
graph saves to the eager path.
"""

import functools
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.model_executor.cuda_graph_config import Backend  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.models.deepseek_common import (  # noqa: E402
    attention_backend_handler as handler,
)
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (  # noqa: E402
    AttnForwardMethod,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

V2_DIMS = dict(
    qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, kv_lora_rank=512
)
# GLM-4.7-Flash (glm4_moe_lite) shares the handler with wider nope and v dims.
GLM_DIMS = dict(
    qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, kv_lora_rank=512
)


def _attn(**dims):
    return SimpleNamespace(
        flashinfer_mla_disable_ragged=False,
        chunked_prefix_cache_threshold=8192,
        disable_chunked_prefix_cache=False,
        **(dims or V2_DIMS),
    )


def _batch(prefix_lens, extend_lens, mode=ForwardMode.EXTEND):
    return SimpleNamespace(
        forward_mode=mode,
        extend_prefix_lens_cpu=list(prefix_lens),
        extend_seq_lens_cpu=list(extend_lens),
        seq_lens_cpu=[p + e for p, e in zip(prefix_lens, extend_lens)],
        get_max_chunk_capacity=lambda: 128 * 1024,
    )


class _PatchedRuntime(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.parallel = SimpleNamespace(dcp_enabled=False, attn_tp_size=1)
        self.lora = SimpleNamespace(enable_lora=False)
        self.platform = SimpleNamespace(is_sm90=True)
        graph = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend=Backend.BREAKABLE)
            )
        )
        for name, value in (
            ("get_schedule", SimpleNamespace(disable_chunked_prefix_cache=False)),
            (
                "get_exec",
                SimpleNamespace(
                    deterministic=SimpleNamespace(enable_deterministic_inference=False),
                    graph=graph,
                ),
            ),
            ("get_parallel", self.parallel),
            ("get_lora", self.lora),
            ("get_platform", self.platform),
        ):
            patcher = mock.patch.object(handler, name, return_value=value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in (
            "is_in_breakable_cuda_graph",
            "is_in_tc_piecewise_cuda_graph",
            "is_cp_active",
            "is_mla_cp_enabled",
            "is_kv_b_lora_active",
            "is_in_full_prefill_graph",
        ):
            patcher = mock.patch.object(handler, name, return_value=False, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        envs.SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD.clear()


class TestFa3MlaPrefillDispatch(_PatchedRuntime):
    def _fa3(self, prefix_lens, extend_lens, mode=ForwardMode.EXTEND, **dims):
        return handler.handle_attention_fa3(
            _attn(**dims), _batch(prefix_lens, extend_lens, mode)
        )

    def test_saved_pairs(self):
        # 8191 new tokens on a 1-token radix hit: 8191 * (1 + 4096) pairs, one
        # cached token up-projected.
        self.assertEqual(
            handler.mha_prefill_saved_pairs([1], [8191]), 8191 * 4097 - 400
        )
        # A 16-token turn on a 32K context: MHA up-projects 32768 tokens to save
        # 16 * (32768 + 8.5) pairs.
        self.assertEqual(
            handler.mha_prefill_saved_pairs([32768], [16]),
            16 * 32768 + 136 - 400 * 32768,
        )

    def test_long_prefill_on_short_prefix_takes_mha(self):
        for prefix, new in ((1, 8191), (512, 4096), (2048, 6144), (8191, 1024)):
            with self.subTest(prefix=prefix, new=new):
                self.assertEqual(
                    self._fa3([prefix], [new]), AttnForwardMethod.MHA_ONE_SHOT
                )

    def test_short_turn_on_long_context_stays_absorbed(self):
        for prefix, new in ((8192, 64), (32768, 256), (100_000, 128)):
            with self.subTest(prefix=prefix, new=new):
                self.assertEqual(self._fa3([prefix], [new]), AttnForwardMethod.MLA)

    def test_crossover_follows_new_tokens(self):
        # At P = 8192 the measured crossover sits near 400 new tokens.
        self.assertEqual(self._fa3([8192], [256]), AttnForwardMethod.MLA)
        self.assertEqual(self._fa3([8192], [1024]), AttnForwardMethod.MHA_ONE_SHOT)

    def test_mixed_batch_decode_rows_count_their_context(self):
        # One 2K-token prefill chunk plus four decode rows on 20K contexts: the
        # decode rows would up-project 80K tokens to save almost nothing.
        prefix = [0] + [20_000] * 4
        new = [2048] + [1] * 4
        self.assertEqual(
            self._fa3(prefix, new, ForwardMode.MIXED), AttnForwardMethod.MLA
        )
        self.assertEqual(
            self._fa3([0, 1], [2048, 2048], ForwardMode.MIXED),
            AttnForwardMethod.MHA_ONE_SHOT,
        )

    def test_no_prefix_still_takes_mha(self):
        self.assertEqual(self._fa3([0], [16]), AttnForwardMethod.MHA_ONE_SHOT)

    def test_explicit_threshold_keeps_the_old_rule(self):
        with envs.SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD.override(8192):
            self.assertEqual(self._fa3([1], [8191]), AttnForwardMethod.MLA)
            self.assertEqual(self._fa3([32768], [16]), AttnForwardMethod.MHA_ONE_SHOT)

    def test_unfitted_head_dims_keep_the_old_rule(self):
        # The 400-pair price was fitted on V2/V3 dims only.
        self.assertEqual(self._fa3([1], [8191], **GLM_DIMS), AttnForwardMethod.MLA)
        self.assertEqual(
            self._fa3([32768], [16], **GLM_DIMS), AttnForwardMethod.MHA_ONE_SHOT
        )

    def test_kv_b_lora_keeps_the_old_rule(self):
        # MHA re-projects cached prefix rows through kv_b_proj, which a LoRA
        # adapter on kv_b_proj cannot cover.
        with mock.patch.object(handler, "is_kv_b_lora_active", return_value=True):
            self.assertEqual(self._fa3([1], [8191]), AttnForwardMethod.MLA)

    def test_dcp_and_other_gpus_keep_the_old_rule(self):
        self.parallel.dcp_enabled = True
        self.assertEqual(self._fa3([1], [8191]), AttnForwardMethod.MLA)
        self.parallel.dcp_enabled = False
        self.platform.is_sm90 = False
        self.assertEqual(self._fa3([1], [8191]), AttnForwardMethod.MLA)

    def test_other_backends_keep_the_threshold(self):
        self.assertEqual(
            handler.handle_attention_flashinfer(_attn(), _batch([1], [8191])),
            AttnForwardMethod.MLA,
        )

    def test_full_prefill_graph_capture_keeps_the_old_rule(self):
        # The full prefill graph captures cached-prefix buckets as MHA
        # chunked-KV; a priced capture would record absorbed MLA instead.
        with mock.patch.object(handler, "is_in_full_prefill_graph", return_value=True):
            self.assertEqual(self._fa3([1], [8191]), AttnForwardMethod.MLA)
            self.assertEqual(self._fa3([32768], [16]), AttnForwardMethod.MHA_ONE_SHOT)

    def test_captured_prefill_stays_absorbed(self):
        with mock.patch.object(
            handler, "is_in_breakable_cuda_graph", return_value=True
        ):
            self.assertEqual(self._fa3([1], [8191]), AttnForwardMethod.MLA)


class TestBreakableGraphLeavesLongMhaPrefillsEager(_PatchedRuntime):
    def _model_runner(self, **overrides):
        fields = dict(
            use_mla_backend=True,
            prefill_attention_backend_str="fa3",
            is_draft_worker=False,
            model_config=SimpleNamespace(num_attention_heads=16, **V2_DIMS),
        )
        fields.update(overrides)
        return SimpleNamespace(**fields)

    def test_rule_applies_only_where_it_was_fitted(self):
        self.assertEqual(
            handler.eager_mha_prefill_local_heads(self._model_runner()), 16
        )
        for overrides in (
            dict(prefill_attention_backend_str="flashinfer"),
            dict(is_draft_worker=True),
            dict(model_config=SimpleNamespace(num_attention_heads=20, **GLM_DIMS)),
        ):
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                self.assertEqual(
                    handler.eager_mha_prefill_local_heads(
                        self._model_runner(**overrides)
                    ),
                    0,
                )
        self.lora.enable_lora = True
        self.assertEqual(handler.eager_mha_prefill_local_heads(self._model_runner()), 0)

    def test_eager_bar_scales_with_local_heads(self):
        # DeepSeek-V3 has 128 heads: 16 per rank at TP 8, all 128 with DP
        # attention, which lowers the graph-exit bar in saved pairs 8x.
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        runner = self._model_runner(
            model_config=SimpleNamespace(num_attention_heads=128, **V2_DIMS)
        )
        self.parallel.attn_tp_size = 8
        self.assertEqual(handler.eager_mha_prefill_local_heads(runner), 16)
        tp8 = FlashAttentionBackend._eager_mha_prefill_rule(runner)
        self.parallel.attn_tp_size = 1
        self.assertEqual(handler.eager_mha_prefill_local_heads(runner), 128)
        dp = FlashAttentionBackend._eager_mha_prefill_rule(runner)
        # A 1024-token chunk on 4096 cached tokens saves about 3.1M pairs: worth
        # leaving the graph only with 128 local heads. On 2048 cached tokens it
        # saves 1.8M pairs and stays in the graph at either width.
        self.assertFalse(tp8([4096], [1024]))
        self.assertTrue(dp([4096], [1024]))
        self.assertFalse(dp([2048], [1024]))

    def test_config_without_nope_dim_keeps_the_old_rule(self):
        # MiniCPM3's model config sets kv_lora_rank and qk_rope_head_dim only.
        minicpm3 = SimpleNamespace(
            num_attention_heads=40,
            kv_lora_rank=256,
            qk_rope_head_dim=32,
            v_head_dim=128,
        )
        runner = self._model_runner(model_config=minicpm3)
        self.assertEqual(handler.eager_mha_prefill_local_heads(runner), 0)

    def test_backend_init_builds_the_rule(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        rule = FlashAttentionBackend._eager_mha_prefill_rule(self._model_runner())
        self.assertTrue(rule([1], [8191]))
        self.assertFalse(rule([1], [4096]))
        minicpm3 = SimpleNamespace(
            num_attention_heads=40,
            kv_lora_rank=256,
            qk_rope_head_dim=32,
            v_head_dim=128,
        )
        self.assertIsNone(
            FlashAttentionBackend._eager_mha_prefill_rule(
                self._model_runner(model_config=minicpm3)
            )
        )

    BATCHES = (
        ([1], [4096]),
        ([1], [8191]),
        ([0], [8192]),
        ([32768], [1024]),
        ([32768], [2048]),
        ([20_000] * 64, [1] * 64),
        # Mixed: a long prefill chunk next to decode rows on long contexts.
        ([0] + [20_000] * 8, [8000] + [1] * 8),
        ([2048] + [30_000] * 32, [6144] + [1] * 32),
        ([0] + [100] * 4, [8000] + [1] * 4),
    )

    def test_vote_and_forward_time_agree(self):
        backend = self._backend()
        for prefix, extend in self.BATCHES:
            with self.subTest(prefix=prefix[:2], extend=extend[:2]):
                forward = backend.can_run_prefill_cuda_graph(
                    SimpleNamespace(
                        extend_prefix_lens_cpu=prefix, extend_seq_lens_cpu=extend
                    )
                )
                vote = backend.vote_prefill_cuda_graph(
                    SimpleNamespace(prefix_lens=prefix, extend_lens=extend)
                )
                self.assertEqual(forward, vote)

    def test_declined_batches_take_mha(self):
        backend = self._backend()
        declined = 0
        for prefix, extend in self.BATCHES:
            if backend.can_run_prefill_cuda_graph(
                SimpleNamespace(
                    extend_prefix_lens_cpu=prefix, extend_seq_lens_cpu=extend
                )
            ):
                continue
            declined += 1
            mode = ForwardMode.MIXED if len(prefix) > 1 else ForwardMode.EXTEND
            with self.subTest(prefix=prefix[:2], extend=extend[:2]):
                self.assertIn(
                    handler.handle_attention_fa3(_attn(), _batch(prefix, extend, mode)),
                    (AttnForwardMethod.MHA_ONE_SHOT, AttnForwardMethod.MHA_CHUNKED_KV),
                )
        self.assertGreaterEqual(declined, 4)

    def _backend(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        backend._prefers_eager_mha_prefill = functools.partial(
            handler.prefers_eager_mha_prefill, num_local_heads=16
        )
        return backend

    def test_replay_decision(self):
        backend = self._backend()
        replay = lambda p, e: backend.can_run_prefill_cuda_graph(  # noqa: E731
            SimpleNamespace(extend_prefix_lens_cpu=p, extend_seq_lens_cpu=e)
        )
        # Measured on H100: graph-replayed MLA wins up to about 4K new tokens on
        # a short prefix; eager MHA wins at 8K, and at 2K new on a 32K context.
        self.assertTrue(replay([1], [4096]))
        self.assertFalse(replay([1], [8191]))
        self.assertFalse(replay([32768], [2048]))
        self.assertTrue(replay([32768], [1024]))
        # Decode rows converted to 1-token extends always replay.
        self.assertTrue(replay([20_000] * 64, [1] * 64))
        # Without the rule (other models, LoRA, CP) every batch replays.
        backend._prefers_eager_mha_prefill = None
        self.assertTrue(replay([1], [8191]))

    def test_dp_vote_matches_forward_time(self):
        from sglang.srt.managers.scheduler_components import dp_attn
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        backend = self._backend()
        runner = mock.Mock(spec=dp_attn.PrefillCudaGraphRunner)
        runner._backend_vote_prefill_cuda_graph = backend.vote_prefill_cuda_graph
        runner.can_replay_locally.return_value = True
        runner.enable_lora = False
        runner.max_context_size = None
        runner.max_seq_len = None

        def vote(prefix_lens, extend_lens):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                multimodal_inputs=None,
                input_embeds=None,
                replace_embeds=None,
                prefix_lens=prefix_lens,
                extend_lens=extend_lens,
                return_logprob=False,
                batch_size=lambda: len(prefix_lens),
                seq_lens_cpu=None,
                reqs=[],
                has_bidir_reqs=False,
            )
            return dp_attn._local_prefill_cuda_graph_vote(
                local_batch=batch,
                num_tokens=sum(extend_lens),
                prefill_graph_runner=runner,
                coordinated_prefill=True,
                breakable_prefill=True,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=object(),
            )

        # Every DP rank must reach the forward-time verdict, or collectives split.
        self.assertTrue(vote([1], [4096]))
        self.assertFalse(vote([1], [8191]))


if __name__ == "__main__":
    unittest.main()
