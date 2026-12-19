"""CPU tests for the ``--enable-mfu-metrics`` FLOP / byte estimates.

* A small dense model keeps the default estimator's numbers.
* DeepSeek-V4.1-Flash (TP 4) goes through the model-aware estimator. Its counts
  are checked against hand-computed values and against a reference per-step
  model (``_reference_step``) at decode bs 1 and 4, a speculative verify step
  and a 4096-token prefill chunk.
* DeepSeek-V3 checks the MLA and dense-layer bookkeeping.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.scheduler_components import metrics_reporter
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.observability.model_perf_estimator import (
    ModelPerfEstimator,
    weight_bytes_per_param,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Trimmed from DeepSeek-V4.1-Flash's config.json (text_config, flattened the
# way the runtime sees it). kv_lora_rank, first_k_dense_replace and
# intermediate_size are DeepseekV3Config defaults the runtime config carries;
# V4 does not use them.
DSV41_FLASH = dict(
    hidden_size=5120,
    num_hidden_layers=40,
    num_attention_heads=64,
    num_key_value_heads=1,
    head_dim=512,
    qk_rope_head_dim=64,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_groups=8,
    moe_intermediate_size=2304,
    n_routed_experts=384,
    n_shared_experts=1,
    num_experts_per_tok=6,
    vocab_size=129280,
    sliding_window=128,
    index_topk=512,
    hc_mult=4,
    kv_lora_rank=512,
    first_k_dense_replace=3,
    intermediate_size=18432,
)
DSV41_QUANT = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}
TP = 4
CTX = 2048  # decode context per request

# Hand-computed DeepSeek-V4.1-Flash sizes (parameters, whole model).
H, L, VOCAB = 5120, 40, 129280
ATTN_PARAMS = (
    5120 * 1280  # q_a
    + 1280 * 64 * 512  # q_b
    + 5120 * 512  # kv, one head
    + 64 * 512 * 1024  # o_a, 8 groups of 8 heads -> o_lora
    + 8 * 1024 * 5120  # o_b
)
EXPERT_PARAMS = 3 * 5120 * 2304  # gate + up + down
FP8_BYTES = 1 + 1 / (32 * 32)  # one UE8M0 scale per 32x32 block
FP4_BYTES = 0.5 + 1 / 32  # MXFP4, one E8M0 scale per 32
KEYS = 128 + 512  # sliding window + index top-k
KV_BYTES = L * 512  # FP8, one 512-wide K=V head per layer, every rank
ACT_BYTES = 2 * L * 4 * 5120 * 2  # hc_mult 4 residual stream, in + out, BF16


def _reference_step(tokens):
    """Per-GPU FLOPs and weight bytes of one target-model step: the plugin's
    ``tools/perf_model.py`` (target model only, no draft, no KV)."""
    distinct = 384 * (1 - (1 - 6 / 384) ** tokens)
    weight_bytes = (
        L * ATTN_PARAMS / TP  # FP8, scales not counted
        + L * EXPERT_PARAMS / TP  # shared expert, FP8
        + L * distinct * EXPERT_PARAMS * FP4_BYTES / TP
        + VOCAB * H * 2 / TP  # LM head, BF16
    )
    active = L * (ATTN_PARAMS + 7 * EXPERT_PARAMS) + VOCAB * H
    attn_score = L * 64 * 512 * 2 * 2 * KEYS
    return tokens * (2 * active + attn_score) / TP, weight_bytes


def _expected_dsv41(tokens, kv_read_keys, logit_tokens):
    """Hand-computed (flops, read, write) for DeepSeek-V4.1-Flash on one GPU."""
    distinct = 384 * (1 - (1 - 6 / 384) ** tokens)
    flops = (
        tokens * 2 * L * (ATTN_PARAMS + 7 * EXPERT_PARAMS) / TP
        + logit_tokens * 2 * VOCAB * H / TP
        + tokens * KEYS * 2 * (512 + 512) * 64 * L / TP
    )
    weights = (
        L * (ATTN_PARAMS + EXPERT_PARAMS) * FP8_BYTES / TP
        + VOCAB * H * 2 / TP
        + distinct * L * EXPERT_PARAMS * FP4_BYTES / TP
    )
    read = weights + kv_read_keys * KV_BYTES + tokens * ACT_BYTES
    write = tokens * (KV_BYTES + ACT_BYTES)
    return flops, read, write


def _model_config(text_config, quant_config=None, dtype=torch.bfloat16, **extra):
    return SimpleNamespace(
        hf_text_config=SimpleNamespace(**text_config),
        hf_config=SimpleNamespace(quantization_config=quant_config),
        dtype=dtype,
        quantization=None,
        is_fp4_experts=False,
        **extra,
    )


def _reporter(model_config, tp_size, kv_cache_dtype="auto"):
    """A SchedulerMetricsReporter built by its constructor with metrics and MFU
    metrics on, so it computes the estimated-perf constants from the config."""
    parallel = SimpleNamespace(
        tp_size=tp_size,
        attn_dp_rank=0,
        attn_tp_rank=0,
        attn_cp_rank=0,
        dp_rank=0,
        pp_rank=0,
        pp_size=1,
    )
    observability = SimpleNamespace(
        decode_log_interval=40,
        enable_mfu_metrics=True,
        enable_forward_pass_metrics=False,
    )
    scheduler = SimpleNamespace(
        model_config=model_config,
        device="cpu",
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace()),
        draft_worker=None,
    )
    context = SimpleNamespace(
        enable_metrics=True,
        is_stats_logging_rank=False,
        current_scheduler_metrics_enabled=False,
    )
    with (
        patch.object(metrics_reporter, "get_parallel", return_value=parallel),
        patch.object(metrics_reporter, "get_observability", return_value=observability),
        patch.object(
            metrics_reporter,
            "get_model",
            return_value=SimpleNamespace(kv_cache_dtype=kv_cache_dtype),
        ),
    ):
        return SchedulerMetricsReporter(
            scheduler=scheduler,
            metrics_collector_context=context,
            metrics_collector=None,
        )


def _decode_batch(seq_lens, spec_algorithm=SpeculativeAlgorithm.NONE):
    return SimpleNamespace(
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        reqs=[],
        spec_algorithm=spec_algorithm,
    )


def _prefill_batch(extend_lens, prefix_lens):
    return SimpleNamespace(extend_lens=extend_lens, prefix_lens=prefix_lens)


class TestDenseModelUnchanged(CustomTestCase):
    """A dense GQA model keeps the default estimator."""

    def setUp(self):
        dense = dict(hidden_size=256, num_hidden_layers=2, intermediate_size=512)
        model_config = _model_config(
            dense,
            hidden_size=256,
            num_attention_layers=2,
            head_dim=64,
            get_num_attention_heads=lambda tp: 4 // tp,
            get_num_kv_heads=lambda tp: 2 // tp,
        )
        self.reporter = _reporter(model_config, tp_size=1)

    def test_uses_default_estimator(self):
        self.assertIsNone(self.reporter._model_perf)

    def test_prefill(self):
        # Per token: linear 2,359,296 FLOPs, weights 2,359,296 B, KV 1,024 B,
        # QKV act 5,120 B, FFN act 6,144 B, attention act 2,048 B;
        # attention 2,048 FLOPs per pair; 8 * 4 + 8 * 9 / 2 = 68 pairs.
        flops, read, write = self.reporter._estimate_prefill_perf(
            _prefill_batch([8], [4])
        )
        self.assertEqual(flops, 8 * 2359296 + 2048 * 68)
        self.assertEqual(read, 8 * 2359296 + 8 * 5120 + 8 * 2048 + 4 * 1024)
        self.assertEqual(write, 8 * (1024 + 5120 + 6144))

    def test_decode(self):
        flops, read, write = self.reporter._estimate_decode_perf(
            _decode_batch([10, 20]), num_tokens=2
        )
        self.assertEqual(flops, 2 * 2359296 + 2048 * 30)
        self.assertEqual(read, 2 * 2359296 + 2 * 5120 + 2 * 1024 + 30 * 1024)
        self.assertEqual(write, 2 * (1024 + 5120 + 6144))


class TestDeepseekV41Flash(CustomTestCase):
    def setUp(self):
        model_config = _model_config(DSV41_FLASH, DSV41_QUANT)
        self.reporter = _reporter(model_config, tp_size=TP, kv_cache_dtype="fp8_e4m3")
        self.estimator = self.reporter._model_perf

    def assertClose(self, actual, expected, rel=1e-9):
        self.assertAlmostEqual(actual / expected, 1.0, delta=rel)

    def test_constants(self):
        est = self.estimator
        self.assertIsNotNone(est)
        self.assertEqual(est.max_keys_per_query, KEYS)
        self.assertTrue(est.sparse_attention)
        self.assertEqual((est.num_experts, est.top_k), (384, 6))
        self.assertEqual(est.kv_bytes_per_token, KV_BYTES)
        self.assertEqual(
            weight_bytes_per_param(DSV41_QUANT, 2.0), (FP8_BYTES, FP4_BYTES)
        )
        self.assertEqual(est.linear_flops_per_token, 7486832640)
        self.assertEqual(est.expert_weight_bytes, 188006400)
        self.assertEqual(est.dense_weight_bytes, 1952588800)

    def _check_decode(self, bs, spec):
        algo = SpeculativeAlgorithm.DSPARK if spec else SpeculativeAlgorithm.NONE
        tokens_per_req = 6 if spec else 1
        with patch.object(
            metrics_reporter,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=6),
        ):
            # num_tokens is the accepted count; the verify step runs all 6.
            flops, read, write = self.reporter._estimate_decode_perf(
                _decode_batch([CTX] * bs, algo), num_tokens=bs
            )
        tokens = bs * tokens_per_req
        exp_flops, exp_read, exp_write = _expected_dsv41(
            tokens, kv_read_keys=tokens * KEYS, logit_tokens=tokens
        )
        self.assertClose(flops, exp_flops)
        self.assertClose(read, exp_read)
        self.assertClose(write, exp_write)

        ref_flops, ref_weights = _reference_step(tokens)
        self.assertClose(flops, ref_flops)
        weights = read - tokens * KEYS * KV_BYTES - tokens * ACT_BYTES
        # Only the FP8 block scales (1/1024 of the FP8 bytes) differ.
        self.assertClose(weights, ref_weights, rel=1e-3)
        return flops, read

    def test_decode_bs1(self):
        flops, _ = self._check_decode(1, spec=False)
        self.assertEqual(flops, 8656650240)

    def test_decode_bs4(self):
        self._check_decode(4, spec=False)

    def test_spec_verify_bs4(self):
        self._check_decode(4, spec=True)

    def test_prefill_chunk_4096(self):
        # Last chunk of a 16K prompt: every query sees the full 640 keys.
        flops, read, write = self.reporter._estimate_prefill_perf(
            _prefill_batch([4096], [12288])
        )
        exp_flops, exp_read, exp_write = _expected_dsv41(
            4096, kv_read_keys=12288, logit_tokens=1
        )
        self.assertClose(flops, exp_flops)
        self.assertClose(read, exp_read)
        self.assertClose(write, exp_write)
        # The reference also counts logits for all 4096 tokens.
        ref_flops, _ = _reference_step(4096)
        self.assertClose(flops, ref_flops - 4095 * 2 * VOCAB * H / TP)

    def test_prefill_first_chunk_pairs(self):
        # Query i sees min(i, 640) keys: 640 * 641 / 2 + (4096 - 640) * 640.
        est = self.estimator
        self.assertEqual(est._attention_pairs(0, 4096), 205120 + 3456 * 640)
        self.assertEqual(
            est._attention_pairs(600, 100), 40 * 600 + 40 * 41 // 2 + 60 * 640
        )
        self.assertEqual(est._attention_pairs(10, 5), 5 * 10 + 15)


class TestDeepseekV3(CustomTestCase):
    def test_mla_moe_counts(self):
        v3 = dict(
            hidden_size=7168,
            num_hidden_layers=61,
            num_attention_heads=128,
            num_key_value_heads=128,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            intermediate_size=18432,
            moe_intermediate_size=2048,
            n_routed_experts=256,
            n_shared_experts=1,
            num_experts_per_tok=8,
            first_k_dense_replace=3,
            moe_layer_freq=1,
            vocab_size=129280,
        )
        quant = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        est = ModelPerfEstimator.from_hf_config(
            SimpleNamespace(**v3), quant, tp_size=1, kv_cache_bytes=2.0
        )
        attn = (
            7168 * 1536
            + 1536 * 128 * 192
            + 7168 * (512 + 64)
            + 512 * 128 * (128 + 128)
            + 128 * 128 * 7168
        )
        expert = 3 * 7168 * 2048
        active = 61 * attn + 58 * 9 * expert + 3 * 3 * 7168 * 18432
        self.assertEqual(est.linear_flops_per_token, 2 * active)
        # About 37B active parameters per token, embeddings excluded.
        self.assertTrue(36e9 < active + 129280 * 7168 < 37.5e9)
        fp8 = 1 + 4 / (128 * 128)
        self.assertAlmostEqual(
            est.dense_weight_bytes,
            (61 * attn + 58 * expert + 3 * 3 * 7168 * 18432) * fp8 + 129280 * 7168 * 2,
            delta=1.0,
        )
        self.assertEqual(est.expert_weight_bytes, 58 * expert * fp8)
        self.assertEqual(est.kv_bytes_per_token, 61 * 576 * 2)
        self.assertEqual(est.attn_flops_per_pair, 2 * (192 + 128) * 128 * 61)
        self.assertIsNone(est.max_keys_per_query)

    def test_dense_model_returns_none(self):
        dense = SimpleNamespace(
            hidden_size=4096,
            num_hidden_layers=32,
            num_attention_heads=32,
            intermediate_size=11008,
            vocab_size=32000,
        )
        self.assertIsNone(ModelPerfEstimator.from_hf_config(dense, None, tp_size=1))


if __name__ == "__main__":
    unittest.main()
