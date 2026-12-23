import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.run_eval import gsm8k_completion_args, run_eval
from sglang.test.server_fixtures.disaggregation_fixture import (
    HeterogeneousTPServerBase,
)
from sglang.test.test_utils import (
    DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_MODEL_NAME_FOR_TEST,
)

register_cuda_ci(est_time=504, stage="extra-b", runner_config="8-gpu-h20")


class TestDisaggregationMooncakeMHAPrefillLargerTP(HeterogeneousTPServerBase):
    model_path = DEFAULT_MODEL_NAME_FOR_TEST
    prefill_tp_size = 4
    decode_tp_size = 2

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(f"Evaluation metrics: {metrics}")

        self.assertGreater(metrics["score"], 0.60)


# The prefill staging buffer is auto-sized to one chunk (chunked_prefill_size);
# the decode ring is sized manually.
STAGING_ENV = {
    "SGLANG_DISAGG_STAGING_BUFFER": "1",
    "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "1024",
}


class TestDisaggregationStagingDecodeLargerTP(HeterogeneousTPServerBase):
    """Prefill TP=2 -> Decode TP=4 with staging buffer enabled (MHA model)."""

    model_path = DEFAULT_MODEL_NAME_FOR_TEST
    prefill_tp_size = 2
    decode_tp_size = 4
    staging_env = STAGING_ENV

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(f"[Staging DecodeLargerTP] Evaluation metrics: {metrics}")
        self.assertGreater(metrics["score"], 0.60)


class TestDisaggregationGDNHybridHeteroTP(HeterogeneousTPServerBase):
    """Prefill TP=1 -> Decode TP=4 on a GDN-hybrid (gated-delta-net) model.

    Exercises the heterogeneous attn-TP *scatter* path (prefill attn_tp <
    decode attn_tp), where two independent bugs corrupt accuracy without the
    fix in this change set:
      1. GDN conv_state is cat([query|key|value]) with each sub-block
         independently head-sharded; a single contiguous slice straddles the
         q/k/v boundaries and delivers wrong channels.
      2. GQA KV heads are replicated when num_key_value_heads < decode attn_tp;
         the scatter head map must use integer division (tp_rank //
         num_kv_head_replicas), not modulo.
    Without the fix gsm8k collapses (~0.4); with it, it recovers to agg level.
    """

    model_path = DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST
    prefill_tp_size = 1
    decode_tp_size = 4

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(f"[GDNHybridHeteroTP] Evaluation metrics: {metrics}")
        self.assertGreater(metrics["score"], 0.60)


class TestDisaggregationStagingRadixPrefillLargerTP(HeterogeneousTPServerBase):
    """Prefill TP=4 -> Decode TP=2, staging + radix cache on both sides.

    The gsm8k few-shot preamble is a prefix shared by every request. With a
    small chunked-prefill-size it spans several staging grid slots, so a
    prefill radix hit bundles a multi-slot prefix into the first send and the
    decode side reuses its own cached prefix -- the exact grid-split and
    decode-prefix scatter-offset paths that a default (single-slot) prefix
    never reaches. Unpatched, this configuration corrupts KV or wedges; the
    gsm8k score guards against both.
    """

    # Small enough that the shared gsm8k few-shot prefix (~900 tokens) spans
    # several staging grid slots, so a radix hit exercises the grid-split path.
    CHUNKED_PREFILL_SIZE = "256"

    model_path = DEFAULT_MODEL_NAME_FOR_TEST
    prefill_tp_size = 4
    decode_tp_size = 2
    staging_env = STAGING_ENV
    extra_prefill_args = ["--chunked-prefill-size", CHUNKED_PREFILL_SIZE]
    extra_decode_args = [
        *extra_prefill_args,
        "--disaggregation-decode-enable-radix-cache",
    ]

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(f"[Staging Radix PrefillLargerTP] Evaluation metrics: {metrics}")
        self.assertGreater(metrics["score"], 0.60)


if __name__ == "__main__":
    unittest.main()
