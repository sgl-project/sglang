"""A two-stage prefill with --enable-unified-memory feeding a one-stage decode.

Each prefill stage's entries hold only its own layers, so every stage must
write its rows at its layers' place inside the decode's full-layer entries:
the owner's MHA pages and the recurrent state slots. A stage that wrote whole
pages at its own stride would leave the decode reading another stage's layers,
which logprob parity against a non-PD unified reference catches.

The 257-token prompt prefills in 64-token chunks, so every stage also ships
pages while its later chunks still run.
"""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.pd_parity_kit import PDLogprobParityMixin
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_cuda_ci(est_time=240, stage="extra-b", runner_config="4-gpu-h100")

# 24 layers, every fourth full attention: each stage holds 3 full-attention
# and 9 linear-attention layers.
QWEN_GDN_MODEL = "Qwen/Qwen3.5-0.8B"
# The hv1 REGISTER does not carry the decode's entry layer ids yet.
SERVER_ENV = {
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
    "SGLANG_DISAGGREGATION_MAX_HEADER_VER": "0",
}

UNIFIED_MEMORY_ARGS = [
    "--skip-tokenizer-init",
    "--random-seed",
    "1",
    "--enable-unified-memory",
    # Page-major layout requires triton for both.
    "--linear-attn-backend",
    "triton",
    "--mamba-backend",
    "triton",
    "--max-mamba-cache-size",
    "32",
    "--max-total-tokens",
    "4096",
    "--chunked-prefill-size",
    "64",
    "--cuda-graph-backend-decode",
    "disabled",
    "--cuda-graph-backend-prefill",
    "disabled",
]


class TestUnifiedMemoryPrefillPipelineDisaggregation(
    PDLogprobParityMixin, PDDisaggregationServerBase
):
    """Prefill --pp-size 2 on GPUs 0-1, decode on GPU 2, vs a one-GPU
    non-PD unified-memory reference."""

    model = QWEN_GDN_MODEL
    extra_prefill_env = SERVER_ENV
    extra_decode_env = SERVER_ENV
    prefill_tp_size = 1
    prefill_pp_size = 2
    decode_tp_size = 1
    decode_base_gpu_id = 2
    baseline_args = UNIFIED_MEMORY_ARGS
    extra_prefill_args = UNIFIED_MEMORY_ARGS
    extra_decode_args = UNIFIED_MEMORY_ARGS


if __name__ == "__main__":
    unittest.main()
