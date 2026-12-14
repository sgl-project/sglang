# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""The GB300 release points' server command lines parse on this tree.

Each entry is the `sglang.launch_server` command line one of the 7 GB300 release
points (G1-G7) ran with, node 0, as its sweep log printed
it (only the rendezvous address is a placeholder). Every argument must be known
and valid here and keep the value those runs had; no model is loaded.
"""

import argparse
import shlex
import unittest

from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GB300_RELEASE_COMMANDS = {
    # G1: TP8/EP8 2x4, CC1 MRR1, flashinfer_mxfp4
    "G1": (
        "--model-path /model --served-model-name ergo-1 --host 0.0.0.0 --port "
        "8000 --nccl-port 17500 --enable-metrics --dist-init-addr 10.0.0.1:8300 "
        "--nnodes 2 --node-rank 0 --attention-backend trtllm_mha "
        "--chunked-prefill-size 16384 --context-length 1048576 "
        "--cuda-graph-max-bs-decode 8 --disable-prefill-cuda-graph --dtype "
        "bfloat16 --enable-cache-report --enable-fp32-lm-head "
        "--enable-metrics-for-all-schedulers --enable-shared-experts-attn-tp "
        "--expert-parallel-size 8 --json-model-override-args "
        "'{\"max_position_embeddings\":1048576}' --kv-cache-dtype fp8_e4m3 "
        "--load-format safetensors --log-level info --max-prefill-tokens 16384 "
        "--max-running-requests 1 --mem-fraction-static 0.85 --moe-a2a-backend "
        "none --moe-runner-backend flashinfer_mxfp4 --prefill-max-requests 8 "
        "--random-seed 42 --schedule-policy fcfs --speculative-algorithm DSPARK "
        "--speculative-draft-kv-cache-dtype bf16 "
        "--speculative-draft-load-format safetensors "
        "--speculative-draft-model-path /draft "
        "--speculative-draft-model-quantization unquant "
        "--speculative-dspark-block-size 7 --stream-interval 1 "
        "--swa-full-tokens-ratio 0.03 --swa-kv-cache-dtype bf16 "
        "--tensor-parallel-size 8 --tokenizer-worker-num 8 --watchdog-timeout "
        "3600"
    ),
    # G2: TEP4, CC1 MRR1, flashinfer_mxfp4
    "G2": (
        "--model-path /model --served-model-name ergo-1 --host 0.0.0.0 --port "
        "8000 --nccl-port 17500 --enable-metrics --attention-backend trtllm_mha "
        "--chunked-prefill-size 16384 --context-length 1048576 "
        "--cuda-graph-max-bs-decode 8 --disable-prefill-cuda-graph --dtype "
        "bfloat16 --enable-cache-report --enable-fp32-lm-head "
        "--enable-metrics-for-all-schedulers --enable-shared-experts-attn-tp "
        "--expert-parallel-size 4 --json-model-override-args "
        "'{\"max_position_embeddings\":1048576}' --kv-cache-dtype fp8_e4m3 "
        "--load-format safetensors --log-level info --max-prefill-tokens 16384 "
        "--max-running-requests 1 --mem-fraction-static 0.85 --moe-a2a-backend "
        "none --moe-runner-backend flashinfer_mxfp4 --prefill-max-requests 8 "
        "--random-seed 42 --schedule-policy fcfs --speculative-algorithm DSPARK "
        "--speculative-draft-load-format safetensors "
        "--speculative-draft-model-path /draft "
        "--speculative-draft-model-quantization unquant "
        "--speculative-dspark-block-size 7 --stream-interval 1 "
        "--swa-full-tokens-ratio 0.03 --tensor-parallel-size 4 "
        "--tokenizer-worker-num 8 --watchdog-timeout 3600"
    ),
    # G3: TP8 2x4, CC14 MRR14, MegaMoE
    "G3": (
        "--model-path /model --served-model-name ergo-1 --host 0.0.0.0 --port "
        "8000 --nccl-port 17500 --enable-metrics --dist-init-addr 10.0.0.1:8300 "
        "--nnodes 2 --node-rank 0 --attention-backend trtllm_mha "
        "--chunked-prefill-size 16384 --context-length 1048576 "
        "--cuda-graph-max-bs-decode 14 --deepep-v2-mode direct "
        "--disable-prefill-cuda-graph --dtype bfloat16 --enable-cache-report "
        "--enable-fp32-lm-head --enable-hierarchical-cache "
        "--enable-metrics-for-all-schedulers --enable-shared-experts-attn-tp "
        "--expert-parallel-size 8 --hicache-io-backend kernel "
        "--hicache-mem-layout page_first --hicache-size 115 "
        "--hicache-write-policy write_back --json-model-override-args "
        "'{\"max_position_embeddings\":1048576}' --kv-cache-dtype fp8_e4m3 "
        "--load-format safetensors --log-level info --max-prefill-tokens 16384 "
        "--max-running-requests 14 --mem-fraction-static 0.9 --moe-a2a-backend "
        "megamoe --moe-runner-backend deep_gemm --prefill-decode-interval 64 "
        "--prefill-decode-interval-min-bs 2 --prefill-max-requests 8 "
        "--random-seed 42 --schedule-policy fcfs --speculative-algorithm DSPARK "
        "--speculative-draft-kv-cache-dtype bf16 "
        "--speculative-draft-load-format safetensors "
        "--speculative-draft-model-path /draft "
        "--speculative-draft-model-quantization unquant "
        "--speculative-dspark-block-size 7 --stream-interval 20 "
        "--swa-full-tokens-ratio 0.02 --swa-kv-cache-dtype bf16 "
        "--tensor-parallel-size 8 --tokenizer-worker-num 8 --watchdog-timeout "
        "3600"
    ),
    # G4: TP8 2x4, CC24 MRR24, MegaMoE
    "G4": (
        "--model-path /model --served-model-name ergo-1 --host 0.0.0.0 --port "
        "8000 --nccl-port 17500 --enable-metrics --dist-init-addr 10.0.0.1:8300 "
        "--nnodes 2 --node-rank 0 --attention-backend trtllm_mha "
        "--chunked-prefill-size 16384 --context-length 1048576 "
        "--cuda-graph-max-bs-decode 24 --deepep-v2-mode direct "
        "--disable-prefill-cuda-graph --dtype bfloat16 --enable-cache-report "
        "--enable-fp32-lm-head --enable-hierarchical-cache "
        "--enable-metrics-for-all-schedulers --enable-shared-experts-attn-tp "
        "--expert-parallel-size 8 --hicache-io-backend kernel "
        "--hicache-mem-layout page_first --hicache-size 115 "
        "--hicache-write-policy write_back --json-model-override-args "
        "'{\"max_position_embeddings\":1048576}' --kv-cache-dtype fp8_e4m3 "
        "--load-format safetensors --log-level info --max-prefill-tokens 16384 "
        "--max-running-requests 24 --mem-fraction-static 0.9 --moe-a2a-backend "
        "megamoe --moe-runner-backend deep_gemm --prefill-decode-interval 64 "
        "--prefill-decode-interval-min-bs 4 --prefill-max-requests 8 "
        "--random-seed 42 --schedule-policy fcfs --speculative-algorithm DSPARK "
        "--speculative-draft-kv-cache-dtype bf16 "
        "--speculative-draft-load-format safetensors "
        "--speculative-draft-model-path /draft "
        "--speculative-draft-model-quantization unquant "
        "--speculative-dspark-block-size 7 --stream-interval 20 "
        "--swa-full-tokens-ratio 0.02 --swa-kv-cache-dtype bf16 "
        "--tensor-parallel-size 8 --tokenizer-worker-num 8 --watchdog-timeout "
        "3600"
    ),
    # G5: TP8 2x4, CC36 MRR36, MegaMoE
    "G5": (
        "--model-path /model --served-model-name ergo-1 --host 0.0.0.0 --port "
        "8000 --nccl-port 17500 --enable-metrics --dist-init-addr 10.0.0.1:8300 "
        "--nnodes 2 --node-rank 0 --attention-backend trtllm_mha "
        "--chunked-prefill-size 16384 --context-length 1048576 "
        "--cuda-graph-max-bs-decode 36 --deepep-v2-mode direct "
        "--disable-prefill-cuda-graph --dtype bfloat16 --enable-cache-report "
        "--enable-fp32-lm-head --enable-hierarchical-cache "
        "--enable-metrics-for-all-schedulers --enable-shared-experts-attn-tp "
        "--expert-parallel-size 8 --hicache-io-backend kernel "
        "--hicache-mem-layout page_first --hicache-size 115 "
        "--hicache-write-policy write_back --json-model-override-args "
        "'{\"max_position_embeddings\":1048576}' --kv-cache-dtype fp8_e4m3 "
        "--load-format safetensors --log-level info --max-prefill-tokens 16384 "
        "--max-running-requests 36 --mem-fraction-static 0.9 --moe-a2a-backend "
        "megamoe --moe-runner-backend deep_gemm --prefill-decode-interval 56 "
        "--prefill-decode-interval-min-bs 4 --prefill-max-requests 8 "
        "--random-seed 42 --schedule-policy fcfs --speculative-algorithm DSPARK "
        "--speculative-draft-kv-cache-dtype bf16 "
        "--speculative-draft-load-format safetensors "
        "--speculative-draft-model-path /draft "
        "--speculative-draft-model-quantization unquant "
        "--speculative-dspark-block-size 7 --stream-interval 20 "
        "--swa-full-tokens-ratio 0.02 --swa-kv-cache-dtype bf16 "
        "--tensor-parallel-size 8 --tokenizer-worker-num 8 --watchdog-timeout "
        "3600"
    ),
    # G6: TEP4, CC36 MRR24, MegaMoE
    "G6": (
        "--model-path /model --served-model-name ergo-1 --host 0.0.0.0 --port "
        "8000 --nccl-port 17500 --enable-metrics --attention-backend trtllm_mha "
        "--chunked-prefill-size 16384 --context-length 1048576 "
        "--cuda-graph-max-bs-decode 24 --deepep-v2-mode direct "
        "--disable-prefill-cuda-graph --dtype bfloat16 --enable-cache-report "
        "--enable-fp32-lm-head --enable-hierarchical-cache "
        "--enable-metrics-for-all-schedulers --enable-shared-experts-attn-tp "
        "--expert-parallel-size 4 --hicache-io-backend kernel "
        "--hicache-mem-layout page_first --hicache-size 120 "
        "--hicache-write-policy write_back --json-model-override-args "
        "'{\"max_position_embeddings\":1048576}' --kv-cache-dtype fp8_e4m3 "
        "--load-format safetensors --log-level info --max-prefill-tokens 16384 "
        "--max-running-requests 24 --mem-fraction-static 0.92 --moe-a2a-backend "
        "megamoe --moe-runner-backend deep_gemm --prefill-decode-interval 32 "
        "--prefill-decode-interval-min-bs 4 --prefill-max-requests 8 "
        "--random-seed 42 --schedule-policy fcfs --speculative-algorithm DSPARK "
        "--speculative-draft-kv-cache-dtype bf16 "
        "--speculative-draft-load-format safetensors "
        "--speculative-draft-model-path /draft "
        "--speculative-draft-model-quantization unquant "
        "--speculative-dspark-block-size 6 --stream-interval 20 "
        "--swa-full-tokens-ratio 0.015 --swa-kv-cache-dtype bf16 "
        "--tensor-parallel-size 4 --tokenizer-worker-num 8 --watchdog-timeout "
        "3600"
    ),
    # G7: TEP4, CC56 MRR48, MegaMoE
    "G7": (
        "--model-path /model --served-model-name ergo-1 --host 0.0.0.0 --port "
        "8000 --nccl-port 17500 --enable-metrics --attention-backend trtllm_mha "
        "--chunked-prefill-size 16384 --context-length 1048576 "
        "--cuda-graph-max-bs-decode 48 --deepep-v2-mode direct "
        "--disable-prefill-cuda-graph --dtype bfloat16 --enable-cache-report "
        "--enable-fp32-lm-head --enable-hierarchical-cache "
        "--enable-metrics-for-all-schedulers --enable-shared-experts-attn-tp "
        "--expert-parallel-size 4 --hicache-io-backend kernel "
        "--hicache-mem-layout page_first --hicache-size 115 "
        "--hicache-write-policy write_back --json-model-override-args "
        "'{\"max_position_embeddings\":1048576}' --kv-cache-dtype fp8_e4m3 "
        "--load-format safetensors --log-level info --max-prefill-tokens 16384 "
        "--max-running-requests 48 --mem-fraction-static 0.92 --moe-a2a-backend "
        "megamoe --moe-runner-backend deep_gemm --prefill-decode-interval 12 "
        "--prefill-decode-interval-min-bs 8 --prefill-max-requests 8 "
        "--random-seed 42 --schedule-policy fcfs --speculative-algorithm DSPARK "
        "--speculative-draft-kv-cache-dtype bf16 "
        "--speculative-draft-load-format safetensors "
        "--speculative-draft-model-path /draft "
        "--speculative-draft-model-quantization unquant "
        "--speculative-dspark-block-size 6 --stream-interval 20 "
        "--swa-full-tokens-ratio 0.015 --swa-kv-cache-dtype bf16 "
        "--tensor-parallel-size 4 --tokenizer-worker-num 8 --watchdog-timeout "
        "3600"
    ),
}

# The arguments whose names or values this port had to keep (G1 and G3-G7 pass
# --swa-kv-cache-dtype; MegaMoE points pass --deepep-v2-mode, which only
# DeepEP v2 reads); values as the release recipes set them.
_MEGAMOE_COMMON = dict(
    swa_kv_cache_dtype="bf16",
    speculative_draft_kv_cache_dtype="bf16",
    deepep_v2_mode="direct",
    enable_hierarchical_cache=True,
    hicache_write_policy="write_back",
    hicache_io_backend="kernel",
    hicache_mem_layout="page_first",
    enable_prefill_delayer=False,
    stream_interval=20,
    enable_shared_experts_attn_tp=True,
    moe_a2a_backend="megamoe",
    moe_runner_backend="deep_gemm",
    kv_cache_dtype="fp8_e4m3",
)
_LOWLAT_COMMON = dict(
    enable_prefill_delayer=False,
    enable_hierarchical_cache=False,
    stream_interval=1,
    enable_shared_experts_attn_tp=True,
    moe_a2a_backend="none",
    moe_runner_backend="flashinfer_mxfp4",
    kv_cache_dtype="fp8_e4m3",
    max_running_requests=1,
    speculative_dspark_block_size=7,
)
EXPECTED = {
    "G1": dict(
        _LOWLAT_COMMON,
        swa_kv_cache_dtype="bf16",
        speculative_draft_kv_cache_dtype="bf16",
        tp_size=8,
        ep_size=8,
    ),
    "G2": dict(
        _LOWLAT_COMMON,
        swa_kv_cache_dtype=None,
        speculative_draft_kv_cache_dtype=None,
        tp_size=4,
        ep_size=4,
    ),
    "G3": dict(
        _MEGAMOE_COMMON,
        tp_size=8,
        ep_size=8,
        hicache_size=115,
        prefill_decode_interval=64,
        prefill_decode_interval_min_bs=2,
        max_running_requests=14,
        speculative_dspark_block_size=7,
    ),
    "G4": dict(
        _MEGAMOE_COMMON,
        tp_size=8,
        ep_size=8,
        hicache_size=115,
        prefill_decode_interval=64,
        prefill_decode_interval_min_bs=4,
        max_running_requests=24,
        speculative_dspark_block_size=7,
    ),
    "G5": dict(
        _MEGAMOE_COMMON,
        tp_size=8,
        ep_size=8,
        hicache_size=115,
        prefill_decode_interval=56,
        prefill_decode_interval_min_bs=4,
        max_running_requests=36,
        speculative_dspark_block_size=7,
    ),
    "G6": dict(
        _MEGAMOE_COMMON,
        tp_size=4,
        ep_size=4,
        hicache_size=120,
        prefill_decode_interval=32,
        prefill_decode_interval_min_bs=4,
        max_running_requests=24,
        speculative_dspark_block_size=6,
    ),
    "G7": dict(
        _MEGAMOE_COMMON,
        tp_size=4,
        ep_size=4,
        hicache_size=115,
        prefill_decode_interval=12,
        prefill_decode_interval_min_bs=8,
        max_running_requests=48,
        speculative_dspark_block_size=6,
    ),
}


class _StrictParser(argparse.ArgumentParser):
    def error(self, message):
        raise AssertionError(message)


def _parser() -> argparse.ArgumentParser:
    parser = _StrictParser(prog="sglang serve")
    ServerArgs.add_cli_args(parser)
    return parser


class TestGB300ReleaseServerArgs(CustomTestCase):
    def test_every_argument_parses(self):
        parser = _parser()
        for point, command in GB300_RELEASE_COMMANDS.items():
            with self.subTest(point=point):
                argv = shlex.split(command)
                _, unknown = parser.parse_known_args(argv)
                self.assertEqual(unknown, [])
                parser.parse_args(argv)

    def test_values(self):
        parser = _parser()
        for point, command in GB300_RELEASE_COMMANDS.items():
            args = ServerArgs.from_cli_args(parser.parse_args(shlex.split(command)))
            for name, value in EXPECTED[point].items():
                with self.subTest(point=point, arg=name):
                    self.assertEqual(getattr(args, name), value)


if __name__ == "__main__":
    unittest.main()
