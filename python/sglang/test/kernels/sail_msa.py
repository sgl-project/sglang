# SPDX-License-Identifier: Apache-2.0
"""Small SAIL MSA backend for CPU metadata and device graph tests."""

from types import SimpleNamespace
from unittest import mock

import torch


def make_sail_msa_backend(
    device="cpu", *, fp8_index=False, attend=False, kv_dtype=torch.bfloat16
):
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.sail.attention import minimax_sparse_backend, msa
    from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
    from sglang.srt.runtime_context import get_context, get_server_args

    sparse = {
        "sparse_index_dim": 128,
        "sparse_block_size": 128,
        "sparse_topk_blocks": 16,
        "sparse_num_index_heads": 4,
        "sparse_init_block": 1,
        "sparse_local_block": 2,
        "sparse_attention_freq": [0, 1],
        "sparse_disable_index_value": [0, 1],
    }
    pool = mock.Mock(spec=MiniMaxSparseKVPool)
    pool.page_size = 128
    pool.index_kv_pool = None
    pool.main_pool = SimpleNamespace(
        device=device, head_num=4, head_dim=128, dtype=kv_dtype, use_hnd=False
    )
    pool.index_k_pool = SimpleNamespace(
        dtype=torch.float8_e4m3fn if fp8_index else torch.bfloat16
    )
    # Each test supplies its own workspace to isolate metadata and graph replay.
    with (
        get_context().override_server_args(tp_size=1, page_size=128),
        envs.SGLANG_DISABLE_MSA.override(True),
        envs.SGLANG_SAIL_MINIMAX_M3_MSA.override(True),
        envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_FP8.override(fp8_index),
        envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_SCORE_BF16.override(False),
        envs.SGLANG_SAIL_MINIMAX_M3_MSA_ATTEND.override(attend),
        mock.patch("sglang.srt.utils.device.get_device_sm", return_value=89),
        mock.patch.object(msa, "ppu_msa_available", return_value=True),
        mock.patch.object(minimax_sparse_backend, "install_msa_jit_cross_process_lock"),
        mock.patch.object(msa, "init_msa_ppu_state"),
        mock.patch.object(msa, "msa_ppu_warmup"),
    ):
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(
                size=1,
                row_width=512,
                req_to_token=torch.arange(
                    512, device=device, dtype=torch.int32
                ).unsqueeze(0),
            ),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(sparse_attention_config=sparse),
                num_attention_heads=64,
            ),
            hisparse_coordinator=None,
            server_args=get_server_args(),
            dtype=torch.bfloat16,
            max_running_requests=1,
        )
        backend = minimax_sparse_backend.SailMiniMaxSparseAttnBackend(runner)
    backend._ppu_msa_q_dtype = runner.dtype
    backend._ppu_msa_scale = backend._ppu_msa_idx_scale = 128**-0.5
    backend._ppu_msa_shared = msa._PpuMsaSharedState(backend)
    backend._ppu_msa_state = backend._ppu_msa_ver = None
    return backend
