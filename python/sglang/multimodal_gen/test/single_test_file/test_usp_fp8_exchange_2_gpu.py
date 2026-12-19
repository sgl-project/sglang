# SPDX-License-Identifier: Apache-2.0
"""FP8 Ulysses exchanges for 16-bit attention, opted into per request.

With ulysses_comm_quantization="fp8" USPAttention carries Q/K/V and the output
through E4M3 records; the output must stay within E4M3 rounding of the BF16
exchange. Without the field it must be the BF16 exchange's bytes. Needs two
CUDA GPUs.

    pytest -v python/sglang/multimodal_gen/test/single_test_file/test_usp_fp8_exchange_2_gpu.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

import torch

from sglang.test.test_utils import CustomTestCase

_WORLD = 2


def _layer(heads: int, head_dim: int):
    import sglang.multimodal_gen.runtime.layers.attention.layer as L
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPAImpl

    scale = head_dim**-0.5
    attn = L.USPAttention.__new__(L.USPAttention)
    torch.nn.Module.__init__(attn)
    attn.causal = False
    attn.softmax_scale = scale
    attn.attn_impl = SDPAImpl(
        num_heads=heads, head_size=head_dim, causal=False, softmax_scale=scale
    )
    attn.skip_sequence_parallel = False
    attn.enable_packed_qkv_input_a2a = False
    attn.allow_cudnn_sdp = False
    attn.capture_dense_attention = False
    attn.backend = L.AttentionBackendEnum.TORCH_SDPA
    attn.dtype = torch.bfloat16
    attn.dropout_p = 0.0
    attn.is_cross_attention = False
    attn.sp_attention_mode = "ulysses"
    attn.sp_attention_mode_is_auto = False
    attn._pipeline_declined = set()
    return attn


def _request(quantization):
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            ulysses_comm_quantization=quantization, quality="lossless"
        ),
        extra={},
    )
    return set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=batch
    )


def _worker() -> int:
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    init_distributed_environment(world_size=world, rank=rank, local_rank=rank)
    initialize_model_parallel(
        sequence_parallel_degree=world, ulysses_degree=world, ring_degree=1
    )
    import sglang.multimodal_gen.runtime.layers.attention.layer as L

    taken = []
    in_format = L.ulysses_attention_in_format

    def counting(*args, **kwargs):
        taken.append(True)
        return in_format(*args, **kwargs)

    L.ulysses_attention_in_format = counting

    failures = []
    device = torch.device(f"cuda:{rank}")
    for batch, rows, heads, dim in ((1, 1024, 8, 128), (2, 333, 4, 64)):
        attn = _layer(heads, dim)
        generator = torch.Generator(device=device).manual_seed(rows)
        q, k, v = (
            torch.randn(
                (batch, rows * world, heads, dim),
                device=device,
                dtype=torch.bfloat16,
                generator=generator,
            )[:, rank * rows : (rank + 1) * rows]
            for _ in range(3)
        )
        with _request(None):
            expected = attn.forward(q, k, v)
        if taken:
            failures.append("format path taken without the request field")
        with _request("fp8"):
            out = attn.forward(q, k, v)
        if len(taken) != 1:
            failures.append(f"B={batch} S={rows}: FP8 exchange not taken")
        taken.clear()
        error = (out.float() - expected.float()).pow(2).mean().sqrt()
        relative = float(error / expected.float().pow(2).mean().sqrt())
        cosine = float(
            torch.nn.functional.cosine_similarity(
                out.float().flatten(), expected.float().flatten(), dim=0
            )
        )
        print(
            f"rank{rank} B={batch} S={rows} H={heads} D={dim}: "
            f"relative RMS {relative:.4f}, cosine {cosine:.6f}",
            flush=True,
        )
        # E4M3 rounding of Q, K, V and the output: about 5% relative RMS on
        # random normal inputs, the class of fp8_fa_sm120's per-call error.
        if out.shape != expected.shape or relative > 0.08 or cosine < 0.998:
            failures.append(f"B={batch} S={rows}: rms={relative} cos={cosine}")

    for failure in failures:
        print(f"FAILURE rank{rank}: {failure}", flush=True)
    return 1 if failures else 0


class TestUSPFp8Exchange(CustomTestCase):
    def test_fp8_exchange_tracks_bf16(self):
        if (
            not torch.cuda.is_available()
            or torch.version.hip is not None
            or torch.cuda.device_count() < _WORLD
            or any(torch.cuda.get_device_capability(i) < (8, 9) for i in range(_WORLD))
        ):
            self.skipTest(f"needs {_WORLD} SM89+ CUDA GPUs")
        procs = []
        for rank in range(_WORLD):
            env = os.environ.copy()
            env.update(
                {
                    "RANK": str(rank),
                    "LOCAL_RANK": str(rank),
                    "WORLD_SIZE": str(_WORLD),
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": "29754",
                }
            )
            procs.append(
                subprocess.Popen(
                    [sys.executable, __file__],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            )
        outputs = [p.communicate(timeout=600)[0] for p in procs]
        print("\n".join(outputs))
        if any(p.returncode for p in procs):
            self.fail("worker failed:\n" + "\n".join(outputs))


if __name__ == "__main__":
    if "RANK" in os.environ:
        sys.exit(_worker())
    unittest.main()
