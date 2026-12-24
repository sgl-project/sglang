# SPDX-License-Identifier: Apache-2.0
"""Ulysses exchange in the consumer's format must not change the output.

USPAttention on the fp8_fa_sm120 backend exchanges Q/K/V as the kernel's
per-head E4M3 operands. The output must be bit-identical to the BF16 exchange
(SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT=0). Needs two SM120/SM121 GPUs.

    pytest -v python/sglang/multimodal_gen/test/single_test_file/test_usp_qkv_format_2_gpu.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

import torch

from sglang.test.test_utils import CustomTestCase

_WORLD = 2
_FLAG = "SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT"


def _layer(heads: int, head_dim: int):
    import sglang.multimodal_gen.runtime.layers.attention.layer as L
    from sglang.multimodal_gen.runtime.layers.attention.backends.fp8_fa_sm120_attn import (
        FP8FlashAttentionSM120Impl,
    )

    scale = head_dim**-0.5
    attn = L.USPAttention.__new__(L.USPAttention)
    torch.nn.Module.__init__(attn)
    attn.causal = False
    attn.softmax_scale = scale
    attn.attn_impl = FP8FlashAttentionSM120Impl(
        num_heads=heads, head_size=head_dim, causal=False, softmax_scale=scale
    )
    attn.attn_impl._report_fallback = lambda reason: (_ for _ in ()).throw(
        AssertionError(f"fp8_fa_sm120 fell back: {reason}")
    )
    attn.skip_sequence_parallel = False
    attn.enable_packed_qkv_input_a2a = False
    attn.allow_cudnn_sdp = False
    attn.capture_dense_attention = False
    attn.backend = L.AttentionBackendEnum.FP8_FA_SM120
    attn.dtype = torch.bfloat16
    attn.dropout_p = 0.0
    attn.is_cross_attention = False
    attn.sp_attention_mode = "ulysses"
    attn.sp_attention_mode_is_auto = False
    attn._pipeline_declined = set()
    return attn


def _worker() -> int:
    from types import SimpleNamespace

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

    L.get_forward_context = lambda: SimpleNamespace(attn_metadata=None)
    taken = []
    in_format = L.ulysses_attention_in_format

    def counting(*args, **kwargs):
        taken.append(True)
        return in_format(*args, **kwargs)

    L.ulysses_attention_in_format = counting

    failures = []
    device = torch.device(f"cuda:{rank}")
    # (local rows, heads): aligned, a gathered length off the 32-key and
    # 128-query tiles, and four heads per rank
    for rows, heads in ((2048, 8), (2990, 8), (1001, 16)):
        attn = _layer(heads, 128)
        generator = torch.Generator(device=device).manual_seed(rows)
        # one fused projection, sliced like a DiT hands Q/K/V over
        qkv = torch.randn(
            (1, rows * world, 3 * heads * 128),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        qkv[..., heads * 128 : heads * 128 + 128] = 0  # an all-zero K head
        q, k, v = (
            qkv[..., i * heads * 128 : (i + 1) * heads * 128].view(
                1, rows * world, heads, 128
            )
            for i in range(3)
        )
        shard = slice(rank * rows, (rank + 1) * rows)
        q, k, v = q[:, shard], k[:, shard], v[:, shard]

        os.environ[_FLAG] = "1"
        taken.clear()
        out = attn.forward(q, k, v)
        if len(taken) != 1:
            failures.append(f"rows={rows} heads={heads}: format path not taken")
        os.environ[_FLAG] = "0"
        expected = attn.forward(q, k, v)
        if not torch.equal(out, expected):
            diff = (out.float() - expected.float()).abs()
            failures.append(
                f"rows={rows} heads={heads}: not bitwise, max={diff.max():.3e} "
                f"mismatches={(out != expected).sum().item()}"
            )

    for failure in failures:
        print(f"FAILURE rank{rank}: {failure}", flush=True)
    return 1 if failures else 0


class TestUSPQKVFormat(CustomTestCase):
    def test_fp8_fa_sm120_format_is_bitwise(self):
        if (
            not torch.cuda.is_available()
            or torch.cuda.device_count() < _WORLD
            or any(
                torch.cuda.get_device_capability(i) not in ((12, 0), (12, 1))
                for i in range(_WORLD)
            )
        ):
            self.skipTest(f"needs {_WORLD} SM120/SM121 GPUs")
        procs = []
        for rank in range(_WORLD):
            env = os.environ.copy()
            env.update(
                {
                    "RANK": str(rank),
                    "LOCAL_RANK": str(rank),
                    "WORLD_SIZE": str(_WORLD),
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": "29753",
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
        if any(p.returncode for p in procs):
            self.fail("worker failed:\n" + "\n".join(outputs))


if __name__ == "__main__":
    if "RANK" in os.environ:
        sys.exit(_worker())
    unittest.main()
