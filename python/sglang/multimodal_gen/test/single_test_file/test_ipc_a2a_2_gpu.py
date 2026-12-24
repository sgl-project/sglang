"""The CUDA-IPC all-to-all must match NCCL bit for bit.

This transport only activates on 2 ranks with peer-to-peer access, so nothing in
the single-GPU suite reaches it. Without this test a regression in the IPC path
lands silently.

Runs the whole USPAttention A2A family twice per shape -- once over NCCL, once
over IPC -- and requires identical bytes:

    pytest -v python/sglang/multimodal_gen/test/single_test_file/test_ipc_a2a_2_gpu.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

import torch

from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.test.test_utils import CustomTestCase

_WORLD = 2


def _worker() -> int:
    """One rank: compare every A2A path against its NCCL result."""
    import torch.distributed as dist

    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1, sp_size=_WORLD, ulysses_degree=_WORLD
    )

    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
        IPC_A2A,
    )
    from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
        _usp_input_all_to_all,
        _usp_output_all_to_all,
    )

    if not torch.cuda.can_device_access_peer(rank, 1 - rank):
        print("SKIP no peer-to-peer access between the two devices", flush=True)
        return 0

    # b, s_local, h_global, d -- h_global must split across the two ranks
    shapes = [
        (1, 256, 8, 64),
        (1, 1152, 24, 128),  # qwen-image 1024x1024 class
        (2, 64, 4, 64),  # batched, and a short sequence like a warmup prompt
    ]
    failures = []
    for b, s_local, h_global, d in shapes:
        torch.manual_seed(1234)  # same input on both ranks' RNG, sliced per rank
        full = torch.randn(
            b, s_local * _WORLD, h_global, d, dtype=torch.bfloat16, device="cuda"
        )
        x_in = full.narrow(1, rank * s_local, s_local).contiguous()

        def both_paths(fn, arg, **kw):
            envs.SGLANG_DIFFUSION_IPC_A2A = False
            nccl = fn(arg, **kw)
            envs.SGLANG_DIFFUSION_IPC_A2A = True
            ipc = fn(arg, **kw)
            envs.SGLANG_DIFFUSION_IPC_A2A = False
            return nccl, ipc

        nccl_out, ipc_out = both_paths(_usp_input_all_to_all, x_in, head_dim=2)
        if not torch.equal(nccl_out, ipc_out):
            failures.append(f"input a2a {(b, s_local, h_global, d)}")

        # the output A2A consumes [b, s_global, h_local, d]
        x_out = torch.randn(
            b,
            s_local * _WORLD,
            h_global // _WORLD,
            d,
            dtype=torch.bfloat16,
            device="cuda",
        )
        nccl_out, ipc_out = both_paths(_usp_output_all_to_all, x_out, head_dim=2)
        if not torch.equal(nccl_out, ipc_out):
            failures.append(f"output a2a {(b, s_local, h_global, d)}")

    # AllToAll4D is a second entry point (stacked-qkv UlyssesAttention, used by
    # wan-VSA) and routes through the same exchange, so it needs its own parity
    # check.
    from sglang.multimodal_gen.runtime.distributed.communication_op import (
        sequence_model_parallel_all_to_all_4D as all_to_all_4D,
    )

    # count exchanges, not staging keys: the key is (n_local, n_peer, dtype),
    # so these shapes reuse the buffers the earlier arms already allocated
    calls_before_a2a4d = IPC_A2A.calls
    flag_before_a2a4d = IPC_A2A.flag
    for b, s_local, h_global, d in shapes:
        torch.manual_seed(4321)
        for scatter_dim in (1, 2):
            if scatter_dim == 2:
                x = torch.randn(
                    b, s_local, h_global, d, dtype=torch.bfloat16, device="cuda"
                )
            else:
                x = torch.randn(
                    b,
                    s_local * _WORLD,
                    h_global // _WORLD,
                    d,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
            envs.SGLANG_DIFFUSION_IPC_A2A = False
            nccl = all_to_all_4D(x, scatter_dim=scatter_dim, gather_dim=3 - scatter_dim)
            envs.SGLANG_DIFFUSION_IPC_A2A = True
            ipc = all_to_all_4D(x, scatter_dim=scatter_dim, gather_dim=3 - scatter_dim)
            envs.SGLANG_DIFFUSION_IPC_A2A = False
            if nccl.shape != ipc.shape:
                failures.append(
                    f"a2a4d scatter={scatter_dim} shape {tuple(nccl.shape)} != "
                    f"{tuple(ipc.shape)} for {(b, s_local, h_global, d)}"
                )
            elif not torch.equal(nccl, ipc):
                failures.append(
                    f"a2a4d scatter={scatter_dim} {(b, s_local, h_global, d)}"
                )

    # A parity check that never reached the IPC branch would pass while proving
    # nothing, so require that exchanges actually happened. A re-init restarts
    # the count, so rule it out first.
    if IPC_A2A.flag is not flag_before_a2a4d:
        failures.append("AllToAll4D re-initialized the IPC transport USP set up")
    elif IPC_A2A.calls == calls_before_a2a4d:
        failures.append(
            f"AllToAll4D never took the IPC path (exchange count stayed at "
            f"{calls_before_a2a4d})"
        )

    # the transport must survive a shape it has never staged before, and the
    # eviction that a capped cache performs
    envs.SGLANG_DIFFUSION_IPC_A2A = True
    IPC_A2A.max_buffers = 1
    for s_local in (32, 48, 64):
        x = torch.randn(1, s_local, 8, 64, dtype=torch.bfloat16, device="cuda")
        if _usp_input_all_to_all(x, head_dim=2) is None:
            failures.append(f"eviction path returned None at s_local={s_local}")
    envs.SGLANG_DIFFUSION_IPC_A2A = False

    # A comparison where both arms quietly fell back to NCCL would pass while
    # testing nothing, so require evidence the transport actually ran.
    if not IPC_A2A.inited or IPC_A2A.failed or not IPC_A2A.staging:
        failures.append(
            f"IPC never engaged (inited={IPC_A2A.inited} failed={IPC_A2A.failed} "
            f"staged={len(IPC_A2A.staging)})"
        )

    # A timeout must retire the transport on BOTH ranks. When only the rank that
    # timed out switched to NCCL, it posted an all_to_all its peer -- still on
    # IPC -- never posted, and the NCCL watchdog took the process down (seen on
    # wan2_2_t2v_a14b_2gpu in CI). Rank 0 waits for a signal rank 1 never sends,
    # so rank 1 may only learn of it through the peer-side flag write.
    IPC_A2A.budget_ns = 5 * 1000 * 1000
    if rank == 0:
        IPC_A2A.signal_and_wait()
    torch.cuda.synchronize()
    dist.barrier()
    if IPC_A2A.timed_out.item() == 0:
        failures.append(f"rank{rank} never saw the timeout flag")
    try:
        IPC_A2A.check_timeout()
        failures.append(f"rank{rank} check_timeout did not raise after a timeout")
    except RuntimeError:
        pass

    verdict = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(verdict)
    if failures:
        print(f"rank{rank} MISMATCH: {failures}", flush=True)
    if rank == 0:
        print(
            f"IPC_A2A_PARITY {'FAIL' if verdict.item() else 'PASS'} "
            f"(staged keys={len(IPC_A2A.staging)})",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if verdict.item() else 0


def _check_h3_lora_fallback() -> None:
    from unittest.mock import patch

    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTArchConfig,
    )
    from sglang.multimodal_gen.runtime.layers.lora.linear import (
        RowParallelLinearWithLoRA,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3DiTBlock

    width = 128
    arch = MiniMaxH3DiTArchConfig(
        hidden_size=width,
        num_attention_heads=2,
        attention_head_dim=64,
        rope_inv_freq_len=8,
        ffn_hidden_size=width,
    )
    block = MiniMaxH3DiTBlock(
        arch, None, prefix="blocks.0", use_adaln_cache=True
    ).cuda()
    block.attn.qkv_proj.weight.fill_(1 / width)
    block.mlp.fc1.weight.fill_(1 / width)
    block.attn.out_proj.weight.zero_()
    block.mlp.fc2.weight.zero_()

    x = torch.ones(1, width, device="cuda", dtype=torch.bfloat16)
    zeros = torch.zeros_like(x)
    kwargs = dict(
        adaln_input=zeros,
        adaln_params=(zeros, zeros, x, zeros, zeros, x),
        combined_indices=torch.tensor([0], device="cuda"),
        rope_cache=None,
        cu_seqlens=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        max_seqlen=1,
    )
    # For one token attention returns V. Keep the real output projection, but
    # don't require a particular attention backend or checkpoint.
    with patch.object(block.attn, "_attend", lambda x, q, k, v, **kw: v.flatten(1)):
        for owner, name in ((block.attn, "out_proj"), (block.mlp, "fc2")):
            assert block._takes_peer_partials(x), name
            layer = RowParallelLinearWithLoRA(
                getattr(owner, name), lora_rank=1, lora_alpha=1
            )
            # A one-hot rank-one update adds just input channel 0 (rank 0's
            # shard) to output channel 0; it must survive the regular all-reduce.
            a = torch.zeros_like(x)
            a[0, 0] = 1
            layer.set_lora_weights(a, a.T.contiguous(), merge_weights=False)
            with patch.object(owner, name, layer):
                assert not block._takes_peer_partials(x), name
                actual = block(x.clone(), **kwargs)
            expected = x.clone()
            # V is one; the MLP's fc2 input is SwiGLU(1, 1).
            expected[:, 0] += (
                1 if name == "out_proj" else torch.nn.functional.silu(x[:, 0])
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)


def _tp_worker() -> int:
    """One rank: a row-parallel layer's all-reduce folded into the Z-Image norm
    kernel, Qwen-Image-2.1's gate and MiniMax-H3's gate kernels, against the
    all-reduce followed by the unfused kernels."""
    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)  # as when serving; the staged GEMM needs it
    maybe_init_distributed_environment_and_model_parallel(tp_size=_WORLD, sp_size=1)
    _check_h3_lora_fallback()

    from sglang.kernels.kda_kernels.residual_gate_add_jit import _route
    from sglang.kernels.ops.diffusion import (
        can_use_indexed_gate_rmsnorm_scale_shift,
        indexed_gate_bf16,
        indexed_gate_bf16_,
        indexed_gate_rmsnorm_scale_shift_,
        residual_gate_add,
        rmsnorm_tanh_residual,
    )
    from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
    from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
        TP_PEER_PARTIALS,
        row_parallel_deferred,
    )
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_group
    from sglang.multimodal_gen.runtime.layers.linear import RowParallelLinear
    from sglang.multimodal_gen.runtime.models.dits.qwen_image21 import (
        projected_residual_gate_add,
    )
    from sglang.multimodal_gen.runtime.models.dits.zimage import (
        ZImageRMSNorm,
        zimage_rmsnorm_scale,
        zimage_rmsnorm_tanh_mul_add,
    )

    # the path's own gate: peer access reported AND a peer write delivered
    if not TP_PEER_PARTIALS.ready(get_tp_group()):
        if rank == 0:
            print("TP_PEER_PARTIALS_PARITY SKIP: unavailable on these GPUs", flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    def raw(t):
        return t.contiguous().view(torch.int16)

    failures = []
    # (hidden dim, batch, tokens): Z-Image's 1024x1024 rows, a batch, a short
    # sequence; the sizes shrink and grow so the staging is reused and regrown
    for dim, batch, tokens in ((3840, 1, 4128), (3840, 2, 96), (1024, 1, 4096)):
        shared = torch.Generator(device="cuda").manual_seed(7)
        mine = torch.Generator(device="cuda").manual_seed(100 + rank)

        def randn(*shape, generator):
            return torch.randn(
                *shape, dtype=torch.bfloat16, device="cuda", generator=generator
            )

        norm, scale_norm = ZImageRMSNorm(dim), ZImageRMSNorm(dim)
        for m in (norm, scale_norm):
            m.weight.data = 1 + 0.1 * randn(dim, generator=shared)
        for bias in (False, True):
            layer = RowParallelLinear(2 * dim, dim, bias=bias, input_is_parallel=True)
            layer.weight.data = randn(dim, dim, generator=mine) / dim**0.5
            if bias:
                layer.bias.data = randn(dim, generator=shared)
            for _ in range(3):
                hidden = randn(batch, tokens, dim, generator=mine)
                residual = randn(batch, tokens, dim, generator=shared)
                gate = randn(batch, 1, dim, generator=shared)
                scale = 1 + 0.1 * randn(batch, 1, dim, generator=shared)

                reduced, _ = layer(hidden)
                x_ref = zimage_rmsnorm_tanh_mul_add(reduced, gate, residual, norm)
                z_ref = zimage_rmsnorm_scale(x_ref, scale, scale_norm)

                where = f"dim={dim} batch={batch} tokens={tokens} bias={bias}"
                partial = row_parallel_deferred(layer, hidden, residual)
                if not isinstance(partial, PartialSum):
                    failures.append(f"declined {where}")
                    continue
                weight = norm.weight.data.contiguous()
                if rmsnorm_tanh_residual(partial, gate, residual, weight, 1e-5) is None:
                    failures.append(f"norm kernel rejected the partials {where}")
                x = zimage_rmsnorm_tanh_mul_add(partial, gate, residual, norm)
                partial = row_parallel_deferred(layer, hidden, residual)
                pair = zimage_rmsnorm_tanh_mul_add(
                    partial, gate, residual, norm, True, scale, scale_norm
                )
                if not torch.equal(raw(x), raw(x_ref)):
                    failures.append(f"residual {where}")
                if not torch.equal(raw(pair[0]), raw(x_ref)):
                    failures.append(f"residual with scale {where}")
                if not torch.equal(raw(pair[1]), raw(z_ref)):
                    failures.append(f"scale {where}")

                # Qwen-Image-2.1's epilogue over the same partials
                tanh_gate = gate.tanh()
                gated_ref = residual_gate_add(residual, reduced, tanh_gate)
                calls = TP_PEER_PARTIALS.calls
                gated = projected_residual_gate_add(layer, hidden, residual, tanh_gate)
                if TP_PEER_PARTIALS.calls == calls:
                    failures.append(f"gate declined {where}")
                if _route(residual, partial.mine, tanh_gate, partial.theirs) is None:
                    failures.append(f"gate kernel rejected the partials {where}")
                if not torch.equal(raw(gated), raw(gated_ref)):
                    failures.append(f"gate {where}")

    # MiniMax-H3: out_proj -> gate + norm2 modulation, fc2 -> gate, per-token
    # rows of small AdaLN tables picked by index; H3's 5376-wide rows (three
    # 2048-column tiles, the last one masked) and a narrower power of two
    for dim, tokens in ((5376, 4133), (5376, 77), (1024, 2048)):
        shared = torch.Generator(device="cuda").manual_seed(11)
        mine = torch.Generator(device="cuda").manual_seed(200 + rank)

        def randn(*shape, generator):
            return torch.randn(
                *shape, dtype=torch.bfloat16, device="cuda", generator=generator
            )

        layer = RowParallelLinear(2048, dim, bias=False, input_is_parallel=True)
        layer.weight.data = randn(dim, 1024, generator=mine) / 32
        tables = 6
        gate = randn(tables, dim, generator=shared)
        # shift and scale as the chunk views of one [tables, 2 * dim] tensor
        shift, scale = (0.1 * randn(tables, 2 * dim, generator=shared)).chunk(2, -1)
        weight = 1 + 0.1 * randn(dim, generator=shared)
        indices = torch.randint(
            0, tables, (tokens,), device="cuda", generator=shared
        ).to(torch.int64)
        for _ in range(3):
            hidden = randn(tokens, 1024, generator=mine)
            residual = randn(tokens, dim, generator=shared)
            reduced, _ = layer(hidden)
            where = f"h3 dim={dim} tokens={tokens}"

            x_ref = indexed_gate_bf16_(residual.clone(), gate, reduced, indices)
            partial = row_parallel_deferred(layer, hidden, residual)
            if not isinstance(partial, PartialSum):
                failures.append(f"declined {where}")
                continue
            x = indexed_gate_bf16_(residual.clone(), gate, partial, indices)
            if not torch.equal(raw(x), raw(x_ref)):
                failures.append(f"gate {where}")
            # out of place, as with Cache-DiT attached
            if not torch.equal(
                raw(indexed_gate_bf16(residual, gate, partial, indices)), raw(x_ref)
            ):
                failures.append(f"gate out of place {where}")

            x_ref = residual.clone()
            y_ref = indexed_gate_rmsnorm_scale_shift_(
                x_ref, gate, reduced, weight, shift, scale, indices, 1e-6
            )
            partial = row_parallel_deferred(layer, hidden, residual)
            if not can_use_indexed_gate_rmsnorm_scale_shift(
                residual, gate, partial, weight, shift, scale, indices
            ):
                failures.append(f"gate + norm2 operands rejected {where}")
            x = residual.clone()
            y = indexed_gate_rmsnorm_scale_shift_(
                x, gate, partial, weight, shift, scale, indices, 1e-6
            )
            if not torch.equal(raw(x), raw(x_ref)):
                failures.append(f"gate + norm2 residual {where}")
            if not torch.equal(raw(y), raw(y_ref)):
                failures.append(f"gate + norm2 modulation {where}")

    # both arms taking the all-reduce would pass while testing nothing
    if not TP_PEER_PARTIALS.inited or not TP_PEER_PARTIALS.calls:
        failures.append(
            f"peer partials never engaged (inited={TP_PEER_PARTIALS.inited} "
            f"failed={TP_PEER_PARTIALS.failed})"
        )

    verdict = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(verdict)
    if failures:
        print(f"rank{rank} MISMATCH: {failures}", flush=True)
    if rank == 0:
        print(
            f"TP_PEER_PARTIALS_PARITY {'FAIL' if verdict.item() else 'PASS'} "
            f"(calls={TP_PEER_PARTIALS.calls})",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if verdict.item() else 0


class TestIpcA2ATwoGpu(CustomTestCase):
    def test_ipc_matches_nccl_bitwise(self):
        # CUDA only: the transport opens torch IPC handles through libcudart and
        # cudaDeviceEnablePeerAccess. On ROCm/NPU it correctly refuses and both
        # arms run over NCCL, which the evidence assertion below reads -- rightly
        # -- as "the transport never engaged". That is unsupported, not broken.
        if not current_platform.is_cuda():
            self.skipTest("CUDA-IPC transport is unavailable on this platform")
        if torch.cuda.device_count() < _WORLD:
            self.skipTest(f"needs {_WORLD} GPUs")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={_WORLD}",
                "--master-port=29517",
                __file__,
                "--worker",
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        print(proc.stdout if proc.returncode else proc.stdout[-4000:])
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        self.assertEqual(proc.returncode, 0, "IPC all-to-all diverged from NCCL")
        self.assertIn("IPC_A2A_PARITY PASS", proc.stdout)

    def test_tp_peer_partials_match_all_reduce_bitwise(self):
        if not current_platform.is_cuda():
            self.skipTest("TP peer partials are unavailable on this platform")
        if torch.cuda.device_count() < _WORLD:
            self.skipTest(f"needs {_WORLD} GPUs")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={_WORLD}",
                "--master-port=29518",
                __file__,
                "--tp-worker",
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        print(proc.stdout if proc.returncode else proc.stdout[-4000:])
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        self.assertEqual(proc.returncode, 0, "peer partials diverged from all-reduce")
        if "TP_PEER_PARTIALS_PARITY SKIP" in proc.stdout:
            self.skipTest("TP peer partials are unavailable between these GPUs")
        self.assertIn("TP_PEER_PARTIALS_PARITY PASS", proc.stdout)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker())
    if "--tp-worker" in sys.argv:
        raise SystemExit(_tp_worker())
    unittest.main()
