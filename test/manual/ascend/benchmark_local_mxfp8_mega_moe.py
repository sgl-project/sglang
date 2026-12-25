"""Isolated A5 W8A8 MegaMoE probe: one replicated expert per EP rank.

Run on idle A5 devices, not alongside an SGLang server:
  torchrun --standalone --nproc-per-node=8 \\
      test/manual/ascend/benchmark_local_mxfp8_mega_moe.py \\
      --hidden 6144 --intermediate 2048 --tokens 4096 --capacity 8192

This measures local-only routing through the distributed provider; it does
not assume EP1 support or reuse the routed W4A4 communicator's buffer.
"""

import argparse
import json
import statistics
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers the NPU backend
from sgl_kernel_npu.operators import quant as npu_quant_ops
from sgl_kernel_npu.operators.moe import get_symm_buffer_for_mega_moe, mega_moe

from sglang.srt.hardware_backend.npu.moe.shared_expert import try_swiglu_mxfp8
from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
    _get_float4_e2m1fn_x2_dtype,
)
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    _npu_w8a8_mxfp8_quant_matmul,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hidden", type=int, default=6144)
    p.add_argument("--intermediate", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--max-relative-rmse", type=float, default=0.08)
    p.add_argument("--with-routed-buffer", action="store_true")
    p.add_argument("--routed-experts", type=int, default=256)
    p.add_argument("--routed-topk", type=int, default=8)
    return p.parse_args()


def mx_quant(x):
    q, s = npu_quant_ops.dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    return q, s.reshape(x.shape[0], x.shape[1] // 64, 2)


def dense_linear(x, weight, scale):
    q, s = mx_quant(x)
    return _npu_w8a8_mxfp8_quant_matmul(
        q, weight.transpose(0, 1), scale.transpose(0, 1), s, torch.bfloat16
    )


def measure(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    allocated = torch.npu.memory_allocated()
    reserved = torch.npu.memory_reserved()
    free_before, total = torch.npu.mem_get_info()
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    free_after, _ = torch.npu.mem_get_info()
    return {
        "median_ms": statistics.median(times),
        "allocated_before_bytes": allocated,
        "reserved_before_bytes": reserved,
        "peak_allocated_bytes": torch.npu.max_memory_allocated(),
        "peak_reserved_bytes": torch.npu.max_memory_reserved(),
        "device_free_before_bytes": free_before,
        "device_free_after_bytes": free_after,
        "device_total_bytes": total,
    }


@torch.inference_mode()
def main():
    import os

    args = parse_args()
    if not (0 < args.tokens <= args.capacity and args.iters > 0 and args.warmup >= 0):
        raise ValueError("Invalid token capacity or iteration count")
    if not (
        1024 <= args.hidden <= 8192
        and args.hidden % 64 == 0
        and 256 <= args.intermediate <= 4096
        and args.intermediate % 128 == 0
    ):
        raise ValueError("Unsupported probe dimensions")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    if not is_npu_arch35():
        raise RuntimeError("Requires Ascend A5 (Arch35)")
    dist.init_process_group("hccl")
    buffer = None
    group = None
    routed_buffer = None
    routed_group = None
    try:
        rank = dist.get_rank()
        ep = dist.get_world_size()
        if ep < 2:
            raise ValueError("CANN 9.2 MegaMoE requires EP >= 2")
        if args.with_routed_buffer:
            if args.routed_experts % ep or args.routed_topk > args.routed_experts:
                raise ValueError("Invalid routed-expert geometry")
            routed_group = dist.new_group(list(range(ep)), backend="hccl")
            dist.all_reduce(torch.ones(1, device=device), group=routed_group)
            routed_buffer = get_symm_buffer_for_mega_moe(
                routed_group,
                num_experts=args.routed_experts,
                num_max_tokens_per_rank=args.capacity,
                num_topk=args.routed_topk,
                hidden=args.hidden,
                intermediate_hidden=args.intermediate,
                max_recv_token_num=0,
                dispatch_quant_mode=4,
                dispatch_quant_out_dtype=_get_float4_e2m1fn_x2_dtype(),
                impl="cann_ops_transformer",
            )
        group = dist.new_group(list(range(ep)), backend="hccl")
        dist.all_reduce(torch.ones(1, device=device), group=group)

        # Identical weight seed: the shared expert is replicated, not sharded.
        torch.manual_seed(123)
        torch.npu.manual_seed(123)
        h, i = args.hidden, args.intermediate
        w1, s1 = mx_quant(
            torch.randn(2 * i, h, device=device, dtype=torch.bfloat16) / h**0.5
        )
        w2, s2 = mx_quant(
            torch.randn(h, i, device=device, dtype=torch.bfloat16) / i**0.5
        )
        torch.npu.manual_seed(456 + rank)
        x = torch.randn(args.tokens, h, device=device, dtype=torch.bfloat16)
        ids = torch.full((args.tokens, 1), rank, device=device, dtype=torch.int32)
        weights = torch.ones((args.tokens, 1), device=device, dtype=torch.float32)

        def dense():
            gate_up = dense_linear(x, w1, s1)
            gate, up = gate_up.chunk(2, dim=-1)
            return dense_linear(torch.nn.functional.silu(gate) * up, w2, s2)

        def fused_dense():
            gate_up = dense_linear(x, w1, s1)
            quantized = try_swiglu_mxfp8(gate_up, None)
            if quantized is None:
                gate, up = gate_up.chunk(2, dim=-1)
                quantized = mx_quant(torch.nn.functional.silu(gate) * up)
            q, scale = quantized
            del gate_up
            return _npu_w8a8_mxfp8_quant_matmul(
                q,
                w2.transpose(0, 1),
                s2.transpose(0, 1),
                scale.reshape(args.tokens, i // 64, 2),
                torch.bfloat16,
            )

        reference = dense()
        dense_stats = measure(dense, args.warmup, args.iters)
        fused_dense_stats = measure(fused_dense, args.warmup, args.iters)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        free_before, _ = torch.npu.mem_get_info()
        buffer = get_symm_buffer_for_mega_moe(
            group,
            num_experts=ep,
            num_max_tokens_per_rank=args.capacity,
            num_topk=1,
            hidden=h,
            intermediate_hidden=i,
            max_recv_token_num=0,
            dispatch_quant_mode=4,
            dispatch_quant_out_dtype=torch.float8_e4m3fn,
            impl="cann_ops_transformer",
        )
        torch.npu.synchronize()
        free_after, _ = torch.npu.mem_get_info()
        e8m0 = torch.float8_e8m0fnu
        args_native = dict(
            x=x,
            topk_ids=ids,
            topk_weights=weights,
            l1_weights=[w1],
            l2_weights=[w2],
            l1_weights_sf=[s1.view(e8m0)],
            l2_weights_sf=[s2.view(e8m0)],
            sym_buffer=buffer,
            activation="swiglu",
            impl="cann_ops_transformer",
        )

        def native():
            return mega_moe(**args_native)

        actual, counts = native()
        torch.npu.synchronize()
        if actual.shape != reference.shape or not torch.isfinite(actual).all().item():
            raise AssertionError("Invalid native output")
        error = (
            (actual.float() - reference.float()).square().mean().sqrt()
            / reference.float().square().mean().sqrt().clamp_min(1e-12)
        ).item()
        if counts.numel() != 1 or counts.reshape(-1)[0].item() != args.tokens:
            raise AssertionError(f"Unexpected local expert counts: {counts}")
        del actual, counts
        native_stats = measure(native, args.warmup, args.iters)
        print(
            json.dumps(
                {
                    "rank": rank,
                    "ep": ep,
                    "tokens": args.tokens,
                    "capacity": args.capacity,
                    "relative_rmse": error,
                    "provider_ccl_buffer_bytes": getattr(
                        buffer, "ccl_buffer_size", None
                    ),
                    "device_free_delta_at_buffer_creation_bytes": free_before
                    - free_after,
                    "dense": dense_stats,
                    "fused_dense": fused_dense_stats,
                    "routed_buffer_present": routed_buffer is not None,
                    "routed_ccl_buffer_bytes": getattr(
                        routed_buffer, "ccl_buffer_size", None
                    ),
                    "native": native_stats,
                },
                default=str,
            ),
            flush=True,
        )
        failed = torch.tensor(
            [int(error > args.max_relative_rmse)], device=device, dtype=torch.int32
        )
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
        if failed.item():
            raise AssertionError("W8A8 native/dense relative RMSE exceeds threshold")
    finally:
        if buffer is not None:
            torch.npu.synchronize()
            buffer.destroy()
        if group is not None:
            dist.destroy_process_group(group)
        if routed_buffer is not None:
            torch.npu.synchronize()
            routed_buffer.destroy()
        if routed_group is not None:
            dist.destroy_process_group(routed_group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
