import os
import sys
import types


def _parse_cpu_list(spec) -> set[int]:
    if not spec:
        return set()
    if isinstance(spec, str):
        cores: set[int] = set()
        for part in spec.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-", 1)
                cores.update(range(int(lo), int(hi) + 1))
            elif part:
                cores.add(int(part))
        return cores
    return {int(c) for c in spec}


def install_load_utils_stub() -> None:
    """Install the kernel loader stub before importing the sgl_kernel package."""
    from sglang_simulator.compat import is_cpu_engine_enabled

    if not is_cpu_engine_enabled():
        return
    import torch

    # The CUDA distribution lacks the optional CPU operators that Qwen
    # binds at import. Model construction needs their names, never a forward.
    def unavailable(*args, **kwargs):
        raise RuntimeError("Unexpected CPU activation in simulator forward")

    for op in (
        "fused_sigmoid_mul_cpu",
        "fused_qk_gemma_rmsnorm_cpu",
        "fused_qk_gemma_rmsnorm_with_gate_cpu",
        "fused_qkvzba_split_reshape_cat_contiguous_cpu",
    ):
        if not hasattr(torch.ops.sgl_kernel, op):
            setattr(torch.ops.sgl_kernel, op, unavailable)

    if not hasattr(torch.ops.sgl_kernel, "assign_req_to_token_pool_cpu"):
        # The GPU wheel omits this CPU op. Keep the native spec allocator and
        # populate its request-to-slot table from the flattened allocation.
        def assign_rows(indices, table, starts, ends, slots, pool_len):
            offset = 0
            for row, start, end in zip(
                indices.tolist(), starts.tolist(), ends.tolist(), strict=True
            ):
                count = end - start
                table[row, start:end] = slots[offset : offset + count]
                offset += count

        torch.ops.sgl_kernel.assign_req_to_token_pool_cpu = assign_rows

    if not hasattr(torch.ops.sgl_kernel, "init_cpu_threads_env"):
        # GPU container images ship a CUDA sgl_kernel wheel without CPU-only thread
        # binding or shared-memory AllReduce ops. Enforce exact Linux core affinity
        # via sched_setaffinity so disjoint core pinning still applies natively.
        def _bind_cpu_threads_env(local_omp_cpuid):
            cores = _parse_cpu_list(local_omp_cpuid)
            if cores and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, cores)

        torch.ops.sgl_kernel.init_cpu_threads_env = _bind_cpu_threads_env

    if not hasattr(torch.ops.sgl_kernel, "initialize"):
        torch.ops.sgl_kernel.initialize = lambda tp_size, tp_rank: None

    module_name = "sgl_kernel.load_utils"
    module = sys.modules.get(module_name)
    if module is None:
        module = types.ModuleType(module_name)
        module.__package__ = "sgl_kernel"
        sys.modules[module_name] = module

    module._load_architecture_specific_ops = lambda *args, **kwargs: None
    module._preload_cuda_library = lambda *args, **kwargs: None
