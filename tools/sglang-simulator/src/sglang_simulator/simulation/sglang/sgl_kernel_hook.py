import sys
import types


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

    module_name = "sgl_kernel.load_utils"
    module = sys.modules.get(module_name)
    if module is None:
        module = types.ModuleType(module_name)
        module.__package__ = "sgl_kernel"
        sys.modules[module_name] = module

    module._load_architecture_specific_ops = lambda *args, **kwargs: None
    module._preload_cuda_library = lambda *args, **kwargs: None

    # Hybrid Mamba/GDN models bind these CPU ops at import time on CPU engines
    # even though the simulator replaces model forward with a latency predictor.
    try:
        import sgl_kernel.mamba as _sgl_kernel_mamba
    except ImportError:
        return

    def unavailable_mamba(*args, **kwargs):
        raise RuntimeError("Unexpected CPU mamba activation in simulator forward")

    for op in ("mamba_chunk_scan_combined_cpu", "selective_state_update_cpu"):
        if not hasattr(_sgl_kernel_mamba, op):
            setattr(_sgl_kernel_mamba, op, unavailable_mamba)
