"""KV-cache canary kernels: plan, write and verify canary slots."""

from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

# The launchers fall back to their torch references off CUDA, so no device pin.
for _mod, _fn, _backend in (
    ("plan.offsets_kernel", "launch_plan_offsets_kernel", KernelBackend.TRITON),
    ("plan.offsets_kernel", "snapshot_stores", KernelBackend.TRITON),
    ("page_gather", "gather_mla_pages", KernelBackend.TRITON),
    ("write", "launch_canary_write_kernel", KernelBackend.JIT),
    ("write", "extend_prefix_host", KernelBackend.JIT),
    ("verify", "launch_canary_verify_kernel", KernelBackend.JIT),
    ("canary_info", "launch_canary_info_kernel", KernelBackend.JIT),
):
    register_op(f"kv_canary.{_fn}", _backend, module=_mod)
del _mod, _fn, _backend
