"""KV-cache canary kernels: plan, write and verify canary slots, and scatter
each request's expected token ids into its pool row."""

from sglang.kernels.registry import _register_op
from sglang.kernels.spec import KernelBackend

# The launchers fall back to their torch references off CUDA, so no device pin.
for _mod, _fn, _backend in (
    ("plan.api", "launch_canary_plan_kernels", KernelBackend.JIT),
    ("write", "launch_canary_write_kernel", KernelBackend.JIT),
    ("verify", "launch_canary_verify_kernel", KernelBackend.JIT),
    ("canary_info", "launch_canary_info_kernel", KernelBackend.JIT),
    (
        "scatter_req_token_ids",
        "launch_scatter_req_token_ids_kernel",
        KernelBackend.TRITON,
    ),
):
    _register_op(f"kv_canary.{_fn}", _backend, module=_mod)
del _mod, _fn, _backend
