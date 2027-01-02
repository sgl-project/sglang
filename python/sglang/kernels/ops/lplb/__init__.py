"""LPLB (LP-based Load Balancer) JIT kernels for expert parallelism."""

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

# Mirrors the SM >= 9.0 check in lplb.torch_solver.
register_op(
    "lplb.solve_ipm", KernelBackend.JIT, spec.CUDA_SM90_PLUS, module="cuda_solver"
)
register_kernel(
    KernelSpec(
        op="lplb.count_local_logical_experts",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.lplb.cuda_solver:count_local_logical_experts",
        capabilities=CUDA_ONLY,
    )
)
for _fn in ("prep_lp_inputs", "extract_log2phy_prob", "dispatch_probability"):
    register_op(f"lplb.{_fn}", KernelBackend.JIT, spec.CUDA_ONLY, module="cuda_solver")
del _fn
