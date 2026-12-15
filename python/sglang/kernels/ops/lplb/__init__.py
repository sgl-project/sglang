"""LPLB (LP-based Load Balancer) JIT kernels for expert parallelism."""

from sglang.kernels.registry import _register_op
from sglang.kernels.spec import CUDA_ONLY, CUDA_SM90_PLUS, KernelBackend

# Mirrors the SM >= 9.0 check in lplb.torch_solver.
_register_op(
    "lplb.solve_ipm",
    KernelBackend.JIT,
    module="cuda_solver",
    capabilities=CUDA_SM90_PLUS,
)
for _fn in ("prep_lp_inputs", "extract_log2phy_prob", "dispatch_probability"):
    _register_op(
        f"lplb.{_fn}", KernelBackend.JIT, module="cuda_solver", capabilities=CUDA_ONLY
    )
del _fn
