"""torch.compile decoration helpers used by the decode-Full path under
``--enable-torch-compile``.

``patch_model`` wraps the model forward with ``torch.compile`` for batch
sizes that fall in the compile bucket list and returns the raw forward
otherwise. ``set_torch_compile_config`` flips the inductor/dynamo config
flags expected by that path.

Note: the prefill-tc_piecewise path (``TcPiecewiseCudaGraphBackend``) does NOT
use ``patch_model`` — it goes through ``compilation/compile.py``'s
``install_torch_compiled``. ``_to_torch`` here is duplicated by
tc_piecewise's local ``_toggle_fused_ops``; the duplication is kept
because the two paths have different lifecycle requirements.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.utils import is_hip
from sglang.srt.utils.patch_torch import monkey_patch_torch_compile

logger = logging.getLogger(__name__)
_is_hip = is_hip()
_logged_mode_override = False

_BATCH_INVARIANT_COMPILE_OPTIONS: dict[str, object] = {
    "deterministic": True,
    "max_autotune": False,
    "max_autotune_gemm": False,
    "max_autotune_pointwise": False,
    "max_autotune_gemm_backends": "ATEN",
    "coordinate_descent_tuning": False,
    "split_reductions": False,
    "combo_kernels": False,
    "triton.autotune_pointwise": False,
    "triton.cudagraphs": False,
}


def is_batch_invariant_compile() -> bool:
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        return True
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    return is_batch_invariant_mode_enabled()


def get_batch_invariant_compile_options() -> dict[str, object]:
    """Inductor options that keep compiled graphs batch-invariant across static
    CUDA-graph buckets while leaving torch.compile active."""
    import torch._inductor.config

    opts = dict(_BATCH_INVARIANT_COMPILE_OPTIONS)
    # Inductor's batch_invariant landed in torch 2.13; ROCm extras still pin 2.11/2.12.
    if "batch_invariant" in torch._inductor.config.get_config_copy():
        opts["batch_invariant"] = True
    return opts


def _to_torch(model: torch.nn.Module, reverse: bool, num_tokens: int) -> None:
    for sub in model._modules.values():
        if isinstance(sub, BaseFusedOp):
            if reverse:
                sub.leave_torch_compile()
            else:
                sub.enter_torch_compile(num_tokens=num_tokens)
        if isinstance(sub, torch.nn.Module):
            _to_torch(sub, reverse, num_tokens)


@contextmanager
def patch_model(
    model: torch.nn.Module,
    enable_compile: bool,
    num_tokens: int,
    tp_group: GroupCoordinator,
):
    """Patch the model to make it compatible with torch.compile."""
    backup_ca_comm = None

    try:
        if enable_compile:
            _to_torch(model, reverse=False, num_tokens=num_tokens)
            backup_ca_comm = tp_group.ca_comm
            compile_kwargs: dict[str, object] = {
                "dynamic": _is_hip and envs.SGLANG_TORCH_DYNAMIC_SHAPE.get(),
            }
            if is_batch_invariant_compile():
                global _logged_mode_override
                if (
                    not _logged_mode_override
                    and envs.SGLANG_TORCH_COMPILE_MODE.is_set()
                ):
                    logger.info(
                        "Ignoring SGLANG_TORCH_COMPILE_MODE=%s in deterministic mode; "
                        "using batch-invariant Inductor compile options.",
                        envs.SGLANG_TORCH_COMPILE_MODE.get(),
                    )
                    _logged_mode_override = True
                # Pin Inductor to ATEN GEMMs and deterministic/batch-invariant options
                # instead of max-autotune across static CUDA-graph buckets.
                compile_kwargs["options"] = get_batch_invariant_compile_options()
            else:
                compile_kwargs["mode"] = envs.SGLANG_TORCH_COMPILE_MODE.get()
            yield torch.compile(
                torch.no_grad()(model.forward),
                **compile_kwargs,
            )
        else:
            yield model.forward
    finally:
        if enable_compile:
            _to_torch(model, reverse=True, num_tokens=num_tokens)
            tp_group.ca_comm = backup_ca_comm


def set_torch_compile_config() -> None:
    import torch._dynamo.config
    import torch._inductor.config

    # Scope deterministic Inductor flags to patch_model(options=...) so toggling
    # mode does not leak globals; only coordinate_descent_tuning is global here.
    torch._inductor.config.coordinate_descent_tuning = not is_batch_invariant_compile()
    torch._inductor.config.triton.unique_kernel_names = True
    torch._inductor.config.fx_graph_cache = True

    torch._dynamo.config.accumulated_cache_size_limit = 1024
    if hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = 1024

    monkey_patch_torch_compile()
