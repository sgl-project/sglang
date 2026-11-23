"""Execution-scoped SM budget for compute kernels."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_compute_num_sms: ContextVar[int | None] = ContextVar("compute_num_sms", default=None)


def get_compute_num_sms() -> int | None:
    return _compute_num_sms.get()


@contextmanager
def compute_sm_budget(num_sms: int | None) -> Iterator[None]:
    """Apply a compute budget; None leaves any enclosing budget unchanged.

    Explicit-argument backends read get_compute_num_sms(). DeepGEMM and
    PyTorch cuBLAS calls instead need their process-wide settings scoped here,
    including attention/indexer and projection calls outside the MoE runner.
    """
    if num_sms is None:
        yield
        return

    from sglang.srt.layers.deep_gemm_wrapper import configure_deep_gemm_num_sms

    if torch.version.cuda is not None:
        original_sm_carveout = torch._C._get_sm_carveout_experimental()

    token = _compute_num_sms.set(num_sms)
    try:
        if torch.version.cuda is not None:
            total_sms = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            # PyTorch takes reserved SMs; cuBLAS uses this as a scheduling hint.
            torch._C._set_sm_carveout_experimental(total_sms - num_sms)
        with configure_deep_gemm_num_sms(num_sms):
            yield
    finally:
        _compute_num_sms.reset(token)
        if torch.version.cuda is not None:
            torch._C._set_sm_carveout_experimental(original_sm_carveout)
