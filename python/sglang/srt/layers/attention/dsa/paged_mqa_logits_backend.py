from __future__ import annotations

from enum import Enum

from sglang.kernels.arch import current_arch
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_hip


class DSAPagedMQALogitsBackend(Enum):
    DEEPGEMM = "deepgemm"
    CUTEDSL = "cutedsl"
    AITER = "aiter"
    TRITON = "triton"

    def is_triton(self) -> bool:
        return self == DSAPagedMQALogitsBackend.TRITON

    def is_cutedsl(self) -> bool:
        return self == DSAPagedMQALogitsBackend.CUTEDSL

    def is_aiter(self) -> bool:
        return self == DSAPagedMQALogitsBackend.AITER

    @staticmethod
    def resolve(value: str) -> DSAPagedMQALogitsBackend:
        if is_hip():
            if value not in ("auto", "aiter"):
                raise ValueError(
                    f"dsa_paged_mqa_logits_backend={value!r} is not supported on "
                    "ROCm; only 'aiter' is implemented."
                )
            return DSAPagedMQALogitsBackend.AITER

        if value == "triton":
            return DSAPagedMQALogitsBackend.TRITON
        if value == "auto" and _cuda_below_sm90():
            # DeepGEMM does not exist below SM90; SM90 and newer keep DeepGEMM.
            return DSAPagedMQALogitsBackend.TRITON
        if value == "auto" or value == "deepgemm":
            return DSAPagedMQALogitsBackend.DEEPGEMM
        if value == "aiter":
            raise ValueError("dsa_paged_mqa_logits_backend='aiter' requires ROCm.")
        if value == "cutedsl":
            if not get_platform().is_sm100:
                raise ValueError(
                    "dsa_paged_mqa_logits_backend='cutedsl' requires SM100 (Blackwell)."
                )
            return DSAPagedMQALogitsBackend.CUTEDSL
        raise ValueError(f"Unknown dsa_paged_mqa_logits_backend: {value!r}")


def _cuda_below_sm90() -> bool:
    cuda = current_arch().cuda
    return cuda is not None and not cuda.is_sm_at_least(9, 0)
