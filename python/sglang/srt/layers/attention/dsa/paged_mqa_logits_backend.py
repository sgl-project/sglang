from __future__ import annotations

from enum import Enum

from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_hip


class DSAPagedMQALogitsBackend(Enum):
    DEEPGEMM = "deepgemm"
    FLASHINFER = "flashinfer"
    AITER = "aiter"

    def is_flashinfer(self) -> bool:
        return self == DSAPagedMQALogitsBackend.FLASHINFER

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

        if value in ("auto", "deepgemm"):
            return DSAPagedMQALogitsBackend.DEEPGEMM
        if value == "aiter":
            raise ValueError("dsa_paged_mqa_logits_backend='aiter' requires ROCm.")
        if value in ("flashinfer", "cutedsl"):
            if not get_platform().is_sm100:
                raise ValueError(
                    f"dsa_paged_mqa_logits_backend={value!r} requires SM100 (Blackwell)."
                )
            return DSAPagedMQALogitsBackend.FLASHINFER
        raise ValueError(f"Unknown dsa_paged_mqa_logits_backend: {value!r}")
