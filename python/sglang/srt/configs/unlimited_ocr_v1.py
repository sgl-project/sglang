"""Serving options for Unlimited-OCR v1."""

import msgspec

from sglang.srt.arg_groups.arg_utils import A


class UocrV1Config(msgspec.Struct, frozen=True):
    _NS_PATH = "mm"

    uocr_ring_swa: A[
        bool,
        "Unlimited-OCR v1 on Ascend: keep the prompt and a fixed sliding-window "
        "ring in one contiguous per-request KV region, so decode needs no mask "
        "and no per-step page-table rebuild. Requires --disable-radix-cache and "
        "a page size greater than 1. Experimental.",
    ] = False
