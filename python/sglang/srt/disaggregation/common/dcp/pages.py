"""Whole-page KV transfers between DCP ranks."""

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.layers.dcp.layout import DCPLayout


class DCPPageRoute(msgspec.Struct, frozen=True):
    prefill_rank: int
    destinations_per_sender: int


def dcp_page_route(
    *, src_tp: int, src_size: int, dst_tp: int, dst_size: int, dst_rank: int
) -> DCPPageRoute:
    """Map a decode attention-TP rank to its sole KV and auxiliary row writer."""
    if (
        src_tp < 1
        or src_size < 1
        or src_tp % src_size
        or not 0 <= dst_rank < dst_tp
        or dst_size <= 1
        or dst_tp % dst_size
        or dst_tp % src_tp
    ):
        raise ValueError(
            "DCP page transfer requires nested groups and an integral TP fan-out"
        )
    fanout = dst_tp // src_tp
    if src_size == 1:
        # Dense prefill ranks own consecutive head ranges.
        return DCPPageRoute(dst_rank // fanout, fanout)
    if dst_size != src_size * fanout:
        raise ValueError("Page-striped peers require matching numbers of DCP groups")
    # Preserve the head group. Inside it, stripe j has owner j % degree.
    group, rank = divmod(dst_rank, dst_size)
    return DCPPageRoute(group * src_size + rank % src_size, fanout)


class DCPPageTransfer(msgspec.Struct, frozen=True, kw_only=True):
    """One prefill rank's pages for one decode rank, in request order."""

    src: DCPLayout
    dst: DCPLayout
    head_slices: int = 1
    head_slice: int = 0

    def __post_init__(self):
        if (
            self.src.page_size != self.dst.page_size
            or self.dst.interleave_size != self.dst.page_size
            or (self.src.size > 1 and self.src.interleave_size != self.src.page_size)
        ):
            raise ValueError("DCP page transfer requires matching whole-page layouts")
        if (
            self.dst.size % self.src.size
            or self.src.owner(self.dst.rank * self.dst.page_size) != self.src.rank
        ):
            raise ValueError(f"Incompatible DCP page owners: {self.src} -> {self.dst}")
        if not 0 <= self.head_slice < self.head_slices:
            raise ValueError("Invalid DCP head slice")

    def pages(
        self,
        src_pages: npt.NDArray[np.int32],
        dst_pages: npt.NDArray[np.int32],
        *,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: int,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        """Both lists exclude the matched prefix. Only the source is chunked."""
        if decode_prefix_len < 0 or decode_prefix_len % self.dst.virtual_page_size:
            raise ValueError("DCP prefix must align to the decode virtual page")
        if (
            src_page_offset < 0
            or num_kv_tokens < 0
            or len(src_pages) != -(-num_kv_tokens // self.src.virtual_page_size)
        ):
            raise ValueError("DCP chunk length does not match its virtual pages")

        # A partial final virtual page may contain no stripe for this source rank.
        stripes = -(-num_kv_tokens // self.src.page_size)
        local_pages = len(range(self.src.rank, stripes, self.src.size))
        step = self.dst.size // self.src.size
        first = (self.dst.rank // self.src.size - src_page_offset) % step
        selected = src_pages[first:local_pages:step]
        start = (src_page_offset + first) // step
        targets = dst_pages[start : start + len(selected)]
        if len(targets) != len(selected):
            raise ValueError("Insufficient destination DCP pages")
        return selected, targets
