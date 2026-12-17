"""Per-request KV regions for Unlimited-OCR's prefill-aware sliding window.

    base .. base+R-1        prompt KV, written once by prefill
    base+R .. base+R+W-1    ring for the last W generated tokens

Decode writes generated token t to ``base + R + (t mod W)`` and attends over
``[base, base + R + min(t+1, W))``, so it needs no mask. A region is sized by
its prompt and one window, not by the context length.
"""

from __future__ import annotations

import msgspec


def validate_ring_swa_config(
    *,
    model_type,
    window,
    is_v2: bool,
    disable_radix_cache: bool,
    enable_mixed_chunk: bool,
    page_size: int,
) -> None:
    """Validate the v1 Ascend ring-SWA launch configuration."""
    if is_v2 or model_type not in ("unlimited-ocr", "unlimited_ocr"):
        raise ValueError(
            "--uocr-ring-swa supports only Unlimited-OCR v1 on Ascend "
            f"(got model_type={model_type!r}, v2={is_v2})"
        )
    if not window:
        raise ValueError(
            "--uocr-ring-swa requires a sliding window in the Unlimited-OCR config"
        )
    if not disable_radix_cache:
        raise ValueError("--uocr-ring-swa requires --disable-radix-cache")
    if enable_mixed_chunk:
        raise ValueError("--uocr-ring-swa does not support --enable-mixed-chunk")
    if page_size <= 1:
        raise ValueError(
            f"--uocr-ring-swa requires page size > 1 (got page_size={page_size})"
        )


def ring_swa_requested() -> bool:
    """Whether --uocr-ring-swa is on (Ascend only; off without config namespaces)."""
    from sglang.srt.runtime_context import get_mm
    from sglang.srt.utils import is_npu

    if not is_npu():
        return False
    try:
        return bool(get_mm().uocr_ring_swa)
    except ValueError:
        return False


class RingRegionAllocator(msgspec.Struct):
    """First-fit allocator of page-aligned contiguous KV runs, released whole."""

    page_size: int
    window: int
    total_pages: int
    free: list[tuple[int, int]] = []
    runs: dict[int, int] = {}
    base_by_row: dict[int, int] = {}
    free_pages: int = 0

    def __post_init__(self) -> None:
        if self.page_size <= 1:
            raise ValueError(
                f"ring SWA requires page_size > 1 (got {self.page_size})"
            )
        # Page 0 is the padded decode row's write target (its out_cache_loc is
        # zeroed), matching the paged allocators, which never hand out page 0.
        if self.total_pages <= 1:
            raise ValueError(
                "ring SWA requires at least two KV pages "
                f"(got total_pages={self.total_pages})"
            )
        first_page = 1
        self.free = [(first_page, self.total_pages)]
        self.runs = {}
        self.base_by_row = {}
        self.free_pages = self.total_pages - first_page

    def pages_for(self, prompt_len: int) -> int:
        needed = prompt_len + self.window
        return (needed + self.page_size - 1) // self.page_size

    def region_tokens(self, prompt_len: int) -> int:
        return self.pages_for(prompt_len) * self.page_size

    def can_fit_pages(self, need_pages: int, pending_pages=()) -> bool:
        """Whether first-fit can place ``pending_pages`` and ``need_pages``.

        The preview works on a copy of the free list, so admission checks leave
        the allocator untouched until the batch actually allocates its regions.
        """
        if need_pages <= 0:
            return True
        free = list(self.free)
        for pages in (*pending_pages, need_pages):
            if pages <= 0:
                continue
            for index, (start, end) in enumerate(free):
                if end - start < pages:
                    continue
                if end - start == pages:
                    free.pop(index)
                else:
                    free[index] = (start + pages, end)
                break
            else:
                return False
        return True

    def reset(self) -> None:
        """Return every run to the free list, keeping page 0 reserved."""
        self.free = [(1, self.total_pages)]
        self.runs = {}
        self.base_by_row = {}
        self.free_pages = self.total_pages - 1

    def alloc(self, prompt_len: int) -> int | None:
        """Reserve a run for one request; return its base token or None."""
        need = self.pages_for(prompt_len)
        for index, (start, end) in enumerate(self.free):
            if end - start < need:
                continue
            if end - start == need:
                self.free.pop(index)
            else:
                self.free[index] = (start + need, end)
            self.runs[start] = need
            self.free_pages -= need
            return start * self.page_size
        return None

    def free_run(self, token: int) -> None:
        """Release the run whose base is ``token`` (no-op if already released)."""
        if token % self.page_size:
            return
        base_page = token // self.page_size
        pages = self.runs.pop(base_page, None)
        if pages is None:
            return
        base_token = base_page * self.page_size
        for row in [r for r, b in self.base_by_row.items() if b == base_token]:
            del self.base_by_row[row]
        start, end = base_page, base_page + pages
        merged: list[tuple[int, int]] = []
        for free_start, free_end in self.free:
            if free_end < start:
                merged.append((free_start, free_end))
            elif end < free_start:
                if start >= 0:
                    merged.append((start, end))
                    start = -1
                merged.append((free_start, free_end))
            else:
                start = min(start, free_start)
                end = max(end, free_end)
        if start >= 0:
            merged.append((start, end))
        self.free = merged
        self.free_pages += pages

    def free_tokens(self, free_index) -> None:
        """Release every run whose base token appears in ``free_index``.

        Ring rows store wrapped slots inside the request's own run, so a base
        token identifies exactly one run. A partial segment that contains no
        base token leaves its run to the request's final release.
        """
        if free_index is None or free_index.numel() == 0:
            return
        for token in free_index.tolist():
            token = int(token)
            if token % self.page_size:
                continue
            if token // self.page_size in self.runs:
                self.free_run(token)

    def available_tokens(self) -> int:
        return self.free_pages * self.page_size


def ring_regions_of(allocator) -> RingRegionAllocator | None:
    """The installed uocr ring allocator, if any (tolerates mocks)."""
    regions = getattr(allocator, "_uocr_ring_regions", None)
    return regions if isinstance(regions, RingRegionAllocator) else None


def extend_locs(*, bases, prefix_lens, seq_lens, page_size, device):
    """Physical slots for the newly extended positions, in request order."""
    import torch

    bases = bases.to(torch.int64)
    lens = (seq_lens - prefix_lens).to(torch.int64)
    total = int(lens.sum().item())
    if total == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    starts = prefix_lens.to(torch.int64)
    segment_starts = torch.cumsum(lens, 0) - lens
    owner = torch.repeat_interleave(torch.arange(bases.numel(), device=device), lens)
    within = torch.arange(total, device=device) - torch.repeat_interleave(
        segment_starts, lens
    )
    return bases[owner] + starts[owner] + within


def ring_write_slots(*, cache_loc, region_base, prompt_lens, window: int):
    """Map one decode token per request from ``base + p`` to the ring slot."""
    import torch

    offset = cache_loc.to(torch.int64) - region_base.to(torch.int64)
    return region_base + prompt_lens + torch.remainder(offset - prompt_lens, window)


def attn_len(*, prompt_lens, seq_lens, window: int):
    """KV length visible to attention: prompt plus at most one window."""
    import torch

    return torch.minimum(seq_lens, prompt_lens + window)
