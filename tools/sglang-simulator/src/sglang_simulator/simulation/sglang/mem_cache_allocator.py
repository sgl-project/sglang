import types

import torch
from sglang_simulator.hook import BaseHook


def _fill_extend_indices_cpu(
    prefix_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    last_loc: torch.Tensor,
    free_pages: torch.Tensor,
    out_indices: torch.Tensor,
    page_size: int,
) -> None:
    if out_indices.shape[0] == 0:
        return

    out_dtype = out_indices.dtype
    page_offsets = (
        torch.arange(page_size, dtype=out_dtype, device=out_indices.device)
        if page_size > 1
        else None
    )
    free_pages_typed = (
        free_pages if free_pages.dtype == out_dtype else free_pages.to(dtype=out_dtype)
    )

    pos = 0
    page_cursor = 0
    num_free_pages = free_pages_typed.numel()
    for prefix_len, seq_len, last in zip(
        prefix_lens.tolist(), seq_lens.tolist(), last_loc.tolist()
    ):
        ext = seq_len - prefix_len
        if ext <= 0:
            continue

        # Fill remaining tail slots of the request's current partial page.
        ceil_prefix = ((prefix_len + page_size - 1) // page_size) * page_size
        num1 = min(seq_len, ceil_prefix) - prefix_len
        if num1 > 0:
            out_indices[pos : pos + num1] = (last + 1) + page_offsets[:num1]
            pos += num1

        rem = ext - num1
        if rem <= 0:
            continue
        n_pages = (rem + page_size - 1) // page_size
        if page_cursor + n_pages > num_free_pages:
            raise AssertionError(
                "_fill_extend_indices_cpu: insufficient free_pages for batch demand"
            )
        pages = free_pages_typed[page_cursor : page_cursor + n_pages]
        page_cursor += n_pages

        if page_size == 1:
            out_indices[pos : pos + rem].copy_(pages)
            pos += rem
            continue

        n_full, tail = divmod(rem, page_size)
        if n_full > 0:
            n_full_toks = n_full * page_size
            torch.add(
                pages[:n_full].unsqueeze(1) * page_size,
                page_offsets,
                out=out_indices[pos : pos + n_full_toks].view(n_full, page_size),
            )
            pos += n_full_toks
        if tail > 0:
            out_indices[pos : pos + tail] = (
                pages[n_full] * page_size + page_offsets[:tail]
            )
            pos += tail


def _alloc_extend_cpu(
    self,
    prefix_lens: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
    extend_num_tokens: int,
    num_new_pages: int = None,
):
    """CPU implementation of PagedTokenToKVPoolAllocator.alloc_extend."""
    from sglang.srt.mem_cache.utils import get_num_new_pages

    if num_new_pages is None:
        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            prefix_lens=prefix_lens_cpu,
        )
    if self.need_sort and num_new_pages > len(self.free_pages):
        self.merge_and_sort_free()
    if num_new_pages > len(self.free_pages):
        return None

    out_indices = torch.empty(
        (extend_num_tokens,),
        dtype=self.free_pages.dtype,
        device=self.device,
    )
    _fill_extend_indices_cpu(
        prefix_lens=prefix_lens_cpu,
        seq_lens=seq_lens_cpu,
        last_loc=last_loc,
        free_pages=self.free_pages,
        out_indices=out_indices,
        page_size=self.page_size,
    )
    self.free_pages = self.free_pages[num_new_pages:]
    return out_indices


def _alloc_decode_cpu(
    self,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
    num_new_pages: int = None,
):
    """CPU decode allocation through the allocator's public method contract."""
    from sglang.srt.mem_cache.utils import get_num_new_pages

    if num_new_pages is None:
        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )
    if self.need_sort and num_new_pages > len(self.free_pages):
        self.merge_and_sort_free()
    if num_new_pages > len(self.free_pages):
        return None

    out_indices = (last_loc + 1).to(dtype=self.free_pages.dtype)
    if num_new_pages:
        need_new_page = seq_lens % self.page_size == 1
        out_indices = out_indices.clone()
        out_indices[need_new_page] = self.free_pages[:num_new_pages] * self.page_size

    self.free_pages = self.free_pages[num_new_pages:]
    return out_indices


def alloc_extend_cpu(*args, **kwargs):
    """Compatibility entry plus the native allocator-method implementation."""
    if args and isinstance(args[0], torch.Tensor):
        prefix_lens, seq_lens, last_loc, free_pages, out_indices = args[:5]
        _fill_extend_indices_cpu(
            prefix_lens=prefix_lens,
            seq_lens=seq_lens,
            last_loc=last_loc,
            free_pages=free_pages,
            out_indices=out_indices,
            page_size=kwargs["page_size"],
        )
        return None
    return _alloc_extend_cpu(*args, **kwargs)


def alloc_decode_cpu(*args, **kwargs):
    """Compatibility entry plus the native allocator-method implementation."""
    if args and isinstance(args[0], torch.Tensor):
        seq_lens, last_loc, free_pages, out_indices = args[:4]
        page_size = kwargs["page_size"]
        need_new_page = seq_lens % page_size == 1
        result = last_loc + 1
        result[need_new_page] = (
            free_pages[: int(need_new_page.sum().item())] * page_size
        )
        out_indices.copy_(result)
        return None
    return _alloc_decode_cpu(*args, **kwargs)


class C_PagedTokenToKVPoolAllocatorHook(BaseHook):
    HOOK_CLASS_NAME = "PagedTokenToKVPoolAllocator"
    HOOK_MODULE_NAME = r"^sglang\.srt\.mem_cache\.allocator(?:\.paged)?$"
    REGEX = True

    @classmethod
    def hook(cls, target):
        original_init = target.__init__

        def wrapped_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if self.device == "cpu":
                self.alloc_extend = types.MethodType(_alloc_extend_cpu, self)
                self.alloc_decode = types.MethodType(_alloc_decode_cpu, self)

        target.__init__ = wrapped_init
