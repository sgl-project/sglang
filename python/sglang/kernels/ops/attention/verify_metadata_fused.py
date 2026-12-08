"""Target-verify CUDA-graph metadata of the Triton backend in one launch: the
qo / kv / mask indptrs and one window rail's indptr, lengths and starts --
what TritonAttnBackend._update_target_verify_buffers builds from arange calls,
cumsums, minimums and copies (integer arithmetic, identical values)."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["bs", "N", "WINDOW"])
def _verify_metadata_kernel(
    seq_lens_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    mask_indptr_ptr,
    win_indptr_ptr,
    win_lens_ptr,
    win_start_ptr,
    win_offsets_ptr,
    bs,
    N,
    WINDOW,
    HAS_WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    m = i < bs
    s = tl.load(seq_lens_ptr + i, mask=m, other=0).to(tl.int64)
    # qo_indptr[: bs + 1] = arange(0, (1 + bs) * N, N)
    tl.store(qo_indptr_ptr + i, (i * N).to(qo_indptr_ptr.dtype.element_ty), mask=m)
    tl.store(
        qo_indptr_ptr + bs + tl.arange(0, 1),
        (tl.zeros((1,), tl.int64) + bs * N).to(qo_indptr_ptr.dtype.element_ty),
    )
    # kv_indptr[1 : bs + 1] = cumsum(seq_lens)
    tl.store(
        kv_indptr_ptr + 1 + i,
        tl.cumsum(s, 0).to(kv_indptr_ptr.dtype.element_ty),
        mask=m,
    )
    # mask_indptr[1 : bs + 1] = cumsum(N * (seq_lens + N))
    tl.store(
        mask_indptr_ptr + 1 + i,
        tl.cumsum(N * (s + N), 0).to(mask_indptr_ptr.dtype.element_ty),
        mask=m,
    )
    if HAS_WINDOW:
        wl = tl.minimum(s, WINDOW)
        tl.store(
            win_indptr_ptr + 1 + i,
            tl.cumsum(wl, 0).to(win_indptr_ptr.dtype.element_ty),
            mask=m,
        )
        tl.store(win_lens_ptr + i, wl.to(win_lens_ptr.dtype.element_ty), mask=m)
        st = s - wl
        tl.store(win_start_ptr + i, st.to(win_start_ptr.dtype.element_ty), mask=m)
        tl.store(win_offsets_ptr + i, st.to(win_offsets_ptr.dtype.element_ty), mask=m)


def verify_metadata(
    seq_lens: torch.Tensor,
    num_tokens_per_req: int,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    mask_indptr: torch.Tensor,
    window: int | None = None,
    win_indptr: torch.Tensor | None = None,
    win_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Writes qo_indptr[: bs + 1], kv_indptr[1 : bs + 1], mask_indptr[1 : bs + 1]
    and, with a window, win_indptr[1 : bs + 1] and win_offsets[:bs]; returns the
    window's (lens, starts) as seq_lens-typed [bs] tensors (or None, None)."""
    bs = seq_lens.numel()
    has_window = window is not None
    if has_window:
        win_lens = torch.empty_like(seq_lens)
        win_start = torch.empty_like(seq_lens)
    else:
        win_lens = win_start = win_indptr = win_offsets = seq_lens
    _verify_metadata_kernel[(1,)](
        seq_lens,
        qo_indptr,
        kv_indptr,
        mask_indptr,
        win_indptr,
        win_lens,
        win_start,
        win_offsets,
        bs,
        num_tokens_per_req,
        window if has_window else 0,
        HAS_WINDOW=has_window,
        # one compiled variant serves every usual verify batch
        BLOCK=max(64, triton.next_power_of_2(bs)),
    )
    return (win_lens, win_start) if has_window else (None, None)
