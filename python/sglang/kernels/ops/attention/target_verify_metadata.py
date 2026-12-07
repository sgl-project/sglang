"""The integer metadata of a target-verify CUDA-graph replay at a few requests,
in one launch: the query, KV and mask row starts and the window rail's lengths,
starts and row starts. The values equal those of the separate torch ops
(``arange``, ``cumsum``, ``minimum``, subtraction) they replace; only entries
those ops write are written (row starts from index 1, the query starts from 0).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# Requests one launch covers.
TARGET_VERIFY_METADATA_MAX_REQS = 8
# Lanes of the launch: the query row starts take one more than the requests.
_BLOCK = 16


# The batch-sized ints and the input vectors (a batch's views) select no other
# build: one build serves every batch size and every floor count.
@triton.jit(
    do_not_specialize=["num_floors", "bs", "rows", "window"],
    do_not_specialize_on_alignment=["seq_lens_ptr", "floors_ptr"],
)
def _target_verify_metadata_kernel(
    seq_lens_ptr,  # in: [bs] each request's committed length
    floors_ptr,  # in: [num_floors] first position each window may start at
    num_floors,  # floors given (the rest are 0)
    bs,
    rows,  # query rows a request
    window,  # the window rail's length
    qo_indptr_ptr,  # out: [0, bs]
    kv_indptr_ptr,  # out: [1, bs]
    mask_indptr_ptr,  # out: [1, bs]
    window_kv_indptr_ptr,  # out: [1, bs]
    window_kv_lens_ptr,  # out: [0, bs)
    window_kv_start_ptr,  # out: [0, bs)
    HAS_WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    live = i < bs
    seq = tl.load(seq_lens_ptr + i, mask=live, other=0).to(tl.int64)
    tl.store(
        qo_indptr_ptr + i,
        (i.to(tl.int64) * rows).to(qo_indptr_ptr.dtype.element_ty),
        mask=i <= bs,
    )
    tl.store(
        kv_indptr_ptr + i + 1,
        tl.cumsum(seq, 0).to(kv_indptr_ptr.dtype.element_ty),
        mask=live,
    )
    mask_len = tl.where(live, rows * (seq + rows), 0)
    tl.store(
        mask_indptr_ptr + i + 1,
        tl.cumsum(mask_len, 0).to(mask_indptr_ptr.dtype.element_ty),
        mask=live,
    )
    if HAS_WINDOW:
        floor = tl.load(floors_ptr + i, mask=live & (i < num_floors), other=0)
        lens = tl.minimum(seq, window)
        lens = tl.minimum(lens, seq - floor.to(tl.int64))
        tl.store(
            window_kv_indptr_ptr + i + 1,
            tl.cumsum(lens, 0).to(window_kv_indptr_ptr.dtype.element_ty),
            mask=live,
        )
        tl.store(
            window_kv_lens_ptr + i,
            lens.to(window_kv_lens_ptr.dtype.element_ty),
            mask=live,
        )
        tl.store(
            window_kv_start_ptr + i,
            (seq - lens).to(window_kv_start_ptr.dtype.element_ty),
            mask=live,
        )


def target_verify_metadata(
    *,
    seq_lens: torch.Tensor,
    rows: int,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    mask_indptr: torch.Tensor,
    window: Optional[int] = None,
    floors: Optional[torch.Tensor] = None,
    window_kv_indptr: Optional[torch.Tensor] = None,
    window_kv_lens: Optional[torch.Tensor] = None,
    window_kv_start: Optional[torch.Tensor] = None,
) -> None:
    """Fill, for ``bs = seq_lens.numel()`` requests of ``rows`` query rows:

    - ``qo_indptr[0:bs+1] = arange(bs + 1) * rows``
    - ``kv_indptr[1:bs+1] = cumsum(seq_lens)``
    - ``mask_indptr[1:bs+1] = cumsum(rows * (seq_lens + rows))``

    and with a ``window`` rail (``floors`` zero-padded to ``bs``, none: 0):

    - ``window_kv_lens[:bs] = min(seq_lens, window, seq_lens - floors)``
    - ``window_kv_indptr[1:bs+1] = cumsum(window_kv_lens)``
    - ``window_kv_start[:bs] = seq_lens - window_kv_lens``
    """
    bs = seq_lens.numel()
    has_window = window is not None
    _target_verify_metadata_kernel[(1,)](
        seq_lens,
        seq_lens if floors is None else floors,
        0 if floors is None else floors.numel(),
        bs,
        rows,
        window if has_window else 0,
        qo_indptr,
        kv_indptr,
        mask_indptr,
        window_kv_indptr if has_window else kv_indptr,
        window_kv_lens if has_window else kv_indptr,
        window_kv_start if has_window else kv_indptr,
        HAS_WINDOW=has_window,
        BLOCK=_BLOCK,
        num_warps=1,
    )
