import torch
import triton
import triton.language as tl


@triton.jit
def _build_draft_topk_kernel(
    state_topk,
    req_pool_indices,
    verify_slots,
    out_rows,
    out_counts,
    state_layer_stride,
    state_req_stride,
    out_layer_stride,
    out_row_stride,
    WIDTH: tl.constexpr,
    TARGET_TOPK: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    req_row = tl.program_id(0)
    layer = tl.program_id(1)
    req = tl.load(req_pool_indices + req_row).to(tl.int64)
    cols = tl.arange(0, TARGET_TOPK)
    history = tl.load(
        state_topk + layer * state_layer_stride + req * state_req_stride + cols
    )
    valid = history >= 0
    packed = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    num_valid = tl.sum(valid.to(tl.int32), axis=0)
    block = tl.arange(0, BLOCK_WIDTH)
    slots = tl.load(
        verify_slots + req_row * WIDTH + block, mask=block < WIDTH, other=-1
    ).to(tl.int32)
    for j in tl.static_range(WIDTH):
        row = req_row * WIDTH + j
        base = out_rows + layer * out_layer_stride + row * out_row_stride
        tl.store(base + packed, history, mask=valid)
        tl.store(base + num_valid + block, slots, mask=block <= j)
        tl.atomic_max(out_counts + row, num_valid + j + 1)


def build_draft_topk(
    *,
    state_topk: torch.Tensor,
    req_pool_indices: torch.Tensor,
    verify_slots: torch.Tensor,
    out_rows: torch.Tensor,
    out_counts: torch.Tensor,
) -> None:
    if state_topk.device.type == "npu":
        _build_draft_topk_torch(
            state_topk, req_pool_indices, verify_slots, out_rows, out_counts
        )
        return
    bs, width = verify_slots.shape
    layers, _, target_topk = state_topk.shape
    rows = out_rows[:, : bs * width]
    rows.fill_(-1)
    out_counts[: bs * width].zero_()
    _build_draft_topk_kernel[(bs, layers)](
        state_topk,
        req_pool_indices,
        verify_slots,
        out_rows,
        out_counts,
        state_topk.stride(0),
        state_topk.stride(1),
        out_rows.stride(0),
        out_rows.stride(1),
        WIDTH=width,
        TARGET_TOPK=target_topk,
        BLOCK_WIDTH=triton.next_power_of_2(width),
    )


def _build_draft_topk_torch(
    state_topk: torch.Tensor,
    req_pool_indices: torch.Tensor,
    verify_slots: torch.Tensor,
    out_rows: torch.Tensor,
    out_counts: torch.Tensor,
) -> None:
    bs, width = verify_slots.shape
    history = state_topk.index_select(1, req_pool_indices.to(torch.int64))
    valid = history >= 0
    ranks = valid.cumsum(-1)
    num_valid = ranks[..., -1]
    columns = torch.arange(history.shape[-1], device=history.device)
    # Pack valid entries in their original order, then place every invalid
    # entry in a distinct suffix position so scatter destinations never race.
    packed_columns = torch.where(
        valid, ranks - 1, num_valid[..., None] + columns - ranks
    )
    packed = torch.empty_like(history).scatter_(
        -1, packed_columns, history.masked_fill(~valid, -1)
    )

    rows = out_rows[:, : bs * width].unflatten(1, (bs, width))
    rows.fill_(-1)
    rows[..., : history.shape[-1]].copy_(packed.unsqueeze(2))
    steps = torch.arange(width, device=history.device)
    destinations = (num_valid[..., None, None] + steps).expand(-1, -1, width, -1)
    slots = verify_slots.to(out_rows.dtype).unsqueeze(1).expand(-1, width, -1)
    slots = slots.masked_fill(steps[None, :] > steps[:, None], -1)
    rows.scatter_(-1, destinations, slots.unsqueeze(0).expand_as(destinations))
    out_counts[: bs * width].copy_(
        (num_valid.max(dim=0).values[:, None] + steps + 1).flatten()
    )


class DFlyRequestState:
    def __init__(
        self,
        *,
        pool_size: int,
        hidden_size: int,
        num_layers: int,
        target_topk: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.hidden = torch.zeros((pool_size, hidden_size), dtype=dtype, device=device)
        self.topk = torch.full(
            (num_layers, pool_size, target_topk), -1, dtype=torch.int32, device=device
        )

    def write(
        self,
        *,
        req_pool_indices: torch.Tensor,
        hidden: torch.Tensor,
        topk: torch.Tensor,
    ) -> None:
        self.hidden[req_pool_indices] = hidden
        self.topk[:, req_pool_indices] = topk
