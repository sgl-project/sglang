import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu
from sglang.srt.utils.device import async_h2d_tensor

if is_npu():
    import triton
    import triton.language as tl
    import triton.language.extra.cann.extension as ascend

    @triton.jit
    def _compact_local(best, indices, lens, out, rank: tl.constexpr, K: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, K)
        offset = row * K
        slot = tl.load(best + offset + col).to(tl.int32) - rank * K
        local = tl.load(indices + offset + col)
        found = tl.gather(local, slot & (K - 1), axis=0)
        keep = (slot >= 0) & (slot < K) & (found >= 0) & (found < tl.load(lens + row))
        # Pack winners in score order, leaving -1 after the last local token.
        order = ascend.sort(tl.where(keep, col, K).to(tl.float32), dim=-1).to(tl.int32)
        packed = tl.gather(found, order & (K - 1), axis=0)
        tl.store(out + offset + col, tl.where(order < K, packed, -1))


class DcpVerify:
    """Graph-local plan for a small Kimi target Verify batch."""

    MAX_ROWS = 20  # Four concurrent DFlash requests with five queries each.

    @staticmethod
    def init_aiv(heads):
        try:
            import sgl_kernel_npu.operators.attention.dcp_aiv as ops
        except ModuleNotFoundError:
            return None  # Older sgl-kernel-npu releases use the standard DCP path.
        group = get_parallel().dcp_group.device_group
        context = ops.DcpAivContext(group, heads_per_rank=heads).initialize()
        return ops, context, torch.npu.Stream()

    def __init__(self, aiv, rows, device):
        self.ops, self.context, self.stream = aiv
        parallel = get_parallel()
        dcp = parallel.attn_dcp_size
        copies = parallel.attn_tp_size // dcp
        self.part = self.restore = None
        if rows <= copies:
            return
        # Equal widths keep the collectives matched. Adjacent groups can overlap
        # by one row, so select only the owned rows of our DCP rank afterwards.
        width = (rows + copies - 1) // copies
        starts = [i * rows // copies for i in range(copies + 1)]
        start = starts[parallel.attn_tp_rank // dcp]
        self.part = slice(start, start + width)
        self.restore = torch.tensor(
            [
                (i * dcp + parallel.attn_dcp_rank) * width + j
                for i in range(copies)
                for j in range(starts[i + 1] - starts[i])
            ],
            dtype=torch.int32,
            device=device,
        )


def plan_index_k_prefill_gather(
    local_block_table: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    page_size: int,
    dcp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the read list and request page table for the transient Index-K."""
    span = page_size * dcp_size
    cycles = (seq_lens_cpu + span - 1) // span
    cycle_ids = torch.arange(local_block_table.shape[1], device=seq_lens_cpu.device)
    device = local_block_table.device
    offsets = (cycle_ids < cycles[:, None]).flatten().nonzero().flatten()

    first = cycles.cumsum(0) - cycles
    logical_pages = torch.arange(
        local_block_table.shape[1] * dcp_size, device=seq_lens_cpu.device
    )
    block_table = first[:, None] * dcp_size + logical_pages
    block_table.masked_fill_(logical_pages * page_size >= seq_lens_cpu[:, None], 0)
    # Transfer local read offsets and the temporary page table together.
    plan = async_h2d_tensor(torch.cat((offsets, block_table.flatten())).int(), device)
    offsets, table = plan.split((offsets.numel(), block_table.numel()))
    pages = local_block_table.flatten().index_select(0, offsets)
    return pages, table.view_as(block_table)


def score_sharded_index_k(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    group,
    *,
    local_only: bool = False,
) -> torch.Tensor:
    if query.shape[0] == 0 or block_table.shape[1] == 0:
        return query.new_full((query.shape[0], topk), -1, dtype=torch.int32)

    from sgl_kernel_npu.operators.indexer import lightning_indexer_v2

    # Decode and Verify both supply one KV frontier per query. Treat each
    # query as a separate request so a page boundary cannot change causality.
    options = dict(
        cu_seqlens_q=torch.arange(
            query.shape[0] + 1, dtype=torch.int32, device=query.device
        ),
        seqused_k=seq_lens,
        layout_q="TND",
        layout_k="PA_BBND",
    )
    if is_npu_arch35():
        from sgl_kernel_npu.operators.indexer import lightning_indexer_v2_metadata

        options["metadata"] = lightning_indexer_v2_metadata(
            query.shape[1],
            key.shape[2],
            query.shape[2],
            topk,
            batch_size=query.shape[0],
            **options,
        )
    indices, scores = lightning_indexer_v2(
        query.contiguous(),
        key,
        weights.reshape(query.shape[:-1]).float().contiguous(),
        topk,
        block_table=block_table.contiguous(),
        return_value=1,
        **options,
    )
    indices, scores = indices.squeeze(1), scores.squeeze(1)
    valid = (indices >= 0) & (indices < seq_lens[:, None])
    scores = scores.masked_fill(~valid, -torch.inf)
    if local_only:
        # Candidate slots encode their source rank, so only scores cross ranks.
        gathered = group.all_gather(scores.view(torch.int32), dim=-1)
        best = gathered.view(torch.float32).topk(topk, dim=-1).indices
        out = torch.empty_like(indices, memory_format=torch.contiguous_format)
        rank = group.rank_in_group
        _compact_local[(query.shape[0],)](
            best.contiguous(), indices.contiguous(), seq_lens, out, rank, topk
        )
        return out

    global_indices = (indices * group.world_size + group.rank_in_group).masked_fill_(
        ~valid, -1
    )
    # One HCCL gather preserves the FP32 score bits and int32 positions.
    candidates = group.all_gather(
        torch.stack((scores.view(torch.int32), global_indices), dim=1), dim=-1
    )
    best = candidates[:, 0].view(torch.float32).topk(topk, dim=-1).indices
    return candidates[:, 1].gather(-1, best)
