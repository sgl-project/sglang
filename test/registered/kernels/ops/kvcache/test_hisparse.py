import sys

import pytest
import torch

from sglang.srt.utils import (
    get_device,
    get_device_module,
    is_cuda,
    is_hip,
    is_xpu,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

if is_xpu():
    from sgl_kernel import (
        load_cache_to_device_buffer_dsv4_mla,
        load_cache_to_device_buffer_mla,
        transfer_cache_dsv4_mla,
    )
else:
    from sglang.kernels.ops.kvcache.hisparse import (
        load_blocks_to_device_buffer_mha,
        load_cache_to_device_buffer_dsv4_mla,
        load_cache_to_device_buffer_mla,
        transfer_cache_dsv4_mla,
    )


pytestmark = pytest.mark.skipif(
    not (is_cuda() or is_hip() or is_xpu()),
    reason="HiSparse kernel tests require CUDA/ROCm/XPU.",
)

_requires_shared_sources = pytest.mark.skipif(
    is_xpu(), reason="Shared Device/Host sources require the CUDA/ROCm JIT swap kernel."
)

DEVICE = get_device()
DTYPE = torch.float32
KV_DIM = 8
HOT_BUFFER_SIZE = 4
PADDED_BUFFER_SIZE = HOT_BUFFER_SIZE + 1
HOST_CACHE_SIZE = 16
DEVICE_CACHE_SIZE = 16
ITEM_SIZE_BYTES = KV_DIM * torch.empty((), dtype=DTYPE).element_size()
DSV4_PAGE_SIZE = 64
DSV4_VALUE_BYTES = 576
DSV4_SCALE_BYTES = 8
DSV4_ITEM_BYTES = DSV4_VALUE_BYTES + DSV4_SCALE_BYTES
DSV4_PAGE_BYTES = ((DSV4_ITEM_BYTES * DSV4_PAGE_SIZE + 575) // 576) * 576
DSV4_SCALE_OFFSET = DSV4_VALUE_BYTES * DSV4_PAGE_SIZE


def _host_cache() -> torch.Tensor:
    host_cache = torch.empty(
        (HOST_CACHE_SIZE, 1, KV_DIM), dtype=DTYPE, device="cpu", pin_memory=True
    )
    host_cache.copy_(torch.arange(host_cache.numel(), dtype=DTYPE).view_as(host_cache))
    return host_cache


def _dsv4_token_pattern(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    value = (
        (torch.arange(DSV4_VALUE_BYTES, dtype=torch.int16) + seed)
        .remainder(256)
        .to(torch.uint8)
    )
    scale = (
        (torch.arange(DSV4_SCALE_BYTES, dtype=torch.int16) + seed + 17)
        .remainder(256)
        .to(torch.uint8)
    )
    return value, scale


def _write_dsv4_token(cache: torch.Tensor, loc: int, seed: int) -> None:
    page = loc // DSV4_PAGE_SIZE
    offset = loc % DSV4_PAGE_SIZE
    value, scale = _dsv4_token_pattern(seed)
    cache[page, offset * DSV4_VALUE_BYTES : (offset + 1) * DSV4_VALUE_BYTES].copy_(
        value.to(cache.device)
    )
    scale_start = DSV4_SCALE_OFFSET + offset * DSV4_SCALE_BYTES
    cache[page, scale_start : scale_start + DSV4_SCALE_BYTES].copy_(
        scale.to(cache.device)
    )


def _read_dsv4_token(cache: torch.Tensor, loc: int) -> torch.Tensor:
    page = loc // DSV4_PAGE_SIZE
    offset = loc % DSV4_PAGE_SIZE
    value = cache[page, offset * DSV4_VALUE_BYTES : (offset + 1) * DSV4_VALUE_BYTES]
    scale_start = DSV4_SCALE_OFFSET + offset * DSV4_SCALE_BYTES
    scale = cache[page, scale_start : scale_start + DSV4_SCALE_BYTES]
    return torch.cat([value, scale])


def _dsv4_ptrs(cache: torch.Tensor) -> torch.Tensor:
    return torch.tensor([cache.data_ptr()], dtype=torch.uint64, device=DEVICE)


def _run_kernel(
    *,
    top_k_tokens: torch.Tensor,
    device_buffer_tokens: torch.Tensor,
    host_cache_locs: torch.Tensor,
    device_buffer_locs: torch.Tensor,
    host_cache: torch.Tensor | None,
    device_buffer: torch.Tensor,
    lru_slots: torch.Tensor,
    seq_len: int | None = None,
    seq_lens: torch.Tensor | None = None,
    seq_lens_dtype: torch.dtype = torch.int32,
    req_pool_indices: torch.Tensor | None = None,
    num_real_reqs: int | None = None,
    output_fill_value: int = -1,
    device_locs: torch.Tensor | None = None,
    host_binding: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size = top_k_tokens.shape[0]
    if req_pool_indices is None:
        req_pool_indices = torch.arange(batch_size, dtype=torch.int64, device=DEVICE)
    if seq_lens is None:
        seq_lens = torch.full(
            (batch_size,), seq_len, dtype=seq_lens_dtype, device=DEVICE
        )
    if num_real_reqs is None:
        num_real_reqs = batch_size

    source_kwargs = {}
    if device_locs is not None:
        source_kwargs["device_locs"] = device_locs
    if host_binding is not None:
        source_kwargs["host_binding"] = host_binding

    out = torch.full_like(top_k_tokens, output_fill_value)
    load_cache_to_device_buffer_mla(
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=host_cache_locs,
        device_buffer_locs=device_buffer_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=out,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        lru_slots=lru_slots,
        item_size_bytes=ITEM_SIZE_BYTES,
        num_top_k=top_k_tokens.shape[1],
        hot_buffer_size=HOT_BUFFER_SIZE,
        page_size=1,
        block_size=256,
        num_real_reqs=torch.tensor([num_real_reqs], dtype=torch.int32, device=DEVICE),
        **source_kwargs,
    )
    get_device_module().synchronize()
    return out


def _make_state(
    device_buffer_locs_rows: list[list[int]],
    device_buffer_tokens_rows: list[list[int]],
    newest_tokens: list[int],
):
    host_cache = _host_cache()
    device_buffer = torch.full(
        (DEVICE_CACHE_SIZE, 1, KV_DIM), -1, dtype=DTYPE, device=DEVICE
    )
    device_buffer_locs = torch.tensor(
        device_buffer_locs_rows, dtype=torch.int32, device=DEVICE
    )
    device_buffer_tokens = torch.tensor(
        device_buffer_tokens_rows, dtype=torch.int32, device=DEVICE
    )
    lru_slots = (
        torch.arange(HOT_BUFFER_SIZE, dtype=torch.int16, device=DEVICE)
        .view(1, -1)
        .repeat(device_buffer_locs.shape[0], 1)
    )
    host_cache_locs = (
        torch.arange(HOST_CACHE_SIZE, dtype=torch.int64, device=DEVICE)
        .view(1, -1)
        .repeat(device_buffer_locs.shape[0], 1)
    )

    # Slots 0..3 participate in LRU; slot 4 is the reserved newest slot.
    for rid, newest_token in enumerate(newest_tokens):
        for slot, token in enumerate(device_buffer_tokens_rows[rid][:HOT_BUFFER_SIZE]):
            if token >= 0:
                device_buffer[device_buffer_locs[rid, slot]].copy_(
                    host_cache[token].to(DEVICE, non_blocking=True)
                )
        device_buffer[device_buffer_locs[rid, HOT_BUFFER_SIZE]].copy_(
            host_cache[newest_token].to(DEVICE, non_blocking=True)
        )
    get_device_module().synchronize()

    return {
        "host_cache": host_cache,
        "device_buffer": device_buffer,
        "device_buffer_locs": device_buffer_locs,
        "device_buffer_tokens": device_buffer_tokens,
        "lru_slots": lru_slots,
        "host_cache_locs": host_cache_locs,
    }


@pytest.mark.skipif(is_hip(), reason="DSV4 paged-layout HiSparse test is CUDA-only.")
def test_transfer_cache_dsv4_mla_copies_paged_token() -> None:
    src_cache = torch.zeros((2, DSV4_PAGE_BYTES), dtype=torch.uint8, device=DEVICE)
    dst_cache = torch.zeros(
        (2, DSV4_PAGE_BYTES), dtype=torch.uint8, device="cpu", pin_memory=True
    )
    src_loc = DSV4_PAGE_SIZE + 6
    dst_loc = DSV4_PAGE_SIZE + 1
    _write_dsv4_token(src_cache, src_loc, seed=41)

    transfer_cache_dsv4_mla(
        src_ptrs=_dsv4_ptrs(src_cache),
        dst_ptrs=_dsv4_ptrs(dst_cache),
        src_indices=torch.tensor([src_loc], dtype=torch.int64, device=DEVICE),
        dst_indices=torch.tensor([dst_loc], dtype=torch.int64, device=DEVICE),
    )
    get_device_module().synchronize()

    assert torch.equal(
        _read_dsv4_token(dst_cache, dst_loc).to(DEVICE),
        _read_dsv4_token(src_cache, src_loc),
    )


@pytest.mark.skipif(is_hip(), reason="DSV4 paged-layout HiSparse test is CUDA-only.")
def test_dsv4_swap_in_reads_paged_host_layout() -> None:
    host_cache = torch.zeros(
        (2, DSV4_PAGE_BYTES), dtype=torch.uint8, device="cpu", pin_memory=True
    )
    device_buffer = torch.zeros((2, DSV4_PAGE_BYTES), dtype=torch.uint8, device=DEVICE)
    host_loc = DSV4_PAGE_SIZE + 1
    swap_loc = DSV4_PAGE_SIZE + 12
    _write_dsv4_token(host_cache, host_loc, seed=41)

    top_k_tokens = torch.tensor([[3]], dtype=torch.int32, device=DEVICE)
    device_buffer_tokens = torch.full(
        (1, PADDED_BUFFER_SIZE), -1, dtype=torch.int32, device=DEVICE
    )
    host_cache_locs = torch.zeros((1, 8), dtype=torch.int64, device=DEVICE)
    host_cache_locs[0, 3] = host_loc
    device_buffer_locs = torch.tensor(
        [[swap_loc, swap_loc + 1, swap_loc + 2, swap_loc + 3, swap_loc + 4]],
        dtype=torch.int32,
        device=DEVICE,
    )
    lru_slots = torch.arange(HOT_BUFFER_SIZE, dtype=torch.int16, device=DEVICE).view(
        1, -1
    )
    out = torch.full_like(top_k_tokens, -1)

    load_cache_to_device_buffer_dsv4_mla(
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=host_cache_locs,
        device_buffer_locs=device_buffer_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=out,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([8], dtype=torch.int32, device=DEVICE),
        lru_slots=lru_slots,
        item_size_bytes=DSV4_ITEM_BYTES,
        num_top_k=1,
        hot_buffer_size=HOT_BUFFER_SIZE,
        page_size=1,
        block_size=256,
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
    )
    get_device_module().synchronize()

    assert out.item() == swap_loc
    assert torch.equal(
        _read_dsv4_token(device_buffer, swap_loc),
        _read_dsv4_token(host_cache, host_loc).to(DEVICE),
    )


def _long_case():
    # One-request baseline used by the stateful cases below:
    # req 0 LRU slots      : [0, 1, 2, 3]
    # req 0 cached tokens  : slot0->1, slot1->4, slot2->2, slot3->5
    # req 0 physical locs  : slot0->9, slot1->7, slot2->3, slot3->5
    # req 0 newest slot    : slot4/newest -> token 7 at physical loc 11
    return _make_state([[9, 7, 3, 5, 11]], [[1, 4, 2, 5, -1]], [7])


@pytest.mark.parametrize("seq_lens_dtype", [torch.int32, torch.int64])
def test_load_cache_to_device_buffer_fast_path(seq_lens_dtype: torch.dtype) -> None:
    host_cache = _host_cache()
    device_buffer = torch.arange(
        DEVICE_CACHE_SIZE * KV_DIM, dtype=DTYPE, device=DEVICE
    ).view(DEVICE_CACHE_SIZE, 1, KV_DIM)
    device_buffer_before = device_buffer.clone()
    device_buffer_locs = torch.tensor(
        [[13, 9, 5, 1, 15]], dtype=torch.int32, device=DEVICE
    )
    device_buffer_tokens = torch.tensor(
        [[10, 11, 12, 13, -1]], dtype=torch.int32, device=DEVICE
    )
    device_buffer_tokens_before = device_buffer_tokens.clone()
    lru_slots = torch.tensor([[0, 1, 2, 3]], dtype=torch.int16, device=DEVICE)
    lru_slots_before = lru_slots.clone()

    # Short-sequence layout:
    # token position 0 -> physical loc 13
    # token position 1 -> physical loc 9
    # token position 2 -> physical loc 5
    #
    # seq_len <= HOT_BUFFER_SIZE should skip host loads and LRU mutations,
    # so top_k_tokens acts like direct indexing into device_buffer_locs.
    out = _run_kernel(
        top_k_tokens=torch.tensor([[2, 0, 1]], dtype=torch.int32, device=DEVICE),
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=torch.arange(
            HOST_CACHE_SIZE, dtype=torch.int64, device=DEVICE
        ).view(1, -1),
        device_buffer_locs=device_buffer_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        lru_slots=lru_slots,
        seq_len=3,
        seq_lens_dtype=seq_lens_dtype,
    )

    assert torch.equal(out.cpu(), torch.tensor([[5, 13, 9]], dtype=torch.int32))
    assert torch.equal(device_buffer_tokens.cpu(), device_buffer_tokens_before.cpu())
    assert torch.equal(lru_slots.cpu(), lru_slots_before.cpu())
    assert torch.equal(device_buffer.cpu(), device_buffer_before.cpu())


def test_load_cache_to_device_buffer_fast_path_overwrites_stale_output() -> None:
    state = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [4])

    out = _run_kernel(
        top_k_tokens=torch.tensor([[1, -1, 0, 0]], dtype=torch.int32, device=DEVICE),
        seq_len=2,
        output_fill_value=123456,
        **state,
    )

    assert torch.equal(out.cpu(), torch.tensor([[7, -1, -1, -1]], dtype=torch.int32))


def test_load_cache_to_device_buffer_hits_newest_and_updates_lru() -> None:
    state = _long_case()

    # Query [4, 2, 7]:
    # 4 hits slot1 -> loc 7
    # 2 hits slot2 -> loc 3
    # 7 is the newest token -> reserved newest loc 11
    #
    # Hits move to the MRU tail, so [0, 1, 2, 3] becomes [0, 3, 1, 2].
    out = _run_kernel(
        top_k_tokens=torch.tensor([[4, 2, 7]], dtype=torch.int32, device=DEVICE),
        seq_len=8,
        **state,
    )

    assert torch.equal(out.cpu(), torch.tensor([[7, 3, 11]], dtype=torch.int32))
    assert torch.equal(
        state["device_buffer_tokens"].cpu(),
        torch.tensor([[1, 4, 2, 5, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        state["lru_slots"].cpu(), torch.tensor([[0, 3, 1, 2]], dtype=torch.int16)
    )


@pytest.mark.skipif(is_xpu(), reason="MiniMax MHA block swap-in has no XPU kernel.")
def test_load_blocks_to_device_buffer_mha_handles_partial_newest_block() -> None:
    """A partial newest block must not consume slots for its invalid tail."""
    sparse_block_size = 4
    hot_buffer_size = 8
    host_k = _host_cache()
    host_v = _host_cache()
    host_v.add_(1000)
    device_k = torch.full(
        (DEVICE_CACHE_SIZE, 1, KV_DIM), -1, dtype=DTYPE, device=DEVICE
    )
    device_v = torch.full_like(device_k, -1)
    device_buffer_locs = torch.arange(
        hot_buffer_size + 1, dtype=torch.int32, device=DEVICE
    ).view(1, -1)
    device_buffer_tokens = torch.tensor(
        [[0, 1, 2, 3, -1, -1, -1, -1, -1]],
        dtype=torch.int32,
        device=DEVICE,
    )
    for slot, token in enumerate([0, 1, 2, 3]):
        device_k[device_buffer_locs[0, slot]].copy_(host_k[token], non_blocking=True)
        device_v[device_buffer_locs[0, slot]].copy_(host_v[token], non_blocking=True)
    device_k[device_buffer_locs[0, hot_buffer_size]].copy_(
        host_k[10], non_blocking=True
    )
    device_v[device_buffer_locs[0, hot_buffer_size]].copy_(
        host_v[10], non_blocking=True
    )

    top_k_blocks = torch.tensor([[0, 2]], dtype=torch.int32, device=DEVICE)
    out = torch.full(
        (1, top_k_blocks.size(1) * sparse_block_size),
        -1,
        dtype=torch.int32,
        device=DEVICE,
    )
    lru_slots = torch.arange(hot_buffer_size, dtype=torch.int16, device=DEVICE).view(
        1, -1
    )
    load_blocks_to_device_buffer_mha(
        top_k_blocks=top_k_blocks,
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=torch.arange(
            HOST_CACHE_SIZE, dtype=torch.int64, device=DEVICE
        ).view(1, -1),
        device_buffer_locs=device_buffer_locs,
        host_cache_k=host_k,
        host_cache_v=host_v,
        device_buffer_k=device_k,
        device_buffer_v=device_v,
        top_k_device_locs=out,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([11], dtype=torch.int32, device=DEVICE),
        lru_slots=lru_slots,
        item_size_bytes=ITEM_SIZE_BYTES,
        hot_buffer_size=hot_buffer_size,
        sparse_block_size=sparse_block_size,
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
    )
    get_device_module().synchronize()

    assert torch.equal(
        out.cpu(), torch.tensor([[0, 1, 2, 3, 4, 5, 8, -1]], dtype=torch.int32)
    )
    assert torch.equal(device_k[4].cpu(), host_k[8])
    assert torch.equal(device_v[4].cpu(), host_v[8])
    assert torch.equal(device_k[5].cpu(), host_k[9])
    assert torch.equal(device_v[5].cpu(), host_v[9])
    assert torch.equal(
        device_buffer_tokens.cpu(),
        torch.tensor([[0, 1, 2, 3, 8, 9, -1, -1, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        lru_slots.cpu(), torch.tensor([[6, 7, 4, 5, 0, 1, 2, 3]], dtype=torch.int16)
    )


def test_load_cache_to_device_buffer_miss_uses_updated_lru_slot() -> None:
    state = _long_case()

    # Step 1: touch tokens [4, 2], so LRU becomes [0, 3, 1, 2].
    # Step 2: query token 6, which is a miss.
    # The kernel should reuse the new LRU head slot0, whose physical loc is 9.
    # This round has no regular hits, so the freshly loaded miss slot ends up at the tail.
    _run_kernel(
        top_k_tokens=torch.tensor([[4, 2]], dtype=torch.int32, device=DEVICE),
        seq_len=8,
        **state,
    )
    out = _run_kernel(
        top_k_tokens=torch.tensor([[6]], dtype=torch.int32, device=DEVICE),
        seq_len=8,
        **state,
    )

    assert torch.equal(out.cpu(), torch.tensor([[9]], dtype=torch.int32))
    assert torch.equal(
        state["device_buffer_tokens"].cpu(),
        torch.tensor([[6, 4, 2, 5, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        state["lru_slots"].cpu(), torch.tensor([[3, 1, 2, 0]], dtype=torch.int16)
    )
    assert torch.equal(state["device_buffer"][9].cpu(), state["host_cache"][6])


@_requires_shared_sources
def test_qsa_long_tail_clears_reused_swap_output_and_miss_plan() -> None:
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices

    hot = 2112
    width = 2051
    row_bytes = 32
    blocks = torch.arange(512, dtype=torch.int32, device=DEVICE).view(1, -1)
    resident = torch.arange(hot + 1, dtype=torch.int32, device=DEVICE).view(1, -1)
    resident[0, hot] = -1
    device_locs = torch.arange(hot + 1, dtype=torch.int32, device=DEVICE).view(1, -1)
    lru_slots = torch.arange(hot, dtype=torch.int16, device=DEVICE).view(1, -1)
    host_locs = torch.arange(4163, dtype=torch.int64, device=DEVICE).view(1, -1)
    host = torch.empty((4163, row_bytes), dtype=torch.uint8, pin_memory=True)
    device = torch.empty((hot + 1, row_bytes), dtype=torch.uint8, device=DEVICE)
    output = torch.full_like(host_locs[:, :width], -8, dtype=torch.int32)
    miss_src = torch.empty_like(output, dtype=torch.int64)
    miss_dst = torch.empty_like(output)
    miss_count = torch.empty(1, dtype=torch.int32, device=DEVICE)
    req = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    num_real_reqs = torch.ones_like(miss_count)
    expected_misses = ([4156, 4157], [], [], [4160], [4161])

    for seq_len, expected in zip(range(4159, 4164), expected_misses):
        lengths = torch.tensor([seq_len], dtype=torch.int32, device=DEVICE)
        selection = torch_expand_qsa_block_indices(
            blocks, lengths - 1, lengths, 4, 2048
        )
        miss_src.fill_(-1)
        miss_dst.fill_(-1)
        load_cache_to_device_buffer_mla(
            top_k_tokens=selection,
            device_buffer_tokens=resident,
            host_cache_locs=host_locs,
            device_buffer_locs=device_locs,
            host_cache=host,
            device_buffer=device,
            top_k_device_locs=output,
            req_pool_indices=req,
            seq_lens=lengths,
            lru_slots=lru_slots,
            item_size_bytes=row_bytes,
            num_top_k=width,
            hot_buffer_size=hot,
            block_size=960,
            num_real_reqs=num_real_reqs,
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
            skip_io=True,
        )
        valid_count = 2048 + seq_len % 4
        assert torch.all(output[0, :valid_count] >= 0)
        assert torch.all(output[0, valid_count:] == -1)
        assert miss_count.item() == len(expected)
        assert sorted(miss_src[0, : len(expected)].tolist()) == expected
        assert torch.all(miss_src[0, len(expected) :] == -1)
        assert torch.all(miss_dst[0, len(expected) :] == -1)


@pytest.mark.skipif(not is_cuda(), reason="Qwen4 FP4 HiSparse uses CUDA.")
@pytest.mark.parametrize(
    ("layer_num", "start_layer"),
    [(1, 0), (3, 0), (3, 7)],
    ids=["single", "multiple", "offset"],
)
def test_qsa_fp4_host_roundtrips_every_allocated_layer(
    layer_num: int, start_layer: int
) -> None:
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        FP4E4M3Block16KVCacheMethod,
    )
    from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseMHAMainPool
    from sglang.srt.mem_cache.pool_host.mha import HiSparseFP4TokenToKVPoolHost

    device_pool = HiSparseMHAMainPool(
        size=128,
        page_size=64,
        dtype=torch.float4_e2m1fn_x2,
        head_num=2,
        head_dim=256,
        layer_num=layer_num,
        device=DEVICE,
        enable_memory_saver=False,
        start_layer=start_layer,
        quant_method=FP4E4M3Block16KVCacheMethod(),
    )
    host_pool = HiSparseFP4TokenToKVPoolHost(
        buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
        device_capacity_tokens=device_pool.size,
        host_to_device_ratio=2,
        start_layer=device_pool.start_layer,
        end_layer=device_pool.end_layer,
        page_size=device_pool.page_size,
    )
    source = torch.tensor([63, 64], dtype=torch.int64, device=DEVICE)
    host_rows = torch.tensor([65, 62], dtype=torch.int64, device=DEVICE)
    destination = torch.tensor([125, 4], dtype=torch.int64, device=DEVICE)
    host_rows_cpu = host_rows.cpu()
    layers = range(start_layer, start_layer + layer_num)
    plane_names = ("K codes", "V codes", "K scales", "V scales")
    expected = {}
    try:
        for local_layer, layer_id in enumerate(layers):
            host_planes, device_planes = host_pool.fp4_transfer_buffers(layer_id)
            for plane_index, (host_plane, device_plane) in enumerate(
                zip(host_planes, device_planes, strict=True)
            ):
                sentinel = 0x20 + 16 * local_layer + 2 * plane_index
                rows = device_plane.new_tensor([sentinel, sentinel + 1]).view(-1, 1, 1)
                device_plane.fill_(0xD0)
                device_plane[source] = rows.expand_as(device_plane[source])
                host_plane.fill_(0xEE)
                expected[layer_id, plane_index] = device_plane[source].cpu()

        host_pool.backup_from_device_all_layer(
            device_pool, host_rows, source, io_backend="kernel"
        )
        torch.cuda.synchronize()
        for layer_id in reversed(layers):
            host_planes, _ = host_pool.fp4_transfer_buffers(layer_id)
            for plane_index, (name, host_plane) in enumerate(
                zip(plane_names, host_planes, strict=True)
            ):
                assert torch.equal(
                    host_plane[host_rows_cpu], expected[layer_id, plane_index]
                ), f"D2H layer {layer_id} {name}"

        for layer_id in layers:
            host_pool.load_to_device_per_layer(
                device_pool, host_rows, destination, layer_id, io_backend="kernel"
            )
        torch.cuda.synchronize()
        for layer_id in reversed(layers):
            _, device_planes = host_pool.fp4_transfer_buffers(layer_id)
            for plane_index, (name, device_plane) in enumerate(
                zip(plane_names, device_planes, strict=True)
            ):
                assert torch.equal(
                    device_plane[destination].cpu(), expected[layer_id, plane_index]
                ), f"H2D layer {layer_id} {name}"
    finally:
        host_pool.destroy()


@pytest.mark.skipif(not is_cuda(), reason="Qwen4 FP4 HiSparse uses CUDA.")
def test_qsa_fp4_swap_refreshes_both_scales_on_slot_reuse(request) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        FP4E4M3Block16KVCacheMethod,
    )
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseMHAMainPool
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    hot, host_rows = 2112, 4160
    device_pool = HiSparseMHAMainPool(
        size=hot + 64,
        page_size=64,
        dtype=torch.float4_e2m1fn_x2,
        head_num=2,
        head_dim=256,
        layer_num=1,
        device=DEVICE,
        enable_memory_saver=False,
        start_layer=0,
        quant_method=FP4E4M3Block16KVCacheMethod(),
    )
    allocator = MagicMock(spec=HiSparseTokenToKVPoolAllocator, compress_ratio=1)
    allocator.get_hisparse_kvcache.return_value = device_pool
    allocator.get_kvcache.return_value = MagicMock(
        spec=QSATokenToKVPool,
        qsa_token_topk=2048,
        qsa_compress_ratio=4,
        full_attention_layer_id_mapping={3: 0},
    )
    req_pool = SimpleNamespace(
        req_to_token=torch.empty((1, host_rows), dtype=torch.int32, device=DEVICE),
        row_width=host_rows,
    )
    with patch.object(torch.distributed, "get_world_size", return_value=1):
        coordinator = HiSparseCoordinator(req_pool, allocator, 2048, hot, DEVICE, None)
    host = coordinator.mem_pool_host
    request.addfinalizer(host.destroy)
    (hk, hv, hks, hvs), (k, v, ks, vs) = host.fp4_transfer_buffers(0)
    # Hold the FP4 codes fixed and vary both scales at the recycled row.
    hk.fill_(0x77)
    hv.fill_(0xFF)
    hks.fill_(0x38)
    hvs.fill_(0x48)
    hks[64].fill_(0x40)
    hvs[64].fill_(0x50)
    k.zero_()
    v.zero_()
    ks.fill_(0x28)
    vs.fill_(0x30)

    coordinator.req_device_buffer_tokens[0, 0, :hot] = torch.arange(
        hot, dtype=torch.int32, device=DEVICE
    )
    coordinator.req_device_buffer_token_locs[0, 0, : hot + 1] = torch.arange(
        1, hot + 2, dtype=torch.int32, device=DEVICE
    )
    coordinator.req_to_host_pool[0, :host_rows] = torch.arange(
        host_rows, dtype=torch.int64, device=DEVICE
    )
    for logical, host_row in ((4156, 63), (2048, 64)):
        coordinator.req_to_host_pool[0, logical] = host_row
        coordinator.req_to_host_pool[0, host_row] = logical
    out = coordinator.top_k_device_locs_buffer
    coordinator.num_real_reqs.fill_(1)
    req = torch.zeros(1, dtype=torch.int64, device=DEVICE)

    # First use blocks 0..511 plus the causal tail (one history miss). Shifting
    # to blocks 16..527 makes the remaining older slots hits and evicts the
    # just-loaded row. Both calls reuse the output, LRU and miss-plan buffers.
    previous_dst = None
    for first_block, length, history, source, k_scale, v_scale in (
        (0, 4158, 4156, 63, 0x38, 0x48),
        (16, 4160, 2048, 64, 0x40, 0x50),
    ):
        blocks = torch.arange(
            first_block, first_block + 512, dtype=torch.int32, device=DEVICE
        ).view(1, -1)
        lengths = torch.tensor([length], dtype=torch.int32, device=DEVICE)
        selection = torch_expand_qsa_block_indices(
            blocks, lengths - 1, lengths, 4, 2048
        )
        slots = coordinator.swap_in_qsa_tokens(req, lengths, selection, layer_id=3)
        dst = slots[0, selection[0] == history].item()
        assert coordinator._qsa_miss_count.item() == 1
        assert coordinator._qsa_miss_src[0, 0].item() == source
        assert coordinator._qsa_miss_dst[0, 0].item() == dst
        assert dst > 0
        if previous_dst is not None:
            assert dst == previous_dst
        previous_dst = dst
        assert slots.data_ptr() == out.data_ptr()
        valid_count = 2048 + length % 4
        assert torch.all(slots[0, :valid_count] > 0)
        assert torch.all(slots[0, valid_count:] == -1)
        assert torch.all(k[dst] == 0x77), f"K codes from host row {source}"
        assert torch.all(v[dst] == 0xFF), f"V codes from host row {source}"
        assert torch.all(ks[dst] == k_scale), f"K scale from host row {source}"
        assert torch.all(vs[dst] == v_scale), f"V scale from host row {source}"


@_requires_shared_sources
def test_qsa_fp4_compact_reads_remapped_slots() -> None:
    """The host table points at zero rows. Only the device slots have data."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        pack_qsa_prefill_kv,
        qwen_sparse_fp4_kv_gather_paged_triton,
        qwen_sparse_kv_extraction_compact_triton,
    )

    def indices(values):
        return torch.tensor(values, dtype=torch.int32, device=DEVICE)

    k = torch.zeros((5, 2, 128), dtype=torch.uint8, device=DEVICE)
    v = torch.zeros_like(k)
    k[3:].fill_(0x77)  # +6
    v[3:].fill_(0xFF)  # -6
    scales = torch.full((5, 2, 16), 0x38, dtype=torch.uint8, device=DEVICE)
    scales[4].fill_(0x40)  # 2
    out = torch.empty((2, 2, 256), dtype=torch.bfloat16, device=DEVICE)
    values = torch.empty_like(out)
    qwen_sparse_kv_extraction_compact_triton(
        k,
        v,
        indices([[1, 2]]),
        indices([0]),
        indices([[0, 1]]),
        indices([2]),
        indices([0, 2]),
        out,
        values,
        1,
        2,
        k_scales=scales,
        v_scales=scales,
        device_slots=indices([[4, 3]]),
    )
    expected = indices([12, 6]).to(out.dtype).view(2, 1, 1).expand_as(out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(values, -expected, rtol=0, atol=0)

    # The same two tokens must be read by prefill and the packed paged path.
    packed = pack_qsa_prefill_kv(
        k=k,
        v=v,
        req_to_token=indices([[1, 2]]),
        req_indices=indices([0]),
        cu_k=indices([0, 2]),
        total_k=2,
        max_k=2,
        output_dtype=out.dtype,
        k_scales=scales,
        v_scales=scales,
        slot_mapping=indices([0, 4, 3]),
    )
    torch.testing.assert_close(packed, (out, values), rtol=0, atol=0)

    q = torch.zeros((1, 16, 256), dtype=out.dtype, device=DEVICE)
    pages = [
        torch.empty((2, 64, width), dtype=torch.uint8, device=DEVICE)
        for width in (128, 128, 16, 16)
    ]
    qwen_sparse_fp4_kv_gather_paged_triton(
        k,
        v,
        scales,
        scales,
        indices([[1, 2]]),
        indices([0]),
        indices([[0, 1]]),
        indices([2]),
        *pages,
        q,
        torch.empty_like(q, dtype=torch.float8_e4m3fn),
        indices([0]),
        1,
        2,
        64,
        64,
        device_slots=indices([[4, 3]]),
    )
    assert (pages[0][:, :2] == 0x77).all()
    assert (pages[1][:, :2] == 0xFF).all()
    for slot, scale in enumerate((0x40, 0x38)):
        assert (pages[2][:, slot] == scale).all()
        assert (pages[3].view(2, 16, 16, 4)[:, 0, :, slot] == scale).all()


@pytest.mark.skipif(
    not is_hip(),
    reason="CUDA transfer_item_warp assumes 16B-aligned items with no sub-8B remainder.",
)
@pytest.mark.parametrize(
    "kv_dim,miss_token",
    [
        # Tokens 0..3 are resident, so the queried token must be >= 4 to miss.
        # The destination is always slot 0, so the source offset
        # (miss_token * item size) is what decides the 16B-alignment check.
        (256, 4),  # 1024B, exactly the gate: one 16B step per lane, no remainder
        (257, 4),  # 1028B: wide path + 4B byte tail
        (258, 4),  # 1032B: wide path + one 64-bit word
        (260, 4),  # 1040B: two wide iterations on lane 0
        (257, 5),  # 1028B, source at 5140: unaligned, wide path skipped
        (5, 4),  # 20B: below the gate, 64-bit loop + 4B byte tail
    ],
)
def test_load_cache_to_device_buffer_miss_copy_is_byte_exact(
    kv_dim: int, miss_token: int
) -> None:
    """A miss must copy the item byte-exactly for any item size and alignment.

    Every other ROCm case in this file uses a 32B item, far below the
    WARP_SIZE * 16 wide-copy gate, so none of them reaches the wide path at all,
    let alone the seam between it and the remainder loops. These sizes sit on
    both sides of the gate and cover each remainder shape.
    """
    item_size_bytes = kv_dim * torch.empty((), dtype=DTYPE).element_size()

    host_cache = torch.empty(
        (HOST_CACHE_SIZE, 1, kv_dim), dtype=DTYPE, device="cpu", pin_memory=True
    )
    host_cache.copy_(torch.arange(host_cache.numel(), dtype=DTYPE).view_as(host_cache))
    device_buffer = torch.full(
        (DEVICE_CACHE_SIZE, 1, kv_dim), -1, dtype=DTYPE, device=DEVICE
    )

    # Slots 0..3 hold tokens 0..3; slot 4 is the reserved newest slot.
    device_buffer_locs = torch.tensor(
        [[0, 1, 2, 3, 4]], dtype=torch.int32, device=DEVICE
    )
    device_buffer_tokens = torch.tensor(
        [[0, 1, 2, 3, -1]], dtype=torch.int32, device=DEVICE
    )
    for slot in range(HOT_BUFFER_SIZE):
        device_buffer[slot].copy_(host_cache[slot].to(DEVICE))
    get_device_module().synchronize()

    top_k_tokens = torch.tensor([[miss_token]], dtype=torch.int32, device=DEVICE)
    out = torch.full_like(top_k_tokens, -1)

    load_cache_to_device_buffer_mla(
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=torch.arange(
            HOST_CACHE_SIZE, dtype=torch.int64, device=DEVICE
        ).view(1, -1),
        device_buffer_locs=device_buffer_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=out,
        req_pool_indices=torch.arange(1, dtype=torch.int64, device=DEVICE),
        seq_lens=torch.full((1,), 8, dtype=torch.int32, device=DEVICE),
        lru_slots=torch.arange(HOT_BUFFER_SIZE, dtype=torch.int16, device=DEVICE).view(
            1, -1
        ),
        item_size_bytes=item_size_bytes,
        num_top_k=1,
        hot_buffer_size=HOT_BUFFER_SIZE,
        page_size=1,
        block_size=256,
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
    )
    get_device_module().synchronize()

    # The miss evicts the LRU head (slot 0, physical loc 0) and lands there.
    assert torch.equal(out.cpu(), torch.tensor([[0]], dtype=torch.int32))
    assert torch.equal(device_buffer[0].cpu(), host_cache[miss_token])
    # Neighbouring slots must not be corrupted by an over-copy.
    for slot in range(1, HOT_BUFFER_SIZE):
        assert torch.equal(device_buffer[slot].cpu(), host_cache[slot])


def test_load_cache_to_device_buffer_multiple_misses_copy_all_slots() -> None:
    state = _make_state(
        [[9, 7, 3, 5, 11]],
        [[0, 1, 2, 3, -1]],
        [8],
    )

    out = _run_kernel(
        top_k_tokens=torch.tensor([[4, 5, 6, 7]], dtype=torch.int32, device=DEVICE),
        seq_len=9,
        **state,
    )

    assert torch.equal(out.cpu(), torch.tensor([[9, 7, 3, 5]], dtype=torch.int32))
    assert torch.equal(
        state["device_buffer_tokens"].cpu(),
        torch.tensor([[4, 5, 6, 7, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        state["lru_slots"].cpu(), torch.tensor([[0, 1, 2, 3]], dtype=torch.int16)
    )
    for token, loc in zip([4, 5, 6, 7], [9, 7, 3, 5]):
        assert torch.equal(
            state["device_buffer"][loc].cpu(), state["host_cache"][token]
        )


def _pool_source(rows: list[list[int]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int32, device=DEVICE)


@_requires_shared_sources
def test_pass_through_returns_pool_slots_without_copying() -> None:
    """Pool-resident positions need neither buffer slots nor host copies."""
    state = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [8])
    buffer_before = state["device_buffer"].clone()
    lru_before = state["lru_slots"].clone()
    tokens_before = state["device_buffer_tokens"].clone()

    # Tokens 4..7 are NOT in the buffer (it holds 0..3), so without the pool
    # source every lane would miss. Here the pool still owns all four.
    device_locs = _pool_source([[-1] * 4 + [12, 13, 14, 15] + [-1] * 8])
    out = _run_kernel(
        top_k_tokens=torch.tensor([[4, 5, 6, 7]], dtype=torch.int32, device=DEVICE),
        seq_len=9,
        device_locs=device_locs,
        **state,
    )

    # Pool slots come straight back...
    assert torch.equal(out.cpu(), torch.tensor([[12, 13, 14, 15]], dtype=torch.int32))
    # ... and nothing else moved: no bytes copied, no residency change, no LRU churn.
    assert torch.equal(state["device_buffer"], buffer_before)
    assert torch.equal(state["device_buffer_tokens"], tokens_before)
    assert torch.equal(state["lru_slots"], lru_before)


@_requires_shared_sources
def test_pass_through_mixes_all_three_sources() -> None:
    """Mixed sources must preserve resident hits while copying only misses."""
    state = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [8])
    # Positions: 5 -> pool slot 13; 2 -> resident in buffer slot 2 (loc 3);
    # 6 and 7 -> given up by the pool, both have host copies.
    device_locs = _pool_source([[-1] * 5 + [13] + [-1] * 10])

    out = _run_kernel(
        top_k_tokens=torch.tensor([[5, 2, 6, 7]], dtype=torch.int32, device=DEVICE),
        seq_len=9,
        device_locs=device_locs,
        **state,
    ).cpu()

    assert out[0, 0].item() == 13, "pool lane must return the pool slot"
    assert out[0, 1].item() == 3, "buffer-resident lane must return its slot"
    # The two evicted lanes take distinct buffer slots and their bytes must land.
    miss_slots = {out[0, 2].item(), out[0, 3].item()}
    assert len(miss_slots) == 2, f"evicted lanes must get distinct slots: {miss_slots}"
    resident = state["device_buffer_tokens"].cpu()[0, :HOT_BUFFER_SIZE].tolist()
    for token in (6, 7):
        assert token in resident, f"token {token} should be resident: {resident}"
        loc = state["device_buffer_locs"].cpu()[0, resident.index(token)].item()
        assert torch.equal(
            state["device_buffer"][loc].cpu(), state["host_cache"][token]
        ), f"token {token}'s bytes must be byte-exact from host"
    # Position 2 must still be resident: a pool lane must not have evicted it.
    assert 2 in resident, f"buffer hit was evicted by a pool lane: {resident}"


@_requires_shared_sources
def test_pass_through_masks_a_lane_the_selector_left_unfilled() -> None:
    """Masked top-k lanes must not consume slots or index host locations."""
    state = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [8])
    buffer_before = state["device_buffer"].clone()
    lru_before = state["lru_slots"].clone()
    tokens_before = state["device_buffer_tokens"].clone()
    device_locs = _pool_source([[-1] * 5 + [13] + [-1] * 10])

    out = _run_kernel(
        top_k_tokens=torch.tensor([[5, -1, -1, -1]], dtype=torch.int32, device=DEVICE),
        seq_len=9,
        device_locs=device_locs,
        **state,
    )

    assert torch.equal(out.cpu(), torch.tensor([[13, -1, -1, -1]], dtype=torch.int32))
    assert torch.equal(state["device_buffer"], buffer_before)
    assert torch.equal(state["device_buffer_tokens"], tokens_before)
    assert torch.equal(state["lru_slots"], lru_before)


@_requires_shared_sources
@pytest.mark.parametrize("pass_host_cache", [False, True])
def test_late_bound_host_binding_matches_the_direct_tensor(
    pass_host_cache: bool,
) -> None:
    """A late-bound host address must work with an absent host tensor."""
    direct = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [8])
    late = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [8])
    top_k = torch.tensor([[4, 5]], dtype=torch.int32, device=DEVICE)

    out_direct = _run_kernel(top_k_tokens=top_k.clone(), seq_len=9, **direct)
    # The holder is filled before the launch here; in production it is filled once
    # the host pool exists, after the graph that reads it was captured.
    host_binding = torch.tensor(
        [late["host_cache"].data_ptr(), ITEM_SIZE_BYTES],
        dtype=torch.int64,
        device=DEVICE,
    )
    # HiCache has no host tensor to pass until after graph capture.
    late_args = {**late, "host_cache": late["host_cache"] if pass_host_cache else None}
    out_late = _run_kernel(
        top_k_tokens=top_k.clone(), seq_len=9, host_binding=host_binding, **late_args
    )

    assert torch.equal(out_direct.cpu(), out_late.cpu())
    assert torch.equal(direct["device_buffer"].cpu(), late["device_buffer"].cpu())
    for token in (4, 5):
        resident = late["device_buffer_tokens"].cpu()[0, :HOT_BUFFER_SIZE].tolist()
        loc = late["device_buffer_locs"].cpu()[0, resident.index(token)].item()
        assert torch.equal(
            late["device_buffer"][loc].cpu(), late["host_cache"][token]
        ), f"token {token} must be byte-exact through the late-bound base"


@_requires_shared_sources
def test_late_bound_host_binding_honours_a_wider_row_stride() -> None:
    """Interleaved host rows must use the supplied byte stride."""
    state = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [8])
    layers = 3
    # [token, layer, cell]: layer 0's rows are `layers` cells apart. Every layer
    # gets distinct bytes, so reading the wrong stride cannot coincide.
    interleaved = torch.empty(
        (HOST_CACHE_SIZE, layers, KV_DIM), dtype=DTYPE, device="cpu", pin_memory=True
    )
    interleaved.copy_(
        torch.arange(interleaved.numel(), dtype=DTYPE).view_as(interleaved)
    )
    state["host_cache"] = interleaved
    host_binding = torch.tensor(
        [interleaved.data_ptr(), layers * ITEM_SIZE_BYTES],
        dtype=torch.int64,
        device=DEVICE,
    )

    out = _run_kernel(
        top_k_tokens=torch.tensor([[4, 5]], dtype=torch.int32, device=DEVICE),
        seq_len=9,
        host_binding=host_binding,
        **state,
    )

    resident = state["device_buffer_tokens"].cpu()[0, :HOT_BUFFER_SIZE].tolist()
    for token in (4, 5):
        loc = state["device_buffer_locs"].cpu()[0, resident.index(token)].item()
        assert torch.equal(
            state["device_buffer"][loc].cpu(), interleaved[token, 0:1]
        ), f"token {token} must read layer 0's row, not a stride-1 blend"
    assert (out.cpu() >= 0).all()


@_requires_shared_sources
# 656 B (GLM-5.2 FP8 MLA) at 960 threads; 1152 B spans two 1 KiB chunks at 256 threads;
# 24 B, one 16 B pair plus the 8 B remainder.
@pytest.mark.parametrize("kv_dim,block_size", [(164, 960), (288, 256), (6, 256)])
def test_many_misses_copy_byte_exact_through_a_strided_host(
    kv_dim: int, block_size: int
) -> None:
    """Each miss must land byte-exactly, and nowhere else.

    40 misses give some warps more than one;
    rows come through a page_first host stride and permuted host and device maps.
    """
    # Four layers keep host rows 16 B aligned (CUDA needs it); so do even device rows.
    hot, layers, seq_len = 64, 4, 300
    item_size_bytes = kv_dim * torch.empty((), dtype=DTYPE).element_size()
    gen = torch.Generator().manual_seed(0)
    host = torch.empty(
        (seq_len, layers, kv_dim), dtype=DTYPE, device="cpu", pin_memory=True
    )
    host.copy_(torch.arange(host.numel(), dtype=DTYPE).view_as(host))
    # Every per-request table has a decoy row 0; the request uses row 1.
    host_locs = torch.stack(
        [torch.randperm(seq_len, generator=gen), torch.randperm(seq_len, generator=gen)]
    )
    # Row 1 maps slots to permuted even rows;
    # the decoy's odd rows stay -1 as canaries.
    even_rows = 2 * torch.randperm(hot + 1, generator=gen)
    device_buffer_locs = torch.stack([even_rows + 1, even_rows]).to(torch.int32)
    device_buffer = torch.full(
        (2 * (hot + 1), 1, kv_dim), -1, dtype=DTYPE, device=DEVICE
    )
    for slot in range(hot):  # slot s holds token s
        device_buffer[device_buffer_locs[1, slot], 0].copy_(
            host[host_locs[1, slot], 0].to(DEVICE)
        )
    device_buffer_tokens = torch.cat(
        [torch.arange(hot, dtype=torch.int32), torch.tensor([-1], dtype=torch.int32)]
    ).repeat(2, 1)
    before = device_buffer.clone()
    hits, misses = list(range(10)), list(range(100, 140))
    top_k = torch.tensor([hits + misses], dtype=torch.int32, device=DEVICE)
    out = torch.full_like(top_k, -1)

    load_cache_to_device_buffer_mla(
        top_k_tokens=top_k,
        device_buffer_tokens=device_buffer_tokens.to(DEVICE),
        host_cache_locs=host_locs.to(DEVICE),
        device_buffer_locs=device_buffer_locs.to(DEVICE),
        host_cache=None,
        device_buffer=device_buffer,
        top_k_device_locs=out,
        req_pool_indices=torch.tensor([1], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEVICE),
        lru_slots=torch.arange(hot, dtype=torch.int16, device=DEVICE).repeat(2, 1),
        item_size_bytes=item_size_bytes,
        num_top_k=top_k.shape[1],
        hot_buffer_size=hot,
        page_size=1,
        block_size=block_size,
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        # All -1, so nothing is pool-resident;
        # the table still selects the kernel variant the HiCache backend runs.
        device_locs=torch.full((2, seq_len), -1, dtype=torch.int32, device=DEVICE),
        host_binding=torch.tensor(
            [host.data_ptr(), layers * item_size_bytes],
            dtype=torch.int64,
            device=DEVICE,
        ),
    )
    get_device_module().synchronize()

    locs = out.cpu()[0].tolist()
    assert min(locs) >= 0, locs
    assert len(set(locs)) == len(locs), locs
    for token, loc in zip(hits + misses, locs):
        assert torch.equal(device_buffer[loc, 0].cpu(), host[host_locs[1, token], 0]), (
            f"token {token} at loc {loc} is not byte-exact"
        )
    untouched = [row for row in range(device_buffer.shape[0]) if row not in set(locs)]
    assert torch.equal(device_buffer[untouched].cpu(), before[untouched].cpu()), (
        "a copy wrote outside its destination row"
    )


@_requires_shared_sources
def test_graph_replay_reads_updated_host_binding() -> None:
    """A captured swap-in must read the current host address on every replay."""
    state = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [8])
    initial_tokens = state["device_buffer_tokens"].clone()
    initial_lru = state["lru_slots"].clone()
    replacement = _host_cache()
    replacement.add_(1000)
    binding = torch.tensor(
        [state["host_cache"].data_ptr(), ITEM_SIZE_BYTES],
        dtype=torch.int64,
        device=DEVICE,
    )
    top_k = torch.tensor([[4, 5]], dtype=torch.int32, device=DEVICE)
    output = torch.empty_like(top_k)
    req_indices = torch.tensor([0], dtype=torch.int64, device=DEVICE)
    seq_lens = torch.tensor([9], dtype=torch.int32, device=DEVICE)
    num_reqs = torch.tensor([1], dtype=torch.int32, device=DEVICE)

    def run():
        state["device_buffer_tokens"].copy_(initial_tokens)
        state["lru_slots"].copy_(initial_lru)
        load_cache_to_device_buffer_mla(
            top_k_tokens=top_k,
            device_buffer_tokens=state["device_buffer_tokens"],
            host_cache_locs=state["host_cache_locs"],
            device_buffer_locs=state["device_buffer_locs"],
            host_cache=None,
            device_buffer=state["device_buffer"],
            top_k_device_locs=output,
            req_pool_indices=req_indices,
            seq_lens=seq_lens,
            lru_slots=state["lru_slots"],
            item_size_bytes=ITEM_SIZE_BYTES,
            num_top_k=2,
            hot_buffer_size=HOT_BUFFER_SIZE,
            block_size=256,
            num_real_reqs=num_reqs,
            host_binding=binding,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    binding.copy_(
        torch.tensor(
            [replacement.data_ptr(), ITEM_SIZE_BYTES],
            dtype=torch.int64,
            device=DEVICE,
        )
    )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        state["device_buffer"][output[0].long()].cpu(), replacement[[4, 5]]
    )


@_requires_shared_sources
def test_pass_through_skips_the_short_sequence_fast_path() -> None:
    """Pool-backed short sequences must follow the explicit slot mapping."""
    state = _make_state([[9, 7, 3, 5, 11]], [[0, 1, 2, 3, -1]], [2])
    # seq_len 3 <= HOT_BUFFER_SIZE would take the fast path and return
    # device_buffer_locs[0..2] = [9, 7, 3]; the pool says otherwise.
    device_locs = _pool_source([[14, 15, 12] + [-1] * 13])

    out = _run_kernel(
        top_k_tokens=torch.tensor([[0, 1, 2]], dtype=torch.int32, device=DEVICE),
        seq_len=3,
        device_locs=device_locs,
        **state,
    )

    assert torch.equal(out.cpu(), torch.tensor([[14, 15, 12]], dtype=torch.int32))


def test_load_cache_to_device_buffer_batched_with_padding() -> None:
    state = _make_state(
        [
            [9, 7, 3, 5, 11],
            [12, 10, 8, 6, 14],
            [15, 4, 2, 1, 13],
        ],
        [
            [1, 4, 2, 5, -1],
            [0, 1, 2, 3, -1],
            [9, 8, 7, 6, -1],
        ],
        [7, 4, 5],
    )
    padded_tokens_before = state["device_buffer_tokens"][2].clone()
    padded_lru_before = state["lru_slots"][2].clone()

    # req 0: long path
    #   cached tokens/locs : 1@9, 4@7, 2@3, 5@5, newest 7@11
    #   query [4, 6, 7]    : hit loc 7, miss into slot0/loc 9, newest loc 11
    #   LRU update         : remaining evictables [2, 3], then miss [0], then hit [1]
    #                      : [0, 1, 2, 3] -> [2, 3, 0, 1]
    #
    # req 1: fast path
    #   seq_len = 3 <= HOT_BUFFER_SIZE, so [2, 1, 0] maps directly to locs [8, 10, 12]
    #
    # req 2: padded block
    #   num_real_reqs = 2 means this row must be ignored entirely.
    out = _run_kernel(
        top_k_tokens=torch.tensor(
            [[4, 6, 7], [2, 1, 0], [9, 8, 7]], dtype=torch.int32, device=DEVICE
        ),
        seq_lens=torch.tensor([8, 3, 8], dtype=torch.int32, device=DEVICE),
        num_real_reqs=2,
        output_fill_value=123456,
        **state,
    )

    assert torch.equal(
        out.cpu(),
        torch.tensor([[7, 9, 11], [8, 10, 12], [-1, -1, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        state["device_buffer_tokens"][:2].cpu(),
        torch.tensor([[6, 4, 2, 5, -1], [0, 1, 2, 3, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        state["lru_slots"][:2].cpu(),
        torch.tensor([[2, 3, 0, 1], [0, 1, 2, 3]], dtype=torch.int16),
    )
    assert torch.equal(
        state["device_buffer_tokens"][2].cpu(), padded_tokens_before.cpu()
    )
    assert torch.equal(state["lru_slots"][2].cpu(), padded_lru_before.cpu())
    assert torch.equal(state["device_buffer"][9].cpu(), state["host_cache"][6])


def test_load_cache_to_device_buffer_dsv4_mla_miss_copy_layout() -> None:
    # Both the host cache and the device buffer use the page-padded C4 layout,
    # matching DeepSeekV4PagedHostPool, the backup/write path, and the swap-in
    # kernel on both CUDA and ROCm. The miss copy must read the host source with
    # paged addressing (get_pointer_paged), not a linear per-item stride.
    num_pages = (HOST_CACHE_SIZE + DSV4_PAGE_SIZE - 1) // DSV4_PAGE_SIZE

    state = _long_case()
    host_cache = torch.zeros(
        (num_pages, DSV4_PAGE_BYTES),
        dtype=torch.uint8,
        device="cpu",
        pin_memory=True,
    )
    for token in range(HOST_CACHE_SIZE):
        _write_dsv4_token(host_cache, token, seed=token + 1)

    device_buffer = torch.full(
        (num_pages, DSV4_PAGE_BYTES),
        0xFF,
        dtype=torch.uint8,
        device=DEVICE,
    )
    out = torch.full((1, 1), -1, dtype=torch.int32, device=DEVICE)

    # Token 6 is a miss in _long_case(), so it should be copied into evict slot 0,
    # whose physical device loc is 9.
    load_cache_to_device_buffer_dsv4_mla(
        top_k_tokens=torch.tensor([[6]], dtype=torch.int32, device=DEVICE),
        device_buffer_tokens=state["device_buffer_tokens"],
        host_cache_locs=state["host_cache_locs"],
        device_buffer_locs=state["device_buffer_locs"],
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=out,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([8], dtype=torch.int32, device=DEVICE),
        lru_slots=state["lru_slots"],
        item_size_bytes=DSV4_ITEM_BYTES,
        num_top_k=1,
        hot_buffer_size=HOT_BUFFER_SIZE,
        page_size=DSV4_PAGE_SIZE,
        block_size=256,
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
    )
    get_device_module().synchronize()

    assert torch.equal(out.cpu(), torch.tensor([[9]], dtype=torch.int32))

    # host_cache_locs[token=6] == 6 in _long_case(); evict slot 0 -> device loc 9.
    assert torch.equal(
        _read_dsv4_token(device_buffer, 9).cpu(),
        _read_dsv4_token(host_cache, 6),
    )


@pytest.mark.skipif(
    not is_hip(), reason="Covers the ROCm wavefront64 fused DSv4 token copy."
)
def test_load_cache_to_device_buffer_dsv4_fused_copy_multi_miss() -> None:
    """Several DSv4 misses in one launch must each land byte-exact.

    The fused copy walks the 576B value and the 8B scale as one 73-word space,
    so the seam between them falls on a lane index rather than a call boundary.
    Vary both the source and the destination page offset, including tokens on
    the second page, so the seam is not always at the same address.
    """
    hot_buffer_size = 4
    num_pages = 2
    # seq_len stays above the queried tokens so none of them is the newest
    # token, which the kernel places without a host copy.
    seq_len = 16
    host_locs = list(range(seq_len))
    miss_tokens = [4, 5, 6, 7]
    # Source offsets: mid-page, last slot of page 0, first slot of page 1,
    # last slot of page 1.
    for token, loc in zip(miss_tokens, [10, 63, 64, 127]):
        host_locs[token] = loc
    # Destination offsets: first, second, last of page 0, then page 1.
    device_locs = [0, 1, 63, 64, 65]

    host_cache = torch.zeros(
        (num_pages, DSV4_PAGE_BYTES), dtype=torch.uint8, device="cpu", pin_memory=True
    )
    for loc in host_locs:
        _write_dsv4_token(host_cache, loc, seed=loc + 1)

    device_buffer = torch.full(
        (num_pages, DSV4_PAGE_BYTES), 0xFF, dtype=torch.uint8, device=DEVICE
    )

    top_k_tokens = torch.tensor([miss_tokens], dtype=torch.int32, device=DEVICE)
    out = torch.full_like(top_k_tokens, -1)

    load_cache_to_device_buffer_dsv4_mla(
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=torch.tensor(
            [[0, 1, 2, 3, -1]], dtype=torch.int32, device=DEVICE
        ),
        host_cache_locs=torch.tensor([host_locs], dtype=torch.int64, device=DEVICE),
        device_buffer_locs=torch.tensor(
            [device_locs], dtype=torch.int32, device=DEVICE
        ),
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=out,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEVICE),
        lru_slots=torch.arange(hot_buffer_size, dtype=torch.int16, device=DEVICE).view(
            1, -1
        ),
        item_size_bytes=DSV4_ITEM_BYTES,
        num_top_k=len(miss_tokens),
        hot_buffer_size=hot_buffer_size,
        page_size=DSV4_PAGE_SIZE,
        block_size=256,
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
    )
    get_device_module().synchronize()

    # Which slot each miss evicts is up to the LRU, so take the destinations
    # from the kernel; only require that they are distinct and in range.
    landed = out.cpu().tolist()[0]
    assert len(set(landed)) == len(landed)
    assert set(landed).issubset(device_locs)

    device_cpu = device_buffer.cpu()
    for token, dst_loc in zip(miss_tokens, landed):
        assert torch.equal(
            _read_dsv4_token(device_cpu, dst_loc),
            _read_dsv4_token(host_cache, host_locs[token]),
        ), f"token {token} -> device loc {dst_loc}"

    # Slots the kernel never wrote must keep their fill, so an over-copy that
    # ran past the value or the scale would be caught.
    for loc in set(device_locs) - set(landed):
        assert torch.all(_read_dsv4_token(device_cpu, loc) == 0xFF)


@pytest.mark.skipif(
    not is_hip(), reason="Covers a ROCm wavefront64 LRU writeback regression."
)
def test_load_cache_to_device_buffer_rocm_large_lru_writeback() -> None:
    top_k = 2048
    hot_buffer_size = 4096
    seq_len = 7299
    kv_dim = 4
    item_size_bytes = kv_dim * torch.empty((), dtype=DTYPE).element_size()

    top_k_tokens = torch.cat(
        [
            torch.arange(1000, 2000, dtype=torch.int32),
            torch.arange(5000, 6048, dtype=torch.int32),
        ]
    ).view(1, -1)
    device_buffer_tokens = torch.arange(hot_buffer_size, dtype=torch.int32).view(1, -1)
    device_buffer_locs = torch.arange(hot_buffer_size + 1, dtype=torch.int32).view(
        1, -1
    )
    lru_slots = torch.arange(hot_buffer_size, dtype=torch.int16).view(1, -1)
    host_cache_locs = torch.arange(seq_len, dtype=torch.int64).view(1, -1)

    top_k_tokens = top_k_tokens.to(DEVICE)
    device_buffer_tokens = device_buffer_tokens.to(DEVICE)
    device_buffer_locs = device_buffer_locs.to(DEVICE)
    lru_slots = lru_slots.to(DEVICE)
    host_cache_locs = host_cache_locs.to(DEVICE)

    host_cache = torch.empty((seq_len, 1, kv_dim), dtype=DTYPE, pin_memory=True)
    host_cache.zero_()
    device_buffer = torch.empty(
        (hot_buffer_size + 1, 1, kv_dim), dtype=DTYPE, device=DEVICE
    )
    out = torch.full_like(top_k_tokens, -1)

    load_cache_to_device_buffer_mla(
        top_k_tokens=top_k_tokens,
        device_buffer_tokens=device_buffer_tokens,
        host_cache_locs=host_cache_locs,
        device_buffer_locs=device_buffer_locs,
        host_cache=host_cache,
        device_buffer=device_buffer,
        top_k_device_locs=out,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEVICE),
        lru_slots=lru_slots,
        item_size_bytes=item_size_bytes,
        num_top_k=top_k,
        hot_buffer_size=hot_buffer_size,
        page_size=1,
        block_size=1024,
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
    )
    get_device_module().synchronize()

    expected_lru = torch.cat(
        [
            torch.arange(2048, 4096, dtype=torch.int16),
            torch.arange(0, 1000, dtype=torch.int16),
            torch.arange(2000, 2048, dtype=torch.int16),
            torch.arange(1000, 2000, dtype=torch.int16),
        ]
    )
    assert torch.equal(lru_slots.cpu().view(-1), expected_lru)


@pytest.mark.skipif(is_xpu(), reason="KPool tail columns use the JIT kernel.")
@pytest.mark.parametrize("block_size", [256, 960, 1024])
@pytest.mark.parametrize("seq_len", [3, 2049, 8192, 8195])
def test_kpool_tail_columns_and_chunked_scan(block_size, seq_len):
    hot_size, history_k, kpool = 4096, 2048, 4
    top_k = history_k + kpool - 1
    host_size = max(hot_size, seq_len)
    # Raw FP8 rows are copied byte-for-byte, without interpreting their values.
    item_bytes = 512
    host = torch.empty((host_size, 1, item_bytes), dtype=torch.uint8, pin_memory=True)
    host.copy_(
        torch.arange(host.numel() // 4, dtype=torch.int32)
        .view(torch.uint8)
        .view_as(host)
    )
    device = torch.zeros(
        (hot_size + 1, 1, item_bytes), dtype=torch.uint8, device=DEVICE
    )
    device[:hot_size].copy_(host[:hot_size])
    device[hot_size].copy_(host[seq_len - 1])
    locs = torch.arange(hot_size + 1, dtype=torch.int32, device=DEVICE)[None, :]
    tokens = locs.clone()
    lru = torch.arange(hot_size, dtype=torch.int16, device=DEVICE)[None, :]
    selected = torch.full((1, top_k), -1, dtype=torch.int32, device=DEVICE)
    # KPool appends the incomplete pool immediately after the selected history.
    tail = seq_len % kpool
    history = min(seq_len - tail, history_k)
    start = 3072 if seq_len > hot_size else 0  # Mix hits and misses on long rows.
    selected[0, :history] = torch.arange(start, start + history, device=DEVICE)
    selected[0, history : history + tail] = torch.arange(
        seq_len - tail, seq_len, device=DEVICE
    )
    if seq_len == 3:
        # Even an in-range stale index in the last column must stay masked.
        selected[0, -1] = 1
    out = torch.full_like(selected, 123)
    kwargs = dict(
        top_k_tokens=selected,
        device_buffer_tokens=tokens,
        host_cache_locs=torch.arange(host_size, dtype=torch.int64, device=DEVICE)[
            None, :
        ],
        device_buffer_locs=locs,
        host_cache=host,
        device_buffer=device,
        top_k_device_locs=out,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEVICE),
        lru_slots=lru,
        item_size_bytes=item_bytes,
        num_top_k=top_k,
        hot_buffer_size=hot_size,
        page_size=1,
        block_size=block_size,
    )
    valid = torch.arange(top_k, device=DEVICE) < history + tail
    for _ in range(2):
        load_cache_to_device_buffer_mla(**kwargs)
        get_device_module().synchronize()
        assert torch.all(out[0, ~valid] == -1)
        assert torch.all((out[0, valid] >= 0) & (out[0, valid] <= hot_size))
        torch.testing.assert_close(
            device[out[0, valid].long()].cpu(),
            host[selected[0, valid].long().cpu()],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            lru[0].sort().values,
            torch.arange(hot_size, dtype=torch.int16, device=DEVICE),
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
