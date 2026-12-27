"""How does the trtllm sparse-MLA kernel address its KV cache?

The unified memory arena (`--enable-unified-memory`) stores one entry per token
holding every layer's row, so a layer's KV view is strided by the entry rather
than contiguous. ``view(-1, page_size, dim)`` succeeds on such a view, so a
backend that hands it to a kernel making different assumptions gets silent
corruption instead of an error. This measures which assumptions the kernel
makes, by feeding it caches that hold the SAME values in different layouts.

Two questions, two answers:

* **Does it read the tensor's row stride?** No. Its sparse-MLA TMA descriptor is
  built over the pool as a flat ``(INT_MAX, head_dim)`` tensor with a row stride
  hard-coded to ``head_dim``
  (`flashinfer/data/include/flashinfer/trtllm/fmha/kernelParams.h`, the
  ``isSparseMla()`` branch), so a per-layer strided view reads as if packed.
* **Does it address the pool by row from the base pointer?** Yes. That same
  descriptor makes a sparse index a row id in units of ``head_dim``, so an
  entry-major arena needs no relayout: scale the slot id by the entry's rows
  and offset the base pointer to the layer's row.

The second answer is what `sglang.srt.layers.attention.dsa.sparse_rows` builds
on, and what admits trtllm to the page-major KV layout.

Run on one CUDA device:
    python test/manual/kernels/attention/check_trtllm_sparse_mla_rows.py
"""

import flashinfer.decode
import torch

KV_CACHE_DIM, NUM_HEADS = 576, 64
KV_LORA_RANK, QK_ROPE_HEAD_DIM, QK_NOPE_HEAD_DIM = 512, 64, 128
ROWS, TOP_K, PAGE_SIZE, SLOTS = 4, 128, 64, 1024
# The GLM LoopLM `full` sub-pool's entry: 78 full-length slots plus the MTP
# draft's fused latent row. Any entry of a whole number of rows would do.
ENTRY_ROWS = 79
# A layer that is neither the first nor the last row of the entry.
LAYER_ROW = 3


def _paged(flat_rows: torch.Tensor) -> torch.Tensor:
    """``[num_rows, dim]`` as the kernel's ``[pages, 1, page_size, dim]``."""
    pages = flat_rows.shape[0] // PAGE_SIZE
    return (
        flat_rows[: pages * PAGE_SIZE].view(pages, PAGE_SIZE, KV_CACHE_DIM).unsqueeze(1)
    )


def _strided_per_layer(band: torch.Tensor) -> torch.Tensor:
    """Layer ``LAYER_ROW``'s rows of ``band`` as the arena hands them out: a
    view whose slot stride is the whole entry."""
    return torch.as_strided(
        band,
        size=(band.shape[0], 1, KV_CACHE_DIM),
        stride=(ENTRY_ROWS * KV_CACHE_DIM, KV_CACHE_DIM, 1),
        storage_offset=LAYER_ROW * KV_CACHE_DIM,
    )


def _run(query, kv_cache, indices, seq_lens, workspace):
    return flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=workspace,
        qk_nope_head_dim=QK_NOPE_HEAD_DIM,
        kv_lora_rank=KV_LORA_RANK,
        qk_rope_head_dim=QK_ROPE_HEAD_DIM,
        block_tables=indices.unsqueeze(1),
        seq_lens=seq_lens,
        max_seq_len=TOP_K,
        sparse_mla_top_k=TOP_K,
        bmm1_scale=0.1,
        backend="trtllm-gen",
    )


def measure(dtype: torch.dtype) -> None:
    device = "cuda"
    torch.manual_seed(0)
    band = torch.randn(SLOTS, ENTRY_ROWS, KV_CACHE_DIM, device=device).to(dtype)
    # The control: layer LAYER_ROW's rows, packed, addressed by slot id.
    packed = band[:, LAYER_ROW, :].contiguous()
    query = torch.randn(ROWS, 1, NUM_HEADS, KV_CACHE_DIM, device=device).to(dtype)
    slots = torch.randint(0, SLOTS, (ROWS, TOP_K), dtype=torch.int32, device=device)
    seq_lens = torch.full((ROWS,), TOP_K, dtype=torch.int32, device=device)
    workspace = torch.zeros(256 << 20, dtype=torch.uint8, device=device)

    strided = _strided_per_layer(band)
    assert torch.equal(strided.reshape(SLOTS, KV_CACHE_DIM), packed), (
        "the strided view and the packed cache must hold equal values"
    )

    control = _run(query, _paged(packed), slots, seq_lens, workspace)
    # 1. The arena's per-layer view, handed over as the static pool's would be.
    from_strided = _run(
        query, _paged(strided.reshape(-1, KV_CACHE_DIM)), slots, seq_lens, workspace
    )
    # 2. The whole band, addressed by row id from the layer's first row.
    row_ids = (slots.long() * ENTRY_ROWS + LAYER_ROW).to(torch.int32)
    from_rows = _run(
        query, _paged(band.view(-1, KV_CACHE_DIM)), row_ids, seq_lens, workspace
    )

    def diff(other):
        return (control.float() - other.float()).abs().max().item()

    print(f"--- {dtype}, entry {ENTRY_ROWS} rows, layer row {LAYER_ROW}")
    print(
        f"reads the tensor row stride: {torch.equal(control, from_strided)} "
        f"(max abs diff {diff(from_strided)})"
    )
    print(
        f"reads by row id from the base: {torch.equal(control, from_rows)} "
        f"(max abs diff {diff(from_rows)})"
    )


def main() -> None:
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        measure(dtype)


if __name__ == "__main__":
    main()
