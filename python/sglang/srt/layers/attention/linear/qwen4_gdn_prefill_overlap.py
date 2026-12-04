"""Token-ordered Triton GDN recurrence and output TP overlap."""

import torch

from sglang.srt.layers.attention.linear.gdn_prefill_graph import GDNPrefillGraphMetadata
from sglang.srt.model_executor.runner.qwen4_prefill_overlap import (
    HIDDEN_SIZE,
    ROWS,
)


class Qwen4GDNPrefillOverlap:
    def __init__(self, device, cache_index_dtype, chunk_rows):
        self.piece = GDNPrefillGraphMetadata.allocate(
            num_tokens=chunk_rows,
            max_seqs_cap=1,
            track=False,
            cache_index_dtype=cache_index_dtype,
            device=device,
        )
        zero = self.piece.cache_indices.new_zeros(1)
        self.piece.fill(
            extend_seq_lens=[chunk_rows],
            cache_indices=zero,
            extend_prefix_lens=zero,
            track_rows=None,
        )

    def run(self, model, backend, mixed_qkv, a, b, z, overlap):
        meta = backend.prefill_graph_metadata
        if meta is None or meta.track or meta.num_tokens != ROWS:
            raise RuntimeError(
                "Qwen4 recurrent overlap requires cold 8192-token metadata"
            )
        q, k, v, g, beta, states, _ = backend.prepare_prefill_graph_inputs(
            layer=model.attn, mixed_qkv=mixed_qkv, a=a, b=b
        )
        heads = v.shape[2]
        if (
            any(t.shape[:2] != (1, ROWS) for t in (q, k, v, g, beta))
            or v.shape[3] != 128
            or states.dtype != torch.float32
            or states.shape[1:] != (heads, 128, 128)
            or not states.is_contiguous()
            or z.shape != (ROWS, heads, 128)
            or z.dtype != torch.bfloat16
            or z.stride() != (mixed_qkv.shape[1] + heads * 128, 128, 1)
        ):
            raise RuntimeError("Qwen4 recurrent overlap input or state layout changed")

        # The cache slot varies on replay. Keep a private FP32 carry across
        # all chunks and only publish the final state to the real slot.
        indices = meta.cache_indices[:1].long()
        carry = states.index_select(0, indices)
        compute = torch.cuda.current_stream(v.device)
        capturing = torch.cuda.is_current_stream_capturing()
        piece = self.piece
        chunk_rows = piece.num_tokens
        reduced = []
        for index, (ready, done) in enumerate(overlap.ar1_events):
            rows = slice(index * chunk_rows, (index + 1) * chunk_rows)
            core, _, _ = backend.kernel_dispatcher.extend(
                q=q[:, rows],
                k=k[:, rows],
                v=v[:, rows],
                g=g[:, rows],
                beta=beta[:, rows],
                ssm_states=carry,
                cache_indices=piece.cache_indices,
                query_start_loc=piece.cu_seqlens,
                chunk_indices=piece.chunk_indices,
                chunk_offsets=piece.chunk_offsets,
                inplace_update=True,
            )
            if core.shape != (1, chunk_rows, heads, 128) or core.dtype != z.dtype:
                raise RuntimeError(
                    "Qwen4 recurrent overlap produced unexpected GDN output"
                )
            normalized = model.norm(core.reshape(-1, 128), z[rows]).reshape(
                chunk_rows, -1
            )
            partial, _ = model.out_proj(normalized)
            if (
                partial.shape != (chunk_rows, HIDDEN_SIZE)
                or partial.dtype != torch.bfloat16
                or not partial.is_contiguous()
            ):
                raise RuntimeError("Qwen4 GDN projection must produce contiguous BF16")
            ready.record(compute)
            with torch.cuda.stream(overlap.comm):
                overlap.comm.wait_event(ready)
                # The graph pool can reuse these allocations because reduced
                # keeps them alive until compute waits for every reduction.
                if not capturing:
                    partial.record_stream(overlap.comm)
                overlap.reduce(partial)
                done.record(overlap.comm)
            reduced.append(partial)

        states.index_copy_(0, indices, carry)
        for _, done in overlap.ar1_events:
            compute.wait_event(done)
        return torch.cat(reduced, dim=0)
