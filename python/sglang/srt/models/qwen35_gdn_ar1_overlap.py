"""Split GDN output production and its BF16 tensor-parallel reduction."""

import torch

from sglang.srt.layers.attention.linear.gdn_prefill_graph import GDNPrefillGraphMetadata
from sglang.srt.layers.layer_boundary.layout import SumGroup

ROWS = 8192
HIDDEN_SIZE = 2048
PARTITION_ROWS = (2048, 4096)


def supports_output_projection(projection):
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import (
        flashinfer_gemm_w8a8_block_fp8_linear_with_fallback,
        get_fp8_gemm_runner_backend,
    )

    method = getattr(projection, "quant_method", None)
    # Native CUTLASS Stream-K depends on the row count and can change rounding.
    # The opt-in FlashInfer CUTLASS path preserves the qualified projection.
    return (
        type(method) is Fp8LinearMethod
        and type(method.quant_config) is Fp8Config
        and method.weight_block_size == [128, 128]
        and method.quant_config.scale_fmt is None
        and not method.use_marlin
        and not method.use_mxfp8
        and not method.block_fp8_as_mxfp8
        and method.w8a8_block_fp8_linear
        is flashinfer_gemm_w8a8_block_fp8_linear_with_fallback
        and get_fp8_gemm_runner_backend().is_flashinfer_cutlass()
    )


def capture_partition(layers, batch, group, whole, backend, *, requested_rows=None):
    """Check GDN geometry, its residual boundary and the native reduction route."""
    if requested_rows is not None and (
        type(requested_rows) is not int or requested_rows not in PARTITION_ROWS
    ):
        return None
    if len(layers) != 30 or any(
        layer.linear_attn.attn_tp_size != group.world_size
        or layer.linear_attn.num_v_heads != 32
        or layer.linear_attn.num_k_heads != 16
        or layer.linear_attn.head_k_dim != 128
        or layer.linear_attn.head_v_dim != 128
        or layer.linear_attn.out_proj.tp_group is not group
        or layer.linear_attn.out_proj.reduce_results
        or layer.linear_attn.out_proj.bias is not None
        or not supports_output_projection(layer.linear_attn.out_proj)
        or not layer.attn_boundary.can_finish_completed_attention_sum(
            batch, group=SumGroup.ATTN_TP
        )
        for layer in layers
    ):
        return None
    if requested_rows is not None:
        # Calibration probes an exact shape. Changing the partition would
        # attribute the result to a plan that the server did not execute.
        candidates = (requested_rows,)
    else:
        candidates = (4096,) if backend == "pynccl" else PARTITION_ROWS
    route = None if backend == "pynccl" else backend
    return next(
        (
            rows
            for rows in candidates
            if group._resolve_outplace_all_reduce_method(whole[:rows]) == route
        ),
        None,
    )


class GDNPrefillAR1:
    """Own the private FP32 recurrence metadata and BF16 SUM events."""

    sum_group = SumGroup.ATTN_TP

    def __init__(self, models, group, device, comm, rows):
        self.models = {model.layer_id: model for model in models}
        self.group = group
        self.comm = comm
        self.piece_tokens = rows
        self.piece_meta = GDNPrefillGraphMetadata.allocate(
            num_tokens=rows,
            max_seqs_cap=1,
            track=False,
            cache_index_dtype=torch.int32,
            device=device,
        )
        self.piece_meta.fill(
            extend_seq_lens=[rows],
            cache_indices=torch.zeros(1, dtype=torch.int32, device=device),
            extend_prefix_lens=torch.zeros(1, dtype=torch.int32, device=device),
            track_rows=None,
        )
        self.events = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in range(ROWS // rows)
        ]
        self.owners = None
        self.captured_layers = set()

    def validate_capture(self):
        if self.captured_layers != set(self.models):
            raise RuntimeError("Qwen3.5 AR1 graph did not capture every GDN layer")

    def run(self, model, backend, mixed_qkv, a, b, z_3d):
        heads = model.num_v_heads // model.attn_tp_size
        meta = backend.prefill_graph_metadata
        if (
            self.models.get(model.layer_id) is not model
            or model.out_proj.tp_group is not self.group
            or model.out_proj.reduce_results
            or type(backend).__name__ != "GDNAttnBackend"
            or meta is None
            or meta.track
            or meta.num_tokens != ROWS
            or mixed_qkv.shape
            != (ROWS, model.attn.q_dim + model.attn.k_dim + model.attn.v_dim)
            or mixed_qkv.dtype != torch.bfloat16
            or z_3d.shape != (ROWS, heads, 128)
            or z_3d.dtype != torch.bfloat16
            or z_3d.device != mixed_qkv.device
            or z_3d.stride() != (3 * heads * 128, 128, 1)
        ):
            raise RuntimeError("GDN core projection/layout/group contract changed")
        query, key, v, g, beta, states, prepared_meta = (
            backend.prepare_prefill_graph_inputs(
                layer=model.attn, mixed_qkv=mixed_qkv, a=a, b=b
            )
        )
        if (
            prepared_meta is not meta
            or states.dtype != torch.float32
            or states.shape[1:] != (heads, 128, 128)
            or not states.is_contiguous()
            or any(
                t.shape[0] != 1 or t.shape[1] != ROWS for t in (query, key, v, g, beta)
            )
        ):
            raise RuntimeError(
                "GDN core requires native fresh whole prepared tensors/FP32 state"
            )
        compute = torch.cuda.current_stream(v.device)
        # The selected slot remains a dynamic GPU value on replay. Recurrence
        # advances only this private FP32 row, never the BF16 h snapshots.
        indices = meta.cache_indices[:1].to(dtype=torch.int64)
        carry = torch.index_select(states, 0, indices)
        piece = self.piece_meta
        n = self.piece_tokens
        reduced, keep = (
            [],
            [mixed_qkv, z_3d, query, key, v, g, beta, states, indices, carry],
        )
        for number, lo in enumerate(range(0, ROWS, n)):
            core = backend.kernel_dispatcher.extend(
                q=query[:, lo : lo + n],
                k=key[:, lo : lo + n],
                v=v[:, lo : lo + n],
                g=g[:, lo : lo + n],
                beta=beta[:, lo : lo + n],
                ssm_states=carry,
                cache_indices=piece.cache_indices,
                query_start_loc=piece.cu_seqlens,
                chunk_indices=piece.chunk_indices,
                chunk_offsets=piece.chunk_offsets,
                inplace_update=True,
            )[0]
            if (
                core.shape != (1, n, heads, 128)
                or core.dtype != torch.bfloat16
                or not core.is_contiguous()
            ):
                raise RuntimeError("GDN private core returned an incompatible output")
            normed = model.norm(core.reshape(-1, 128), z_3d[lo : lo + n])
            partial, _ = model.out_proj(normed.reshape(n, heads * 128))
            if (
                partial.dtype != torch.bfloat16
                or partial.shape != (n, HIDDEN_SIZE)
                or not partial.is_contiguous()
            ):
                raise RuntimeError("GDN core requires native contiguous BF16 partials")
            ready, done = self.events[number]
            ready.record(compute)
            with torch.cuda.stream(self.comm):
                self.comm.wait_event(ready)
                partial.record_stream(self.comm)
                value = self.group.all_reduce(partial)
                done.record(self.comm)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != partial.shape
                or value.dtype != partial.dtype
                or value.device != partial.device
            ):
                raise RuntimeError("GDN core SUM returned an incompatible Tensor")
            value.record_stream(compute)
            reduced.append(value)
            keep.extend((core, normed, partial, value))
        for _, done in self.events:
            compute.wait_event(done)
        output = torch.cat(reduced, dim=0)
        states.index_copy_(0, indices, carry)
        # Update the live state once after all output SUM joins. Later
        # layers use the same ordered compute stream; record_stream covers
        # cross-stream partials, and graph-pool liveness owns older temporaries.
        self.owners = (keep, reduced, output)
        if torch.cuda.is_current_stream_capturing():
            self.captured_layers.add(model.layer_id)
        return output
