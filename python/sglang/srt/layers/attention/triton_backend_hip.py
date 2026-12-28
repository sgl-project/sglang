"""ROCm glue of triton_backend, bound there under _is_hip as _hip: TritonAttnBackend's
state for the gfx950 M3.1 DSpark draft (its grouped-head verify kernel reads a sliding
window, its target verify reads only the window KV indices, and its KV store skips the
defensive k/v clone when the pool stores them as given), and Inkling2's relative-bias
attention kernels, length-based decode splits and the DSpark draft's block-anchored
windows."""

from __future__ import annotations

import functools
import logging

import torch
import triton

from sglang.kernels.ops.attention.metadata_hip import (
    get_num_kv_splits_by_length_triton,
)
from sglang.srt.configs.inkling2 import INKLING2_ARCHS
from sglang.srt.configs.model_config import is_dspark_draft
from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

_DECODE_SPLIT_MIN_TOKENS = 32
_DECODE_SPLIT_MAX = 128


def _windows_every_layer(hf_config) -> bool:
    from sglang.srt.speculative.dflash_utils import get_dflash_layer_types

    layer_types = get_dflash_layer_types(hf_config)
    return bool(layer_types) and all(t == "sliding_attention" for t in layer_types)


def is_minimax_m31_dspark_draft(hf_config) -> bool:
    """The DSpark draft of an M3.1 target (NVFP4 or Quark MXFP4); the MXFP8 M3 base
    target shares its arch."""
    # is_dspark_draft first, so other models never read the target's method here.
    return (
        is_dspark_draft(hf_config)
        and hf_config.architectures[0] == "DSparkMiniMaxDraftModel"
        and target_model_quantization() in ("minimax_m3_nvfp4", "quark")
    )


def init_m31_draft(backend, hf_config) -> None:
    """The ROCm state of TritonAttnBackend.__init__; reads backend.sliding_window_size."""
    from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd

    m31_draft = is_minimax_m31_dspark_draft(hf_config)
    # The sliding-window path is validated only on the M3.1 draft (window 4095).
    backend.verify_shared_kv_fwd = torch.compiler.disable(
        functools.partial(verify_shared_kv_fwd, allow_sliding_window=m31_draft)
    )
    backend.is_gfx950_m31_draft = is_gfx95_supported() and m31_draft
    # The M3.1 draft windows every layer and reads only window_kv_indices; its
    # target-verify steps skip packing the full-context index stream.
    backend.verify_reads_window_kv_only = (
        backend.is_gfx950_m31_draft
        and backend.sliding_window_size is not None
        and backend.sliding_window_size > 0
        and _windows_every_layer(hf_config)
    )


def stores_kv_as_given(backend, k: torch.Tensor) -> bool:
    """Whether set_kv_buffer stores k and v as given: a plain MHA pool of their
    dtype ignores the layer's scales."""
    pool = backend.token_to_kv_pool
    return (
        type(pool) is MHATokenToKVPool
        and pool.dtype == k.dtype
        and not pool.is_quantized_kv_cache
    )


def init_inkling2_state(backend, model_runner, max_bs) -> None:
    """The ROCm state of TritonAttnBackend.__init__ for Inkling2 and DSpark drafts."""
    backend.anchor_max_bs = max_bs
    # No prefix is longer than the context length (a DSpark draft's equals its target's):
    # the long-KV verify split sizes its partial buffers by it, fixed before graph capture.
    backend.rel_verify_context_len = model_runner.model_config.context_len
    # (indptr, indices) buffers of block-anchored windows, sized on first use, and
    # (forward_batch, forward_metadata, width, (indptr, indices)) of the last fill.
    backend.anchor_window_buffers = None
    backend._anchor_window_fill = None
    backend._zero_extent_biases = {}
    # (forward_metadata, kv_indptr, (window, capturing), splits, bound) of the last fill
    backend._window_splits_fill = None
    backend.window_num_kv_splits_buf = None
    # full-graph prefill buffers, sized at the first (largest) capture
    backend.full_cg_extend_buffers = None
    backend.full_cg_extend_window_out_cache_loc = None
    # ROCm DSpark drafts run their short blocks on the split-KV verify kernel
    backend.is_hip_dspark_draft = (
        model_runner.is_draft_worker and model_runner.spec_algorithm.is_dspark()
    )
    arch = model_runner.model_config.hf_config.architectures[0]
    # Inkling2's relative-bias extend kernels compute their row offsets in 64 bits from an
    # int64 qo_indptr (15-30% slower on MI350X); int32 holds any chunked-prefill batch
    # (row offsets overflow only past ~2.8M tokens at 6 heads x 128).
    backend.int32_qo_indptr = arch.startswith(INKLING2_ARCHS)
    if (
        arch.startswith(INKLING2_ARCHS)
        and not backend.use_mla
        and not backend.enable_deterministic
        and not backend.static_kv_splits
        and backend.split_tile_size is None
    ):
        # KV splits of 32 keys, up to 128 per request (swept on MI350X)
        backend.decode_split_min_tokens = _DECODE_SPLIT_MIN_TOKENS
        backend.max_kv_splits = max(backend.max_kv_splits, _DECODE_SPLIT_MAX)
    # the sub-pool's window is w - 1 keys behind the new token; decode reads all w
    window = getattr(
        getattr(model_runner.model_config.hf_config, "text_config", None),
        "sliding_window_size",
        None,
    )
    if window and arch.startswith(INKLING2_ARCHS):
        backend.window_lengths = {
            name: max(length, window) for name, length in backend.window_lengths.items()
        }


def _window_rail(backend):
    """(name, window) of the backend's one window rail, or (None, None) without one;
    the ROCm paths here build a single rail."""
    if not backend.window_lengths:
        return None, None
    if len(backend.window_lengths) > 1:
        raise NotImplementedError(
            "The ROCm Triton full-graph prefill path builds one window rail"
        )
    ((name, window),) = backend.window_lengths.items()
    return name, window


def rel_verify_max_extend():
    from sglang.kernels.ops.attention.inkling2_attn_hip import REL_VERIFY_MAX_EXTEND

    return REL_VERIFY_MAX_EXTEND


def init_full_cg_extend_metadata(backend, forward_batch, in_capture):
    """Full-graph prefill (EXTEND / MIXED): the eager extend branch's indptrs and
    prefix / window indices, written into buffers the captured kernels read on
    replay. Prefill graphs are captured before the decode graphs and with a fixed
    request-slot count, so they get their own buffers, sized at the first capture.
    max_extend_len is baked at capture as the bucket's token count, an upper bound:
    the kernels read real extents from qo_indptr."""
    from sglang.srt.layers.attention.triton_backend import (
        ForwardMetadata,
        WindowRail,
        update_sliding_window_buffer,
    )

    if backend.dcp_size > 1 or backend.enable_deterministic:
        raise NotImplementedError(
            "Full-graph prefill on the Triton backend has no DCP or deterministic mode"
        )
    bs = forward_batch.batch_size
    name, window = _window_rail(backend)
    bufs = backend.full_cg_extend_buffers
    if bufs is None:
        assert in_capture
        bufs = backend.full_cg_extend_buffers = (
            # every prefix fits a req_to_token row
            torch.empty(
                bs * backend.max_kv_len, dtype=torch.int64, device=backend.device
            ),
            torch.empty(
                bs * window if name is not None else 0,
                dtype=torch.int64,
                device=backend.device,
            ),
            torch.zeros(bs, dtype=torch.int32, device=backend.device),
        )
    kv_indices, window_kv_indices, window_kv_offsets = bufs
    assert bs <= window_kv_offsets.shape[0], (bs, window_kv_offsets.shape[0])
    plan = forward_batch.iteration_ids
    req_pool_indices = forward_batch.req_pool_indices[:bs]
    prefix_lens = forward_batch.extend_prefix_lens[:bs]
    kv_indptr = backend._fill_kv_indptr_and_indices(
        plan, bs, prefix_lens, req_pool_indices, kv_indices
    )
    qo_indptr = backend.qo_indptr[: bs + 1]
    qo_indptr[1:] = torch.cumsum(forward_batch.extend_seq_lens[:bs], dim=0)
    windows = {}
    if name is not None:
        window_kv_indptr, _, _, window_kv_start_idx = update_sliding_window_buffer(
            backend.window_kv_indptr[name],
            backend.runner_ids,
            plan,
            req_pool_indices,
            window,
            prefix_lens,
            bs,
            token_to_kv_pool=backend.token_to_kv_pool,
            window_kv_indices=window_kv_indices,
            kind=name,
        )
        window_kv_offsets = window_kv_offsets[:bs]
        window_kv_offsets.copy_(window_kv_start_idx)
        windows[name] = WindowRail(
            kv_indptr=window_kv_indptr,
            kv_indices=window_kv_indices,
            kv_offsets=window_kv_offsets,
            out_cache_loc=_fill_full_cg_extend_window_out_cache_loc(
                backend, forward_batch, name, in_capture
            ),
        )
    if not in_capture:
        return
    backend.forward_metadata = ForwardMetadata(
        attn_logits=None,
        attn_lse=None,
        max_extend_len=forward_batch.input_ids.shape[0],
        num_kv_splits=None,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        qo_indptr=qo_indptr,
        custom_mask=None,
        mask_indptr=None,
        windows=windows,
    )


def decode_split_bound(backend, num_token, window=None):
    """Most KV splits a length-based decode launch takes: one wave of programs for
    num_token rows, and with window no more than the window's keys need."""
    group = backend.num_head // backend.num_kv_head
    head_tiles = (
        backend.num_head
        if group == 1
        else triton.cdiv(backend.num_head, min(16, group))
    )
    bound = backend.device_core_count // max(1, num_token * head_tiles)
    bound = max(1, min(backend.max_kv_splits, bound))
    if window is not None:
        bound = min(bound, triton.cdiv(window + 1, backend.decode_split_min_tokens))
    return bound


def window_num_kv_splits(backend, layer, kv_indptr, num_token):
    """(num_kv_splits, bound) of a sliding-window decode layer: cdiv(window length,
    decode_split_min_tokens) splits per request. The first window layer of a forward
    (or of a captured graph) computes them from the rail's indptr; the rest reuse."""
    window = layer.sliding_window_size
    # A capture's eager warmup shares its forward_metadata: key on capturing too.
    capturing = torch.cuda.is_current_stream_capturing()
    fill = backend._window_splits_fill
    if (
        fill is not None
        and fill[0] is backend.forward_metadata
        and fill[1] is kv_indptr
        and fill[2] == (window, capturing)
    ):
        return fill[3], fill[4]
    num_seq = kv_indptr.shape[0] - 1
    bound = decode_split_bound(backend, num_token, window)
    if capturing:
        if backend.window_num_kv_splits_buf is None:
            backend.window_num_kv_splits_buf = torch.empty_like(
                backend.cuda_graph_num_kv_splits
            )
        splits = backend.window_num_kv_splits_buf[:num_token]
    else:
        splits = torch.empty(num_token, dtype=torch.int32, device=backend.device)
    get_num_kv_splits_by_length_triton[(1,)](
        splits,
        kv_indptr,
        num_seq,
        num_token // max(1, num_seq),
        bound,
        MIN_TOKENS=backend.decode_split_min_tokens,
        MAX_NUM_SEQ=max(256, triton.next_power_of_2(num_seq)),
        INDPTR=True,
    )
    backend._window_splits_fill = (
        backend.forward_metadata,
        kv_indptr,
        (window, capturing),
        splits,
        bound,
    )
    return splits, bound


def check_extend(backend, rel_bias, sinks, layer, gate_sink, ua_rel_proj=None):
    """gate_sink is applied only by the split-KV relative-bias verify kernel (short extends)
    and the UA fork (ua_rel_proj, longer extends on gfx950), and full-graph prefill is built
    for the relative-bias extend kernels only: the generic extend kernels size their grids
    from host-side lengths, which a graph would freeze at capture."""
    if gate_sink is not None and not (
        takes_rel_extend(backend, rel_bias, sinks, layer)
        and (
            backend.forward_metadata.max_extend_len <= rel_verify_max_extend()
            or ua_rel_proj is not None
        )
    ):
        raise NotImplementedError(
            "gate_sink is applied only by the split-KV relative-bias verify kernel "
            "and the UA fork (ua_rel_proj)"
        )
    bufs = backend.full_cg_extend_buffers
    if (
        bufs is not None
        and backend.forward_metadata.kv_indices is bufs[0]
        and not takes_rel_extend(backend, rel_bias, sinks, layer)
    ):
        raise NotImplementedError(
            "Full-graph prefill on the ROCm Triton backend takes only the relative-"
            "bias extend attention (Inkling2); use --disable-prefill-cuda-graph"
        )


def _fill_full_cg_extend_window_out_cache_loc(backend, forward_batch, name, in_capture):
    """The window rail's write ids of a full-graph prefill in a buffer sized at the
    first (largest) capture; the bucket's padded tail writes the window's zero dummy
    slot."""
    out_cache_loc = forward_batch.out_cache_loc
    if name not in backend.window_write_sub_pools or out_cache_loc is None:
        return None
    n = out_cache_loc.shape[0]
    buf = backend.full_cg_extend_window_out_cache_loc
    if buf is None:
        assert in_capture
        buf = backend.full_cg_extend_window_out_cache_loc = torch.zeros(
            (n,), dtype=torch.int64, device=backend.device
        )
    assert n <= buf.shape[0], (n, buf.shape[0])
    if in_capture:
        buf[:n].zero_()
    else:
        buf[:n].copy_(backend.runner_ids.write_ids(forward_batch, name))
    buf[n:].zero_()
    return buf[:n]


def takes_rel_extend(backend, rel_bias, sinks, layer):
    """Whether forward_extend takes forward_rel_extend for this layer."""
    return (
        rel_bias is not None
        and backend.forward_metadata.custom_mask is None
        and backend.forward_metadata.block_boundaries is None
        and sinks is None
        and backend.dllm_attention is None
        and layer.k_scale is None
        and not layer.window_anchor_at_start
    )


# The largest local window the UA fork is tested at: keys behind the query (RadixAttention's
# sliding_window_size), Inkling2's sliding_window_size 1024 minus the query's own key.
_UA_MAX_WINDOW = 1023
# Query heads per KV head the UA fork is tested at; its query block is 128 // this rows.
_UA_QUERY_GROUP = 6


def ua_supports(
    *, is_local, q_heads, kv_heads, head_dim, d_rel, window, page_size, kv_dtype
):
    """Whether the UA-Gluon fork serves a layer's prefill: the geometry it is tested at,
    Inkling2's at TP8 (one KV head per rank, 6 query heads, head dim 128, d_rel 16) on a bf16
    KV cache, a local window (the attention's sliding_window_size, keys behind the query) of
    at most 1023, and global layers on PAGE_GLOBAL-token pages. Other layers keep the
    relative-bias extend kernel."""
    from sglang.kernels.ops.attention.inkling2_ua_hip import PAGE_GLOBAL

    return (
        # the window staging rows are one KV head wide
        kv_heads == 1
        and q_heads == _UA_QUERY_GROUP * kv_heads
        # the fork's FP8 KV mode is compiled out (static assert)
        and kv_dtype == torch.bfloat16
        and head_dim == 128
        and d_rel == 16
        and (0 <= window <= _UA_MAX_WINDOW if is_local else page_size == PAGE_GLOBAL)
    )


@functools.cache
def ua_available() -> bool:
    """Whether the UA fork's kernel imports and compiles (it needs aiter's Triton utilities
    and Triton's Gluon); without them every layer keeps the relative-bias extend kernel. The
    first call compiles both variants on a tiny problem, so call it at load: a pin whose Gluon
    cannot compile the fork then falls back instead of failing the first long prefill."""
    try:
        from sglang.kernels.ops.attention.inkling2_ua_hip import compile_probe

        compile_probe()
    # an older aiter or Triton can fail at import or compile with other errors than ImportError
    except Exception as e:  # noqa: BLE001
        logger.warning("Inkling2 UA prefill attention unavailable: %r", e)
        return False
    return True


def _forward_ua(
    *,
    backend,
    q,
    k,
    v,
    layer,
    kv_indptr,
    kv_indices,
    window,
    causal,
    r,
    proj_t,
    gate_sink,
    forward_batch,
    o,
):
    """A prefill on the UA-Gluon fork, the gated output in q's dtype; the kernel computes the
    bias from r and proj_t (the transposed projection). Local layers (window >= 0) stage
    their window rail; global layers read the full pool's
    pages through a block table, the extend's K/V already stored."""
    from sglang.kernels.ops.attention.inkling2_ua_hip import (
        PAGE_GLOBAL,
        ua_global_extend,
        ua_local_extend,
    )

    assert causal and gate_sink is not None, (
        "the UA path is a causal extend with the gate and sink"
    )
    kv = backend.kv_layers.read(layer.layer_id)
    common = dict(
        q=q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
        qo_indptr=backend.forward_metadata.qo_indptr,
        r=r,
        proj_t=proj_t,
        gate=gate_sink[0],
        sinks=gate_sink[1],
        scale=layer.scaling,
    )
    # Write the gated output straight into the caller's buffer (in a prefill graph, the
    # graph's attention output), so RadixAttention needs no copy afterwards.
    rows = common["q"].shape[0]
    if (
        o is not None
        and o.dtype == q.dtype
        and o.is_contiguous()
        and o.numel() == rows * layer.tp_q_head_num * layer.v_head_dim
    ):
        common["y"] = o.view(rows, -1)
    if window >= 0:
        return ua_local_extend(
            k=k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
            v=v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
            k_pool=kv.key(),
            v_pool=kv.value(),
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            seq_lens=forward_batch.seq_lens,
            window=window,
            **common,
        )
    assert backend.page_size == PAGE_GLOBAL, (
        f"the UA global path reads {PAGE_GLOBAL}-token pages; page size {backend.page_size}"
    )
    # page ids of each request's whole sequence; +2 columns: the kernel reads block ids up to
    # two key tiles past its last one
    pages = (
        backend.req_to_token[forward_batch.req_pool_indices, ::PAGE_GLOBAL]
        // PAGE_GLOBAL
    )
    block_table = torch.nn.functional.pad(pages.to(torch.int32), (0, 2))
    return ua_global_extend(
        k_pool=kv.key(),
        v_pool=kv.value(),
        block_table=block_table,
        seq_lens=forward_batch.seq_lens,
        **common,
    )


def forward_rel_extend(
    backend,
    q,
    k,
    v,
    o,
    lse,
    rel_bias,
    layer,
    kv_indptr,
    kv_indices,
    window,
    causal,
    gate_sink=None,
    ua_rel_proj=None,
    forward_batch=None,
):
    """Inkling2's relative-bias extend: skips the bias on key tiles beyond its
    extent, which the generic score_mod kernel evaluates everywhere. Short
    extends (MTP verify, and the bidirectional MTP draft blocks) split the
    prefix keys across programs instead. Returns o, or with gate_sink the gated output in
    q's dtype: of the split-KV reduction (short extends) or, with ua_rel_proj, of the UA
    fork, which computes the bias from rel_bias = r itself."""
    from sglang.kernels.ops.attention.inkling2_attn_hip import (
        REL_VERIFY_MAX_EXTEND,
        rel_extend_attention,
        rel_verify_attention,
    )

    if ua_rel_proj is not None:
        return _forward_ua(
            backend=backend,
            q=q,
            k=k,
            v=v,
            layer=layer,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            window=window,
            causal=causal,
            r=rel_bias,
            proj_t=ua_rel_proj,
            gate_sink=gate_sink,
            forward_batch=forward_batch,
            o=o,
        )
    if lse is None:
        lse = q.new_empty((q.shape[0], layer.tp_q_head_num), dtype=torch.float32)
    if gate_sink is not None and o.dtype != torch.float32:
        # o is then the prefill graph's buffer for the gated output (q's dtype); the
        # kernels write an FP32 o, which gate_sink reads.
        o = q.new_empty(
            (q.shape[0], layer.tp_q_head_num * layer.v_head_dim), dtype=torch.float32
        )
    gated = None
    if backend.forward_metadata.max_extend_len <= REL_VERIFY_MAX_EXTEND:
        epilogue = None
        if gate_sink is not None:
            gated = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
            epilogue = (gate_sink[0], gate_sink[1], gated)
        attention = functools.partial(
            rel_verify_attention,
            causal=causal,
            gate_sink=epilogue,
            context_len=backend.rel_verify_context_len,
        )
    else:
        assert causal, "rel_extend_attention is causal"
        attention = rel_extend_attention
    attention(
        q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
        k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
        v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
        backend.kv_layers.read(layer.layer_id).key(),
        backend.kv_layers.read(layer.layer_id).value(),
        rel_bias,
        o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
        lse,
        backend.forward_metadata.qo_indptr,
        kv_indptr,
        kv_indices,
        backend.forward_metadata.max_extend_len,
        layer.scaling,
        window=window,
        page_size=backend.page_size,
    )
    return o if gated is None else gated


def zero_extent_bias(backend, q):
    """An empty (1, 1, 0) relative bias in q's dtype, made once (it is never read)."""
    bias = backend._zero_extent_biases.get(q.dtype)
    if bias is None:
        bias = q.new_zeros((1, 1, 1))[:, :, :0]
        backend._zero_extent_biases[q.dtype] = bias
    return bias


def anchored_window_kv(backend, layer, forward_batch):
    """FA4's window_anchor_at_start: every query of a bidirectional block sees the
    sliding_window_size + 1 cached keys before the block, plus the block itself."""
    from sglang.srt.layers.attention.triton_backend import update_sliding_window_buffer

    if (
        layer.attn_type != AttentionType.ENCODER_ONLY
        or backend.forward_metadata.custom_mask is not None
        or backend.dcp_size > 1
    ):
        raise NotImplementedError(
            "Block-anchored windows require bidirectional attention without "
            "a custom mask"
        )
    bs = forward_batch.batch_size
    width = layer.sliding_window_size + 1
    # Every anchored layer of one forward reads the same window: fill it once
    # (the DSpark draft's 4 local layers otherwise rebuild it each, 5 launches).
    # The init_forward_metadata* entries reset the fill for each new forward.
    fill = backend._anchor_window_fill
    if (
        fill is not None
        and fill[0] is forward_batch
        and fill[1] is backend.forward_metadata
        and fill[2] == width
    ):
        return fill[3]
    if backend.anchor_window_buffers is None:
        backend.anchor_window_buffers = (
            torch.zeros(
                backend.anchor_max_bs + 1, dtype=torch.int32, device=backend.device
            ),
            torch.empty(
                backend.anchor_max_bs * width, dtype=torch.int64, device=backend.device
            ),
        )
    indptr, indices = backend.anchor_window_buffers
    prefix_lens = (
        forward_batch.seq_lens
        if forward_batch.forward_mode.is_target_verify()
        else forward_batch.extend_prefix_lens
    )
    indptr, indices, _, _ = update_sliding_window_buffer(
        indptr,
        backend.runner_ids,
        forward_batch.iteration_ids,
        forward_batch.req_pool_indices,
        width,
        prefix_lens[:bs],
        bs,
        backend.device,
        backend.token_to_kv_pool,
        window_kv_indices=indices[: bs * width],
        kind=backend.kv_layers.route(layer.layer_id).sub_pool,
    )
    backend._anchor_window_fill = (
        forward_batch,
        backend.forward_metadata,
        width,
        (indptr, indices),
    )
    return indptr, indices


def fused_kv_write_buffers(backend, layer, forward_batch):
    """(k_buffer, v_buffer, loc) where save_kv_cache would store this layer's K/V
    rows; None for MLA, DCP, a translating pool or a cache that transforms them."""
    if (
        backend.use_mla
        or backend.dcp_size > 1
        or backend.runner_ids.is_translating
        or layer.k_scale is not None
    ):
        return None
    write_loc = KVWriteLoc.for_layer(
        forward_batch, layer, window_locs=backend._window_write_locs()
    )
    sub_pool = backend.kv_layers.route(layer.layer_id).sub_pool
    locations = (
        (write_loc.window_locs or {}).get(sub_pool)
        if sub_pool in backend.window_write_sub_pools
        else write_loc.loc
    )
    if locations is None:
        return None
    buffers = backend.kv_layers.read(layer.layer_id).kv()
    shapes = (
        (layer.tp_k_head_num, layer.qk_head_dim),
        (layer.tp_v_head_num, layer.v_head_dim),
    )
    for buffer, shape in zip(buffers, shapes):
        if (
            buffer.dtype != backend.token_to_kv_pool.dtype
            or buffer.shape[1:] != shape
            or buffer.stride()[-2:] != (shape[-1], 1)
        ):
            return None
    return (*buffers, locations)


def takes_draft_block(
    backend, layer, rel_bias, score_mod, sinks, logits_soft_cap, sliding_window_size
):
    """Whether forward_extend runs this DSpark draft block (at most
    REL_VERIFY_MAX_EXTEND tokens, full or block-anchored windows) on the split-KV
    verify kernel instead of the extend kernel's serial walk over the prefix."""
    return (
        backend.is_hip_dspark_draft
        and rel_bias is None
        and score_mod is None
        and sinks is None
        and not logits_soft_cap
        and backend.forward_metadata.custom_mask is None
        and backend.forward_metadata.block_boundaries is None
        and backend.dllm_attention is None
        and layer.k_scale is None
        and sliding_window_size < 0
        and not (layer.xai_temperature_len and layer.xai_temperature_len > 0)
        and layer.qk_head_dim == layer.v_head_dim
        and backend.forward_metadata.max_extend_len <= rel_verify_max_extend()
    )


def forward_draft_block(backend, q, k, v, o, lse, layer, kv_indptr, kv_indices, causal):
    """A DSpark draft block on the split-KV verify kernel, with a zero-extent bias."""
    forward_rel_extend(
        backend,
        q,
        k,
        v,
        o,
        lse,
        zero_extent_bias(backend, q),
        layer,
        kv_indptr,
        kv_indices,
        -1,
        causal,
    )


def unified_window_aux(aux_tensors, sliding_window_size):
    """The unified kernel faults reading a half-precision score_mod aux on a window
    layer (gfx950); it adds the aux to fp32 logits either way, so pass fp32."""
    if (
        sliding_window_size > 0
        and aux_tensors
        and aux_tensors[0].dtype in (torch.bfloat16, torch.float16)
    ):
        return [aux_tensors[0].float()]
    return aux_tensors


def forward_decode_unified(
    backend,
    q,
    o,
    layer,
    forward_batch,
    kv_indptr,
    kv_indices,
    logits_soft_cap,
    sinks,
    score_mod,
    aux_tensors,
    return_lse,
):
    """Deterministic decode as a one-token extend on the unified kernel, its window
    rail padded to absolute tiles: the token sums its keys in prefill's tiles and
    order."""
    bs = forward_batch.batch_size
    seq_lens = forward_batch.seq_lens[:bs].to(torch.int32)
    sliding_window_size, window_start_pos = -1, None
    if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
        sliding_window_size = layer.sliding_window_size
        window_lens = kv_indptr[1 : bs + 1] - kv_indptr[:bs]
        kv_indptr, kv_indices = backend.align_window_kv_to_tiles(
            kv_indptr, kv_indices, seq_lens - window_lens, bs
        )
        window_start_pos = seq_lens - (kv_indptr[1 : bs + 1] - kv_indptr[:bs])
    kv_lens = kv_indptr[1 : bs + 1] - kv_indptr[:bs]
    lse = (
        q.new_empty((q.shape[0], layer.tp_q_head_num), dtype=torch.float32)
        if return_lse
        else None
    )
    if layer.k_scale is not None and layer.v_scale is not None:
        k_descale, v_descale = layer.k_scale_float, layer.v_scale_float
    else:
        k_descale = v_descale = 1.0
    kv = backend.kv_layers.read(layer.layer_id)
    aux_tensors = unified_window_aux(aux_tensors, sliding_window_size)
    backend.extend_attention_fwd_unified(
        q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
        o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
        kv.key(),
        kv.value(),
        k_descale,
        v_descale,
        torch.arange(bs + 1, dtype=torch.int32, device=q.device),
        kv_indptr,
        kv_indices,
        (kv_lens - 1).to(torch.int32),
        1,
        sm_scale=layer.scaling,
        logit_cap=logits_soft_cap,
        is_causal=True,
        sliding_window_size=sliding_window_size,
        sinks=sinks,
        window_start_pos=window_start_pos,
        xai_temperature_len=layer.xai_temperature_len,
        page_size=backend.page_size,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        lse=lse,
    )
    return (o, lse) if return_lse else o
