"""ROCm forward of Inkling2Attention: the Triton backend's relative-bias attention."""

from sglang.kernels.ops.attention.inkling2_attn import gate_sink
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.quantization.unquant import _prefer_triton_a16w16
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported

_IS_GFX95 = is_gfx95_supported()

_aiter_a16w16 = None
if is_gfx95_supported():
    try:
        from aiter.ops.triton.gemm_a16w16 import gemm_a16w16 as _aiter_a16w16
    except ImportError:
        pass


def forward(
    attention, attn, q, k, v, r, gate, sinks, sources, positions, forward_batch
):
    """ROCm: the Triton backend's relative-bias attention on a compact rel bias.
    Decode and MTP verify take the fused prologue (verify saves the conv windows),
    which also stores K and V into the KV cache when the backend names the target,
    and apply the gate and sink in their attention reductions."""
    tokens = q.shape[0]
    mode = forward_batch.forward_mode
    verify = mode.is_target_verify()
    if attention.fused_decode_prologue and (mode.is_decode() or verify):
        kv_pool = fused_kv_write_buffers(attn, forward_batch, k.dtype)
        q, k, v, rel_bias = attention._decode_prologue(
            q,
            k,
            v,
            r,
            sources,
            positions,
            forward_batch,
            False,
            verify=verify,
            kv_pool=kv_pool,
        )
        verify_kwargs = (
            dict(rel_bias_scale_after_add=True, pack_gqa=False) if verify else {}
        )
        output = attn(
            q,
            k,
            v,
            forward_batch,
            save_kv_cache=kv_pool is None,
            rel_bias=rel_bias,
            gate_sink=(gate, sinks),
            **verify_kwargs,
        )
    elif takes_ua(attention, attn, mode, r):
        # the UA kernel computes the bias from r and the projection itself (no producer)
        q, k, v, r = attention._prologue(q, k, v, r, sources, positions, forward_batch)
        output = attn(
            q,
            k,
            v,
            forward_batch,
            rel_bias=r,
            ua_rel_proj=attention.ua_proj_t,
            gate_sink=(gate, sinks),
        )
    else:
        q, k, v, r = attention._prologue(q, k, v, r, sources, positions, forward_batch)
        output, lse = attn(
            q,
            k,
            v,
            forward_batch,
            rel_bias=attention.rel_logits_proj(r),
            return_lse=True,
            rel_bias_scale_after_add=True,
            pack_gqa=False,
        )
        output = gate_sink(
            output.reshape(tokens, -1), gate, lse, sinks, output_dtype=q.dtype
        )
    # The gated paths return (tokens, heads * head_dim) from the backend, but inside a
    # prefill graph RadixAttention copies it into a buffer shaped like q (tokens, heads,
    # head_dim) and returns that, which wo_ud would read as tokens * heads rows.
    output = apply_wo_ud(attention.wo_ud, output.reshape(tokens, -1))
    return get_parallel().attn_tp_group.all_reduce(output)


def takes_ua(attention, attn, mode, rel_bias):
    """Whether a layer's prefill takes the UA-Gluon fork (gfx950): plain or mixed extends
    longer than the split-KV verify kernel's limit (it stays the choice for short extends),
    only where the relative-bias extend kernel would take the layer (the backend sends the
    others to another kernel), and where ua_eligible accepts the layer under the backend's
    settings."""
    from sglang.srt.layers.attention.triton_backend_hip import (
        rel_verify_max_extend,
        takes_rel_extend,
    )

    if not (
        _IS_GFX95
        and mode.is_extend_or_draft_extend_or_mixed()
        # filled after loading (Inkling2CausalLLM.prepare_loop)
        and attention.ua_proj_t is not None
    ):
        return False
    backend = get_attn_backend().resolve(mode)
    return (
        # custom mask, block boundaries, dllm, k_scale and window_anchor_at_start go to other
        # kernels, which the UA call would reject in check_extend (no sinks reach the backend)
        takes_rel_extend(backend, rel_bias, None, attn)
        and backend.forward_metadata.max_extend_len > rel_verify_max_extend()
        and ua_eligible(
            attention,
            # the window the kernel gets (the backend reads it off the same layer)
            window=attn.sliding_window_size,
            deterministic=backend.enable_deterministic,
            translates_ids=backend.runner_ids.is_translating,
            page_size=backend.page_size,
            kv_dtype=backend.token_to_kv_pool.dtype,
        )
    )


def ua_eligible(
    attention, *, window, deterministic, translates_ids, page_size, kv_dtype
):
    """Whether a layer can take the UA-Gluon fork under a server's settings: deterministic
    mode off, no KV id translation, the geometry ua_supports accepts, and a fork kernel that
    compiles. The forward (takes_ua) reads the settings off its backend, and
    Inkling2CausalLLM._takes_ua_prefill, while the weights load, off the server args; both
    ask here, so loading prepares no layer that the forward refuses under the same settings."""
    from sglang.srt.layers.attention.triton_backend_hip import ua_available, ua_supports

    return (
        # deterministic mode routes extends to the unified kernel, which reads a compact bias
        not deterministic
        # the global layers' block table comes from req_to_token, which holds untranslated ids
        and not translates_ids
        and ua_supports(
            is_local=attention.is_local,
            q_heads=attention.num_tp_heads,
            kv_heads=attention.num_tp_kv_heads,
            head_dim=attention.head_dim,
            d_rel=attention.d_rel,
            window=window,
            page_size=page_size,
            kv_dtype=kv_dtype,
        )
        and ua_available()
    )


def apply_wo_ud(layer, x):
    """wo_ud on aiter's Triton BF16 GEMM (gfx95) where SGLang's aiter linear path routes
    decode shapes to it, else the layer's own GEMM; at TP8 (K 768), up to 64 rows, the two
    differ only in the order of their fp32 sums."""
    if (
        _aiter_a16w16 is not None
        and not is_batch_invariant_mode_enabled()
        and layer.bias is None
        and _prefer_triton_a16w16(x, layer.weight)
    ):
        return _aiter_a16w16(x, layer.weight, None, dtype=x.dtype)
    return layer(x)[0]


def fused_kv_write_buffers(layer, forward_batch, dtype):
    """The (k_buffer, v_buffer, loc) for layer of the backend serving this forward,
    when its rows are of dtype, else None."""
    backend = get_attn_backend().resolve(forward_batch.forward_mode)
    buffers = backend.get_fused_kv_write_buffers(layer, forward_batch)
    return buffers if buffers is not None and buffers[0].dtype == dtype else None
