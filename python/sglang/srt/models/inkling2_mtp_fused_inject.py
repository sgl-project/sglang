"""Fused draft KV inject for the Inkling-2 MTP draft model (opt-in, HIP only).

Off by default: SGLANG_OPT_INKLING2_ROCM_FUSED_DRAFT_KV_INJECT.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.inkling2_mtp import _mix_rmsnorm_row
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.runtime_context import get_platform

# Fused target-hidden KV inject. The per-layer path runs 7 kernels per draft layer (mix, kv_proj_ctx, K copy,
# k_norm_ctx, RoPE, V copy, prefix store); this runs 3 for all layers: one layer-batched mix (the served _mix_rmsnorm_row),
# one bmm over the layers' kv_proj_ctx (or per-layer mm where the bmm is not bitwise), and one kernel for k_norm_ctx, RoPE
# and the prefix-valid store of every layer. On with SGLANG_OPT_INKLING2_ROCM_FUSED_DRAFT_KV_INJECT=1, for prefix commits on HIP. The first
# call runs the per-layer path and checks every fused stage against it on the same inputs, including the pool rows that
# path wrote; each new row count checks the GEMM. Any difference or unsupported setup keeps the per-layer path.


@triton.jit
def _fixi_mix_kernel(
    X,
    ALPHA,
    WEIGHT,
    OUT,
    ROWS,
    ROW_STRIDE: tl.constexpr,
    TAP_STRIDE: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    TAPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    h = tl.arange(0, BLOCK)
    out = _mix_rmsnorm_row(
        X + row * ROW_STRIDE,
        ALPHA + layer * TAPS,
        WEIGHT + layer * HIDDEN,
        TAP_STRIDE,
        HIDDEN_STRIDE,
        TAPS,
        HIDDEN,
        EPS,
        BLOCK,
    )
    tl.store(OUT + (layer * ROWS + row) * HIDDEN + h, out, h < HIDDEN)


@triton.jit
def _fixi_kv_kernel(
    KV,
    KNW,
    COS_SIN,
    POS,
    DST_K,
    DST_V,
    LOC_FULL,
    LOC_WIN,
    IS_WIN,
    COMMIT,
    KV_L,
    KV_R,
    DST_R,
    BLOCK_SIZE,
    EPS: tl.constexpr,
    HALF: tl.constexpr,
    NH: tl.constexpr,
):
    # One committed row of one layer. k_norm_ctx in the order of aiter's rmsnorm2d_fwd for head_dim 128 (16 threads x 8
    # elements summed with fma, a balanced tree over the 16 partials, rsqrtf(sum / 128 + double eps), (x * rcp) * w, one
    # bf16 rounding); neox RoPE with each product and the sum rounded to bf16, as sgl_kernel's rotary_embedding on bf16;
    # then K and V at the layer's write id, as set_kv_buffer_prefix_valid_tiled stores them.
    bid = tl.program_id(0)
    row = tl.program_id(1)
    layer = tl.program_id(2)
    if row >= tl.load(COMMIT + bid):
        return
    src_row = bid * BLOCK_SIZE + row
    if tl.load(IS_WIN + layer) != 0:
        loc = tl.load(LOC_WIN + src_row).to(tl.int64)
    else:
        loc = tl.load(LOC_FULL + src_row).to(tl.int64)
    dk = tl.load(DST_K + layer).to(tl.pointer_type(tl.bfloat16)) + loc * DST_R
    dv = tl.load(DST_V + layer).to(tl.pointer_type(tl.bfloat16)) + loc * DST_R
    c = tl.arange(0, HALF)
    t = tl.arange(0, 16)
    p = tl.load(POS + src_row).to(tl.int64)
    cos = tl.load(COS_SIN + p * 2 * HALF + c).to(tl.float32)
    sin = tl.load(COS_SIN + p * 2 * HALF + HALF + c).to(tl.float32)
    w1 = tl.load(KNW + layer * 2 * HALF + c).to(tl.float32)
    w2 = tl.load(KNW + layer * 2 * HALF + HALF + c).to(tl.float32)
    src = KV + layer * KV_L + src_row.to(tl.int64) * KV_R
    for head in tl.static_range(NH):
        k = src + head * 2 * HALF
        sq = tl.zeros((16,), tl.float32)
        for i in tl.static_range(8):
            x = tl.load(k + t * 8 + i).to(tl.float32)
            sq = tl.fma(x, x, sq)
        sq = tl.sum(tl.reshape(sq, (8, 2)), 1)
        sq = tl.sum(tl.reshape(sq, (4, 2)), 1)
        sq = tl.sum(tl.reshape(sq, (2, 2)), 1)
        var = tl.sum(sq, 0) / (2 * HALF)
        inv = tl.rsqrt((var.to(tl.float64) + EPS).to(tl.float32))
        x1 = (tl.load(k + c).to(tl.float32) * inv * w1).to(tl.bfloat16)
        x2 = (tl.load(k + HALF + c).to(tl.float32) * inv * w2).to(tl.bfloat16)
        x1, x2 = x1.to(tl.float32), x2.to(tl.float32)
        o1 = (x1 * cos).to(tl.bfloat16).to(tl.float32) - (x2 * sin).to(tl.bfloat16).to(
            tl.float32
        )
        o2 = (x2 * cos).to(tl.bfloat16).to(tl.float32) + (x1 * sin).to(tl.bfloat16).to(
            tl.float32
        )
        tl.store(dk + head * 2 * HALF + c, o1.to(tl.bfloat16))
        tl.store(dk + head * 2 * HALF + HALF + c, o2.to(tl.bfloat16))
        v = src + (NH + head) * 2 * HALF
        tl.store(dv + head * 2 * HALF + c, tl.load(v + c))
        tl.store(dv + head * 2 * HALF + HALF + c, tl.load(v + HALF + c))


def _fixi_say(device, msg):
    print(f"[fixI] cuda:{device.index} {msg}", flush=True)


def _fixi_unsupported(model, pool):
    """Why the per-layer inject does not take the path the fused kernels reproduce, or None."""
    if not get_platform().is_hip:
        return "not HIP"
    attns = [layer.self_attn for layer in model.layers]
    a0 = attns[0]
    rotary, head_dim, kv_size = a0.rotary_emb, a0.head_dim, a0.kv_size
    if head_dim != 128 or kv_size != a0.num_kv_heads * head_dim:
        return f"head_dim {head_dim}, kv_size {kv_size}"
    if not (
        rotary.is_neox_style
        and rotary.rotary_dim == rotary.head_size == head_dim
        and getattr(rotary, "use_fallback_kernel", False)
        and not getattr(rotary, "_force_native", False)
    ):
        return "rotary is not sgl_kernel's neox rotary over the whole head"
    if len({layer.dflare_norm.variance_epsilon for layer in model.layers}) != 1:
        return "dflare_norm eps differs across layers"
    if len({a.k_norm_ctx.variance_epsilon for a in attns}) != 1:
        return "k_norm_ctx eps differs across layers"
    for layer, a in zip(model.layers, attns):
        weight, norm = a.kv_proj_ctx.weight, a.k_norm_ctx
        if a.rotary_emb is not rotary or a.head_dim != head_dim or a.kv_size != kv_size:
            return "layers differ in rotary or KV shape"
        if (
            weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (2 * kv_size, model.config.hidden_size)
            or getattr(a.kv_proj_ctx, "bias", None) is not None
        ):
            return "kv_proj_ctx is not a bf16 [2 x kv_size, hidden] weight without bias"
        if (
            type(norm) is not RMSNorm
            or getattr(getattr(norm, "_forward_method", None), "__func__", None)
            is not RMSNorm.forward_aiter
            or norm.weight.dtype != torch.bfloat16
            or norm.cast_x_before_out_mul
            or norm.variance_size_override is not None
            or getattr(norm, "x_pad_to_multiple", 0)
        ):
            return "k_norm_ctx does not take aiter's rmsnorm2d_fwd"
        if layer.dflare_norm.weight.dtype != torch.bfloat16:
            return "dflare_norm weight is not bf16"
        kvl = pool.layer_router.layer(a.attn.layer_id)
        view = kvl.view
        if (
            kvl.plain
            or not isinstance(view, MHATokenToKVPool)
            or type(view).set_kv_buffer_prefix_valid
            is not MHATokenToKVPool.set_kv_buffer_prefix_valid
        ):
            return "a layer's KV view is not a routed MHA pool"
        if (
            view.dtype != torch.bfloat16
            or view.store_dtype != torch.bfloat16
            or view.row_dim != kv_size
            or view.v_row_dim != kv_size
            or (view.use_hnd and view.page_size != 1)
        ):
            return "KV pool layout (bf16 rows of kv_size, page 1)"
    return None


def _fixi_key(model, pool):
    attns = [layer.self_attn for layer in model.layers]
    kvls = [pool.layer_router.layer(a.attn.layer_id) for a in attns]
    kbuf = [kvl.view.k_buffer[kvl.view_layer_id - kvl.view.start_layer] for kvl in kvls]
    vbuf = [kvl.view.v_buffer[kvl.view_layer_id - kvl.view.start_layer] for kvl in kvls]
    alpha = model._fuse_alpha
    key = (
        id(pool),
        tuple(t.data_ptr() for t in kbuf + vbuf),
        tuple(a.kv_proj_ctx.weight.data_ptr() for a in attns),
        alpha.data_ptr(),
        alpha._version,
    )
    return key, (attns, kvls, kbuf, vbuf)


def _fixi_build(model, pool, key, parts, device):
    """Stacked weights and the pool's per-layer K/V pointer tables; None if the K/V buffers are not uniform bf16 rows."""
    attns, kvls, kbuf, vbuf = parts
    row = kbuf[0].stride(0)
    if any(
        t.dtype != torch.bfloat16 or not t.is_contiguous() or t.stride(0) != row
        for t in kbuf + vbuf
    ):
        return None
    num_layers = len(attns)
    return {
        "pool": pool,
        "key": key,
        "state": "new",
        "routes": {},
        "attns": attns,
        "win": [not kvl.owner for kvl in kvls],
        "kbuf": kbuf,
        "vbuf": vbuf,
        "row": row,
        "rotary": attns[0].rotary_emb,
        "eps_mix": model.layers[0].dflare_norm.variance_epsilon,
        "eps_k": attns[0].k_norm_ctx.variance_epsilon,
        "w_t": torch.stack([a.kv_proj_ctx.weight for a in attns]).transpose(1, 2),
        "knw": torch.stack([a.k_norm_ctx.weight for a in attns]).contiguous(),
        "normw": torch.stack([layer.dflare_norm.weight for layer in model.layers]),
        "alpha": model._fuse_alpha[:num_layers].to(torch.bfloat16).contiguous(),
        "dst_k": torch.tensor(
            [t.data_ptr() for t in kbuf], dtype=torch.int64, device=device
        ),
        "dst_v": torch.tensor(
            [t.data_ptr() for t in vbuf], dtype=torch.int64, device=device
        ),
        "is_win": torch.tensor(
            [0 if kvl.owner else 1 for kvl in kvls], dtype=torch.int32, device=device
        ),
    }


def _fixi_mix(plan, targets):
    rows, taps, hidden = targets.shape
    num_layers = plan["alpha"].shape[0]
    ctx = targets.new_empty((num_layers, rows, hidden))
    _fixi_mix_kernel[(rows, num_layers)](
        targets,
        plan["alpha"],
        plan["normw"],
        ctx,
        rows,
        *targets.stride(),
        taps,
        hidden,
        plan["eps_mix"],
        triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return ctx


def _fixi_gemm(plan, ctx, route):
    if route == "bmm":
        return torch.bmm(ctx, plan["w_t"])
    kv = ctx.new_empty((ctx.shape[0], ctx.shape[1], plan["w_t"].shape[2]))
    for i, a in enumerate(plan["attns"]):
        torch.mm(ctx[i], a.kv_proj_ctx.weight.t(), out=kv[i])
    return kv


def _fixi_route(plan, ctx, ref):
    """The batched GEMM that is bitwise to the layers' own kv_proj_ctx on these rows: bmm, mm, or none ("layers")."""
    for route in ("bmm", "mm"):
        if torch.equal(_fixi_gemm(plan, ctx, route), ref):
            return route
    return "layers"


def _fixi_store(
    plan, kv, positions, loc_2d, swa_2d, commit_lens, dst_k, dst_v, is_win, row
):
    bs, block = loc_2d.shape
    a0 = plan["attns"][0]
    _fixi_kv_kernel[(bs, block, kv.shape[0])](
        kv,
        plan["knw"],
        plan["rotary"].cos_sin_cache_as(torch.bfloat16),
        positions,
        dst_k,
        dst_v,
        loc_2d,
        loc_2d if swa_2d is None else swa_2d,
        is_win,
        commit_lens,
        kv.stride(0),
        kv.stride(1),
        row,
        block,
        EPS=plan["eps_k"],
        HALF=a0.head_dim // 2,
        NH=a0.num_kv_heads,
        num_warps=1,
    )


def _fixi_first_call(
    model,
    plan,
    targets,
    pool,
    positions,
    cache_loc,
    cache_loc_2d,
    commit_lens,
    swa_loc,
    swa_2d,
):
    """Runs the per-layer path, which writes the pool, keeping its intermediates; then every fused stage on the same
    inputs, into scratch rows, and the pool rows at the fused path's write ids. Turns the fused path on only if all match
    bitwise. The call is complete either way."""
    keep = []
    model._write_target_hidden_kv_layers(
        targets, pool, positions, cache_loc, cache_loc_2d, commit_lens, swa_loc, keep
    )
    rows, device = targets.shape[0], targets.device
    committed = int(commit_lens.sum())
    if committed == 0:
        return True  # nothing stored to check against; check on a later call
    num_layers, (bs, block) = len(keep), cache_loc_2d.shape
    kv_size = plan["attns"][0].kv_size
    ctx = _fixi_mix(plan, targets)
    kv_ref = torch.stack([kv for _, kv, _, _ in keep])
    k_ref = torch.stack([k.reshape(rows, -1) for _, _, k, _ in keep])
    v_ref = torch.stack([v.reshape(rows, -1) for _, _, _, v in keep])
    stage, route = None, None
    if not all(torch.equal(ctx[i], c) for i, (c, _, _, _) in enumerate(keep)):
        stage = "the mix"
    else:
        route = _fixi_route(plan, ctx, kv_ref)
        # k_norm_ctx + RoPE + store on the layers' own GEMM output, into scratch rows 0..rows-1 of every layer
        sk = targets.new_empty((num_layers, rows, kv_size))
        sv = torch.empty_like(sk)
        ptr = lambda t: torch.tensor(  # noqa: E731
            [t[i].data_ptr() for i in range(num_layers)],
            dtype=torch.int64,
            device=device,
        )
        _fixi_store(
            plan,
            kv_ref,
            positions,
            torch.arange(rows, dtype=torch.int64, device=device).view(bs, block),
            None,
            torch.full((bs,), block, dtype=torch.int32, device=device),
            ptr(sk),
            ptr(sv),
            torch.zeros(num_layers, dtype=torch.int32, device=device),
            kv_size,
        )
        if not torch.equal(sk, k_ref):
            stage = "k_norm_ctx + RoPE"
        elif not torch.equal(sv, v_ref):
            stage = "V"
        else:
            live = (
                torch.arange(block, device=device)[None, :] < commit_lens.view(-1, 1)
            ).view(-1)
            for i in range(num_layers):
                ids = (
                    (swa_2d if plan["win"][i] else cache_loc_2d)
                    .reshape(-1)[live]
                    .long()
                )
                kb, vb = plan["kbuf"][i], plan["vbuf"][i]
                if not (
                    torch.equal(kb.view(kb.shape[0], -1)[ids], k_ref[i][live])
                    and torch.equal(vb.view(vb.shape[0], -1)[ids], v_ref[i][live])
                ):
                    stage = f"the pool rows of layer {i}"
                    break
    if stage is not None:
        model._fixi_off = f"{stage} differs from the per-layer path"
        _fixi_say(device, f"off: {model._fixi_off} (first call, {rows} rows)")
        return True
    plan["state"] = "on"
    plan["routes"][rows] = route
    window = [i for i, w in enumerate(plan["win"]) if w]
    _fixi_say(
        device,
        f"on: fused inject bitwise in every stage, {rows} rows at the first call, {committed} committed, {num_layers} layers, "
        f"{plan['attns'][0].num_kv_heads} KV heads, window layers {window}; rows {rows}: {route}",
    )
    return True


def fused_inject(
    model, targets, pool, positions, cache_loc, cache_loc_2d, commit_lens, swa_loc
):
    """The fused inject. False leaves the call to the per-layer path."""
    if model._fixi_off is not None or is_batch_invariant_mode_enabled():
        return False
    rows = targets.shape[0]
    if (
        rows == 0
        or targets.dtype != torch.bfloat16
        or cache_loc_2d.dim() != 2
        or cache_loc_2d.numel() != rows
        or tuple(commit_lens.shape) != (cache_loc_2d.shape[0],)
        or tuple(positions.shape) != (rows,)
        or not (cache_loc_2d.is_contiguous() and commit_lens.is_contiguous())
        or not positions.is_contiguous()
        or (
            swa_loc is not None
            and (swa_loc.numel() != rows or not swa_loc.is_contiguous())
        )
    ):
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    plan = model._fixi_plan
    if plan is not None and (
        plan["pool"] is not pool or plan["key"] != _fixi_key(model, pool)[0]
    ):
        plan = None  # another pool, or a weight or KV buffer moved: check again
    if plan is None:
        if capturing:
            return False
        reason = _fixi_unsupported(model, pool)
        if reason is None:
            plan = _fixi_build(model, pool, *_fixi_key(model, pool), targets.device)
        if plan is None:
            model._fixi_off = reason or "the KV buffers are not uniform bf16 rows"
            _fixi_say(targets.device, f"off: {model._fixi_off}")
            return False
        model._fixi_plan = plan
    swa_2d = None if swa_loc is None else swa_loc.view_as(cache_loc_2d)
    if (any(plan["win"]) and swa_2d is None) or plan[
        "rotary"
    ].cos_sin_cache.device != targets.device:
        return False
    if plan["state"] != "on":
        if capturing:
            return False
        return _fixi_first_call(
            model,
            plan,
            targets,
            pool,
            positions,
            cache_loc,
            cache_loc_2d,
            commit_lens,
            swa_loc,
            swa_2d,
        )
    route = plan["routes"].get(rows)
    if route is None and capturing:
        return False
    ctx = _fixi_mix(plan, targets)
    if route is None:
        ref = torch.stack(
            [a.kv_proj_ctx(ctx[i])[0] for i, a in enumerate(plan["attns"])]
        )
        route = plan["routes"][rows] = _fixi_route(plan, ctx, ref)
        _fixi_say(targets.device, f"rows {rows}: {route}")
    if route == "layers":
        return False
    kv = _fixi_gemm(plan, ctx, route)
    _fixi_store(
        plan,
        kv,
        positions,
        cache_loc_2d,
        swa_2d,
        commit_lens,
        plan["dst_k"],
        plan["dst_v"],
        plan["is_win"],
        plan["row"],
    )
    return True
