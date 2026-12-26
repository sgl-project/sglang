"""Ascend NPU Bole/WY snapshot-free GDN speculative verify and commit kernels.

Standard GDN speculative verify on Ascend allocates a full per-draft-step state
snapshot buffer ``intermediate_ssm`` of shape ``[L, slots, D, HV, V, K]`` (several
GBs of HBM for Qwen3.5/3.8/Qwen4-Next models), writes every step's ``[HV, V, K]``
state during verify, and gather-scatters the accepted snapshot on commit.

Using the Bole/WY low-rank factorization of the Gated Delta Rule recurrence:

    S_i = exp(g_i) S_{p(i)} + u_i k_i^T,
    u_i = beta_i (v_i - exp(g_i) S_{p(i)} k_i),

unrolling along any prefix-closed ancestor mask ``M`` (``M[i, j] = 1`` iff ``j`` is
an ancestor of ``i``, covering both linear draft chains and arbitrary branching draft
trees) gives cumulative log-decay ``alpha_i = sum_{j in anc(i)} g_j`` and a strictly
lower-triangular unit system:

    (I + A) U = B,
    A_{i, j} = M^{strict}_{i, j} * beta_i * exp(alpha_i - alpha_j) * (k_i^T k_j),
    B_i      = beta_i * (v_i - exp(alpha_i) * S_0 k_i).

Because ``A`` is strictly lower-triangular of size ``T x T``, ``A^T = 0``, so
``(I + A)^{-1} = (I - A)(I + A^2)(I + A^4)...`` is computed exactly in
``ceil(log2(T))`` small batched matmuls with zero scalar loops and full ``NPUGraph``
compatibility. State ``S_0`` is read once via a fused ``[k, q] @ S_0^T`` Cube matmul,
never mutated during verify, and only the compact ``(u, k, alpha)`` low-rank factors
(``~64x`` smaller than ``intermediate_ssm`` at ``V = K = 128``) are saved into
``MambaPool``'s existing ``intermediate_ssm_{u,k,g}`` buffers.

At commit time, a UB-safe Triton-Ascend kernel (``16 KB`` tile per program, well
within the ``96 KB`` double-buffered UB budget) reconstructs the exact accepted state
directly into ``ssm_states``:

    S_commit = exp(alpha_{i*}) S_0 + sum_{j in anc(i*)} exp(alpha_{i*} - alpha_j) u_j k_j^T.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _l2_normalize_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def _prepare_ancestor_mask(
    ancestor_mask: torch.Tensor | None,
    bs: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a ``[B, 1, T, T]`` bool ancestor mask (``True`` iff col j in anc(row i))."""
    if ancestor_mask is None:
        base = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        )
        return base.view(1, 1, seq_len, seq_len).expand(bs, 1, seq_len, seq_len)
    if ancestor_mask.dim() == 2:
        return (
            ancestor_mask.to(device=device, dtype=torch.bool)
            .view(1, 1, seq_len, seq_len)
            .expand(bs, 1, seq_len, seq_len)
        )
    if ancestor_mask.dim() == 3:
        return ancestor_mask.to(device=device, dtype=torch.bool).unsqueeze(1)
    raise ValueError(
        f"Expected ancestor_mask of shape [T, T] or [B, T, T], got {tuple(ancestor_mask.shape)}"
    )


def _invert_unit_lower_triangular(a_mat: torch.Tensor) -> torch.Tensor:
    """Exact inverse ``(I + A)^{-1}`` for strictly lower-triangular ``A`` via doubling.

    Since ``A`` is strictly lower-triangular of width ``T``, ``A^T == 0``, so
    ``(I + A)^{-1} = (I - A)(I + A^2)(I + A^4)...`` in ``ceil(log2(T))`` matmuls.
    """
    seq_len = int(a_mat.shape[-1])
    eye = torch.eye(seq_len, dtype=a_mat.dtype, device=a_mat.device).view(
        1, 1, seq_len, seq_len
    )
    inv = eye - a_mat
    if seq_len <= 2:
        return inv
    p = a_mat
    power = 2
    while power < seq_len:
        p = torch.matmul(p, p)
        inv = torch.matmul(inv, eye + p)
        power *= 2
    return inv


def bole_gdn_spec_verify(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    u_cache: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    g_cache: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    ancestor_mask: torch.Tensor | None = None,
    scale: float | None = None,
    l2_norm_qk: bool = True,
    l2_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run snapshot-free Bole/WY GDN speculative verify for linear or tree drafts.

    Does NOT mutate ``ssm_states`` in place; instead emits compact ``(u, k, alpha)``
    factors (and writes them into ``u_cache / k_cache / g_cache`` when provided).

    Args:
        query: ``[B, T, HK, K]`` post-conv query tensor.
        key: ``[B, T, HK, K]`` post-conv key tensor.
        value: ``[B, T, HV, V]`` post-conv value tensor.
        g: ``[B, T, HV]`` log-decay tensor (``<= 0``).
        beta: ``[B, T, HV]`` sigmoid update gate in ``(0, 1)``.
        ssm_states: ``[num_slots, HV, V, K]`` pre-verify recurrent states ``S_0``.
        cache_indices: ``[B]`` working slot indices into ``ssm_states``.
        u_cache: optional ``[spec_slots, T, HV, V]`` FP32 buffer for ``u`` factors.
        k_cache: optional ``[spec_slots, T, HV, K]`` FP32 buffer for normalized ``k``.
        g_cache: optional ``[spec_slots, T, HV]`` FP32 buffer for cumulative ``alpha``.
        intermediate_state_indices: optional ``[B]`` row indices in ``u/k/g_cache``
            (defaults to ``0..B-1``).
        ancestor_mask: optional ``[T, T]`` or ``[B, T, T]`` bool ancestor mask
            (``True`` iff col ``j`` is an ancestor of row ``i``, including ``j == i``).
            Defaults to a causal lower-triangular linear chain mask.
        scale: optional query scaling factor (defaults to ``K ** -0.5``).
        l2_norm_qk: whether to L2-normalize ``query`` and ``key`` along ``K``.
        l2_norm_eps: epsilon for L2 normalization.

    Returns:
        ``(core_attn_out, u, k_norm, alpha)`` where:
        - ``core_attn_out``: ``[B, T, HV, V]`` in ``value.dtype``
        - ``u``: ``[B, T, HV, V]`` FP32 Bole residual factor
        - ``k_norm``: ``[B, T, HV, K]`` FP32 normalized key
        - ``alpha``: ``[B, T, HV]`` FP32 cumulative path log-decay
    """
    bs, seq_len, num_k_heads, head_k_dim = key.shape
    num_v_heads = value.shape[2]
    device = value.device
    out_dtype = value.dtype
    if scale is None:
        scale = float(head_k_dim**-0.5)

    q_f = _l2_normalize_fp32(query, eps=l2_norm_eps) if l2_norm_qk else query.float()
    k_f = _l2_normalize_fp32(key, eps=l2_norm_eps) if l2_norm_qk else key.float()
    if num_v_heads != num_k_heads:
        repeat = num_v_heads // num_k_heads
        q_f = q_f.repeat_interleave(repeat, dim=2)
        k_f = k_f.repeat_interleave(repeat, dim=2)

    # Transpose to [B, HV, T, D] for batched Cube matmuls.
    q_h = q_f.permute(0, 2, 1, 3).contiguous()  # [B, HV, T, K]
    k_h = k_f.permute(0, 2, 1, 3).contiguous()  # [B, HV, T, K]
    v_h = value.float().permute(0, 2, 1, 3).contiguous()  # [B, HV, T, V]
    g_h = g.float().permute(0, 2, 1).contiguous()  # [B, HV, T]
    beta_h = beta.float().permute(0, 2, 1).contiguous()  # [B, HV, T]

    mask = _prepare_ancestor_mask(ancestor_mask, bs, seq_len, device)  # [B, 1, T, T]
    eye_bool = torch.eye(seq_len, dtype=torch.bool, device=device).view(
        1, 1, seq_len, seq_len
    )
    strict_mask = mask & (~eye_bool)

    # Cumulative log-decay alpha_i = sum_{j in anc(i)} g_j.
    if ancestor_mask is None:
        alpha_h = torch.cumsum(g_h, dim=-1)  # [B, HV, T]
    else:
        alpha_h = torch.matmul(mask.float(), g_h.unsqueeze(-1)).squeeze(-1)

    # Masked path decay E_{i,j} = M_{i,j} * exp(alpha_i - alpha_j); mask before exp
    # so unrelated tree branches with alpha_i > alpha_j never overflow.
    raw_delta = alpha_h.unsqueeze(-1) - alpha_h.unsqueeze(-2)
    safe_delta = torch.where(mask, raw_delta, torch.zeros_like(raw_delta))
    exp_delta = torch.where(mask, torch.exp(safe_delta), torch.zeros_like(safe_delta))

    # Build strictly lower-triangular coupling matrix A and invert (I + A).
    kk = torch.matmul(k_h, k_h.transpose(-2, -1))  # [B, HV, T, T]
    a_mat = torch.where(
        strict_mask,
        beta_h.unsqueeze(-1) * exp_delta * kk,
        torch.zeros_like(kk),
    )
    inv = _invert_unit_lower_triangular(a_mat)  # [B, HV, T, T]

    # Single-read fused projection of pre-verify S_0 against both k and q.
    slot_idx = cache_indices.to(device=device, dtype=torch.int64)
    s0 = ssm_states.index_select(0, slot_idx).float()  # [B, HV, V, K]
    kq = torch.cat((k_h, q_h), dim=2)  # [B, HV, 2T, K]
    sk_sq = torch.matmul(kq, s0.transpose(-2, -1))  # [B, HV, 2T, V]
    sk, sq = sk_sq.split(seq_len, dim=2)

    exp_alpha = torch.exp(alpha_h).unsqueeze(-1)  # [B, HV, T, 1]
    rhs = beta_h.unsqueeze(-1) * (v_h - exp_alpha * sk)  # [B, HV, T, V]
    u_h = torch.matmul(inv, rhs)  # [B, HV, T, V]

    qk = torch.matmul(q_h, k_h.transpose(-2, -1))  # [B, HV, T, T]
    c_mat = exp_delta * qk  # [B, HV, T, T]
    out_h = scale * (exp_alpha * sq + torch.matmul(c_mat, u_h))  # [B, HV, T, V]

    out = out_h.permute(0, 2, 1, 3).contiguous().to(out_dtype)
    u_out = u_h.permute(0, 2, 1, 3).contiguous()  # [B, T, HV, V]
    k_out = k_h.permute(0, 2, 1, 3).contiguous()  # [B, T, HV, K]
    alpha_out = alpha_h.permute(0, 2, 1).contiguous()  # [B, T, HV]

    if u_cache is not None and k_cache is not None and g_cache is not None:
        if intermediate_state_indices is None:
            u_cache[:bs].copy_(u_out)
            k_cache[:bs].copy_(k_out)
            g_cache[:bs].copy_(alpha_out)
        else:
            row_idx = intermediate_state_indices.to(device=device, dtype=torch.int64)
            u_cache.index_copy_(0, row_idx, u_out)
            k_cache.index_copy_(0, row_idx, k_out)
            g_cache.index_copy_(0, row_idx, alpha_out)

    return out, u_out, k_out, alpha_out


if _HAS_TRITON:

    @triton.jit
    def _bole_commit_kernel(
        ssm_ptr,
        u_ptr,
        k_ptr,
        alpha_ptr,
        src_slot_ptr,
        dst_slot_ptr,
        cache_row_ptr,
        step_ptr,
        active_mask_ptr,
        V,
        K,
        S_MAX,
        C_MAX,
        T: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
        NVB: tl.constexpr,
        ss_l,
        ss_s,
        ss_h,
        ss_v,
        ss_k,
        su_l,
        su_s,
        su_t,
        su_h,
        su_v,
        sk_l,
        sk_s,
        sk_t,
        sk_h,
        sk_k,
        sa_l,
        sa_s,
        sa_t,
        sa_h,
        sm_r,
        sm_t,
    ):
        i_l = tl.program_id(0)
        i_r = tl.program_id(1)
        i_hv = tl.program_id(2)
        i_h = i_hv // NVB
        i_vb = i_hv % NVB

        step = tl.load(step_ptr + i_r)
        src_slot = tl.load(src_slot_ptr + i_r)
        dst_slot = tl.load(dst_slot_ptr + i_r)
        cache_row = tl.load(cache_row_ptr + i_r)

        valid = (
            (step >= 0)
            & (step < T)
            & (src_slot >= 0)
            & (src_slot < S_MAX)
            & (dst_slot >= 0)
            & (dst_slot < S_MAX)
            & (cache_row >= 0)
            & (cache_row < C_MAX)
        )
        safe_step = tl.where(valid, step, 0)
        safe_src = tl.where(valid, src_slot, 0)
        safe_dst = tl.where(valid, dst_slot, 0)
        safe_row = tl.where(valid, cache_row, 0)

        v_offs = i_vb * BV + tl.arange(0, BV)
        k_offs = tl.arange(0, BK)
        m_v = v_offs < V
        m_k = k_offs < K
        m_vk = m_v[:, None] & m_k[None, :] & valid

        src_base = i_l * ss_l + safe_src * ss_s + i_h * ss_h
        dst_base = i_l * ss_l + safe_dst * ss_s + i_h * ss_h
        vk_offs = v_offs[:, None] * ss_v + k_offs[None, :] * ss_k

        h = tl.load(ssm_ptr + src_base + vk_offs, mask=m_vk, other=0.0).to(tl.float32)

        a_base = i_l * sa_l + safe_row * sa_s + i_h * sa_h
        alpha_end = tl.load(
            alpha_ptr + a_base + safe_step * sa_t, mask=valid, other=0.0
        ).to(tl.float32)
        h = h * tl.exp(alpha_end)

        u_base = i_l * su_l + safe_row * su_s + i_h * su_h
        k_base = i_l * sk_l + safe_row * sk_s + i_h * sk_h

        for t in range(T):
            act = tl.load(
                active_mask_ptr + i_r * sm_r + t * sm_t, mask=valid, other=0
            )
            is_act = (act != 0) & valid
            alpha_t = tl.load(
                alpha_ptr + a_base + t * sa_t, mask=is_act, other=0.0
            ).to(tl.float32)
            delta = tl.where(is_act, alpha_end - alpha_t, 0.0)
            w = tl.where(is_act, tl.exp(delta), 0.0)
            u_vec = tl.load(
                u_ptr + u_base + t * su_t + v_offs * su_v,
                mask=m_v & is_act,
                other=0.0,
            ).to(tl.float32)
            k_vec = tl.load(
                k_ptr + k_base + t * sk_t + k_offs * sk_k,
                mask=m_k & is_act,
                other=0.0,
            ).to(tl.float32)
            h = h + (w * u_vec)[:, None] * k_vec[None, :]

        tl.store(
            ssm_ptr + dst_base + vk_offs,
            h.to(ssm_ptr.dtype.element_ty),
            mask=m_vk,
        )


def _build_commit_active_mask(
    step_indices: torch.Tensor,
    seq_len: int,
    ancestor_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return ``[R, T]`` int8 mask marking nodes on the accepted path to ``step_indices``."""
    device = step_indices.device
    num_reqs = int(step_indices.shape[0])
    steps = step_indices.to(torch.int64)
    if ancestor_mask is None:
        cols = torch.arange(seq_len, dtype=torch.int64, device=device).unsqueeze(0)
        return ((cols <= steps.unsqueeze(1)) & (steps.unsqueeze(1) >= 0)).to(torch.int8)

    safe_steps = steps.clamp(min=0, max=seq_len - 1)
    if ancestor_mask.dim() == 2:
        picked = ancestor_mask.to(device=device, dtype=torch.bool)[safe_steps]
    elif ancestor_mask.dim() == 3:
        req_idx = torch.arange(num_reqs, dtype=torch.int64, device=device)
        picked = ancestor_mask.to(device=device, dtype=torch.bool)[req_idx, safe_steps]
    else:
        raise ValueError(
            f"Expected ancestor_mask of shape [T, T] or [R, T, T], got {tuple(ancestor_mask.shape)}"
        )
    return (picked & (steps.unsqueeze(1) >= 0)).to(torch.int8).contiguous()


def _bole_commit_pytorch(
    ssm_states: torch.Tensor,
    u_cache: torch.Tensor,
    k_cache: torch.Tensor,
    alpha_cache: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    cache_indices: torch.Tensor,
    step_indices: torch.Tensor,
    active_mask: torch.Tensor,
) -> None:
    """Reference PyTorch implementation of Bole/WY state commit (used on CPU/fallback)."""
    _, s_max, _, _, _ = ssm_states.shape
    c_max = int(u_cache.shape[1])
    seq_len = int(u_cache.shape[2])
    num_reqs = int(src_indices.shape[0])

    for r in range(num_reqs):
        step = int(step_indices[r].item())
        src_slot = int(src_indices[r].item())
        dst_slot = int(dst_indices[r].item())
        cache_row = int(cache_indices[r].item())
        if (
            step < 0
            or step >= seq_len
            or src_slot < 0
            or src_slot >= s_max
            or dst_slot < 0
            or dst_slot >= s_max
            or cache_row < 0
            or cache_row >= c_max
        ):
            continue
        act = active_mask[r].to(torch.bool)  # [T]
        u_r = u_cache[:, cache_row].float().permute(0, 2, 1, 3)  # [L, HV, T, V]
        k_r = k_cache[:, cache_row].float().permute(0, 2, 1, 3)  # [L, HV, T, K]
        alpha_r = alpha_cache[:, cache_row].float().permute(0, 2, 1)  # [L, HV, T]
        alpha_end = alpha_r[:, :, step : step + 1]  # [L, HV, 1]
        raw_delta = alpha_end - alpha_r  # [L, HV, T]
        act_b = act.view(1, 1, seq_len)
        w = torch.where(
            act_b,
            torch.exp(torch.where(act_b, raw_delta, torch.zeros_like(raw_delta))),
            torch.zeros_like(raw_delta),
        )  # [L, HV, T]
        s0 = ssm_states[:, src_slot].float()  # [L, HV, V, K]
        uw = (u_r * w.unsqueeze(-1)).transpose(-2, -1)  # [L, HV, V, T]
        delta_s = torch.matmul(uw, k_r)  # [L, HV, V, K]
        s_new = s0 * torch.exp(alpha_end).unsqueeze(-1) + delta_s
        ssm_states[:, dst_slot].copy_(s_new.to(ssm_states.dtype))


def bole_gdn_commit_state(
    ssm_states: torch.Tensor,
    u_cache: torch.Tensor,
    k_cache: torch.Tensor,
    alpha_cache: torch.Tensor,
    pool_indices: torch.Tensor,
    cache_indices: torch.Tensor,
    step_indices: torch.Tensor,
    *,
    dest_indices: torch.Tensor | None = None,
    ancestor_mask: torch.Tensor | None = None,
    use_triton: bool = True,
) -> None:
    """Commit accepted Bole/WY GDN states from ``(u, k, alpha)`` into ``ssm_states``.

    Reads pre-verify states from ``ssm_states[:, pool_indices]``, applies the exact
    rank-``|anc(i*)|`` update along the accepted linear or tree path, and writes the
    result into ``ssm_states[:, dest_indices]`` (in place when ``dest_indices`` is
    ``None``). Rows with ``step_indices < 0`` are skipped with zero D2H sync.

    Args:
        ssm_states: ``[L, num_slots, HV, V, K]`` temporal state pool.
        u_cache: ``[L, spec_slots, T, HV, V]`` FP32 ``u`` factors from verify.
        k_cache: ``[L, spec_slots, T, HV, K]`` FP32 normalized ``k`` from verify.
        alpha_cache: ``[L, spec_slots, T, HV]`` FP32 cumulative ``alpha`` from verify.
        pool_indices: ``[R]`` source working state slot indices.
        cache_indices: ``[R]`` row indices in ``u_cache / k_cache / alpha_cache``.
        step_indices: ``[R]`` accepted node index in ``[0, T)``, or ``< 0`` to skip.
        dest_indices: optional ``[R]`` destination slot indices (e.g. prefix-cache
            track slots). Defaults to ``pool_indices``.
        ancestor_mask: optional ``[T, T]`` or ``[R, T, T]`` bool tree ancestor mask.
            When ``None``, commits the linear chain prefix ``0..step_indices[r]``.
        use_triton: prefer the fused Triton-Ascend kernel on NPU/CUDA devices.
    """
    num_reqs = int(pool_indices.shape[0])
    if num_reqs == 0 or ssm_states.numel() == 0:
        return

    if dest_indices is None:
        dest_indices = pool_indices
    seq_len = int(u_cache.shape[2])
    active_mask = _build_commit_active_mask(step_indices, seq_len, ancestor_mask)

    if use_triton and _HAS_TRITON and ssm_states.device.type in ("npu", "cuda"):
        num_layers, s_max, num_heads, dim_v, dim_k = ssm_states.shape
        c_max = int(u_cache.shape[1])
        # 32 x 128 FP32 tile = 16 KB, safely under Ascend's 96 KB double-buffered UB.
        bv = min(32, triton.next_power_of_2(dim_v))
        bk = triton.next_power_of_2(dim_k)
        nvb = triton.cdiv(dim_v, bv)
        grid = (num_layers, num_reqs, num_heads * nvb)
        _bole_commit_kernel[grid](
            ssm_states,
            u_cache,
            k_cache,
            alpha_cache,
            pool_indices.to(torch.int64),
            dest_indices.to(torch.int64),
            cache_indices.to(torch.int64),
            step_indices.to(torch.int32),
            active_mask,
            dim_v,
            dim_k,
            s_max,
            c_max,
            seq_len,
            bv,
            bk,
            nvb,
            *ssm_states.stride(),
            *u_cache.stride(),
            *k_cache.stride(),
            *alpha_cache.stride(),
            *active_mask.stride(),
        )
        return

    _bole_commit_pytorch(
        ssm_states,
        u_cache,
        k_cache,
        alpha_cache,
        pool_indices.to(torch.int64),
        dest_indices.to(torch.int64),
        cache_indices.to(torch.int64),
        step_indices.to(torch.int32),
        active_mask,
    )
