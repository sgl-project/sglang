# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU Triton fusions for MOSSImage DiT blocks.

Provides four persistent-grid, UB-tiled Ascend NPU Triton kernels matching the
four hot elementwise/norm/RoPE chains across all 44 MOSSImage DiT blocks:

1. ``moss_situ_softcap_mul_npu`` -- bounded SiTU activation
   ``(4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))`` using
   ``2 * sigmoid(2 * u) - 1`` with explicit per-op BF16 rounding steps (avoiding
   2D LUT gather scalarization on Ascend NPU).
2. ``moss_gated_resnorm_modulate_npu`` -- fused gated residual add
   (``updated = residual + update * gate``), FP32-variance RMSNorm with BF16
   cast-before-weight, and ``y * (1 + scale) + shift``.
3. ``moss_norm_modulate_npu`` -- fused FP32-variance RMSNorm (BF16
   cast-before-weight) + ``y * (1 + scale) + shift``.
4. ``moss_qk_rmsnorm_rope_npu`` -- single-launch persistent token-looped
   head-tiled Q/K RMSNorm (BF16 cast-before-weight) + NeoX rotate-half RoPE
   reading strided fused-QKV slices directly.

All four ops keep the exact reference precision and BF16 rounding boundaries;
because FP32 reduction order and ``tanh`` decomposition can differ from ATen by
up to 1 ULP, callers gate them under ``request_allows_lossless()`` and disable
them when ``SGLANG_ENABLE_DETERMINISTIC_INFERENCE`` is set.
"""

from __future__ import annotations

import math

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional on non-NPU hosts
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on non-Triton hosts
    triton = None
    tl = None

_NPU_PLAIN_FORMATS = (0, 2)  # ACL_FORMAT_NCHW (0), ACL_FORMAT_ND (2)
_HIDDEN_BLOCK_C = 1024
_SITU_BLOCK_C = 2048
_QK_HEAD_DIM = 128
_QK_HALF_DIM = 64
_QK_BLOCK_H = 8
_MAX_GRID = 65535

_NPU_TRITON_READY = False
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_WARMED_SPECS: set[tuple] = set()


def _has_ascend_triton() -> bool:
    """Return True iff Triton's active driver targets Ascend NPU (positive-only cache)."""
    global _NPU_TRITON_READY
    if _NPU_TRITON_READY:
        return True
    if triton is None or not hasattr(torch, "npu") or not torch.npu.is_available():
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        if target.backend == "npu":
            _NPU_TRITON_READY = True
            return True
    except Exception:
        return False
    return False


def _resolve_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.npu.current_device())


def _get_num_vectorcore(dev_idx: int) -> int:
    cached = _NUM_VECTORCORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        nvc = int(props["num_vectorcore"])
        if nvc > 0:
            _NUM_VECTORCORE_CACHE[dev_idx] = nvc
            return nvc
    except Exception:
        pass
    return 40


def _is_plain_npu_tensor(
    t: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    if type(t) not in (torch.Tensor, torch.nn.Parameter):
        return False
    if t.device.type != "npu":
        return False
    if device is not None and t.device != device:
        return False
    if dtype is not None and t.dtype != dtype:
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if t.is_neg():
        return False
    if torch_npu is None or torch_npu.get_npu_format(t) not in _NPU_PLAIN_FORMATS:
        return False
    return True


def _valid_eps(eps: float) -> bool:
    return (
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0.0
    )


def _check_capture_safe(dev_idx: int, spec_key: tuple) -> bool:
    if spec_key in _WARMED_SPECS:
        return True
    with torch.npu.device(dev_idx):
        return not torch.npu.is_current_stream_capturing()


def _valid_mod_2d(
    tensor: torch.Tensor, batch: int, hidden: int, device: torch.device
) -> bool:
    return (
        _is_plain_npu_tensor(tensor, device=device, dtype=torch.bfloat16)
        and tensor.shape == (batch, hidden)
        and tensor.stride(-1) == 1
        and (batch == 1 or tensor.stride(0) >= 0)
    )


def _valid_weight_1d(tensor: torch.Tensor, width: int, device: torch.device) -> bool:
    return (
        _is_plain_npu_tensor(tensor, device=device, dtype=torch.bfloat16)
        and tensor.shape == (width,)
        and tensor.is_contiguous()
    )


# ---------------------------------------------------------------------------
# Predicates
# ---------------------------------------------------------------------------


def can_use_moss_situ_npu(hidden: torch.Tensor, gate: torch.Tensor) -> bool:
    """Return True if ``moss_situ_softcap_mul_npu`` supports ``(hidden, gate)``."""
    if torch.compiler.is_compiling() or not _has_ascend_triton():
        return False
    if not (
        _is_plain_npu_tensor(hidden, dtype=torch.bfloat16)
        and _is_plain_npu_tensor(gate, device=hidden.device, dtype=torch.bfloat16)
    ):
        return False
    if not (
        hidden.ndim == 3
        and hidden.shape == gate.shape
        and hidden.numel() > 0
        and hidden.stride(-1) == 1
        and gate.stride(-1) == 1
        and hidden.stride(1) >= hidden.shape[2]
        and gate.stride(1) >= gate.shape[2]
        and (
            hidden.shape[0] == 1
            or hidden.stride(0) == hidden.shape[1] * hidden.stride(1)
        )
        and (gate.shape[0] == 1 or gate.stride(0) == gate.shape[1] * gate.stride(1))
    ):
        return False
    dev_idx = _resolve_device_index(hidden.device)
    align_key = (hidden.data_ptr() % 16 == 0, gate.data_ptr() % 16 == 0)
    spec_key = ("situ", dev_idx, hidden.shape[-1], align_key)
    return _check_capture_safe(dev_idx, spec_key)


def can_defer_moss_gated_residual_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    """Return True if ``residual + update * gate[:, None]`` can be deferred to NPU resnorm."""
    if torch.compiler.is_compiling() or not _has_ascend_triton():
        return False
    if not _is_plain_npu_tensor(residual, dtype=torch.bfloat16):
        return False
    if not (
        residual.ndim == 3
        and residual.numel() > 0
        and residual.is_contiguous()
        and residual.shape[-1] > 0
    ):
        return False
    batch, _, hidden = residual.shape
    if not (
        _is_plain_npu_tensor(update, device=residual.device, dtype=torch.bfloat16)
        and update.shape == residual.shape
        and update.is_contiguous()
        and _valid_mod_2d(gate, batch, hidden, residual.device)
    ):
        return False
    dev_idx = _resolve_device_index(residual.device)
    align_key = (
        residual.data_ptr() % 16 == 0,
        update.data_ptr() % 16 == 0,
        gate.data_ptr() % 16 == 0,
    )
    return _check_capture_safe(dev_idx, ("resnorm", dev_idx, hidden, True, align_key))


def can_use_moss_gated_resnorm_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> bool:
    """Return True if ``moss_gated_resnorm_modulate_npu`` supports the operands."""
    if not _valid_eps(eps):
        return False
    if not can_defer_moss_gated_residual_npu(residual, update, gate):
        return False
    batch, _, hidden = residual.shape
    dev = residual.device
    if not (
        _valid_weight_1d(weight, hidden, dev)
        and _valid_mod_2d(scale, batch, hidden, dev)
        and _valid_mod_2d(shift, batch, hidden, dev)
    ):
        return False
    dev_idx = _resolve_device_index(dev)
    align_key = (
        residual.data_ptr() % 16 == 0,
        update.data_ptr() % 16 == 0,
        gate.data_ptr() % 16 == 0,
        weight.data_ptr() % 16 == 0,
        scale.data_ptr() % 16 == 0,
        shift.data_ptr() % 16 == 0,
    )
    spec_key = ("resnorm_full", dev_idx, hidden, True, align_key)
    return _check_capture_safe(dev_idx, spec_key)


def can_use_moss_norm_modulate_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> bool:
    """Return True if ``moss_norm_modulate_npu`` supports the operands."""
    if torch.compiler.is_compiling() or not _has_ascend_triton() or not _valid_eps(eps):
        return False
    if not _is_plain_npu_tensor(x, dtype=torch.bfloat16):
        return False
    if not (x.ndim == 3 and x.numel() > 0 and x.is_contiguous() and x.shape[-1] > 0):
        return False
    batch, _, hidden = x.shape
    dev = x.device
    if not (
        _valid_weight_1d(weight, hidden, dev)
        and _valid_mod_2d(scale, batch, hidden, dev)
        and _valid_mod_2d(shift, batch, hidden, dev)
    ):
        return False
    dev_idx = _resolve_device_index(dev)
    align_key = (
        x.data_ptr() % 16 == 0,
        weight.data_ptr() % 16 == 0,
        scale.data_ptr() % 16 == 0,
        shift.data_ptr() % 16 == 0,
    )
    spec_key = ("resnorm_full", dev_idx, hidden, False, align_key)
    return _check_capture_safe(dev_idx, spec_key)


def can_use_moss_qk_rmsnorm_rope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> bool:
    """Return True if ``moss_qk_rmsnorm_rope_npu`` supports the operands."""
    if torch.compiler.is_compiling() or not _has_ascend_triton() or not _valid_eps(eps):
        return False
    if not (
        _is_plain_npu_tensor(q, dtype=torch.bfloat16)
        and _is_plain_npu_tensor(k, device=q.device, dtype=torch.bfloat16)
    ):
        return False
    if not (
        q.ndim == 4
        and q.shape == k.shape
        and q.shape[-1] == _QK_HEAD_DIM
        and q.numel() > 0
    ):
        return False
    dev = q.device
    if not (
        _valid_weight_1d(q_weight, _QK_HEAD_DIM, dev)
        and _valid_weight_1d(k_weight, _QK_HEAD_DIM, dev)
    ):
        return False
    cos_shape = (q.shape[0] * q.shape[1], _QK_HEAD_DIM)
    for cs in (cos, sin):
        if not (
            _is_plain_npu_tensor(cs, device=dev, dtype=torch.bfloat16)
            and cs.shape == cos_shape
            and cs.stride(-1) == 1
            and cs.stride(0) >= _QK_HEAD_DIM
        ):
            return False
    for tensor in (q, k):
        if not (
            tensor.stride(-1) == 1
            and tensor.stride(-2) == _QK_HEAD_DIM
            and tensor.stride(1) >= tensor.shape[2] * _QK_HEAD_DIM
            and (tensor.shape[0] == 1 or tensor.stride(0) >= 0)
        ):
            return False
    dev_idx = _resolve_device_index(dev)
    head_tiles = (q.shape[2] + _QK_BLOCK_H - 1) // _QK_BLOCK_H
    align_key = (
        q.data_ptr() % 16 == 0,
        k.data_ptr() % 16 == 0,
        q_weight.data_ptr() % 16 == 0,
        k_weight.data_ptr() % 16 == 0,
        cos.data_ptr() % 16 == 0,
        sin.data_ptr() % 16 == 0,
    )
    spec_key = ("qk_rope", dev_idx, head_tiles, align_key)
    return _check_capture_safe(dev_idx, spec_key)


# ---------------------------------------------------------------------------
# Triton Kernels (Ascend NPU)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "hidden_row_stride",
            "gate_row_stride",
            "num_programs",
        ]
    )
    def _moss_situ_npu_kernel(
        out_ptr,
        hidden_ptr,
        gate_ptr,
        n_rows,
        hidden_row_stride,
        gate_row_stride,
        num_programs,
        DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES_PER_ROW: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_progs = num_programs.to(tl.int64)
        hrs = hidden_row_stride.to(tl.int64)
        grs = gate_row_stride.to(tl.int64)
        total_tiles = n_rows.to(tl.int64) * TILES_PER_ROW
        offs_c = tl.arange(0, BLOCK_C)

        for t in range(pid, total_tiles, n_progs):
            row = t // TILES_PER_ROW
            tile = t % TILES_PER_ROW
            col = tile * BLOCK_C + offs_c
            mask = col < DIM
            h = tl.load(hidden_ptr + row * hrs + col, mask=mask, other=0.0).to(
                tl.float32
            )
            g = tl.load(gate_ptr + row * grs + col, mask=mask, other=0.0).to(tl.float32)

            # Explicit BF16 rounding boundaries matching eager 9-op SiTU chain.
            gq = (g * 0.25).to(tl.bfloat16).to(tl.float32)
            gt_raw = tl.where(tl.abs(gq) < 1.0e-4, gq, 2.0 * tl.sigmoid(2.0 * gq) - 1.0)
            gt = gt_raw.to(tl.bfloat16).to(tl.float32)
            gs = (4.0 * gt).to(tl.bfloat16).to(tl.float32)
            gsig = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
            gf = (gs * gsig).to(tl.bfloat16).to(tl.float32)

            hs = (h * (1.0 / 25.0)).to(tl.bfloat16).to(tl.float32)
            ht_raw = tl.where(tl.abs(hs) < 1.0e-4, hs, 2.0 * tl.sigmoid(2.0 * hs) - 1.0)
            ht = ht_raw.to(tl.bfloat16).to(tl.float32)
            hf = (25.0 * ht).to(tl.bfloat16).to(tl.float32)

            res = (gf * hf).to(tl.bfloat16)
            res = tl.where(
                (h == h) & (g == g), res, tl.full([BLOCK_C], float("nan"), tl.bfloat16)
            )
            tl.store(out_ptr + row * DIM + col, res, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "seq_len",
            "stride_g",
            "stride_sc",
            "stride_sh",
            "eps",
            "num_programs",
        ]
    )
    def _moss_resnorm_modulate_npu_kernel(
        out_ptr,
        res_out_ptr,
        res_ptr,
        upd_ptr,
        gate_ptr,
        w_ptr,
        scale_ptr,
        shift_ptr,
        n_rows,
        seq_len,
        stride_g,
        stride_sc,
        stride_sh,
        eps,
        num_programs,
        DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_progs = num_programs.to(tl.int64)
        m64 = n_rows.to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        sg64 = stride_g.to(tl.int64)
        ssc64 = stride_sc.to(tl.int64)
        ssh64 = stride_sh.to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        num_tiles: tl.constexpr = (DIM + BLOCK_C - 1) // BLOCK_C

        for row in range(pid, m64, n_progs):
            b_idx = row // seq64
            row_base = row * DIM
            g_base = b_idx * sg64
            sc_base = b_idx * ssc64
            sh_base = b_idx * ssh64

            ssum = tl.zeros((1,), dtype=tl.float32)
            for ti in tl.static_range(num_tiles):
                col = ti * BLOCK_C + offs_c
                mask = col < DIM
                if HAS_RESIDUAL:
                    r = tl.load(res_ptr + row_base + col, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    u = tl.load(upd_ptr + row_base + col, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    g = tl.load(gate_ptr + g_base + col, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    # Bit-exact vs residual + (update * gate).to(bf16)
                    x_bf16 = (r + (u * g).to(tl.bfloat16).to(tl.float32)).to(
                        tl.bfloat16
                    )
                    tl.store(res_out_ptr + row_base + col, x_bf16, mask=mask)
                    xf = x_bf16.to(tl.float32)
                else:
                    xf = tl.load(res_ptr + row_base + col, mask=mask, other=0.0).to(
                        tl.float32
                    )
                xf = tl.where(mask, xf, 0.0)
                ssum += tl.sum(xf * xf, axis=0)

            rstd = tl.rsqrt(ssum / DIM + eps)

            for ti in tl.static_range(num_tiles):
                col = ti * BLOCK_C + offs_c
                mask = col < DIM
                if HAS_RESIDUAL:
                    xf = tl.load(res_out_ptr + row_base + col, mask=mask, other=0.0).to(
                        tl.float32
                    )
                else:
                    xf = tl.load(res_ptr + row_base + col, mask=mask, other=0.0).to(
                        tl.float32
                    )
                w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
                sc = tl.load(scale_ptr + sc_base + col, mask=mask, other=0.0).to(
                    tl.float32
                )
                sh = tl.load(shift_ptr + sh_base + col, mask=mask, other=0.0).to(
                    tl.float32
                )
                yn = (
                    ((xf * rstd).to(tl.bfloat16).to(tl.float32) * w)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                out = (yn * (1.0 + sc).to(tl.bfloat16).to(tl.float32)).to(
                    tl.bfloat16
                ).to(tl.float32) + sh
                tl.store(out_ptr + row_base + col, out.to(tl.bfloat16), mask=mask)

    @triton.jit(
        do_not_specialize=[
            "q_batch_stride",
            "q_tok_stride",
            "k_batch_stride",
            "k_tok_stride",
            "cos_row_stride",
            "sin_row_stride",
            "seq_len",
            "n_toks",
            "nheads",
            "eps",
            "num_programs",
        ]
    )
    def _moss_qk_norm_rope_npu_kernel(
        qo_ptr,
        ko_ptr,
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_batch_stride,
        q_tok_stride,
        k_batch_stride,
        k_tok_stride,
        cos_row_stride,
        sin_row_stride,
        seq_len,
        n_toks,
        nheads,
        eps,
        num_programs,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HEAD_TILES: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_progs = num_programs.to(tl.int64)
        qbs = q_batch_stride.to(tl.int64)
        qts = q_tok_stride.to(tl.int64)
        kbs = k_batch_stride.to(tl.int64)
        kts = k_tok_stride.to(tl.int64)
        crs = cos_row_stride.to(tl.int64)
        srs = sin_row_stride.to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        nh64 = nheads.to(tl.int64)

        offs_h = tl.arange(0, BLOCK_H)
        offs_half = tl.arange(0, HALF_DIM)

        qw0 = tl.load(qw_ptr + offs_half).to(tl.float32)
        qw1 = tl.load(qw_ptr + HALF_DIM + offs_half).to(tl.float32)
        kw0 = tl.load(kw_ptr + offs_half).to(tl.float32)
        kw1 = tl.load(kw_ptr + HALF_DIM + offs_half).to(tl.float32)

        total_work = n_toks.to(tl.int64) * HEAD_TILES
        for w in range(pid, total_work, n_progs):
            tok = w // HEAD_TILES
            ht = w % HEAD_TILES
            b_idx = tok // seq64
            s_idx = tok % seq64
            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < nheads

            c0 = tl.load(cos_ptr + tok * crs + offs_half).to(tl.float32)
            c1 = tl.load(cos_ptr + tok * crs + HALF_DIM + offs_half).to(tl.float32)
            s0 = tl.load(sin_ptr + tok * srs + offs_half).to(tl.float32)
            s1 = tl.load(sin_ptr + tok * srs + HALF_DIM + offs_half).to(tl.float32)

            out_base = (tok * nh64 + h_idx[:, None].to(tl.int64)) * HEAD_DIM
            q_base = b_idx * qbs + s_idx * qts + h_idx[:, None].to(tl.int64) * HEAD_DIM
            k_base = b_idx * kbs + s_idx * kts + h_idx[:, None].to(tl.int64) * HEAD_DIM

            # Q: RMSNorm (cast-before-weight) + NeoX rotate-half RoPE
            q0 = tl.load(
                q_ptr + q_base + offs_half[None, :], mask=h_mask[:, None], other=0.0
            ).to(tl.float32)
            q1 = tl.load(
                q_ptr + q_base + HALF_DIM + offs_half[None, :],
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            qr = tl.rsqrt(
                (tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1)) / HEAD_DIM + eps
            )
            qn0 = (
                ((q0 * qr[:, None]).to(tl.bfloat16).to(tl.float32) * qw0[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            qn1 = (
                ((q1 * qr[:, None]).to(tl.bfloat16).to(tl.float32) * qw1[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            qo0 = (qn0 * c0[None, :]).to(tl.bfloat16).to(tl.float32) - (
                qn1 * s0[None, :]
            ).to(tl.bfloat16).to(tl.float32)
            qo1 = (qn1 * c1[None, :]).to(tl.bfloat16).to(tl.float32) + (
                qn0 * s1[None, :]
            ).to(tl.bfloat16).to(tl.float32)
            tl.store(
                qo_ptr + out_base + offs_half[None, :],
                qo0.to(tl.bfloat16),
                mask=h_mask[:, None],
            )
            tl.store(
                qo_ptr + out_base + HALF_DIM + offs_half[None, :],
                qo1.to(tl.bfloat16),
                mask=h_mask[:, None],
            )

            # K: RMSNorm (cast-before-weight) + NeoX rotate-half RoPE
            k0 = tl.load(
                k_ptr + k_base + offs_half[None, :], mask=h_mask[:, None], other=0.0
            ).to(tl.float32)
            k1 = tl.load(
                k_ptr + k_base + HALF_DIM + offs_half[None, :],
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            kr = tl.rsqrt(
                (tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1)) / HEAD_DIM + eps
            )
            kn0 = (
                ((k0 * kr[:, None]).to(tl.bfloat16).to(tl.float32) * kw0[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            kn1 = (
                ((k1 * kr[:, None]).to(tl.bfloat16).to(tl.float32) * kw1[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            ko0 = (kn0 * c0[None, :]).to(tl.bfloat16).to(tl.float32) - (
                kn1 * s0[None, :]
            ).to(tl.bfloat16).to(tl.float32)
            ko1 = (kn1 * c1[None, :]).to(tl.bfloat16).to(tl.float32) + (
                kn0 * s1[None, :]
            ).to(tl.bfloat16).to(tl.float32)
            tl.store(
                ko_ptr + out_base + offs_half[None, :],
                ko0.to(tl.bfloat16),
                mask=h_mask[:, None],
            )
            tl.store(
                ko_ptr + out_base + HALF_DIM + offs_half[None, :],
                ko1.to(tl.bfloat16),
                mask=h_mask[:, None],
            )


# ---------------------------------------------------------------------------
# Public Launch Wrappers
# ---------------------------------------------------------------------------


def moss_situ_softcap_mul_npu(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Evaluate MOSSImage SiTU on Ascend NPU for BF16 ``[B, S, D]`` operands."""
    if not can_use_moss_situ_npu(hidden, gate):
        raise ValueError(
            "moss_situ_softcap_mul_npu requires matching Ascend NPU BF16 [B, S, D] "
            "plain-ND tensors with dense rows."
        )
    dim = hidden.shape[-1]
    n_rows = hidden.shape[0] * hidden.shape[1]
    block_c = (
        _SITU_BLOCK_C if dim >= _SITU_BLOCK_C else max(16, triton.next_power_of_2(dim))
    )
    tiles_per_row = (dim + block_c - 1) // block_c
    total_tiles = n_rows * tiles_per_row
    dev_idx = _resolve_device_index(hidden.device)
    grid = min(_get_num_vectorcore(dev_idx), total_tiles, _MAX_GRID)

    out = torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    with torch.npu.device(dev_idx):
        _moss_situ_npu_kernel[(grid,)](
            out,
            hidden,
            gate,
            n_rows,
            hidden.stride(1),
            gate.stride(1),
            grid,
            DIM=dim,
            BLOCK_C=block_c,
            TILES_PER_ROW=tiles_per_row,
        )
    align_key = (hidden.data_ptr() % 16 == 0, gate.data_ptr() % 16 == 0)
    _WARMED_SPECS.add(("situ", dev_idx, dim, align_key))
    return out


def moss_gated_resnorm_modulate_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused gated residual add + RMSNorm (cast-before-weight) + modulate on NPU."""
    if not can_use_moss_gated_resnorm_npu(
        residual, update, gate, weight, scale, shift, eps=eps
    ):
        raise ValueError(
            "moss_gated_resnorm_modulate_npu requires contiguous Ascend NPU BF16 "
            "plain-ND tensors with matching shapes and finite eps > 0."
        )
    batch, seq_len, hidden = residual.shape
    n_rows = batch * seq_len
    block_c = (
        _HIDDEN_BLOCK_C
        if hidden >= _HIDDEN_BLOCK_C
        else max(16, triton.next_power_of_2(hidden))
    )
    dev_idx = _resolve_device_index(residual.device)
    grid = min(_get_num_vectorcore(dev_idx), n_rows, _MAX_GRID)

    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    with torch.npu.device(dev_idx):
        _moss_resnorm_modulate_npu_kernel[(grid,)](
            output,
            residual_out,
            residual,
            update,
            gate,
            weight,
            scale,
            shift,
            n_rows,
            seq_len,
            gate.stride(0) if batch > 1 else 0,
            scale.stride(0) if batch > 1 else 0,
            shift.stride(0) if batch > 1 else 0,
            float(eps),
            grid,
            DIM=hidden,
            BLOCK_C=block_c,
            HAS_RESIDUAL=True,
        )
    defer_align = (
        residual.data_ptr() % 16 == 0,
        update.data_ptr() % 16 == 0,
        gate.data_ptr() % 16 == 0,
    )
    full_align = (
        *defer_align,
        weight.data_ptr() % 16 == 0,
        scale.data_ptr() % 16 == 0,
        shift.data_ptr() % 16 == 0,
    )
    _WARMED_SPECS.add(("resnorm", dev_idx, hidden, True, defer_align))
    _WARMED_SPECS.add(("resnorm_full", dev_idx, hidden, True, full_align))
    return output, residual_out


def moss_norm_modulate_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused RMSNorm (cast-before-weight) + modulate on Ascend NPU."""
    if not can_use_moss_norm_modulate_npu(x, weight, scale, shift, eps=eps):
        raise ValueError(
            "moss_norm_modulate_npu requires contiguous Ascend NPU BF16 plain-ND "
            "tensors with matching shapes and finite eps > 0."
        )
    batch, seq_len, hidden = x.shape
    n_rows = batch * seq_len
    block_c = (
        _HIDDEN_BLOCK_C
        if hidden >= _HIDDEN_BLOCK_C
        else max(16, triton.next_power_of_2(hidden))
    )
    dev_idx = _resolve_device_index(x.device)
    grid = min(_get_num_vectorcore(dev_idx), n_rows, _MAX_GRID)

    output = torch.empty_like(x)
    with torch.npu.device(dev_idx):
        _moss_resnorm_modulate_npu_kernel[(grid,)](
            output,
            output,
            x,
            x,
            scale,
            weight,
            scale,
            shift,
            n_rows,
            seq_len,
            0,
            scale.stride(0) if batch > 1 else 0,
            shift.stride(0) if batch > 1 else 0,
            float(eps),
            grid,
            DIM=hidden,
            BLOCK_C=block_c,
            HAS_RESIDUAL=False,
        )
    align_key = (
        x.data_ptr() % 16 == 0,
        weight.data_ptr() % 16 == 0,
        scale.data_ptr() % 16 == 0,
        shift.data_ptr() % 16 == 0,
    )
    _WARMED_SPECS.add(("resnorm_full", dev_idx, hidden, False, align_key))
    return output


def moss_qk_rmsnorm_rope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch persistent Q/K RMSNorm + NeoX rotate-half RoPE on Ascend NPU."""
    if not can_use_moss_qk_rmsnorm_rope_npu(
        q, k, q_weight, k_weight, cos, sin, eps=eps
    ):
        raise ValueError(
            "moss_qk_rmsnorm_rope_npu requires Ascend NPU BF16 [B, S, H, 128] "
            "plain-ND Q/K tensors with matching cos/sin tables and finite eps > 0."
        )
    batch, seq_len, nheads, _ = q.shape
    n_toks = batch * seq_len
    head_tiles = (nheads + _QK_BLOCK_H - 1) // _QK_BLOCK_H
    total_work = n_toks * head_tiles
    dev_idx = _resolve_device_index(q.device)
    grid = min(_get_num_vectorcore(dev_idx), total_work, _MAX_GRID)

    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    with torch.npu.device(dev_idx):
        _moss_qk_norm_rope_npu_kernel[(grid,)](
            q_out,
            k_out,
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            q.stride(0) if batch > 1 else 0,
            q.stride(1),
            k.stride(0) if batch > 1 else 0,
            k.stride(1),
            cos.stride(0),
            sin.stride(0),
            seq_len,
            n_toks,
            nheads,
            float(eps),
            grid,
            HEAD_DIM=_QK_HEAD_DIM,
            HALF_DIM=_QK_HALF_DIM,
            BLOCK_H=_QK_BLOCK_H,
            HEAD_TILES=head_tiles,
        )
    align_key = (
        q.data_ptr() % 16 == 0,
        k.data_ptr() % 16 == 0,
        q_weight.data_ptr() % 16 == 0,
        k_weight.data_ptr() % 16 == 0,
        cos.data_ptr() % 16 == 0,
        sin.data_ptr() % 16 == 0,
    )
    _WARMED_SPECS.add(("qk_rope", dev_idx, head_tiles, align_key))
    return q_out, k_out


__all__ = [
    "can_defer_moss_gated_residual_npu",
    "can_use_moss_gated_resnorm_npu",
    "can_use_moss_norm_modulate_npu",
    "can_use_moss_qk_rmsnorm_rope_npu",
    "can_use_moss_situ_npu",
    "moss_gated_resnorm_modulate_npu",
    "moss_norm_modulate_npu",
    "moss_qk_rmsnorm_rope_npu",
    "moss_situ_softcap_mul_npu",
]
