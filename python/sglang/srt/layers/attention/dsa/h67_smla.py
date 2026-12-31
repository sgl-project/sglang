"""H67: GLM-5.3-Flash sparse MLA decode core (TP4: 16 heads, nope-only 512, FP8 Q/KV) in place of trtllm-gen's
sparse MLA decode on the DSA trtllm route (SGLANG_OPT_DSA_FUSED_SPARSE_MLA=1), with trtllm-gen's FP8 P: per 128-token tile,
P = e4m3(ex2(s * scale_log2 - running max) * 448), FP32 accumulation (h67_smla.cuh). The split merge either runs as
its own kernel (BF16 [rows, 16, 512] like trtllm-gen's output) or, with SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV=1, inside the W_UV
projection (h67_mvc: merge + w_vc in one clustered kernel writing the o_proj input; the merged latent is rounded to
BF16 first, as the stock bmm reads it).

Rows per call: 1..32 (decode, draft decode, draft extend, target verify); other calls stay on trtllm-gen."""

import logging
import math
import os
from functools import cache
from pathlib import Path

import torch

from sglang.srt.presets.glm53_flash import C1, TP8_C1, TP16_C1, log_dispatch_once

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA", "0").strip() not in ("", "0")
# SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV: 1 = the split merge runs inside the W_UV projection (h67_mvc; v1 H67_MVC=1),
# 2 = 1 + h67_muv with 64-wide v slices (v1 H67_MVC=1 + H138_UV=4).
_W_UV_ENV = os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV", "0").strip()
_W_UV = int(_W_UV_ENV) if _W_UV_ENV.isdigit() else 0
MVC = ENABLED and _W_UV != 0
# flags: 1 fma-form exponent, 2 l from quantized P, 4 running max, 8 BF16 normalized partials, 16 FP16 P (no FP8),
# 32 own 128-token tile max, 64 log2(p_scale) folded into the bias, 128 two CTAs per SM (T 128). Default 65 at T 128 =
# trtllm-gen P quantization: P = e4m3(ex2(fma(s, scale, log2(448) - m*scale))), m = the 128-token tile max.
# Fixed at the v1 default 97 (1 | 32 | 64); SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BULK_KV_GATHER=1 adds 512 (H121 bulk KV row
# gather; v1 H67_FLAGS=609).
FLAGS = 97 | (512 if os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BULK_KV_GATHER", "0").strip() not in ("", "0") else 0)
P_SCALE = float(os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_P_SCALE", "448"))
# H138 flag 1024 (CM): the row's KV splits run as one thread-block cluster (T 256, <= 16 splits, rows <= 16) and merge
# in DSMEM inside the core, which writes the merged BF16 latent (= h67_merge, bit-identical); with SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV
# the W_UV projection then runs as h67_uv (no merge, no cluster; bit-identical to h67_mvc). Other calls: unchanged.
CM = ENABLED and bool(FLAGS & 1024) and not (FLAGS & 8)
# H138 UV mode 1 (not reachable from env in v2): instead of h67_mvc (split merge + split-K W_UV + cluster
# DSMEM reduce), run h67_merge (the same merge, its own kernel) and h67_uv (full-K W_UV per (head, 32-wide v slice),
# no cluster): bit-identical to h67_mvc (kb-h138 K8/K10), ~1.3-2.5 us shorter per call at TP8 6 rows. Rows <= 16.
_UV_MODE = 4 if _W_UV == 2 else 0
# 1: h67_merge + h67_uv; 2: same, the merge kernel at 128 threads x 4 values (merge flag 4096); 3 / 4: h67_muv (merge +
# W_UV per (v slice 32 / 64, head, row), one kernel, no cluster). All bit-identical to h67_mvc.
UV = MVC and _UV_MODE in (1, 2) and not (FLAGS & 8)
UV_MERGE_FLAGS = 4096 if (UV and _UV_MODE == 2) else 0
# SM103 TP4, six query rows, 17 KV splits. Share W_UV across 2 or 3 rows.
_DIRECT = os.environ.get("SGLANG_OPT_DSA_TP4_DIRECT", "0") == "1"
_MUV_WARP = os.environ.get("SGLANG_OPT_DSA_MUV_WARP", "0") == "1"
_MUV_ROWS = int(os.environ.get("SGLANG_OPT_DSA_MUV_ROWS", "1"))
if _MUV_ROWS not in (1, 2, 3):
    raise ValueError("SGLANG_OPT_DSA_MUV_ROWS must be 1, 2, or 3")
MUV_VS = {3: 32, 4: 64}.get(_UV_MODE, 0) if (MVC and not (FLAGS & 8)) else 0
# Tokens per CTA (KV split): "auto" = 256 (2 tiles, own-tile max) for rows >= the big-rows bound, else 128. Bound:
# SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BIG_ROWS (10) at 16 heads/rank (TP4: T256 faster at 12 rows, T128 at 1-6), _BIG_ROWS8 (4) at 8 heads
# (TP8: T256 faster at 6 and 12 rows, T128 at 1; bench r5).
_TOK_ENV = os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_TOKENS_PER_CTA", "auto").strip()
TOKENS = 0 if _TOK_ENV == "auto" else int(_TOK_ENV)
BIG_ROWS = int(os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BIG_ROWS", "10"))
BIG_ROWS8 = int(os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BIG_ROWS_8_HEADS", "4"))


def _tokens(rows, nh=16):
    return TOKENS if TOKENS else (256 if rows >= (BIG_ROWS8 if nh == 8 else BIG_ROWS) else 128)
# SGLANG_OPT_DSA_FUSED_SPARSE_MLA_L2_PREFETCH=1: the core prefetches the layer's o_proj and W_UV weights into L2 before its PDL wait.
PREFETCH = ENABLED and os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_L2_PREFETCH", "0").strip() not in ("", "0")
_SPLIT_DRAFT = os.environ.get("SGLANG_OPT_DSA_TP4_SPLIT_DRAFT", "0") == "1"
WARPS = int(os.environ.get("SGLANG_OPT_DSA_FUSED_SPARSE_MLA_WARPS", "8"))
MAX_ROWS = 32
HEADS, DIM, VDIM = 16, 512, 256  # HEADS: the most heads per rank (TP4); TP8 runs 8
_HEADS_OK = (8, 16)
LOG2E = 1.0 / math.log(2.0)

# The deferred merge: set by forward_absorb_core around attn_mqa when the W_UV bmm that follows is the plain BF16
# torch.bmm; the backend then leaves the merge to project_mla_values (consume()).
DEFER = [False]
# (o_proj weight, w_vc) of the layer whose attn_mqa runs now; set by forward_absorb_core.
PF_WEIGHTS = [None]
_PENDING = [None]
_LOGGED = [False, False, False]


@cache
def _module():
    import sglang
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "h67_smla",
        cuda_files=[str(Path(__file__).with_suffix(".cuh"))],
        cuda_wrappers=[
            ("run", "h67_smla::Binding::run"),
            ("merge", "h67_smla::Binding::merge"),
            ("mvc", "h67_smla::Binding::mvc"),
            ("run_cm", "h67_smla::Binding::run_cm"),
            ("uv", "h67_smla::Binding::uv"),
            ("muv", "h67_smla::Binding::muv"),
        ],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )


_BUFS = {}


def _buffers(device, cols):
    key = (device, cols)
    b = _BUFS.get(key)
    if b is None:
        splits = -(-cols // 128)  # the most splits any T uses
        b = (
            torch.empty(MAX_ROWS * splits * HEADS * DIM, dtype=torch.float32, device=device),
            torch.empty(MAX_ROWS * splits * HEADS * 2, dtype=torch.float32, device=device),
            splits,
        )
        _BUFS[key] = b
    return b


_TP16_MUV = (
    TP16_C1 and os.environ.get("SGLANG_OPT_DSA_TP16_PACKED_MUV", "0") == "1"
    and FLAGS == 609 and MUV_VS == 64 and WARPS == 8
)


def _tp16_call(q, rows, cols, nh):
    return (
        _TP16_MUV and DEFER[0] and nh == 4 and q.shape[-2] == nh
        and rows in (1, 6) and cols in (2051, 2052) and _tokens(rows, nh) == 128
        and torch.cuda.get_device_capability(q.device) == (10, 3)
    )


def eligible(q, kv_cache, page_table, lens, kv_cache_dim, num_heads, kernel_heads, qk_rope_head_dim):
    return (
        ENABLED
        and (TP16_C1 or num_heads in _HEADS_OK)
        and kernel_heads == num_heads
        and qk_rope_head_dim == 0
        and kv_cache_dim == DIM
        and lens is not None
        and q.dtype == torch.float8_e4m3fn
        and kv_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        and q.shape[-1] == DIM
        and 1 <= q.shape[0] <= MAX_ROWS
        and page_table.dtype == torch.int32
        and page_table.dim() == 2
        and page_table.stride(-1) == 1
        and page_table.shape[0] == q.shape[0]
        and lens.shape[0] >= q.shape[0]
        and page_table.shape[1] <= 128 * 17
        and (
            not TP16_C1 or num_heads in _HEADS_OK or
            (num_heads == 4 and _tp16_call(q, q.shape[0], page_table.shape[1], num_heads))
        )
    )


def forward(q, kv_cache, page_table, lens, bmm1_scale, bmm2_scale=1.0):
    """q [rows, 1, 16, 512] (or [rows, 16, 512]) FP8; kv_cache: the layer pool (512 B per slot); page_table [rows,
    cols] int32 slots; lens [rows] int32 -> out [rows, 1, 16, 512] BF16 (or the deferred-merge placeholder)."""
    if _PENDING[0] is not None:
        raise RuntimeError("H67: a deferred sparse MLA merge was not consumed by the W_UV projection")
    rows, cols = q.shape[0], page_table.shape[1]
    nh = q.shape[-2]
    if CM and rows <= 16 and cols <= 256 * 16:
        out = torch.empty((rows, 1, nh, DIM), dtype=torch.bfloat16, device=q.device)
        _module().run_cm(
            q.reshape(rows, nh * DIM).view(torch.uint8),
            kv_cache.view(torch.uint8).reshape(-1),
            page_table,
            lens[:rows],
            out.view(rows, nh * DIM),
            float(bmm1_scale) * LOG2E,
            P_SCALE,
            float(bmm2_scale),
            FLAGS,
            0,
        )
        if MVC and DEFER[0]:
            _PENDING[0] = ("cm", out.data_ptr(), rows, out)
        if not _LOGGED[2]:
            _LOGGED[2] = True
            logger.info(f"H138 CM sparse MLA core in use (cluster merge, T 256, rows {rows}, heads {nh}, flags {FLAGS}, W_UV h67_uv {MVC and DEFER[0]})")
        return out
    partial, stats, _ = _buffers(q.device, cols)
    tok = _tokens(rows, nh)
    splits = -(-cols // tok)
    mod = _module()
    sl = float(bmm1_scale) * LOG2E
    pf = [0, 0, 0, 0]
    if PREFETCH and PF_WEIGHTS[0] is not None:
        for i, t in enumerate(PF_WEIGHTS[0][:2]):
            if t is not None and t.is_cuda and t.is_contiguous():
                pf[2 * i], pf[2 * i + 1] = t.data_ptr(), t.numel() * t.element_size()
    core_flags = FLAGS
    if (
        _TP8_DIRECT_R6 and nh == 8 and rows == 6 and tok == 256 and splits == 9
        and torch.cuda.get_device_capability(q.device) == (10, 3)
    ):
        core_flags |= 4194304
        if "direct-r6" not in _PACKED_LOGGED:
            _PACKED_LOGGED.add("direct-r6")
            logger.info("H67 TP8 direct gather rows=6 splits=9 tokens=256")
    if (
        _TP8_PACKED_MUV and nh == 8 and rows == 1 and tok == 128 and splits == 17
        and torch.cuda.get_device_capability(q.device) == (10, 3)
    ):
        core_flags |= 4194304
    if _tp16_call(q, rows, cols, nh):
        core_flags |= 4194304
    if (
        _DIRECT and FLAGS == 609 and rows in (1, 6) and splits == 17 and nh == 16
        and tok == 128 and WARPS == 8 and torch.cuda.get_device_capability(q.device) == (10, 3)
    ):
        core_flags |= 65536
        # The one-row grid has just 17 CTAs. Two independent groups of
        # eight heads reuse the same KV slots and write disjoint partials.
        # Six-row verification is faster with one group per slot tile.
        if _SPLIT_DRAFT and rows == 1:
            core_flags |= 393216
    mod.run(
        q.reshape(rows, nh * DIM).view(torch.uint8),
        kv_cache.view(torch.uint8).reshape(-1),
        page_table,
        lens[:rows],
        partial,
        stats,
        sl,
        P_SCALE,
        tok,
        WARPS,
        core_flags,
        0,
        *pf,
    )
    out = torch.empty((rows, 1, nh, DIM), dtype=torch.bfloat16, device=q.device)
    if MVC and DEFER[0] and not (UV and rows <= 16):
        _PENDING[0] = (out.data_ptr(), rows, splits, float(bmm2_scale), sl, partial, stats)
        if not _LOGGED[1]:
            _LOGGED[1] = True
            logger.info("H67 sparse MLA: merge deferred to W_UV (h67_mvc) in use")
        return out
    uv_now = UV and DEFER[0] and rows <= 16
    mod.merge(partial, stats, out.view(rows, nh * DIM), rows, splits, float(bmm2_scale), sl,
              FLAGS | (UV_MERGE_FLAGS if uv_now else 0))
    if uv_now:
        _PENDING[0] = ("cm", out.data_ptr(), rows, out)
        if not _LOGGED[2]:
            _LOGGED[2] = True
            logger.info(f"H138 UV in use: h67_merge + h67_uv in place of h67_mvc (rows {rows}, heads {nh}, tokens {tok})")
    if not _LOGGED[0]:
        _LOGGED[0] = True
        logger.info(f"H67 sparse MLA core in use (tokens {tok} at {rows} rows, auto={TOKENS == 0}, warps {WARPS}, flags {FLAGS}, p_scale {P_SCALE})")
    return out


_PACKED_MUV = (
    C1 and os.environ.get("SGLANG_OPT_DSA_TP4_PACKED_MUV", "0") == "1"
    and MUV_VS == 64 and FLAGS == 609
)
_TP8_PACKED_MUV = (
    TP8_C1 and os.environ.get("SGLANG_OPT_DSA_TP8_PACKED_MUV", "0") == "1"
    and FLAGS == 609 and MUV_VS == 64 and WARPS == 8
)
_TP8_DIRECT_R6 = _TP8_PACKED_MUV and os.environ.get("SGLANG_OPT_DSA_TP8_DIRECT_R6", "0") == "1"
_PACKED_LOGGED = set()


def pack_muv_weight(w):
    """One extra 256 KiB per local head, built before graph capture."""
    if (
        not C1 or not w.is_cuda or w.dtype != torch.bfloat16
        or len(w.shape) != 3 or w.shape[1:] != (512, 256)
        or not (
            (_PACKED_MUV and w.shape[0] == 16)
            or (_TP8_PACKED_MUV and w.shape[0] == 8)
            or (_TP16_MUV and w.shape[0] == 4)
        )
        or w.stride() != (131072, 1, 512)
        or torch.cuda.get_device_capability(w.device) != (10, 3)
    ):
        return None
    return (
        w.detach().transpose(1, 2).view(w.shape[0], 32, 8, 16, 4, 4, 2)
        .permute(0, 1, 3, 2, 5, 4, 6).contiguous()
        .view(w.shape[0], 256, 512).transpose(1, 2)
    )


def consume(attn_output, w_vc, out, packed_w_vc=None):
    """In project_mla_values: if the backend deferred the merge of ``attn_output``, run merge + W_UV into ``out``
    [rows, 16*256] BF16 and return True."""
    pend = _PENDING[0]
    if pend is None:
        return False
    if pend[0] == "cm":
        _, ptr, rows, lat = pend
        if ptr != attn_output.data_ptr() or attn_output.shape[0] != rows:
            raise RuntimeError("H138: deferred W_UV input does not match the CM core output")
        _PENDING[0] = None
        _module().uv(lat.view(rows, -1), w_vc, out, rows, 0)
        return True
    ptr, rows, splits, bmm2, sl, partial, stats = pend
    if ptr != attn_output.data_ptr() or attn_output.shape[0] != rows:
        raise RuntimeError("H67: deferred merge does not match the W_UV input")
    _PENDING[0] = None
    if MUV_VS:
        if not _LOGGED[2]:
            _LOGGED[2] = True
            logger.info(f"H138 MUV in use: h67_muv (v slice {MUV_VS}) in place of h67_mvc (rows {rows}, splits {splits})")
        flags = FLAGS
        # Warp-parallel statistics help the one-row draft. Verification
        # benefits from grouping three rows and a thread-local denominator.
        warp_merge = _MUV_WARP and rows == 1
        if (
            (warp_merge or (_MUV_ROWS != 1 and rows == 6)) and MUV_VS == 64 and rows in (1, 6) and splits == 17
            and w_vc.shape == (16, 512, 256) and w_vc.stride() == (131072, 1, 512)
            and torch.cuda.get_device_capability(out.device) == (10, 3)
        ):
            flags |= 32768 if warp_merge else (_MUV_ROWS - 1) * 8192
        if (
            _PACKED_MUV and packed_w_vc is not None and rows in (1, 6) and splits == 17
            and packed_w_vc.device == w_vc.device == out.device
            and w_vc.dtype == packed_w_vc.dtype == torch.bfloat16
            and w_vc.shape == packed_w_vc.shape == (16, 512, 256)
            and w_vc.stride() == packed_w_vc.stride() == (131072, 1, 512)
            and torch.cuda.get_device_capability(out.device) == (10, 3)
        ):
            flags = FLAGS | 2097152
            w_vc = packed_w_vc
            if rows not in _PACKED_LOGGED:
                _PACKED_LOGGED.add(rows)
                logger.info("H67 TP4 packed MUV active at %d row(s)", rows)
        vs = MUV_VS
        if (
            _TP8_PACKED_MUV and packed_w_vc is not None
            and ((rows == 1 and splits == 17) or (rows == 6 and splits == 9))
            and w_vc.shape == packed_w_vc.shape == (8, 512, 256)
            and packed_w_vc.device == w_vc.device == out.device
            and w_vc.dtype == packed_w_vc.dtype == torch.bfloat16
            and w_vc.stride() == packed_w_vc.stride() == (131072, 1, 512)
            and torch.cuda.get_device_capability(out.device) == (10, 3)
        ):
            vs = 64 if rows == 1 else 32
            flags, w_vc = FLAGS | 4194304, packed_w_vc
            if (rows, splits) not in _PACKED_LOGGED:
                _PACKED_LOGGED.add((rows, splits))
                logger.info("H67 TP8 packed MUV rows=%d splits=%d slice=%d", rows, splits, vs)
        if (
            _TP16_MUV and packed_w_vc is not None and rows in (1, 6) and splits == 17
            and w_vc.shape[0] == 4 and w_vc.shape == packed_w_vc.shape
            and w_vc.shape[1:] == (512, 256) and packed_w_vc.device == w_vc.device == out.device
            and w_vc.dtype == packed_w_vc.dtype == torch.bfloat16
            and w_vc.stride() == packed_w_vc.stride() == (131072, 1, 512)
            and torch.cuda.get_device_capability(out.device) == (10, 3)
        ):
            vs = 64
            flags, w_vc = FLAGS | 4194304, packed_w_vc
            if (rows, w_vc.shape[0]) not in _PACKED_LOGGED:
                _PACKED_LOGGED.add((rows, w_vc.shape[0]))
                logger.info("H67 TP16 packed MUV heads=%d rows=%d slice=%d", w_vc.shape[0], rows, vs)
        _module().muv(partial, stats, w_vc, out, rows, splits, bmm2, sl, flags, vs)
        if flags & (2097152 | 4194304):
            log_dispatch_once(
                f"h67_packed_muv_r{rows}", __file__, heads=w_vc.shape[0], splits=splits, vs=vs
            )
        return True
    _module().mvc(partial, stats, w_vc, out, rows, splits, bmm2, sl, FLAGS, 0)
    return True


def mvc_eligible(w_vc, num_local_heads, v_head_dim, kv_lora_rank):
    if not MVC or w_vc is None or w_vc.dtype != torch.bfloat16:
        return False
    if num_local_heads not in _HEADS_OK and not (_TP16_MUV and num_local_heads == 4):
        return False
    if v_head_dim != VDIM or kv_lora_rank != DIM or w_vc.dim() != 3:
        return False
    if tuple(w_vc.shape) != (num_local_heads, DIM, VDIM) or w_vc.stride(0) != DIM * VDIM:
        return False
    if num_local_heads == 4 and w_vc.stride() != (131072, 1, 512):
        return False
    return (w_vc.stride(2) == 1 and w_vc.stride(1) == VDIM) or (w_vc.stride(1) == 1 and w_vc.stride(2) == DIM)
