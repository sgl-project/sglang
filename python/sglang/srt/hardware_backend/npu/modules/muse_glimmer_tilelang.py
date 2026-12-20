"""TileLang-Ascend (T.SimdVF) fused kernels for Muse Glimmer 1.5 on Ascend 950.

Fuses:
1. ``fused_split_qkv_qknorm_rope_kvcache`` (decode / target_verify):
   QKV[T, C] -> Q_out[T, Hq*D] + in-place K/V scatter into paged KV cache,
   performing split + weightless QK-RMSNorm + optional NeoX RoPE in one kernel.
2. ``fused_split_qkv_qknorm_rope`` (prefill / extend):
   QKV[T, C] -> contiguous Q[T, Hq*D], K[T, Hkv*D], V[T, Hkv*D].
"""

import logging
import math
from functools import lru_cache
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_TILELANG_AVAILABLE = False
try:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    _TILELANG_AVAILABLE = True
except Exception:
    tilelang = None
    T = None
    S = None

_VL = 64
_HEAD_DIM = 128
# Conservative per-kernel Ascend 950 (248 KB UB) dimension ceilings.
_MAX_Q_HEADS = 64
_MAX_KV_HEADS = 32
_MAX_HIDDEN_DIM = 8192


@lru_cache(None)
def is_tilelang_available() -> bool:
    if not _TILELANG_AVAILABLE:
        return False
    try:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        return bool(is_npu_arch35())
    except Exception:
        return False


@lru_cache(None)
def _get_num_aiv(device_index: int = 0) -> int:
    try:
        props = torch.npu.get_device_properties(device_index)
        aiv = int(getattr(props, "vector_core_num", 0) or 0)
        if aiv > 0:
            return aiv
    except Exception:
        pass
    try:
        import acl

        aiv, ret = acl.rt.get_device_info(device_index, 2)
        if ret == 0 and aiv > 0:
            return int(aiv)
    except Exception:
        pass
    return 56


def _choose_q_chunks(num_q_heads: int) -> int:
    for c in (2, 1):
        if num_q_heads % c == 0:
            return c
    return 1


def _torch_float_dtype_name(t: torch.Tensor) -> Optional[str]:
    if t.dtype == torch.bfloat16:
        return "bfloat16"
    if t.dtype == torch.float32:
        return "float32"
    return None


@lru_cache(None)
def _compile_split_qkv_qknorm_rope_kvcache(
    num_aiv: int,
    qkv_cols: int,
    num_q_heads: int,
    num_kv_heads: int,
    use_rope: bool,
    q_chunks: int,
    pos_dtype: str,
    loc_dtype: str,
    cs_dtype: str = "bfloat16",
):
    D = _HEAD_DIM
    VL = _VL
    Q_SIZE = num_q_heads * D
    KV_SIZE = num_kv_heads * D
    QH_CHUNK = num_q_heads // q_chunks
    Q_CHUNK_ELEMS = QH_CHUNK * D
    TASKS_PER_ROW = q_chunks + 1
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    MAX_POS_dyn = T.dynamic("MAX_POS")
    S_KV_dyn = T.dynamic("S_KV")

    if use_rope:

        @T.prim_func
        def main_rope(
            QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
            KV_LOC: T.Tensor((R_dyn,), loc_dtype),
            Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
            K_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            V_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)

                total_tasks = R_s * TASKS_PER_ROW
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // TASKS_PER_ROW
                        chunk = t_id % TASKS_PER_ROW
                        pos = POS[row]
                        if chunk < q_chunks:
                            col0 = chunk * Q_CHUNK_ELEMS
                            T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                for h in T.serial(QH_CHUNK):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                    )
                                    x1 = S.vcvt(
                                        S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(x0, rstd_v, m32)
                                    y1 = S.vmul(x1, rstd_v, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        q_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        q_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                        else:
                            slot = KV_LOC[row]
                            if slot >= 0:
                                T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                                T.copy(
                                    QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                                    v_ub,
                                )
                                T.copy(COS_SIN[pos, 0:D], cs_ub)
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(T.float32(1.0), "float32", m32)
                                    cos_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[0], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[0])
                                    )
                                    sin_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[VL])
                                    )
                                    for h in T.serial(num_kv_heads):
                                        off = h * D
                                        x0 = S.vcvt(
                                            S.vld(k_in_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        x1 = S.vcvt(
                                            S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(x0, x0, m32),
                                                S.vmul(x1, x1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        var_v = S.vadds(
                                            S.vmuls(sq, T.float32(INV_D), m32),
                                            eps_s,
                                            m32,
                                        )
                                        rstd_v = S.vdupv(
                                            S.vdiv(
                                                one_v,
                                                S.vsqrt(
                                                    var_v, m32, precision="ftz_true"
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        y0 = S.vmul(x0, rstd_v, m32)
                                        y1 = S.vmul(x1, rstd_v, m32)
                                        o0 = S.vsub(
                                            S.vmul(y0, cos_v, m32),
                                            S.vmul(y1, sin_v, m32),
                                            m32,
                                        )
                                        o1 = S.vadd(
                                            S.vmul(y0, sin_v, m32),
                                            S.vmul(y1, cos_v, m32),
                                            m32,
                                        )
                                        S.vsts(
                                            k_out_ub[off],
                                            S.vcvt(o0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            k_out_ub[off + VL],
                                            S.vcvt(o1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                T.copy(k_out_ub, K_CACHE[slot, 0:KV_SIZE])
                                T.copy(v_ub, V_CACHE[slot, 0:KV_SIZE])

        return tilelang.compile(main_rope, target="ascend", pass_configs=pass_cfg)

    @T.prim_func
    def main_nope(
        QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
        KV_LOC: T.Tensor((R_dyn,), loc_dtype),
        Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
        K_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
        V_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")

            total_tasks = R_s * TASKS_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TASKS_PER_ROW
                    chunk = t_id % TASKS_PER_ROW
                    if chunk < q_chunks:
                        col0 = chunk * Q_CHUNK_ELEMS
                        T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for h in T.serial(QH_CHUNK):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                )
                                x1 = S.vcvt(
                                    S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                S.vsts(
                                    q_out_ub[off],
                                    S.vcvt(S.vmul(x0, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    q_out_ub[off + VL],
                                    S.vcvt(S.vmul(x1, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                    else:
                        slot = KV_LOC[row]
                        if slot >= 0:
                            T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                            T.copy(
                                QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                                v_ub,
                            )
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                for h in T.serial(num_kv_heads):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(k_in_ub[off], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32),
                                        eps_s,
                                        m32,
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        k_out_ub[off],
                                        S.vcvt(
                                            S.vmul(x0, rstd_v, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        k_out_ub[off + VL],
                                        S.vcvt(
                                            S.vmul(x1, rstd_v, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(k_out_ub, K_CACHE[slot, 0:KV_SIZE])
                            T.copy(v_ub, V_CACHE[slot, 0:KV_SIZE])

    return tilelang.compile(main_nope, target="ascend", pass_configs=pass_cfg)


@lru_cache(None)
def _compile_split_qkv_qknorm_rope(
    num_aiv: int,
    qkv_cols: int,
    num_q_heads: int,
    num_kv_heads: int,
    use_rope: bool,
    q_chunks: int,
    pos_dtype: str,
    cs_dtype: str = "bfloat16",
):
    D = _HEAD_DIM
    VL = _VL
    Q_SIZE = num_q_heads * D
    KV_SIZE = num_kv_heads * D
    QH_CHUNK = num_q_heads // q_chunks
    Q_CHUNK_ELEMS = QH_CHUNK * D
    TASKS_PER_ROW = q_chunks + 1
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    MAX_POS_dyn = T.dynamic("MAX_POS")

    if use_rope:

        @T.prim_func
        def main_rope_out(
            QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
            Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
            K_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
            V_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)

                total_tasks = R_s * TASKS_PER_ROW
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // TASKS_PER_ROW
                        chunk = t_id % TASKS_PER_ROW
                        pos = POS[row]
                        if chunk < q_chunks:
                            col0 = chunk * Q_CHUNK_ELEMS
                            T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                for h in T.serial(QH_CHUNK):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                    )
                                    x1 = S.vcvt(
                                        S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(x0, rstd_v, m32)
                                    y1 = S.vmul(x1, rstd_v, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        q_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        q_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                        else:
                            T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                            T.copy(
                                QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE], v_ub
                            )
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                for h in T.serial(num_kv_heads):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(k_in_ub[off], "UNPK_B16"), "float32", m32
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(x0, rstd_v, m32)
                                    y1 = S.vmul(x1, rstd_v, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        k_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        k_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(k_out_ub, K_OUT[row, 0:KV_SIZE])
                            T.copy(v_ub, V_OUT[row, 0:KV_SIZE])

        return tilelang.compile(main_rope_out, target="ascend", pass_configs=pass_cfg)

    @T.prim_func
    def main_nope_out(
        QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
        Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
        K_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        V_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")

            total_tasks = R_s * TASKS_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TASKS_PER_ROW
                    chunk = t_id % TASKS_PER_ROW
                    if chunk < q_chunks:
                        col0 = chunk * Q_CHUNK_ELEMS
                        T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for h in T.serial(QH_CHUNK):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                )
                                x1 = S.vcvt(
                                    S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                S.vsts(
                                    q_out_ub[off],
                                    S.vcvt(S.vmul(x0, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    q_out_ub[off + VL],
                                    S.vcvt(S.vmul(x1, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                    else:
                        T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                        T.copy(
                            QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE], v_ub
                        )
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for h in T.serial(num_kv_heads):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(k_in_ub[off], "UNPK_B16"), "float32", m32
                                )
                                x1 = S.vcvt(
                                    S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                S.vsts(
                                    k_out_ub[off],
                                    S.vcvt(S.vmul(x0, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    k_out_ub[off + VL],
                                    S.vcvt(S.vmul(x1, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(k_out_ub, K_OUT[row, 0:KV_SIZE])
                        T.copy(v_ub, V_OUT[row, 0:KV_SIZE])

    return tilelang.compile(main_nope_out, target="ascend", pass_configs=pass_cfg)


def _torch_int_dtype_name(t: torch.Tensor) -> Optional[str]:
    if t.dtype == torch.int64:
        return "int64"
    if t.dtype == torch.int32:
        return "int32"
    return None


def fused_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE + paged KV scatter."""
    if (
        not is_tilelang_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    loc_dtype = _torch_int_dtype_name(kv_loc)
    if loc_dtype is None or not kv_loc.is_contiguous() or kv_loc.shape != (rows,):
        return None
    if (
        k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None
    use_rope = positions is not None and cos_sin_cache is not None
    pos_dtype = "int64"
    cs_dtype = "bfloat16"
    if use_rope:
        pos_flat = positions.reshape(-1)
        pos_dtype = _torch_int_dtype_name(pos_flat)
        cs_dtype = _torch_float_dtype_name(cos_sin_cache)
        if (
            pos_dtype is None
            or cs_dtype is None
            or not pos_flat.is_contiguous()
            or pos_flat.shape != (rows,)
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != head_dim
            or not cos_sin_cache.is_contiguous()
        ):
            return None
    if q_chunks is None:
        q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None

    num_aiv = _get_num_aiv(qkv.device.index or 0)
    k_cache_2d = k_cache.view(-1, kv_size)
    v_cache_2d = v_cache.view(-1, kv_size)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    kernel = _compile_split_qkv_qknorm_rope_kvcache(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        use_rope,
        q_chunks,
        pos_dtype,
        loc_dtype,
        cs_dtype,
    )
    if use_rope:
        kernel(
            qkv,
            pos_flat,
            cos_sin_cache,
            kv_loc,
            q_out,
            k_cache_2d,
            v_cache_2d,
            rows,
            float(eps),
        )
    else:
        kernel(qkv, kv_loc, q_out, k_cache_2d, v_cache_2d, rows, float(eps))
    return q_out


def fused_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE -> (Q, K, V)."""
    if (
        not is_tilelang_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    use_rope = positions is not None and cos_sin_cache is not None
    pos_dtype = "int64"
    cs_dtype = "bfloat16"
    if use_rope:
        pos_flat = positions.reshape(-1)
        pos_dtype = _torch_int_dtype_name(pos_flat)
        cs_dtype = _torch_float_dtype_name(cos_sin_cache)
        if (
            pos_dtype is None
            or cs_dtype is None
            or not pos_flat.is_contiguous()
            or pos_flat.shape != (rows,)
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != head_dim
            or not cos_sin_cache.is_contiguous()
        ):
            return None
    if q_chunks is None:
        q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None

    num_aiv = _get_num_aiv(qkv.device.index or 0)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    kernel = _compile_split_qkv_qknorm_rope(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        use_rope,
        q_chunks,
        pos_dtype,
        cs_dtype,
    )
    if use_rope:
        kernel(qkv, pos_flat, cos_sin_cache, q_out, k_out, v_out, rows, float(eps))
    else:
        kernel(qkv, q_out, k_out, v_out, rows, float(eps))
    return q_out, k_out, v_out


@lru_cache(None)
def _compile_sigmoid_mul_mx_quant(
    num_aiv: int,
    hidden_dim: int,
    gate_stride: int,
    gate_offset: int,
    chunks: int,
):
    VL = _VL
    CHUNK = hidden_dim // chunks
    NVEC = CHUNK // VL
    NS = CHUNK // 32
    S_TOTAL = hidden_dim // 32

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_sig_mx(
        X: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        G: T.Tensor((R_dyn, gate_stride), "bfloat16"),
        QX: T.Tensor((R_dyn, hidden_dim), "float8_e4m3fn"),
        XS: T.Tensor((R_dyn, S_TOTAL), "uint8"),
        R_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((CHUNK,), "bfloat16")
            g_ub = T.alloc_shared((CHUNK,), "bfloat16")
            q_ub = T.alloc_shared((CHUNK,), "float8_e4m3fn")
            s_ub = T.alloc_shared((NS,), "uint8")

            total_tasks = R_s * chunks
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // chunks
                    ck = t_id % chunks
                    c0 = ck * CHUNK
                    s0 = ck * NS
                    T.copy(X[row, c0 : c0 + CHUNK], x_ub)
                    T.copy(
                        G[row, gate_offset + c0 : gate_offset + c0 + CHUNK], g_ub
                    )
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m_lo = S.pset(32, "PAT_VL32")
                        m_hi = S.pnot(m_lo, m32)
                        m8 = S.pset(8, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        c254 = S.vdup(T.int32(254), "int32", m32)
                        for k in T.serial(NVEC):
                            off = k * VL
                            xv = S.vcvt(
                                S.vld(x_ub[off], "UNPK_B16"), "float32", m32
                            )
                            gv = S.vcvt(
                                S.vld(g_ub[off], "UNPK_B16"), "float32", m32
                            )
                            sig = S.vdiv(
                                one_v,
                                S.vadd(
                                    one_v,
                                    S.vexp(
                                        S.vneg(gv, m32),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                ),
                                m32,
                                precision="ftz_true",
                            )
                            yv = S.vmul(xv, sig, m32)
                            ay = S.vabs(yv, m32)
                            am0 = S.vcmax(ay, m_lo)
                            am1 = S.vcmax(ay, m_hi)
                            e0 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am0, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            e1 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am1, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            S.vsts(
                                s_ub[2 * k],
                                S.vcvt(e0, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            S.vsts(
                                s_ub[2 * k + 1],
                                S.vcvt(e1, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            e_pair = S.vsel(
                                S.vdupv(e0, m32), S.vdupv(e1, m32), m_lo
                            )
                            inv_s = T.reinterpret(
                                S.vshls(
                                    S.vsub(c254, e_pair, m32), T.int32(23), m32
                                ),
                                "float32x64",
                            )
                            ys = S.vmins(
                                S.vmaxs(
                                    S.vmul(yv, inv_s, m32),
                                    T.float32(-448.0),
                                    m32,
                                ),
                                T.float32(448.0),
                                m32,
                            )
                            qv = S.vcvt(
                                ys,
                                "float8_e4m3fn",
                                m32,
                                round="ROUND_R",
                                sat=True,
                                part=0,
                            )
                            S.vsts(q_ub[off], qv, m32, "PK4_B32")
                    T.copy(q_ub, QX[row, c0 : c0 + CHUNK])
                    T.copy(s_ub, XS[row, s0 : s0 + NS])

    return tilelang.compile(main_sig_mx, target="ascend", pass_configs=pass_cfg)


def fused_sigmoid_mul_mx_quant(
    x: torch.Tensor,
    gate_src: torch.Tensor,
    gate_offset: int = 0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``mx_quant(x * sigmoid(gate_src[:, gate_offset:gate_offset+D]))``."""
    if not is_tilelang_available():
        return None
    if (
        x.ndim != 2
        or gate_src.ndim != 2
        or x.dtype != torch.bfloat16
        or gate_src.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not gate_src.is_contiguous()
    ):
        return None
    rows, hidden_dim = x.shape
    gate_stride = gate_src.shape[1]
    if (
        rows == 0
        or gate_src.shape[0] != rows
        or hidden_dim % 64 != 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or gate_offset < 0
        or gate_offset + hidden_dim > gate_stride
    ):
        return None
    chunks = 2 if (hidden_dim >= 2048 and hidden_dim % 128 == 0) else 1
    num_aiv = _get_num_aiv(x.device.index or 0)
    qx = torch.empty((rows, hidden_dim), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((rows, hidden_dim // 32), dtype=torch.uint8, device=x.device)
    kernel = _compile_sigmoid_mul_mx_quant(
        num_aiv, hidden_dim, gate_stride, gate_offset, chunks
    )
    kernel(x, gate_src, qx, xs, rows)
    return qx, xs.view(rows, hidden_dim // 64, 2)


@lru_cache(None)
def _compile_postnorm_add_prenorm_mxquant(num_aiv: int, hidden_dim: int):
    VL = _VL
    NVEC = hidden_dim // VL
    NS = hidden_dim // 32
    INV_D = 1.0 / float(hidden_dim)
    NVEC_PAIR = (NVEC // 2) * 2

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_post_add_pre_mx(
        DELTA: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        RES: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        W_POST: T.Tensor((hidden_dim,), "bfloat16"),
        W_PRE: T.Tensor((hidden_dim,), "bfloat16"),
        RES_OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        QX: T.Tensor((R_dyn, hidden_dim), "float8_e4m3fn"),
        XS: T.Tensor((R_dyn, NS), "uint8"),
        R_s: T.int32,
        eps_post_s: T.float32,
        eps_pre_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            d_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            r_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            wp_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            wn_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            ro_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            q_ub = T.alloc_shared((hidden_dim,), "float8_e4m3fn")
            s_ub = T.alloc_shared((NS,), "uint8")

            T.copy(W_POST[0:hidden_dim], wp_ub)
            T.copy(W_PRE[0:hidden_dim], wn_ub)

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    row = bx + it * num_aiv
                    T.copy(DELTA[row, 0:hidden_dim], d_ub)
                    T.copy(RES[row, 0:hidden_dim], r_ub)
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m_lo = S.pset(32, "PAT_VL32")
                        m_hi = S.pnot(m_lo, m32)
                        m8 = S.pset(8, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        c254 = S.vdup(T.int32(254), "int32", m32)

                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for k in T.serial(NVEC // 2):
                            x0 = S.vcvt(
                                S.vld(d_ub[(2 * k) * VL], "UNPK_B16"), "float32", m32
                            )
                            x1 = S.vcvt(
                                S.vld(d_ub[(2 * k + 1) * VL], "UNPK_B16"),
                                "float32",
                                m32,
                            )
                            S.vmula(acc[0], x0, x0, m32)
                            S.vmula(acc[1], x1, x1, m32)
                        if NVEC > NVEC_PAIR:
                            xt = S.vcvt(
                                S.vld(d_ub[NVEC_PAIR * VL], "UNPK_B16"),
                                "float32",
                                m32,
                            )
                            S.vmula(acc[0], xt, xt, m32)
                        sq_post = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        rstd_post = S.vdupv(
                            S.vdiv(
                                one_v,
                                S.vsqrt(
                                    S.vadds(
                                        S.vmuls(
                                            sq_post, T.float32(INV_D), m32
                                        ),
                                        eps_post_s,
                                        m32,
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                                precision="ftz_true",
                            ),
                            m32,
                        )

                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for k in T.serial(NVEC // 2):
                            off0 = (2 * k) * VL
                            off1 = (2 * k + 1) * VL
                            dx0 = S.vcvt(
                                S.vld(d_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            wp0 = S.vcvt(
                                S.vld(wp_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            rv0 = S.vcvt(
                                S.vld(r_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            rn0 = S.vadd(
                                rv0,
                                S.vmul(S.vmul(dx0, rstd_post, m32), wp0, m32),
                                m32,
                            )
                            S.vsts(
                                ro_ub[off0],
                                S.vcvt(rn0, "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )

                            dx1 = S.vcvt(
                                S.vld(d_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            wp1 = S.vcvt(
                                S.vld(wp_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            rv1 = S.vcvt(
                                S.vld(r_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            rn1 = S.vadd(
                                rv1,
                                S.vmul(S.vmul(dx1, rstd_post, m32), wp1, m32),
                                m32,
                            )
                            S.vsts(
                                ro_ub[off1],
                                S.vcvt(rn1, "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                        if NVEC > NVEC_PAIR:
                            offt = NVEC_PAIR * VL
                            dxt = S.vcvt(
                                S.vld(d_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            wpt = S.vcvt(
                                S.vld(wp_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            rvt = S.vcvt(
                                S.vld(r_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            rnt = S.vadd(
                                rvt,
                                S.vmul(S.vmul(dxt, rstd_post, m32), wpt, m32),
                                m32,
                            )
                            S.vsts(
                                ro_ub[offt],
                                S.vcvt(rnt, "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                        # Accumulate RMS denominator from the BF16-rounded
                        # residual stored in ro_ub so denominator and numerator
                        # share identical BF16-rounded values (matching unfused
                        # Add + RMSNorm parity).
                        S.mem_bar("VST_VLD")
                        for k in T.serial(NVEC // 2):
                            off0 = (2 * k) * VL
                            off1 = (2 * k + 1) * VL
                            rq0 = S.vcvt(
                                S.vld(ro_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            rq1 = S.vcvt(
                                S.vld(ro_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(acc[0], rq0, rq0, m32)
                            S.vmula(acc[1], rq1, rq1, m32)
                        if NVEC > NVEC_PAIR:
                            offt = NVEC_PAIR * VL
                            rqt = S.vcvt(
                                S.vld(ro_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(acc[0], rqt, rqt, m32)
                        sq_pre = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        rstd_pre = S.vdupv(
                            S.vdiv(
                                one_v,
                                S.vsqrt(
                                    S.vadds(
                                        S.vmuls(
                                            sq_pre, T.float32(INV_D), m32
                                        ),
                                        eps_pre_s,
                                        m32,
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                                precision="ftz_true",
                            ),
                            m32,
                        )

                        for k in T.serial(NVEC):
                            off = k * VL
                            rn = S.vcvt(
                                S.vld(ro_ub[off], "UNPK_B16"), "float32", m32
                            )
                            wn = S.vcvt(
                                S.vld(wn_ub[off], "UNPK_B16"), "float32", m32
                            )
                            yv = S.vmul(S.vmul(rn, rstd_pre, m32), wn, m32)
                            ay = S.vabs(yv, m32)
                            am0 = S.vcmax(ay, m_lo)
                            am1 = S.vcmax(ay, m_hi)
                            e0 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am0, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            e1 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am1, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            S.vsts(
                                s_ub[2 * k],
                                S.vcvt(e0, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            S.vsts(
                                s_ub[2 * k + 1],
                                S.vcvt(e1, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            e_pair = S.vsel(
                                S.vdupv(e0, m32), S.vdupv(e1, m32), m_lo
                            )
                            inv_s = T.reinterpret(
                                S.vshls(
                                    S.vsub(c254, e_pair, m32), T.int32(23), m32
                                ),
                                "float32x64",
                            )
                            ys = S.vmins(
                                S.vmaxs(
                                    S.vmul(yv, inv_s, m32),
                                    T.float32(-448.0),
                                    m32,
                                ),
                                T.float32(448.0),
                                m32,
                            )
                            qv = S.vcvt(
                                ys,
                                "float8_e4m3fn",
                                m32,
                                round="ROUND_R",
                                sat=True,
                                part=0,
                            )
                            S.vsts(q_ub[off], qv, m32, "PK4_B32")
                    T.copy(ro_ub, RES_OUT[row, 0:hidden_dim])
                    T.copy(q_ub, QX[row, 0:hidden_dim])
                    T.copy(s_ub, XS[row, 0:NS])

    return tilelang.compile(main_post_add_pre_mx, target="ascend", pass_configs=pass_cfg)


def fused_postnorm_add_prenorm_mxquant(
    delta: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """Fused ``res_new = res + rmsnorm(delta, w_post)`` + ``mx_quant(rmsnorm(res_new, w_pre))``."""
    if not is_tilelang_available():
        return None
    if (
        delta.ndim != 2
        or residual.ndim != 2
        or delta.shape != residual.shape
        or delta.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or w_post.dtype != torch.bfloat16
        or w_pre.dtype != torch.bfloat16
        or not delta.is_contiguous()
        or not residual.is_contiguous()
        or not w_post.is_contiguous()
        or not w_pre.is_contiguous()
    ):
        return None
    rows, hidden_dim = delta.shape
    if (
        rows == 0
        or hidden_dim % 64 != 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or w_post.shape != (hidden_dim,)
        or w_pre.shape != (hidden_dim,)
    ):
        return None
    num_aiv = _get_num_aiv(delta.device.index or 0)
    res_out = torch.empty_like(residual)
    qx = torch.empty((rows, hidden_dim), dtype=torch.float8_e4m3fn, device=delta.device)
    xs = torch.empty((rows, hidden_dim // 32), dtype=torch.uint8, device=delta.device)
    kernel = _compile_postnorm_add_prenorm_mxquant(num_aiv, hidden_dim)
    kernel(
        delta,
        residual,
        w_post,
        w_pre,
        res_out,
        qx,
        xs,
        rows,
        float(eps_post),
        float(eps_pre),
    )
    return (qx, xs.view(rows, hidden_dim // 64, 2)), res_out


@lru_cache(None)
def _compile_dflash_grouped_conv(
    num_aiv: int,
    hidden_dim: int,
    group_size: int,
    block_size: int,
    chunks: int,
):
    VL = _VL
    G = hidden_dim // group_size
    CHUNK = hidden_dim // chunks
    G_CHUNK = CHUNK // group_size
    NVEC = CHUNK // VL
    G_UB_PAD = ((G_CHUNK + VL - 1) // VL) * VL
    SHIFT = int(math.log2(group_size))
    GROUPS_PER_VEC = VL // group_size
    VECS_PER_G_LOAD = VL // GROUPS_PER_VEC  # 16 for group_size=16
    FULL_LOADS = NVEC // VECS_PER_G_LOAD
    REM_VECS = NVEC % VECS_PER_G_LOAD

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    CORES_PER_CHUNK = num_aiv // chunks

    @T.prim_func
    def main_dflash_conv(
        H: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        COEF: T.Tensor((R_dyn, 4, G), "bfloat16"),
        BASE: T.Tensor((2, hidden_dim), "bfloat16"),
        OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        R_s: T.int32,
        side_off_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            x0_ub = T.alloc_shared((CHUNK,), "bfloat16")
            x1_ub = T.alloc_shared((CHUNK,), "bfloat16")
            b0_ub = T.alloc_shared((CHUNK,), "bfloat16")
            b1_ub = T.alloc_shared((CHUNK,), "bfloat16")
            d0_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            d1_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            o_ub = T.alloc_shared((CHUNK,), "bfloat16")

            # Pin each AIV core to a fixed chunk so BASE[0/1] is hoisted once outside the loop.
            ck = bx % chunks
            core_in_ck = bx // chunks
            c0 = ck * CHUNK
            g0 = ck * G_CHUNK
            T.copy(BASE[0, c0 : c0 + CHUNK], b0_ub)
            T.copy(BASE[1, c0 : c0 + CHUNK], b1_ub)

            if core_in_ck < R_s:
                num_iters = (R_s - core_in_ck + CORES_PER_CHUNK - 1) // CORES_PER_CHUNK
                for it in T.Pipelined(num_iters, num_stages=2):
                    row = core_in_ck + it * CORES_PER_CHUNK
                    pos_blk = row % block_size
                    T.copy(H[row, c0 : c0 + CHUNK], x0_ub)
                    T.copy(
                        COEF[row, side_off_s, g0 : g0 + G_CHUNK],
                        d0_ub[0:G_CHUNK],
                    )
                    if pos_blk >= 1:
                        T.copy(H[row - 1, c0 : c0 + CHUNK], x1_ub)
                        T.copy(
                            COEF[row, side_off_s + 1, g0 : g0 + G_CHUNK],
                            d1_ub[0:G_CHUNK],
                        )
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        base_idx = S.vshrs(
                            S.vci(0, "int32"), T.int32(SHIFT), m32
                        )
                        if pos_blk >= 1:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_v = S.vcvt(
                                    S.vld(d1_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_v, idx),
                                        m32,
                                    )
                                    y = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_vt = S.vcvt(
                                    S.vld(d1_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_vt, idx),
                                        m32,
                                    )
                                    y = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                        else:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    y = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    y = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                    T.copy(o_ub, OUT[row, c0 : c0 + CHUNK])

    return tilelang.compile(main_dflash_conv, target="ascend", pass_configs=pass_cfg)


def tilelang_dflash_grouped_conv(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    side: int,
    block_size: int,
    group_size: int,
    taps: int,
) -> Optional[torch.Tensor]:
    """TileLang T.SimdVF 2-tap grouped conv reading contiguous ``coef_all [R, 4, G]``."""
    if not is_tilelang_available() or taps != 2:
        return None
    if group_size not in (8, 16, 32) or block_size <= 0:
        return None
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or coef_all.dtype != torch.bfloat16
        or not coef_all.is_contiguous()
        or base.dtype != torch.bfloat16
        or not base.is_contiguous()
    ):
        return None
    rows, hidden_dim = hidden_states.shape
    num_groups = hidden_dim // group_size
    if (
        rows == 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or hidden_dim % group_size != 0
        or coef_all.shape != (rows, 4, num_groups)
        or base.shape != (2, hidden_dim)
    ):
        return None
    num_aiv = _get_num_aiv(hidden_states.device.index or 0)
    chunks = 1 if rows >= 32 else 2
    if num_aiv % chunks != 0 or hidden_dim % (chunks * _VL) != 0:
        chunks = 1
        if hidden_dim % _VL != 0:
            return None
    out = torch.empty_like(hidden_states)
    kernel = _compile_dflash_grouped_conv(
        num_aiv, hidden_dim, group_size, block_size, chunks
    )
    kernel(hidden_states, coef_all, base, out, rows, int(side) * 2)
    return out


# ---------------------------------------------------------------------------
# OPT 6C: Fused Logits Post-Processing (Scale + Softcap -> FP32, BF16 ArgMax,
# and Single-Pass BF16 TopK-16)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_scale_softcap_to_fp32(
    num_aiv: int,
    v_pad: int,
    v_valid: int,
    tile: int = 4096,
):
    VL = _VL
    FULL_TILES = v_valid // tile
    TAIL = v_valid % tile
    TILES_PER_ROW = FULL_TILES + (1 if TAIL > 0 else 0)
    TILE_VECS = tile // VL
    TAIL_VECS = TAIL // VL
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_scale_softcap_fp32(
        X: T.Tensor((R_dyn, v_pad), "bfloat16"),
        OUT: T.Tensor((R_dyn, v_valid), "float32"),
        R_s: T.int32,
        scale_div_cap_s: T.float32,
        cap_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((tile,), "bfloat16")
            o_ub = T.alloc_shared((tile,), "float32")
            total_tasks = R_s * TILES_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TILES_PER_ROW
                    ti = t_id % TILES_PER_ROW
                    col0 = ti * tile
                    if ti < FULL_TILES:
                        T.copy(X[row, col0 : col0 + tile], x_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for k in T.serial(TILE_VECS):
                                off = k * VL
                                xv = S.vcvt(
                                    S.vld(x_ub[off], "UNPK_B16"), "float32", m32
                                )
                                u = S.vmuls(xv, scale_div_cap_s, m32)
                                au = S.vabs(u, m32)
                                e = S.vexp(
                                    S.vmuls(au, T.float32(-2.0), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                ta = S.vdiv(
                                    S.vsub(one_v, e, m32),
                                    S.vadd(one_v, e, m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                t = S.vsel(
                                    ta,
                                    S.vneg(ta, m32),
                                    S.vcmps(u, T.float32(0.0), m32, "ge"),
                                )
                                S.vsts(
                                    o_ub[off],
                                    S.vmuls(t, cap_s, m32),
                                    m32,
                                    "NORM_B32",
                                )
                        T.copy(o_ub, OUT[row, col0 : col0 + tile])
                    elif TAIL > 0:
                        T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for k in T.serial(TAIL_VECS):
                                off = k * VL
                                xv = S.vcvt(
                                    S.vld(x_ub[off], "UNPK_B16"), "float32", m32
                                )
                                u = S.vmuls(xv, scale_div_cap_s, m32)
                                au = S.vabs(u, m32)
                                e = S.vexp(
                                    S.vmuls(au, T.float32(-2.0), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                ta = S.vdiv(
                                    S.vsub(one_v, e, m32),
                                    S.vadd(one_v, e, m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                t = S.vsel(
                                    ta,
                                    S.vneg(ta, m32),
                                    S.vcmps(u, T.float32(0.0), m32, "ge"),
                                )
                                S.vsts(
                                    o_ub[off],
                                    S.vmuls(t, cap_s, m32),
                                    m32,
                                    "NORM_B32",
                                )
                        T.copy(o_ub[0:TAIL], OUT[row, col0 : col0 + TAIL])

    return tilelang.compile(
        main_scale_softcap_fp32, target="ascend", pass_configs=pass_cfg
    )


def fused_scale_softcap_to_fp32(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float],
    softcap: float,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused ``cap * tanh(logits[:, :valid_vocab].float() * scale / cap) -> fp32``."""
    if not is_tilelang_available() or softcap <= 0:
        return None
    if (
        logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return None
    rows, v_pad = logits.shape
    if (
        rows == 0
        or valid_vocab <= 0
        or valid_vocab > v_pad
        or valid_vocab % _VL != 0
    ):
        return None
    if out is not None:
        if (
            out.shape != (rows, valid_vocab)
            or out.dtype != torch.float32
            or not out.is_contiguous()
            or out.device != logits.device
        ):
            return None
    else:
        out = torch.empty((rows, valid_vocab), dtype=torch.float32, device=logits.device)
    scale = 1.0 if logit_scale is None else float(logit_scale)
    tile = 4096 if valid_vocab >= 4096 else _VL
    num_aiv = _get_num_aiv(logits.device.index or 0)
    kernel = _compile_scale_softcap_to_fp32(num_aiv, v_pad, valid_vocab, tile)
    kernel(logits, out, rows, float(scale / softcap), float(softcap))
    return out


@lru_cache(None)
def _compile_bf16_argmax_fast(
    num_aiv: int,
    v_pad: int,
    v_valid: int,
    tile: int = 8192,
    use_softcap: bool = False,
):
    VL = _VL
    FULL_TILES = v_valid // tile
    TAIL = v_valid % tile
    TILE_VECS = tile // VL
    TAIL_VECS = TAIL // VL
    NUM_TILES = FULL_TILES + (1 if TAIL > 0 else 0)
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    if use_softcap:

        @T.prim_func
        def main_argmax_softcap(
            X: T.Tensor((R_dyn, v_pad), "bfloat16"),
            OUT: T.Tensor((R_dyn,), "int32"),
            R_s: T.int32,
            scale_div_cap_s: T.float32,
            cap_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                x_ub = T.alloc_shared((tile,), "bfloat16")
                tmax_ub = T.alloc_shared((8,), "float32")
                targ_ub = T.alloc_shared((8,), "int32")
                out_ub = T.alloc_shared((8,), "int32")
                if bx < R_s:
                    num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                    for it in T.serial(num_iters):
                        row = bx + it * num_aiv
                        has_best = T.alloc_var("int32")
                        best_val = T.alloc_var("float32")
                        best_idx = T.alloc_var("int32")
                        has_best = T.int32(0)
                        best_val = T.float32(-3.4e38)
                        best_idx = T.int32(0)
                        for ti in T.Pipelined(NUM_TILES, num_stages=2):
                            col0 = ti * tile
                            if ti < FULL_TILES:
                                T.copy(X[row, col0 : col0 + tile], x_ub)
                            else:
                                T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                mv = S.alloc_local((1,), "float32")
                                mv[0] = S.vcvt(
                                    S.vld(x_ub[0], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if ti < FULL_TILES:
                                    for k in T.serial(max(0, TILE_VECS - 1)):
                                        xv = S.vcvt(
                                            S.vld(x_ub[(k + 1) * VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        mv[0] = S.vmax(mv[0], xv, m32)
                                else:
                                    for k in T.serial(max(0, TAIL_VECS - 1)):
                                        xv = S.vcvt(
                                            S.vld(x_ub[(k + 1) * VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        mv[0] = S.vmax(mv[0], xv, m32)
                                # Softcap is monotonically non-decreasing in FP32,
                                # so max_j f(x_j) == f(max_j x_j); evaluate f once
                                # per tile using the exact materialized formula.
                                tm_v = S.vdupv(S.vcmax(mv[0], m32), m32)
                                u = S.vmuls(tm_v, scale_div_cap_s, m32)
                                au = S.vabs(u, m32)
                                e = S.vexp(
                                    S.vmuls(au, T.float32(-2.0), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                ta = S.vdiv(
                                    S.vsub(one_v, e, m32),
                                    S.vadd(one_v, e, m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                t = S.vsel(
                                    ta,
                                    S.vneg(ta, m32),
                                    S.vcmps(u, T.float32(0.0), m32, "ge"),
                                )
                                S.vsts(
                                    tmax_ub[0],
                                    S.vmuls(t, cap_s, m32),
                                    m32,
                                    "ONEPT_B32",
                                )
                            tm = tmax_ub[0]
                            if (has_best == 0) or (tm > best_val):
                                has_best = T.int32(1)
                                best_val = tm
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(T.float32(1.0), "float32", m32)
                                    tm_v = S.vdup(tm, "float32", m32)
                                    big_i = S.vdup(
                                        T.int32(2147483647), "int32", m32
                                    )
                                    bi = S.alloc_local((1,), "int32")
                                    ci = S.alloc_local((1,), "int32")
                                    bi[0] = big_i
                                    ci[0] = S.vci(col0, "int32")
                                    if ti < FULL_TILES:
                                        for k in T.serial(TILE_VECS):
                                            xv = S.vcvt(
                                                S.vld(x_ub[k * VL], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            )
                                            u = S.vmuls(xv, scale_div_cap_s, m32)
                                            au = S.vabs(u, m32)
                                            e = S.vexp(
                                                S.vmuls(au, T.float32(-2.0), m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta = S.vdiv(
                                                S.vsub(one_v, e, m32),
                                                S.vadd(one_v, e, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            t = S.vsel(
                                                ta,
                                                S.vneg(ta, m32),
                                                S.vcmps(
                                                    u, T.float32(0.0), m32, "ge"
                                                ),
                                            )
                                            fv = S.vmuls(t, cap_s, m32)
                                            eq = S.vcmp(fv, tm_v, m32, "eq")
                                            bi[0] = S.vmin(
                                                bi[0],
                                                S.vsel(ci[0], big_i, eq),
                                                m32,
                                            )
                                            ci[0] = S.vadds(
                                                ci[0], T.int32(VL), m32
                                            )
                                    else:
                                        for k in T.serial(TAIL_VECS):
                                            xv = S.vcvt(
                                                S.vld(x_ub[k * VL], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            )
                                            u = S.vmuls(xv, scale_div_cap_s, m32)
                                            au = S.vabs(u, m32)
                                            e = S.vexp(
                                                S.vmuls(au, T.float32(-2.0), m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta = S.vdiv(
                                                S.vsub(one_v, e, m32),
                                                S.vadd(one_v, e, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            t = S.vsel(
                                                ta,
                                                S.vneg(ta, m32),
                                                S.vcmps(
                                                    u, T.float32(0.0), m32, "ge"
                                                ),
                                            )
                                            fv = S.vmuls(t, cap_s, m32)
                                            eq = S.vcmp(fv, tm_v, m32, "eq")
                                            bi[0] = S.vmin(
                                                bi[0],
                                                S.vsel(ci[0], big_i, eq),
                                                m32,
                                            )
                                            ci[0] = S.vadds(
                                                ci[0], T.int32(VL), m32
                                            )
                                    S.vsts(
                                        targ_ub[0],
                                        S.vcmin(bi[0], m32),
                                        m32,
                                        "ONEPT_B32",
                                    )
                                cand_idx = targ_ub[0]
                                best_idx = T.if_then_else(
                                    cand_idx < T.int32(v_valid),
                                    cand_idx,
                                    T.int32(col0),
                                )
                        out_ub[0] = best_idx
                        T.copy(out_ub[0:1], OUT[row : row + 1])

        return tilelang.compile(
            main_argmax_softcap, target="ascend", pass_configs=pass_cfg
        )

    @T.prim_func
    def main_argmax_fast(
        X: T.Tensor((R_dyn, v_pad), "bfloat16"),
        OUT: T.Tensor((R_dyn,), "int32"),
        R_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((tile,), "bfloat16")
            tmax_ub = T.alloc_shared((8,), "float32")
            targ_ub = T.alloc_shared((8,), "int32")
            out_ub = T.alloc_shared((8,), "int32")
            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    row = bx + it * num_aiv
                    has_best = T.alloc_var("int32")
                    best_val = T.alloc_var("float32")
                    best_idx = T.alloc_var("int32")
                    has_best = T.int32(0)
                    best_val = T.float32(-3.4e38)
                    best_idx = T.int32(0)
                    for ti in T.Pipelined(NUM_TILES, num_stages=2):
                        col0 = ti * tile
                        if ti < FULL_TILES:
                            T.copy(X[row, col0 : col0 + tile], x_ub)
                        else:
                            T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            mv = S.alloc_local((1,), "float32")
                            mv[0] = S.vcvt(
                                S.vld(x_ub[0], "UNPK_B16"),
                                "float32",
                                m32,
                            )
                            if ti < FULL_TILES:
                                for k in T.serial(max(0, TILE_VECS - 1)):
                                    xv = S.vcvt(
                                        S.vld(x_ub[(k + 1) * VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    mv[0] = S.vmax(mv[0], xv, m32)
                            else:
                                for k in T.serial(max(0, TAIL_VECS - 1)):
                                    xv = S.vcvt(
                                        S.vld(x_ub[(k + 1) * VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    mv[0] = S.vmax(mv[0], xv, m32)
                            S.vsts(
                                tmax_ub[0], S.vcmax(mv[0], m32), m32, "ONEPT_B32"
                            )
                        tm = tmax_ub[0]
                        if (has_best == 0) or (tm > best_val):
                            has_best = T.int32(1)
                            best_val = tm
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                tm_v = S.vdup(tm, "float32", m32)
                                big_i = S.vdup(T.int32(2147483647), "int32", m32)
                                bi = S.alloc_local((1,), "int32")
                                ci = S.alloc_local((1,), "int32")
                                bi[0] = big_i
                                ci[0] = S.vci(col0, "int32")
                                if ti < FULL_TILES:
                                    for k in T.serial(TILE_VECS):
                                        xv = S.vcvt(
                                            S.vld(x_ub[k * VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        eq = S.vcmp(xv, tm_v, m32, "eq")
                                        bi[0] = S.vmin(
                                            bi[0], S.vsel(ci[0], big_i, eq), m32
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                else:
                                    for k in T.serial(TAIL_VECS):
                                        xv = S.vcvt(
                                            S.vld(x_ub[k * VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        eq = S.vcmp(xv, tm_v, m32, "eq")
                                        bi[0] = S.vmin(
                                            bi[0], S.vsel(ci[0], big_i, eq), m32
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                S.vsts(
                                    targ_ub[0],
                                    S.vcmin(bi[0], m32),
                                    m32,
                                    "ONEPT_B32",
                                )
                            cand_idx = targ_ub[0]
                            best_idx = T.if_then_else(
                                cand_idx < T.int32(v_valid),
                                cand_idx,
                                T.int32(col0),
                            )
                    out_ub[0] = best_idx
                    T.copy(out_ub[0:1], OUT[row : row + 1])

    return tilelang.compile(
        main_argmax_fast, target="ascend", pass_configs=pass_cfg
    )


def fused_bf16_argmax(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Direct BF16 row argmax over ``logits[:, :valid_vocab]`` returning int64 ``[R]``.

    When ``softcap`` is positive, resolves ties over the exact FP32
    ``cap * tanh(x * scale / cap)`` values so saturated ties match materialized
    logits bit-for-bit.
    """
    if not is_tilelang_available():
        return None
    if logit_scale is not None and float(logit_scale) <= 0:
        return None
    if (
        logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return None
    rows, v_pad = logits.shape
    if (
        rows == 0
        or valid_vocab <= 0
        or valid_vocab > v_pad
        or valid_vocab % _VL != 0
    ):
        return None
    tile = 8192 if valid_vocab >= 8192 else _VL
    num_aiv = _get_num_aiv(logits.device.index or 0)
    out_i32 = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    use_softcap = bool(softcap is not None and float(softcap) > 0)
    kernel = _compile_bf16_argmax_fast(
        num_aiv, v_pad, valid_vocab, tile, use_softcap=use_softcap
    )
    if use_softcap:
        cap = float(softcap)
        scale = 1.0 if logit_scale is None else float(logit_scale)
        kernel(logits, out_i32, rows, float(scale / cap), cap)
    else:
        kernel(logits, out_i32, rows)
    return out_i32.long()


@lru_cache(None)
def _compile_bf16_topk16(
    num_aiv: int,
    v_pad: int,
    v_valid: int,
    tile: int = 4096,
    k_top: int = 16,
):
    VL = _VL
    FULL_TILES = v_valid // tile
    TAIL = v_valid % tile
    TILE_VECS = tile // VL
    TAIL_VECS = TAIL // VL
    NUM_TILES = FULL_TILES + (1 if TAIL > 0 else 0)
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_topk16(
        X: T.Tensor((R_dyn, v_pad), "bfloat16"),
        OUT_V: T.Tensor((R_dyn, k_top), "bfloat16"),
        OUT_I: T.Tensor((R_dyn, k_top), "int32"),
        R_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((tile,), "bfloat16")
            xf_ub = T.alloc_shared((tile,), "float32")
            top_v = T.alloc_shared((VL,), "float32")
            top_i = T.alloc_shared((k_top,), "int32")
            out_v_ub = T.alloc_shared((VL,), "bfloat16")
            tmax_ub = T.alloc_shared((8,), "float32")
            targ_ub = T.alloc_shared((8,), "int32")
            ngt_ub = T.alloc_shared((8,), "int32")

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    row = bx + it * num_aiv
                    for j in T.serial(k_top):
                        top_v[j] = T.float32(-3.4e38)
                        top_i[j] = T.int32(2147483647)
                    cur_min = T.alloc_var("float32")
                    min_slot = T.alloc_var("int32")
                    filled = T.alloc_var("int32")
                    cur_min = T.float32(-3.4e38)
                    min_slot = T.int32(0)
                    filled = T.int32(0)

                    for ti in T.Pipelined(NUM_TILES, num_stages=2):
                        col0 = ti * tile
                        if ti < FULL_TILES:
                            T.copy(X[row, col0 : col0 + tile], x_ub)
                        else:
                            T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])

                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            neg_big = S.vdup(T.float32(-3.4e38), "float32", m32)
                            mv = S.alloc_local((1,), "float32")
                            mv[0] = neg_big
                            if ti < FULL_TILES:
                                for k in T.serial(TILE_VECS):
                                    xv = S.vcvt(
                                        S.vld(x_ub[k * VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    ok = S.vcmp(xv, xv, m32, "eq")
                                    mv[0] = S.vmax(
                                        mv[0], S.vsel(xv, neg_big, ok), m32
                                    )
                            else:
                                for k in T.serial(TAIL_VECS):
                                    xv = S.vcvt(
                                        S.vld(x_ub[k * VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    ok = S.vcmp(xv, xv, m32, "eq")
                                    mv[0] = S.vmax(
                                        mv[0], S.vsel(xv, neg_big, ok), m32
                                    )
                            S.vsts(
                                tmax_ub[0], S.vcmax(mv[0], m32), m32, "ONEPT_B32"
                            )

                        if tmax_ub[0] > cur_min:
                            cm_snap = cur_min
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                neg_big = S.vdup(
                                    T.float32(-3.4e38), "float32", m32
                                )
                                cmin_v = S.vdup(cm_snap, "float32", m32)
                                one_i = S.vdup(T.int32(1), "int32", m32)
                                zero_i = S.vdup(T.int32(0), "int32", m32)
                                bv = S.alloc_local((1,), "float32")
                                bi = S.alloc_local((1,), "int32")
                                ci = S.alloc_local((1,), "int32")
                                cnt = S.alloc_local((1,), "int32")
                                bv[0] = neg_big
                                bi[0] = zero_i
                                ci[0] = S.vci(0, "int32")
                                cnt[0] = zero_i
                                if ti < FULL_TILES:
                                    for k in T.serial(TILE_VECS):
                                        off = k * VL
                                        xv_raw = S.vcvt(
                                            S.vld(x_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        ok = S.vcmp(xv_raw, xv_raw, m32, "eq")
                                        xv = S.vsel(xv_raw, neg_big, ok)
                                        S.vsts(xf_ub[off], xv, m32, "NORM_B32")
                                        gt = S.vcmp(xv, bv[0], m32, "gt")
                                        bv[0] = S.vsel(xv, bv[0], gt)
                                        bi[0] = S.vsel(ci[0], bi[0], gt)
                                        above = S.vcmp(xv, cmin_v, m32, "gt")
                                        cnt[0] = S.vadd(
                                            cnt[0],
                                            S.vsel(one_i, zero_i, above),
                                            m32,
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                else:
                                    for k in T.serial(TAIL_VECS):
                                        off = k * VL
                                        xv_raw = S.vcvt(
                                            S.vld(x_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        ok = S.vcmp(xv_raw, xv_raw, m32, "eq")
                                        xv = S.vsel(xv_raw, neg_big, ok)
                                        S.vsts(xf_ub[off], xv, m32, "NORM_B32")
                                        gt = S.vcmp(xv, bv[0], m32, "gt")
                                        bv[0] = S.vsel(xv, bv[0], gt)
                                        bi[0] = S.vsel(ci[0], bi[0], gt)
                                        above = S.vcmp(xv, cmin_v, m32, "gt")
                                        cnt[0] = S.vadd(
                                            cnt[0],
                                            S.vsel(one_i, zero_i, above),
                                            m32,
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                rmax_raw = S.vcmax(bv[0], m32)
                                rmax = S.vdupv(rmax_raw, m32)
                                is_mx = S.vcmp(bv[0], rmax, m32, "eq")
                                big_i = S.vdup(T.int32(2147483647), "int32", m32)
                                win = S.vcmin(S.vsel(bi[0], big_i, is_mx), m32)
                                S.vsts(tmax_ub[0], rmax_raw, m32, "ONEPT_B32")
                                S.vsts(targ_ub[0], win, m32, "ONEPT_B32")
                                S.vsts(
                                    ngt_ub[0], S.vcadd(cnt[0], m32), m32, "ONEPT_B32"
                                )

                            val1 = tmax_ub[0]
                            lidx1 = targ_ub[0]
                            n_gt = ngt_ub[0]
                            if top_i[min_slot] == T.int32(2147483647):
                                filled = filled + T.int32(1)
                            top_v[min_slot] = val1
                            top_i[min_slot] = col0 + lidx1
                            xf_ub[lidx1] = T.float32(-3.4e38)
                            nm_v = T.alloc_var("float32")
                            nm_i = T.alloc_var("int32")
                            nm_s = T.alloc_var("int32")
                            nm_v = T.float32(3.4e38)
                            nm_i = T.int32(-1)
                            nm_s = T.int32(0)
                            for j in T.serial(k_top):
                                vj = top_v[j]
                                ij = top_i[j]
                                better = T.if_then_else(
                                    vj < nm_v,
                                    1,
                                    T.if_then_else(
                                        vj == nm_v,
                                        T.if_then_else(ij > nm_i, 1, 0),
                                        0,
                                    ),
                                )
                                nm_v = T.if_then_else(better == 1, vj, nm_v)
                                nm_i = T.if_then_else(better == 1, ij, nm_i)
                                nm_s = T.if_then_else(better == 1, j, nm_s)
                            cur_min = nm_v
                            min_slot = nm_s

                            rem_steps = T.max(
                                T.int32(0), T.min(n_gt - 1, k_top - 1)
                            )
                            done = T.alloc_var("int32")
                            done = T.int32(0)
                            for _step in T.serial(rem_steps):
                                if done == 0:
                                    with T.SimdVF():
                                        m32 = S.pset(32, "PAT_ALL")
                                        bv = S.alloc_local((1,), "float32")
                                        bi = S.alloc_local((1,), "int32")
                                        ci = S.alloc_local((1,), "int32")
                                        bv[0] = S.vdup(
                                            T.float32(-3.4e38), "float32", m32
                                        )
                                        bi[0] = S.vdup(T.int32(0), "int32", m32)
                                        ci[0] = S.vci(0, "int32")
                                        if ti < FULL_TILES:
                                            for k in T.serial(TILE_VECS):
                                                xv = S.vld(xf_ub[k * VL])
                                                gt = S.vcmp(xv, bv[0], m32, "gt")
                                                bv[0] = S.vsel(xv, bv[0], gt)
                                                bi[0] = S.vsel(ci[0], bi[0], gt)
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        else:
                                            for k in T.serial(TAIL_VECS):
                                                xv = S.vld(xf_ub[k * VL])
                                                gt = S.vcmp(xv, bv[0], m32, "gt")
                                                bv[0] = S.vsel(xv, bv[0], gt)
                                                bi[0] = S.vsel(ci[0], bi[0], gt)
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        rmax_raw = S.vcmax(bv[0], m32)
                                        rmax = S.vdupv(rmax_raw, m32)
                                        is_mx = S.vcmp(bv[0], rmax, m32, "eq")
                                        big_i = S.vdup(
                                            T.int32(2147483647), "int32", m32
                                        )
                                        win = S.vcmin(
                                            S.vsel(bi[0], big_i, is_mx), m32
                                        )
                                        S.vsts(
                                            tmax_ub[0], rmax_raw, m32, "ONEPT_B32"
                                        )
                                        S.vsts(targ_ub[0], win, m32, "ONEPT_B32")
                                    val = tmax_ub[0]
                                    lidx = targ_ub[0]
                                    if val > cur_min:
                                        if top_i[min_slot] == T.int32(2147483647):
                                            filled = filled + T.int32(1)
                                        top_v[min_slot] = val
                                        top_i[min_slot] = col0 + lidx
                                        xf_ub[lidx] = T.float32(-3.4e38)
                                        nm_v = T.float32(3.4e38)
                                        nm_i = T.int32(-1)
                                        nm_s = T.int32(0)
                                        for j in T.serial(k_top):
                                            vj = top_v[j]
                                            ij = top_i[j]
                                            better = T.if_then_else(
                                                vj < nm_v,
                                                1,
                                                T.if_then_else(
                                                    vj == nm_v,
                                                    T.if_then_else(
                                                        ij > nm_i, 1, 0
                                                    ),
                                                    0,
                                                ),
                                            )
                                            nm_v = T.if_then_else(
                                                better == 1, vj, nm_v
                                            )
                                            nm_i = T.if_then_else(
                                                better == 1, ij, nm_i
                                            )
                                            nm_s = T.if_then_else(
                                                better == 1, j, nm_s
                                            )
                                        cur_min = nm_v
                                        min_slot = nm_s
                                    else:
                                        done = T.int32(1)

                    if filled < k_top:
                        # Row had fewer than k_top values > -3.4e38 (e.g. -inf
                        # or NaN entries). Backfill unfilled slots with the
                        # lowest unused valid indices in [0, VL) so every output
                        # index is distinct and guaranteed in [0, valid_vocab).
                        T.copy(X[row, 0:VL], x_ub[0:VL])
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            # Replace NaNs with -inf so backfilled slots never
                            # inject NaN into downstream selector softmax/argmax.
                            neg_inf_v = S.vdiv(
                                S.vdup(T.float32(-1.0), "float32", m32),
                                S.vdup(T.float32(0.0), "float32", m32),
                                m32,
                            )
                            xv_raw = S.vcvt(
                                S.vld(x_ub[0], "UNPK_B16"), "float32", m32
                            )
                            ok = S.vcmp(xv_raw, xv_raw, m32, "eq")
                            S.vsts(
                                xf_ub[0],
                                S.vsel(xv_raw, neg_inf_v, ok),
                                m32,
                                "NORM_B32",
                            )
                        for cand in T.serial(VL):
                            if filled < k_top:
                                used = T.alloc_var("int32")
                                used = T.int32(0)
                                for j in T.serial(k_top):
                                    if top_i[j] == cand:
                                        used = T.int32(1)
                                if used == 0:
                                    slot = T.alloc_var("int32")
                                    slot = T.int32(0)
                                    for j in T.serial(k_top):
                                        if top_i[j] == T.int32(2147483647):
                                            slot = j
                                    top_v[slot] = xf_ub[cand]
                                    top_i[slot] = cand
                                    filled = filled + T.int32(1)

                    for i in T.serial(k_top):
                        for j in T.serial(k_top - 1):
                            if j >= i:
                                vi = top_v[i]
                                ii = top_i[i]
                                vn = top_v[j + 1]
                                in_ = top_i[j + 1]
                                swap = T.if_then_else(
                                    vn > vi,
                                    1,
                                    T.if_then_else(
                                        vn == vi,
                                        T.if_then_else(in_ < ii, 1, 0),
                                        0,
                                    ),
                                )
                                if swap == 1:
                                    top_v[i] = vn
                                    top_i[i] = in_
                                    top_v[j + 1] = vi
                                    top_i[j + 1] = ii

                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        S.vsts(
                            out_v_ub[0],
                            S.vcvt(S.vld(top_v[0]), "bfloat16", m32),
                            m32,
                            "PK_B32",
                        )
                    T.copy(out_v_ub[0:k_top], OUT_V[row, 0:k_top])
                    T.copy(top_i, OUT_I[row, 0:k_top])

    return tilelang.compile(main_topk16, target="ascend", pass_configs=pass_cfg)


def fused_bf16_topk16(
    logits: torch.Tensor,
    k: int,
    valid_vocab: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Single-pass BF16 exact top-16 over ``logits[:, :valid_vocab]`` -> ``(vals_bf16, ids_int32)``."""
    if not is_tilelang_available() or k != 16:
        return None
    if (
        logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return None
    rows, v_pad = logits.shape
    # Beats CANN TopKV2 by ~1.78x for R >= 24; for R < 24 CANN TopKV2 is faster.
    if (
        rows < 24
        or valid_vocab < k
        or valid_vocab > v_pad
        or valid_vocab % _VL != 0
    ):
        return None
    tile = 4096 if valid_vocab >= 4096 else _VL
    num_aiv = _get_num_aiv(logits.device.index or 0)
    out_v = torch.empty((rows, k), dtype=torch.bfloat16, device=logits.device)
    out_i = torch.empty((rows, k), dtype=torch.int32, device=logits.device)
    kernel = _compile_bf16_topk16(num_aiv, v_pad, valid_vocab, tile, k)
    kernel(logits, out_v, out_i, rows)
    return out_v, out_i


# ---------------------------------------------------------------------------
# OPT 6D: DFlash-2 Draft Fused Kernels
#   1. fused_draft_split_qkv_qknorm_rope (weighted QK-RMSNorm + NeoX RoPE)
#   2. fused_dflash_conv_finish_add_rmsnorm (grouped conv finish + add + RMSNorm)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_draft_split_qkv_qknorm_rope(
    num_aiv: int,
    qkv_cols: int,
    num_q_heads: int,
    num_kv_heads: int,
    q_chunks: int,
    pos_dtype: str,
    cs_dtype: str,
    w_dtype: str,
    use_kv_cache: bool = False,
    loc_dtype: str = "int64",
):
    D = _HEAD_DIM
    VL = _VL
    Q_SIZE = num_q_heads * D
    KV_SIZE = num_kv_heads * D
    QH_CHUNK = num_q_heads // q_chunks
    Q_CHUNK_ELEMS = QH_CHUNK * D
    TASKS_PER_ROW = q_chunks + 1
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"
    w_is_bf16 = w_dtype == "bfloat16"
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    MAX_POS_dyn = T.dynamic("MAX_POS")
    S_KV_dyn = T.dynamic("S_KV")

    if use_kv_cache:

        @T.prim_func
        def main_draft_qkv_rope_kvcache(
            QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
            W_Q: T.Tensor((D,), w_dtype),
            W_K: T.Tensor((D,), w_dtype),
            KV_LOC: T.Tensor((R_dyn,), loc_dtype),
            Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
            K_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            V_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)
                wq_ub = T.alloc_shared((D,), w_dtype)
                wk_ub = T.alloc_shared((D,), w_dtype)

                T.copy(W_Q[0:D], wq_ub)
                T.copy(W_K[0:D], wk_ub)

                total_tasks = R_s * TASKS_PER_ROW
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // TASKS_PER_ROW
                        chunk = t_id % TASKS_PER_ROW
                        pos = POS[row]
                        if chunk < q_chunks:
                            col0 = chunk * Q_CHUNK_ELEMS
                            T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                w0 = (
                                    S.vcvt(S.vld(wq_ub[0], "UNPK_B16"), "float32", m32)
                                    if w_is_bf16
                                    else S.vld(wq_ub[0])
                                )
                                w1 = (
                                    S.vcvt(S.vld(wq_ub[VL], "UNPK_B16"), "float32", m32)
                                    if w_is_bf16
                                    else S.vld(wq_ub[VL])
                                )
                                for h in T.serial(QH_CHUNK):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(q_in_ub[off], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                    y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        q_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        q_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                        else:
                            slot = KV_LOC[row]
                            if slot >= 0:
                                T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                                T.copy(
                                    QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                                    v_ub,
                                )
                                T.copy(COS_SIN[pos, 0:D], cs_ub)
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(T.float32(1.0), "float32", m32)
                                    cos_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[0])
                                    )
                                    sin_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[VL])
                                    )
                                    w0 = (
                                        S.vcvt(
                                            S.vld(wk_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        if w_is_bf16
                                        else S.vld(wk_ub[0])
                                    )
                                    w1 = (
                                        S.vcvt(
                                            S.vld(wk_ub[VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if w_is_bf16
                                        else S.vld(wk_ub[VL])
                                    )
                                    for h in T.serial(num_kv_heads):
                                        off = h * D
                                        x0 = S.vcvt(
                                            S.vld(k_in_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        x1 = S.vcvt(
                                            S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(x0, x0, m32),
                                                S.vmul(x1, x1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        var_v = S.vadds(
                                            S.vmuls(sq, T.float32(INV_D), m32),
                                            eps_s,
                                            m32,
                                        )
                                        rstd_v = S.vdupv(
                                            S.vdiv(
                                                one_v,
                                                S.vsqrt(
                                                    var_v, m32, precision="ftz_true"
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        y0 = S.vmul(
                                            S.vmul(x0, rstd_v, m32), w0, m32
                                        )
                                        y1 = S.vmul(
                                            S.vmul(x1, rstd_v, m32), w1, m32
                                        )
                                        o0 = S.vsub(
                                            S.vmul(y0, cos_v, m32),
                                            S.vmul(y1, sin_v, m32),
                                            m32,
                                        )
                                        o1 = S.vadd(
                                            S.vmul(y0, sin_v, m32),
                                            S.vmul(y1, cos_v, m32),
                                            m32,
                                        )
                                        S.vsts(
                                            k_out_ub[off],
                                            S.vcvt(o0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            k_out_ub[off + VL],
                                            S.vcvt(o1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                T.copy(k_out_ub, K_CACHE[slot, 0:KV_SIZE])
                                T.copy(v_ub, V_CACHE[slot, 0:KV_SIZE])

        return tilelang.compile(
            main_draft_qkv_rope_kvcache, target="ascend", pass_configs=pass_cfg
        )

    @T.prim_func
    def main_draft_qkv_rope(
        QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
        POS: T.Tensor((R_dyn,), pos_dtype),
        COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
        W_Q: T.Tensor((D,), w_dtype),
        W_K: T.Tensor((D,), w_dtype),
        Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
        K_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        V_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            cs_ub = T.alloc_shared((D,), cs_dtype)
            wq_ub = T.alloc_shared((D,), w_dtype)
            wk_ub = T.alloc_shared((D,), w_dtype)

            T.copy(W_Q[0:D], wq_ub)
            T.copy(W_K[0:D], wk_ub)

            total_tasks = R_s * TASKS_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TASKS_PER_ROW
                    chunk = t_id % TASKS_PER_ROW
                    pos = POS[row]
                    if chunk < q_chunks:
                        col0 = chunk * Q_CHUNK_ELEMS
                        T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                        T.copy(COS_SIN[pos, 0:D], cs_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            cos_v = (
                                S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[0])
                            )
                            sin_v = (
                                S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[VL])
                            )
                            w0 = (
                                S.vcvt(S.vld(wq_ub[0], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wq_ub[0])
                            )
                            w1 = (
                                S.vcvt(S.vld(wq_ub[VL], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wq_ub[VL])
                            )
                            for h in T.serial(QH_CHUNK):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(q_in_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                x1 = S.vcvt(
                                    S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                o0 = S.vsub(
                                    S.vmul(y0, cos_v, m32),
                                    S.vmul(y1, sin_v, m32),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(y0, sin_v, m32),
                                    S.vmul(y1, cos_v, m32),
                                    m32,
                                )
                                S.vsts(
                                    q_out_ub[off],
                                    S.vcvt(o0, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    q_out_ub[off + VL],
                                    S.vcvt(o1, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                    else:
                        T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                        T.copy(
                            QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                            v_ub,
                        )
                        T.copy(COS_SIN[pos, 0:D], cs_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            cos_v = (
                                S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[0])
                            )
                            sin_v = (
                                S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[VL])
                            )
                            w0 = (
                                S.vcvt(S.vld(wk_ub[0], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wk_ub[0])
                            )
                            w1 = (
                                S.vcvt(S.vld(wk_ub[VL], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wk_ub[VL])
                            )
                            for h in T.serial(num_kv_heads):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(k_in_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                x1 = S.vcvt(
                                    S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                o0 = S.vsub(
                                    S.vmul(y0, cos_v, m32),
                                    S.vmul(y1, sin_v, m32),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(y0, sin_v, m32),
                                    S.vmul(y1, cos_v, m32),
                                    m32,
                                )
                                S.vsts(
                                    k_out_ub[off],
                                    S.vcvt(o0, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    k_out_ub[off + VL],
                                    S.vcvt(o1, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(k_out_ub, K_OUT[row, 0:KV_SIZE])
                        T.copy(v_ub, V_OUT[row, 0:KV_SIZE])

    return tilelang.compile(
        main_draft_qkv_rope, target="ascend", pass_configs=pass_cfg
    )


def fused_draft_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE -> ``(Q, K, V)``."""
    if (
        not is_tilelang_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    pos_flat = positions.reshape(-1)
    pos_dtype = _torch_int_dtype_name(pos_flat)
    cs_dtype = _torch_float_dtype_name(cos_sin_cache)
    wq_dtype = _torch_float_dtype_name(q_weight)
    wk_dtype = _torch_float_dtype_name(k_weight)
    if (
        pos_dtype is None
        or cs_dtype is None
        or wq_dtype is None
        or wk_dtype is None
        or wq_dtype != wk_dtype
        or not pos_flat.is_contiguous()
        or pos_flat.shape != (rows,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or not cos_sin_cache.is_contiguous()
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
    ):
        return None
    q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None
    num_aiv = _get_num_aiv(qkv.device.index or 0)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    kernel = _compile_draft_split_qkv_qknorm_rope(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        q_chunks,
        pos_dtype,
        cs_dtype,
        wq_dtype,
    )
    kernel(
        qkv,
        pos_flat,
        cos_sin_cache,
        q_weight,
        k_weight,
        q_out,
        k_out,
        v_out,
        rows,
        float(eps),
    )
    return q_out, k_out, v_out


def fused_draft_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Optional[torch.Tensor]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE + direct KV cache scatter."""
    if (
        not is_tilelang_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    pos_flat = positions.reshape(-1)
    loc_flat = kv_loc.reshape(-1)
    pos_dtype = _torch_int_dtype_name(pos_flat)
    loc_dtype = _torch_int_dtype_name(loc_flat)
    cs_dtype = _torch_float_dtype_name(cos_sin_cache)
    wq_dtype = _torch_float_dtype_name(q_weight)
    wk_dtype = _torch_float_dtype_name(k_weight)
    if (
        pos_dtype is None
        or loc_dtype is None
        or cs_dtype is None
        or wq_dtype is None
        or wk_dtype is None
        or wq_dtype != wk_dtype
        or not pos_flat.is_contiguous()
        or not loc_flat.is_contiguous()
        or pos_flat.shape != (rows,)
        or loc_flat.shape != (rows,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or not cos_sin_cache.is_contiguous()
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None
    q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None
    num_aiv = _get_num_aiv(qkv.device.index or 0)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    k_cache_2d = k_cache.view(-1, kv_size)
    v_cache_2d = v_cache.view(-1, kv_size)
    kernel = _compile_draft_split_qkv_qknorm_rope(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        q_chunks,
        pos_dtype,
        cs_dtype,
        wq_dtype,
        use_kv_cache=True,
        loc_dtype=loc_dtype,
    )
    kernel(
        qkv,
        pos_flat,
        cos_sin_cache,
        q_weight,
        k_weight,
        loc_flat,
        q_out,
        k_cache_2d,
        v_cache_2d,
        rows,
        float(eps),
    )
    return q_out


@lru_cache(None)
def _compile_dflash_conv_finish_add_rmsnorm(
    num_aiv: int,
    hidden_dim: int,
    group_size: int,
    block_size: int,
):
    VL = _VL
    G = hidden_dim // group_size
    NVEC = hidden_dim // VL
    G_UB_PAD = ((G + VL - 1) // VL) * VL
    SHIFT = int(math.log2(group_size))
    GROUPS_PER_VEC = VL // group_size
    VECS_PER_G_LOAD = VL // GROUPS_PER_VEC
    FULL_LOADS = NVEC // VECS_PER_G_LOAD
    REM_VECS = NVEC % VECS_PER_G_LOAD
    INV_D = 1.0 / float(hidden_dim)
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_conv_add_norm(
        H: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        COEF: T.Tensor((R_dyn, 4, G), "bfloat16"),
        BASE: T.Tensor((2, hidden_dim), "bfloat16"),
        RES: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        W_NORM: T.Tensor((hidden_dim,), "bfloat16"),
        NORM_OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        RES_OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            x0_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            x1_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            r_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            b0_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            b1_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            wn_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            d0_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            d1_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            ro_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            no_ub = T.alloc_shared((hidden_dim,), "bfloat16")

            T.copy(BASE[0, 0:hidden_dim], b0_ub)
            T.copy(BASE[1, 0:hidden_dim], b1_ub)
            T.copy(W_NORM[0:hidden_dim], wn_ub)

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    row = bx + it * num_aiv
                    pos_blk = row % block_size
                    T.copy(H[row, 0:hidden_dim], x0_ub)
                    T.copy(RES[row, 0:hidden_dim], r_ub)
                    T.copy(COEF[row, 2, 0:G], d0_ub[0:G])
                    if pos_blk >= 1:
                        T.copy(H[row - 1, 0:hidden_dim], x1_ub)
                        T.copy(COEF[row, 3, 0:G], d1_ub[0:G])
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        base_idx = S.vshrs(S.vci(0, "int32"), T.int32(SHIFT), m32)
                        acc = S.alloc_local((1,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        if pos_blk >= 1:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_v = S.vcvt(
                                    S.vld(d1_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_v, idx),
                                        m32,
                                    )
                                    cv = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    S.vsts(
                                        ro_ub[off],
                                        S.vcvt(rn, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_vt = S.vcvt(
                                    S.vld(d1_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_vt, idx),
                                        m32,
                                    )
                                    cv = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    S.vsts(
                                        ro_ub[off],
                                        S.vcvt(rn, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                        else:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    cv = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    S.vsts(
                                        ro_ub[off],
                                        S.vcvt(rn, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    cv = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    S.vsts(
                                        ro_ub[off],
                                        S.vcvt(rn, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                        # Accumulate RMS denominator from the BF16-rounded
                        # residual in ro_ub so denominator and numerator agree.
                        S.mem_bar("VST_VLD")
                        for k in T.serial(NVEC):
                            off = k * VL
                            rq = S.vcvt(
                                S.vld(ro_ub[off], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(acc[0], rq, rq, m32)
                        sq = S.vcadd(acc[0], m32)
                        rstd = S.vdupv(
                            S.vdiv(
                                one_v,
                                S.vsqrt(
                                    S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32),
                                        eps_s,
                                        m32,
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                                precision="ftz_true",
                            ),
                            m32,
                        )
                        for k in T.serial(NVEC):
                            off = k * VL
                            rn = S.vcvt(
                                S.vld(ro_ub[off], "UNPK_B16"), "float32", m32
                            )
                            wn = S.vcvt(
                                S.vld(wn_ub[off], "UNPK_B16"), "float32", m32
                            )
                            S.vsts(
                                no_ub[off],
                                S.vcvt(
                                    S.vmul(S.vmul(rn, rstd, m32), wn, m32),
                                    "bfloat16",
                                    m32,
                                ),
                                m32,
                                "PK_B32",
                            )
                    T.copy(no_ub, NORM_OUT[row, 0:hidden_dim])
                    T.copy(ro_ub, RES_OUT[row, 0:hidden_dim])

    return tilelang.compile(
        main_conv_add_norm, target="ascend", pass_configs=pass_cfg
    )


def fused_dflash_conv_finish_add_rmsnorm(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    block_size: int,
    group_size: int,
    taps: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused DFlash grouped-conv finish + residual add + RMSNorm -> ``(norm_out, res_out)``."""
    if not is_tilelang_available() or taps != 2:
        return None
    if group_size not in (8, 16, 32) or block_size <= 0:
        return None
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or coef_all.dtype != torch.bfloat16
        or not coef_all.is_contiguous()
        or base.dtype != torch.bfloat16
        or not base.is_contiguous()
        or residual.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
    ):
        return None
    rows, hidden_dim = hidden_states.shape
    num_groups = hidden_dim // group_size
    if (
        rows == 0
        or hidden_dim % group_size != 0
        or hidden_dim % _VL != 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or coef_all.shape != (rows, 4, num_groups)
        or base.shape != (2, hidden_dim)
        or residual.shape != (rows, hidden_dim)
        or norm_weight.shape != (hidden_dim,)
    ):
        return None
    num_aiv = _get_num_aiv(hidden_states.device.index or 0)
    norm_out = torch.empty_like(hidden_states)
    res_out = torch.empty_like(hidden_states)
    kernel = _compile_dflash_conv_finish_add_rmsnorm(
        num_aiv, hidden_dim, group_size, block_size
    )
    kernel(
        hidden_states,
        coef_all,
        base,
        residual,
        norm_weight,
        norm_out,
        res_out,
        rows,
        float(eps),
    )
    return norm_out, res_out


# ---------------------------------------------------------------------------
# OPT 7A: Fused Draft Target-Hidden KV Inject (K-RMSNorm + NeoX RoPE + Store)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_draft_kv_knorm_rope_store(
    num_aiv: int,
    total_cols: int,
    num_kv_heads: int,
    pos_dtype: str,
    loc_dtype: str,
    cs_dtype: str,
    w_dtype: str,
    use_commit_lens: bool,
):
    D = _HEAD_DIM
    VL = _VL
    KV_SIZE = num_kv_heads * D
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"
    w_is_bf16 = w_dtype == "bfloat16"
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    P_dyn = T.dynamic("P")
    CAP_dyn = T.dynamic("CAP")
    BS_dyn = T.dynamic("BS")

    if use_commit_lens:

        @T.prim_func
        def main_draft_kv_store_prefix(
            KV_ALL: T.Tensor((R_dyn, total_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((P_dyn, D), cs_dtype),
            W_K: T.Tensor((D,), w_dtype),
            LOC: T.Tensor((R_dyn,), loc_dtype),
            COMMIT_LENS: T.Tensor((BS_dyn,), "int32"),
            K_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            V_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            col_off: T.int32,
            block_size: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)
                wk_ub = T.alloc_shared((D,), w_dtype)

                T.copy(W_K[0:D], wk_ub)

                if bx < R_s:
                    num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                    for it in T.serial(num_iters):
                        row = bx + it * num_aiv
                        req = row // block_size
                        within = row % block_size
                        cl = COMMIT_LENS[req]
                        loc = LOC[row]
                        do_write = T.if_then_else(
                            within < cl,
                            T.if_then_else(loc > 0, 1, 0),
                            0,
                        )
                        if do_write == 1:
                            pos = POS[row]
                            T.copy(
                                KV_ALL[row, col_off : col_off + KV_SIZE], k_in_ub
                            )
                            T.copy(
                                KV_ALL[
                                    row,
                                    col_off + KV_SIZE : col_off + 2 * KV_SIZE,
                                ],
                                v_ub,
                            )
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(
                                        S.vld(cs_ub[0], "UNPK_B16"), "float32", m32
                                    )
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(
                                        S.vld(cs_ub[VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                w0 = (
                                    S.vcvt(
                                        S.vld(wk_ub[0], "UNPK_B16"), "float32", m32
                                    )
                                    if w_is_bf16
                                    else S.vld(wk_ub[0])
                                )
                                w1 = (
                                    S.vcvt(
                                        S.vld(wk_ub[VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if w_is_bf16
                                    else S.vld(wk_ub[VL])
                                )
                                for h in T.serial(num_kv_heads):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(k_in_ub[off], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32),
                                        eps_s,
                                        m32,
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(
                                                var_v, m32, precision="ftz_true"
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(
                                        S.vmul(x0, rstd_v, m32), w0, m32
                                    )
                                    y1 = S.vmul(
                                        S.vmul(x1, rstd_v, m32), w1, m32
                                    )
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        k_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        k_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(k_out_ub, K_CACHE[loc, 0:KV_SIZE])
                            T.copy(v_ub, V_CACHE[loc, 0:KV_SIZE])

        return tilelang.compile(
            main_draft_kv_store_prefix, target="ascend", pass_configs=pass_cfg
        )

    @T.prim_func
    def main_draft_kv_store(
        KV_ALL: T.Tensor((R_dyn, total_cols), "bfloat16"),
        POS: T.Tensor((R_dyn,), pos_dtype),
        COS_SIN: T.Tensor((P_dyn, D), cs_dtype),
        W_K: T.Tensor((D,), w_dtype),
        LOC: T.Tensor((R_dyn,), loc_dtype),
        K_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        V_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        col_off: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            cs_ub = T.alloc_shared((D,), cs_dtype)
            wk_ub = T.alloc_shared((D,), w_dtype)

            T.copy(W_K[0:D], wk_ub)

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    row = bx + it * num_aiv
                    loc = LOC[row]
                    if loc > 0:
                        pos = POS[row]
                        T.copy(
                            KV_ALL[row, col_off : col_off + KV_SIZE], k_in_ub
                        )
                        T.copy(
                            KV_ALL[
                                row, col_off + KV_SIZE : col_off + 2 * KV_SIZE
                            ],
                            v_ub,
                        )
                        T.copy(COS_SIN[pos, 0:D], cs_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            cos_v = (
                                S.vcvt(
                                    S.vld(cs_ub[0], "UNPK_B16"), "float32", m32
                                )
                                if cs_is_bf16
                                else S.vld(cs_ub[0])
                            )
                            sin_v = (
                                S.vcvt(
                                    S.vld(cs_ub[VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if cs_is_bf16
                                else S.vld(cs_ub[VL])
                            )
                            w0 = (
                                S.vcvt(
                                    S.vld(wk_ub[0], "UNPK_B16"), "float32", m32
                                )
                                if w_is_bf16
                                else S.vld(wk_ub[0])
                            )
                            w1 = (
                                S.vcvt(
                                    S.vld(wk_ub[VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if w_is_bf16
                                else S.vld(wk_ub[VL])
                            )
                            for h in T.serial(num_kv_heads):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(k_in_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                x1 = S.vcvt(
                                    S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32),
                                    eps_s,
                                    m32,
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(
                                            var_v, m32, precision="ftz_true"
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                o0 = S.vsub(
                                    S.vmul(y0, cos_v, m32),
                                    S.vmul(y1, sin_v, m32),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(y0, sin_v, m32),
                                    S.vmul(y1, cos_v, m32),
                                    m32,
                                )
                                S.vsts(
                                    k_out_ub[off],
                                    S.vcvt(o0, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    k_out_ub[off + VL],
                                    S.vcvt(o1, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(k_out_ub, K_CACHE[loc, 0:KV_SIZE])
                        T.copy(v_ub, V_CACHE[loc, 0:KV_SIZE])

    return tilelang.compile(
        main_draft_kv_store, target="ascend", pass_configs=pass_cfg
    )


def fused_draft_kv_knorm_rope_store(
    kv_all: torch.Tensor,
    col_offset: int,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
) -> bool:
    """Fused draft KV slice + weighted K-RMSNorm + NeoX RoPE + direct KV cache store."""
    if (
        not is_tilelang_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return False
    if kv_all.ndim != 2 or kv_all.dtype != torch.bfloat16 or not kv_all.is_contiguous():
        return False
    rows, total_cols = kv_all.shape
    kv_size = num_kv_heads * head_dim
    if rows == 0 or col_offset < 0 or col_offset + 2 * kv_size > total_cols:
        return False
    pos_flat = positions.reshape(-1)
    loc_flat = cache_loc.reshape(-1)
    pos_dtype = _torch_int_dtype_name(pos_flat)
    loc_dtype = _torch_int_dtype_name(loc_flat)
    cs_dtype = _torch_float_dtype_name(cos_sin_cache)
    wk_dtype = _torch_float_dtype_name(k_weight)
    if (
        pos_dtype is None
        or loc_dtype is None
        or cs_dtype is None
        or wk_dtype is None
        or not pos_flat.is_contiguous()
        or not loc_flat.is_contiguous()
        or pos_flat.shape != (rows,)
        or loc_flat.shape != (rows,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or not cos_sin_cache.is_contiguous()
        or k_weight.shape != (head_dim,)
        or not k_weight.is_contiguous()
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return False
    if commit_lens is not None:
        if (
            block_size <= 0
            or commit_lens.ndim != 1
            or commit_lens.dtype != torch.int32
            or not commit_lens.is_contiguous()
            or rows != commit_lens.numel() * block_size
        ):
            return False
        use_commit = True
    else:
        use_commit = False
    num_aiv = _get_num_aiv(kv_all.device.index or 0)
    k_cache_2d = k_cache.view(-1, kv_size)
    v_cache_2d = v_cache.view(-1, kv_size)
    kernel = _compile_draft_kv_knorm_rope_store(
        num_aiv,
        total_cols,
        num_kv_heads,
        pos_dtype,
        loc_dtype,
        cs_dtype,
        wk_dtype,
        use_commit,
    )
    if use_commit:
        kernel(
            kv_all,
            pos_flat,
            cos_sin_cache,
            k_weight,
            loc_flat,
            commit_lens,
            k_cache_2d,
            v_cache_2d,
            rows,
            int(col_offset),
            int(block_size),
            float(eps),
        )
    else:
        kernel(
            kv_all,
            pos_flat,
            cos_sin_cache,
            k_weight,
            loc_flat,
            k_cache_2d,
            v_cache_2d,
            rows,
            int(col_offset),
            float(eps),
        )
    return True
