"""gfx942 KDA decode for 8 heads of 128 x 128, bit-identical to the Triton decode()."""

import ctypes
import os

import torch

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
from sglang.srt.environ import envs

_CO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kda_decode_gfx942.co")
_HV, _K, _V = 8, 128, 128
# (max requests, kernel, columns per lane, waves per workgroup); first row covering N.
_TABLE = (
    (1, 408, 1, 4),
    (8, 408, 2, 4),
    (12, 152, 2, 4),
    (16, 152, 4, 4),
    (64, 152, 2, 4),
)
_MAX_N = _TABLE[-1][0]
_state = {}


def _kernels(device):
    ks = _state.get("k")
    if ks is None:
        ks = False
        if (
            torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            == "gfx942"
        ):
            lib = hip_lib()
            mod = ctypes.c_void_p()
            check_hip(
                lib.hipModuleLoad(ctypes.byref(mod), _CO.encode()), "hipModuleLoad"
            )
            ks = {}
            for _, var, cpt, _ in _TABLE:
                for add in (0, 1024, 2048, 3072):
                    name = f"kddx{var + add}_c{cpt}"
                    if name not in ks:
                        fn = ctypes.c_void_p()
                        check_hip(
                            lib.hipModuleGetFunction(
                                ctypes.byref(fn), mod, name.encode()
                            ),
                            "hipModuleGetFunction",
                        )
                        ks[name] = fn
            ks = (lib.hipModuleLaunchKernel, ks)
        _state["k"] = ks
    return ks


def _in_range(q, k, v, a, b, A_log, dt_bias, h0, idx, cu, lower_bound):
    if not (
        envs.SGLANG_ROCM_KDA_DECODE_GFX942.get()
        and lower_bound is not None
        and cu is not None
        and not torch.compiler.is_compiling()
        and q.dim() == 4
        and a.dim() == 2
        and b.dim() == 3
        and h0.dim() == 4
    ):
        return False
    T = q.shape[1]
    N = cu.numel() - 1
    bf, f32 = torch.bfloat16, torch.float32
    return (
        1 <= N <= _MAX_N
        and q.shape == (1, T, _HV, _K)
        and k.shape == (1, T, _HV, _K)
        and v.shape == (1, T, _HV, _V)
        and q.dtype == bf
        and k.dtype == bf
        and v.dtype == bf
        and q.stride(3) == 1
        and q.stride(2) == _K
        and k.stride(3) == 1
        and k.stride(2) == _K
        and v.stride(3) == 1
        and v.stride(2) == _V
        and q.stride(1) % 4 == 0
        and k.stride(1) % 4 == 0
        and q.data_ptr() % 8 == 0
        and k.data_ptr() % 8 == 0
        and a.shape == (T, _HV * _K)
        and a.dtype == bf
        and a.stride(1) == 1
        and a.stride(0) % 4 == 0
        and a.data_ptr() % 8 == 0
        and b.shape == (1, T, _HV)
        and b.dtype == bf
        and b.stride(2) == 1
        and A_log.numel() == _HV
        and A_log.dtype == f32
        and A_log.is_contiguous()
        and dt_bias.shape == (_HV * _K,)
        and dt_bias.dtype == f32
        and dt_bias.is_contiguous()
        and dt_bias.data_ptr() % 16 == 0
        and h0.shape[1:] == (_HV, _K, _V)
        and h0.dtype == f32
        and h0.stride(3) == 1
        and h0.stride(2) == _V
        and h0.stride(1) == _K * _V
        and h0.stride(0) % 4 == 0
        and h0.data_ptr() % 16 == 0
        and idx.dtype in (torch.int32, torch.int64)
        and idx.is_contiguous()
        and idx.numel() >= N
        and cu.dtype in (torch.int32, torch.int64)
        and cu.is_contiguous()
        and max(q.stride(1), k.stride(1), v.stride(1), a.stride(0), b.stride(1)) < 2**31
        and all(t.device == q.device for t in (k, v, a, b, A_log, dt_bias, h0, idx, cu))
    )


def decode(
    q,
    k,
    v,
    a,
    b,
    *,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    query_start_loc,
    lower_bound=None,
    **kwargs,
):
    """``TritonKDAKernel.decode`` from a prebuilt kernel, or None for fallback."""
    h0, idx, cu = ssm_states, cache_indices, query_start_loc
    if not _in_range(q, k, v, a, b, A_log, dt_bias, h0, idx, cu, lower_bound):
        return None
    ks = _kernels(q.device)
    if not ks:
        return None
    T, N = q.shape[1], cu.numel() - 1
    var, cpt, wpb = next((x, c, w) for bound, x, c, w in _TABLE if N <= bound)
    var += 1024 * (idx.dtype == torch.int64) + 2048 * (cu.dtype == torch.int64)
    o = q.new_empty(1, T, _HV, _V)
    P = ctypes.c_void_p
    i32 = ctypes.c_int
    args = [
        P(A_log.data_ptr()),
        P(a.data_ptr()),
        P(dt_bias.data_ptr()),
        ctypes.c_float(lower_bound),
        P(q.data_ptr()),
        P(k.data_ptr()),
        P(v.data_ptr()),
        P(b.data_ptr()),
        P(o.data_ptr()),
        P(h0.data_ptr()),
        P(idx.data_ptr()),
        ctypes.c_int64(h0.stride(0)),
        P(cu.data_ptr()),
        ctypes.c_float(_K**-0.5),
        i32(T),
        i32(a.stride(0)),
        i32(q.stride(1)),
        i32(k.stride(1)),
        i32(v.stride(1)),
        i32(b.stride(1)),
        i32(N),
        i32(wpb),
        i32(0),
    ]
    arr = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(x), ctypes.c_void_p) for x in args]
    )
    waves = N * _HV * (_V // (2 * cpt))
    u = ctypes.c_uint
    check_hip(
        ks[0](
            ks[1][f"kddx{var}_c{cpt}"],
            u((waves + wpb - 1) // wpb),
            u(1),
            u(1),
            u(64 * wpb),
            u(1),
            u(1),
            u(0),
            ctypes.c_void_p(torch.cuda.current_stream(q.device).cuda_stream),
            arr,
            None,
        ),
        "hipModuleLaunchKernel",
    )
    return o
