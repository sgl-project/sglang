"""gfx942 DSA sparse decode (GLM-5.3-Flash), bit-identical to tilelang_sparse_fwd."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
from sglang.srt.environ import envs

_CO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsa_sparse_gfx942.co")
_DV, _W, _NI, _SM, _MAX_B, _COMB_LDS = 512, 2112, 33, 0.0625, 64, 528
# Heads per GPU -> ((max tokens, kernel, LDS bytes, combine kernel, blocks/head), ...)
TABLES = {
    8: (
        (9, "ds_part_v1q", 41216, "ds_comb_v", 1),
        (64, "ds_part_v4q", 16640, "ds_comb_v", 1),
    ),
    16: (
        (9, "ds_part_v1q_h16_pbd_eh", 41216, "ds_comb_v_h16_c2f", 4),
        (27, "ds_part_v4q_h16_pbd_pfq_eh", 9216, "ds_comb_v_h16_c2f", 4),
        (64, "ds_part_v4q_h16_pbd_pfq_eh", 9216, "ds_comb_v_h16", 1),
    ),
}
_fns = {}
logger = logging.getLogger(__name__)


def _kernels(device):
    fns = _fns.get("all")
    if fns is not None:
        return fns
    fns = False
    try:
        props = torch.cuda.get_device_properties(device)
        if props.gcnArchName.split(":")[0] == "gfx942":
            lib, mod = hip_lib(), ctypes.c_void_p()
            check_hip(
                lib.hipModuleLoad(ctypes.byref(mod), _CO.encode()), "hipModuleLoad"
            )
            fns = {}
            for rows in TABLES.values():
                for name in {n for r in rows for n in (r[1], r[3])}:
                    fn = ctypes.c_void_p()
                    check_hip(
                        lib.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()),
                        f"hipModuleGetFunction {name}",
                    )
                    fns[name] = fn
    except (OSError, RuntimeError) as e:
        fns = False
        logger.warning("dsa_sparse_gfx942 disabled: %s", e)
    _fns["all"] = fns
    return fns


def _launch(fn, grid, block, shared, args, stream):
    params = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args]
    )
    check_hip(
        hip_lib().hipModuleLaunchKernel(
            fn, grid[0], grid[1], 1, block, 1, 1, shared, stream, params, None
        ),
        "hipModuleLaunchKernel",
    )


def _in_range(q, kv, indices, sm_scale, d_v):
    if not (
        envs.SGLANG_ROCM_DSA_SPARSE_GFX942.get()
        and sm_scale == _SM
        and d_v == _DV
        and q.dim() == 3
        and kv.dim() == 3
        and indices.dim() == 3
        and not torch.compiler.is_compiling()
    ):
        return False
    B, H = q.shape[0], q.shape[1]
    return (
        1 <= B <= _MAX_B
        and H in TABLES
        and q.shape == (B, H, _DV)
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and q.data_ptr() % 16 == 0
        and kv.shape[1:] == (1, _DV)
        and kv.dtype == torch.float8_e4m3fnuz
        and kv.stride(2) == 1
        and kv.stride(0) == _DV
        and kv.data_ptr() % 16 == 0
        and 1 <= kv.shape[0] < 2**31
        and indices.shape == (B, 1, _W)
        and indices.dtype == torch.int32
        and indices.is_contiguous()
        and kv.device == q.device
        and indices.device == q.device
    )


def try_sparse_decode(q, kv, indices, sm_scale, d_v=512):
    """tilelang_sparse_fwd(...) from a prebuilt kernel, or None when out of range."""
    if not _in_range(q, kv, indices, sm_scale, d_v):
        return None
    fns = _kernels(q.device)
    if not fns:
        return None
    B, H = q.shape[0], q.shape[1]
    name, lds, comb, cmul = next(r[1:] for r in TABLES[H] if B <= r[0])
    po = q.new_empty(1, B, _NI, H, _DV)
    pl = torch.empty(1, B, _NI, H, dtype=torch.float32, device=q.device)
    out = q.new_empty(1, B, H, _DV)
    P, Int = ctypes.c_void_p, ctypes.c_int
    stream = ctypes.c_void_p(torch.cuda.current_stream(q.device).cuda_stream)
    _launch(
        fns[name],
        (B, _NI),
        256,
        lds,
        [
            P(indices.data_ptr()),
            P(kv.data_ptr()),
            P(pl.data_ptr()),
            P(po.data_ptr()),
            P(q.data_ptr()),
            Int(kv.shape[0]),
            Int(B),
        ],
        stream,
    )
    _launch(
        fns[comb],
        (B * H * cmul, 1),
        64,
        _COMB_LDS,
        [P(out.data_ptr()), P(pl.data_ptr()), P(po.data_ptr()), Int(B)],
        stream,
    )
    return out
