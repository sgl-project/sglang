"""Single-kernel fused SWA target-verify attention for Muse Spark on MI355X (gfx950).

Replaces the 2-kernel split-KV + reduce-norm-gate path for Muse Spark sliding-window target
verify (8 verify tokens, GQA 8, head_dim 64, BF16 Q, FP8 e4m3fn paged KV, window 2047) with
a single gfx950 HIP kernel using:
  - Native CDNA4 v_mfma_f32_16x16x32_bf16 (exact BF16 QK / PV, zero precision sacrifice)
  - Exact FP8 -> BF16 upcast via v_cvt_scalef32_pk_bf16_fp8
  - Hardware-transposed V loads via ds_read_b64_tr_b8 (XOR bank-conflict-free wave-private LDS)
  - Cooperative WG page-table preload into LDS + XCD-aware seq-grouped grid swizzle
  - Two single-launch cooperative split-K modes:
      * S == 1: in-WG split-K across W waves (zero global partials)
      * S > 1:  cross-WG split-K across S WGs with self-resetting agent-coherent last-WG merge
  - Fused epilogue: exact BF16 RNE round-trip + weightless per-head RMSNorm + optional sigmoid(o_gate)
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
from typing import Optional

import torch

from sglang.srt.rocm_muse_spark.finalize_allreduce import _check, _hip_lib

logger = logging.getLogger(__name__)

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "muse_swa_verify_fused.hip"
)
_PAGE_SHIFT_MAP = {16: 4, 32: 5, 64: 6, 128: 7}
_SUPPORTED_QGWS = (
    (4, 8, 1),
    (2, 4, 1),
    (2, 8, 1),
    (1, 4, 1),
    (1, 8, 1),
    (4, 16, 2),
    (4, 16, 4),
    (4, 8, 8),
)


class _FusedSwaArgs(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("table", ctypes.c_void_p),
        ("seqused_k", ctypes.c_void_p),
        ("k_scale", ctypes.c_void_p),
        ("v_scale", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("ws_o", ctypes.c_void_p),
        ("ws_ml", ctypes.c_void_p),
        ("ws_cnt", ctypes.c_void_p),
        ("q_s0", ctypes.c_int64),
        ("q_s1", ctypes.c_int64),
        ("k_s0", ctypes.c_int64),
        ("k_s1", ctypes.c_int64),
        ("k_s2", ctypes.c_int64),
        ("v_s0", ctypes.c_int64),
        ("v_s1", ctypes.c_int64),
        ("v_s2", ctypes.c_int64),
        ("out_s0", ctypes.c_int64),
        ("out_s1", ctypes.c_int64),
        ("g_s0", ctypes.c_int64),
        ("g_s1", ctypes.c_int64),
        ("table_stride", ctypes.c_int32),
        ("num_seqs", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("window", ctypes.c_int32),
        ("page_shift", ctypes.c_int32),
        ("heads_per_group", ctypes.c_int32),
        ("softmax_scale", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("seqlen_is_i64", ctypes.c_int32),
        ("grid_mode", ctypes.c_int32),
    ]


assert ctypes.sizeof(_FusedSwaArgs) == 232


def is_gfx950(device: torch.device | int = 0) -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    return (
        torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx950"
    )


def _build_or_cache(arch: str) -> str:
    with open(_SRC, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    cache_dir = os.path.join(
        tempfile.gettempdir(), "sglang_muse_swa_verify_fused_cache"
    )
    os.makedirs(cache_dir, exist_ok=True)
    co = os.path.join(cache_dir, f"muse_swa_verify_fused_{arch}_{src_hash}.co")
    if os.path.isfile(co):
        return co
    tmp_co = f"{co}.tmp.{os.getpid()}"
    hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
    cmd = [
        hipcc,
        "--genco",
        f"--offload-arch={arch}",
        "-O3",
        "-o",
        tmp_co,
        _SRC,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if os.path.exists(tmp_co):
            os.remove(tmp_co)
        raise RuntimeError(
            f"hipcc failed building muse_swa_verify_fused.hip:\n{res.stdout}\n{res.stderr}"
        )
    os.replace(tmp_co, co)
    return co


class _SwaKernel:
    def __init__(self, module, name: str):
        self._hip = _hip_lib()
        self.fn = ctypes.c_void_p()
        _check(
            self._hip.hipModuleGetFunction(
                ctypes.byref(self.fn), module, name.encode()
            ),
            name,
        )

    def launch(self, grid: int, args, stream: int, block: int) -> None:
        size = ctypes.c_size_t(ctypes.sizeof(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(args), 2, ctypes.addressof(size), 3
        )  # HIP_LAUNCH_PARAM_BUFFER_POINTER / _SIZE / _END
        _check(
            self._hip.hipModuleLaunchKernel(
                self.fn,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                ctypes.c_void_p(stream),
                None,
                ctypes.cast(extra, ctypes.c_void_p),
            ),
            "hipModuleLaunchKernel",
        )


class _FusedSwaModule:
    """Loaded code object, kernel handles, and persistent split-K workspace for one GPU."""

    def __init__(self, device: torch.device):
        h = _hip_lib()
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            co = _build_or_cache(arch)
            module = ctypes.c_void_p()
            _check(h.hipModuleLoad(ctypes.byref(module), co.encode()), "hipModuleLoad")
            self._module = module
            self._kernels: dict[tuple[int, int, int, int, int], _SwaKernel] = {}
            for qg, w, s in _SUPPORTED_QGWS:
                for pg in (0, 1):
                    for ng in (0, 1):
                        name = f"muse_swa_verify_qg{qg}_w{w}_s{s}_pg{pg}_ng{ng}"
                        self._kernels[(qg, w, s, pg, ng)] = _SwaKernel(module, name)
            # Persistent zero-initialized workspace for S > 1 cross-WG split-K (graph-capturable!)
            # Max slots = 512 (covers up to bs=32, kvh=4, QG=4), max S = 8:
            #   ws_o:  [512, 8, 16, 64] FP32 = 16 MiB
            #   ws_ml: [512, 8, 32] FP32     = 512 KiB
            #   ws_cnt:[512] int32           = 2 KiB (self-resetting to 0 inside last arriving WG!)
            self._max_slots = 512
            self._ws_o = torch.empty(
                (self._max_slots, 8, 16, 64), dtype=torch.float32, device=device
            )
            self._ws_ml = torch.empty(
                (self._max_slots, 8, 32), dtype=torch.float32, device=device
            )
            self._ws_cnt = torch.zeros(
                (self._max_slots,), dtype=torch.int32, device=device
            )

    def get(self, qg: int, w: int, s: int, pg: int, ng: int) -> _SwaKernel:
        return self._kernels[(qg, w, s, pg, ng)]


_MODULES: dict[int, _FusedSwaModule] = {}


def _get_module(device: torch.device) -> _FusedSwaModule:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    mod = _MODULES.get(idx)
    if mod is None:
        mod = _FusedSwaModule(device)
        _MODULES[idx] = mod
    return mod


def pick_config(num_seqs: int, num_kv_heads: int) -> tuple[int, int, int, int]:
    """Select (qg, waves, splits, grid_mode) for MI355X (256 CUs).

    Tuned across cold-KV (>380 MiB) HIP-graph sweeps on both TP8 (kvh=2, ps=16)
    and TP4 (kvh=4, ps=128) geometries as a function of sk = num_seqs * num_kv_heads.
    """
    sk = num_seqs * num_kv_heads
    if sk <= 8:
        return 4, 8, 8, 1
    if sk <= 16:
        return 4, 16, 4, 0
    if sk <= 32:
        return 4, 16, 2, 0
    if sk <= 64:
        return 4, 8, 1, 0
    if sk <= 128:
        return 2, 8, 1, 0
    if sk <= 256:
        return 1, 8, 1, 0
    return 2, 4, 1, 0


def muse_swa_verify_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    softmax_scale: float,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    *,
    window: int = 2047,
    gate: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    apply_norm_gate: bool = False,
    config: Optional[tuple[int, int, int, int]] = None,
) -> torch.Tensor:
    num_seqs = int(seqused_k.numel())
    num_kv_heads = int(k.shape[2])
    page_size = int(k.shape[1])
    num_q_heads = int(q.shape[1])

    assert q.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert k.dtype == torch.float8_e4m3fn and v.dtype == torch.float8_e4m3fn
    assert q.shape[0] == num_seqs * 8 and q.shape[2] == 64
    assert num_q_heads == num_kv_heads * 8
    assert k.shape[1] == v.shape[1] and page_size in _PAGE_SHIFT_MAP
    assert (
        q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and out.stride(-1) == 1
    )
    assert block_table.dtype == torch.int32 and block_table.stride(-1) == 1
    assert seqused_k.dtype in (torch.int32, torch.int64) and seqused_k.is_contiguous()

    page_shift = _PAGE_SHIFT_MAP[page_size]
    pg = 1 if page_size >= 32 else 0
    ng = 1 if apply_norm_gate else 0

    if apply_norm_gate and gate is not None:
        assert gate.dtype == torch.bfloat16 and gate.stride(-1) == 1
        if gate.ndim == 2:
            assert gate.shape[0] == q.shape[0] and gate.shape[1] == num_q_heads * 64
            g_s0 = int(gate.stride(0))
            g_s1 = 0
            heads_per_group = num_q_heads
        elif gate.ndim == 3:
            assert gate.shape[0] == q.shape[0]
            assert gate.shape[2] % 64 == 0
            assert gate.shape[1] * gate.shape[2] == num_q_heads * 64
            g_s0 = int(gate.stride(0))
            g_s1 = int(gate.stride(1))
            heads_per_group = int(gate.shape[2]) // 64
        else:
            raise ValueError(f"Unsupported gate ndim={gate.ndim}")
        gate_ptr = int(gate.data_ptr())
    else:
        gate_ptr = 0
        g_s0 = 0
        g_s1 = 0
        heads_per_group = num_q_heads

    if config is not None:
        qg, w, s, grid_mode = config
    else:
        qg, w, s, grid_mode = pick_config(num_seqs, num_kv_heads)

    mod = _get_module(q.device)
    if s > 1:
        num_slots = num_seqs * num_kv_heads * qg
        if num_slots > mod._max_slots:
            # Fallback safely to S=1 if caller requests huge bs with S>1
            qg, w, s, grid_mode = 1, 4, 1, 0

    args = _FusedSwaArgs(
        q=int(q.data_ptr()),
        k=int(k.data_ptr()),
        v=int(v.data_ptr()),
        table=int(block_table.data_ptr()),
        seqused_k=int(seqused_k.data_ptr()),
        k_scale=int(k_descale.data_ptr()) if k_descale is not None else 0,
        v_scale=int(v_descale.data_ptr()) if v_descale is not None else 0,
        gate=gate_ptr,
        out=int(out.data_ptr()),
        ws_o=int(mod._ws_o.data_ptr()) if s > 1 else 0,
        ws_ml=int(mod._ws_ml.data_ptr()) if s > 1 else 0,
        ws_cnt=int(mod._ws_cnt.data_ptr()) if s > 1 else 0,
        q_s0=int(q.stride(0)),
        q_s1=int(q.stride(1)),
        k_s0=int(k.stride(0)),
        k_s1=int(k.stride(1)),
        k_s2=int(k.stride(2)),
        v_s0=int(v.stride(0)),
        v_s1=int(v.stride(1)),
        v_s2=int(v.stride(2)),
        out_s0=int(out.stride(0)),
        out_s1=int(out.stride(1)),
        g_s0=g_s0,
        g_s1=g_s1,
        table_stride=int(block_table.stride(0)),
        num_seqs=num_seqs,
        num_kv_heads=num_kv_heads,
        window=int(window),
        page_shift=page_shift,
        heads_per_group=heads_per_group,
        softmax_scale=float(softmax_scale),
        eps=float(eps),
        seqlen_is_i64=1 if seqused_k.dtype == torch.int64 else 0,
        grid_mode=int(grid_mode),
    )

    grid = num_seqs * num_kv_heads * qg * s
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)
    kernel = mod.get(qg, w, s, pg, ng)
    kernel.launch(grid, args, stream, block=w * 64)
    return out
