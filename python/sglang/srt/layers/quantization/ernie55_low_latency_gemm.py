# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Low-latency MXFP8 GEMM routing for ERNIE 5.5 decode (M <= 32).

Routes tuned (N, K, M) shapes and M=17..32 through FlashInfer's cute-dsl MXFP8
tcgen05 split-K kernel (swapAB, TMEM acc, PDL), falling back to HALOps
``dense_gemm`` for M=17..32 or ``low_latency_mma_gemm`` for M=1..16.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.halops_mxfp8 import (
    HALOPS_MODE,
    swizzle_scale_to_sfatom,
)
from sglang.srt.layers.quantization.mxfp8_block_convert import MXFP8_BLOCK_SIZE
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

logger = logging.getLogger(__name__)

TC_MAX_TOKENS = 32
_TC_SPLITS_BF16 = {
    (1536, 4096): (0, 0, 2),
    (1600, 4096): (4, 0, 2),
    (1024, 4096): (4, 4, 0),
    (512, 4096): (4, 0, 2),
    (2048, 1024): (0, 1, 1),
    (4096, 1024): (0, 1, 1),
    (8192, 1024): (1, 1, 1),
    (4096, 2048): (0, 2, 1),
    (4096, 3584): (4, 2, 1),
    (4096, 4096): (2, 2, 1),
    (7168, 4096): (2, 1, 1),
    (4096, 12288): (4, 4, 2),
    (50304, 4096): (0, 1, 1),
}
_TC_SPLITS_PREQUANT = {
    (8192, 1024): (0, 0, 1),
    (4096, 3584): (0, 0, 1),
    (4096, 4096): (0, 0, 1),
    (7168, 4096): (0, 0, 1),
    (4096, 12288): (4, 4, 2),
    (50304, 4096): (0, 1, 1),
}
_TC_SPLITS_DUAL = {(2048, 4096, 4096): (0, 0, 1)}
_TC_SPLITS_DUAL_SWZ = {(2048, 4096, 4096): (0, 2, 1)}

_UNSET = object()
_TC = _UNSET
_SWZ_ON_LL_WARNED: set = set()


def _swizzle_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    """Row-major UE8M0 [rows, K/32] -> [ceil(rows/128)*128, K/32] 128x4 SfAtom."""
    rows, cols = int(sf.shape[0]), int(sf.shape[1])
    padded = -(-rows // 128) * 128
    if padded != rows:
        src = sf.new_full((padded, cols), 127)
        src[:rows].copy_(sf)
    else:
        src = sf
    return swizzle_scale_to_sfatom(src)


def _swizzle_act_sf(sf: torch.Tensor, m: int) -> torch.Tensor:
    """Row-major [m, K/32] uint8 (m <= 32) -> 128x4 SfAtom [128, K/32]."""
    cols = int(sf.shape[1])
    dst = sf.new_empty((128, cols))
    dst.view(cols // 4, 32, 4, 4)[:, :m, 0, :].copy_(
        sf.unflatten(1, (cols // 4, 4)).permute(1, 0, 2)
    )
    return dst


def _unswizzle_act_sf(sf: torch.Tensor, m: int) -> torch.Tensor:
    """Inverse of _swizzle_act_sf: [128, K/32] 128x4 (m <= 32) -> [m, K/32]."""
    cols = int(sf.shape[1])
    return sf.view(cols // 4, 32, 4, 4)[:, :m, 0, :].permute(1, 0, 2).reshape(m, cols)


def is_swizzled_sf(sf: torch.Tensor, m: int) -> bool:
    """Whether a group-32 uint8 activation scale of ``m`` rows is in 128x4 SfAtom
    layout ([128, K/32]) rather than row-major [m, K/32] (for m <= 32)."""
    return sf.dim() == 2 and 1 <= m <= TC_MAX_TOKENS and int(sf.shape[0]) == 128


def _tc_split(
    table: dict,
    key: tuple,
    m: int,
    k: int,
    sm_count: int,
    tiles: int,
    *,
    force_above_ll: bool = False,
) -> int:
    """Split-K slices for this shape and M, or 0 to keep HALOps LL GEMM."""
    min_m = max(1, int(envs.SGLANG_ERNIE55_LL_TC_MIN_M.get()))
    if not 1 <= m <= TC_MAX_TOKENS:
        return 0
    splits = table.get(key)
    if splits is None:
        split = (
            1
            if (force_above_ll and m > Ernie5_5LowLatencyGemm.HALOPS_LL_MAX_TOKENS)
            else 0
        )
    elif m < min_m and not (
        force_above_ll and m > Ernie5_5LowLatencyGemm.HALOPS_LL_MAX_TOKENS
    ):
        return 0
    else:
        split = splits[0 if m <= 8 else 1 if m <= 16 else 2]
        if (
            not split
            and force_above_ll
            and m > Ernie5_5LowLatencyGemm.HALOPS_LL_MAX_TOKENS
        ):
            split = 1
    if split and sm_count > 0 and tiles * split > sm_count:
        split = 1 if tiles <= sm_count else 0
    if split and k % (128 * split):
        split = 1 if (force_above_ll and k % 128 == 0) else 0
    return split


def _tc_runner():
    """(cute-dsl MXFP8 runner with PDL, mma_tiler_mn_for_m), imported once."""
    global _TC
    if _TC is _UNSET:
        try:
            from flashinfer.gemm import gemm_base
            from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import (
                Sm100BlockScaledSplitKGemmKernel,
            )

            major, minor = torch.cuda.get_device_capability()
            runner = gemm_base._cute_dsl_gemm_mxfp8_runner(
                major, minor, True, torch.bfloat16
            )
            _TC = (runner, Sm100BlockScaledSplitKGemmKernel.mma_tiler_mn_for_m)
            _tc_compile_all()
        except Exception as exc:  # pragma: no cover - deployment dependent
            logger.warning("ERNIE5.5 LL tcgen05 route unavailable (%s)", exc)
            _TC = None
    return _TC


def _tc_compile_all() -> None:
    """Pre-compile every (M tier, split) kernel the tables use outside capture."""
    if torch.cuda.is_current_stream_capturing():
        return
    min_m = max(1, int(envs.SGLANG_ERNIE55_LL_TC_MIN_M.get()))
    used = {(2, 1)}
    for table in (
        _TC_SPLITS_BF16,
        _TC_SPLITS_PREQUANT,
        _TC_SPLITS_DUAL,
        _TC_SPLITS_DUAL_SWZ,
    ):
        for splits in table.values():
            used.update(
                (tier, s)
                for tier, s in enumerate(splits)
                if s and (8, 16, 32)[tier] >= min_m
            )
    k = 512
    weight = torch.zeros((128, k), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.full((128, k // 32), 127, dtype=torch.uint8, device="cuda")
    for tier, split in sorted(used):
        m = (8, 16, 32)[tier]
        q = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device="cuda")
        out = torch.empty((m, 128), dtype=torch.bfloat16, device="cuda")
        _tc_gemm(q, sf, weight, sf, out, split)
    logger.info(
        "ERNIE5.5 LL tcgen05 route: compiled %d cute-dsl MXFP8 kernels", len(used)
    )


def _tc_gemm(q, sfa_swz, weight, sfb_swz, output, split: int) -> None:
    runner, tiler = _tc_runner()
    runner.forward(
        [
            q,
            weight.T,
            sfa_swz.reshape(-1),
            sfb_swz.reshape(-1),
            torch.bfloat16,
            output,
            None,
        ],
        tactic=(tiler(int(q.shape[0])), (1, 1), True, False, split),
    )


class Ernie5_5LowLatencyGemm:
    HALOPS_LL_MAX_TOKENS = 16
    MAX_TOKENS = 32
    PLAN_ATTR = "_low_latency_gemm_plan"

    def __init__(
        self,
        weight: torch.Tensor,
        sfb: torch.Tensor,
        sfb_swz: Optional[torch.Tensor] = None,
    ):
        self.weight = weight
        self.sfb = sfb
        self.sfb_swz = sfb_swz

    @classmethod
    def max_tokens(cls) -> int:
        raw = int(envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.get())
        return max(1, min(raw, cls.MAX_TOKENS))

    @classmethod
    def register_hooks(cls) -> None:
        fp8 = "sglang.srt.layers.quantization.fp8.Fp8LinearMethod."
        HookRegistry.register(
            fp8 + "process_weights_after_loading_block_quant",
            cls._process_weights,
            HookType.AROUND,
        )
        HookRegistry.register(fp8 + "apply", cls._apply, HookType.AROUND)
        HookRegistry.apply_hooks()

    @staticmethod
    def block_scale_group32(
        scale: torch.Tensor, n: int, k: int, block_size: list
    ) -> torch.Tensor:
        """UE8M0 exponents of an FP8 weight scale, one per output row and 32 columns.

        ``scale`` is either fp32 with one power-of-two value per ``block_size``
        tile, or per-row UE8M0 bytes (int32-packed or uint8) per ``block_k``
        columns. Leading group dimensions are kept.
        """
        block_n, block_k = block_size
        if scale.dtype == torch.float32:
            bits = scale.contiguous().view(torch.int32)
            if bool((bits & 0x807FFFFF).any()):
                raise ValueError("fp32 FP8 block scales must be powers of two")
            rows = ((bits >> 23) & 0xFF).to(torch.uint8)
            rows = rows.repeat_interleave(block_n, dim=-2)
        else:
            packed = scale.contiguous()
            rows = packed.reshape(-1).view(torch.uint8).view(*packed.shape[:-1], -1)
        rows = rows[..., :n, : -(-k // block_k)]
        rows = rows.repeat_interleave(block_k // MXFP8_BLOCK_SIZE, dim=-1)
        return rows[..., : k // MXFP8_BLOCK_SIZE].contiguous()

    @staticmethod
    def _build_sfb_swz(sfb: torch.Tensor, n: int, k: int) -> Optional[torch.Tensor]:
        if k % 128 != 0:
            return None
        if not (
            envs.SGLANG_ERNIE55_LL_TC.get()
            or Ernie5_5LowLatencyGemm.max_tokens()
            > Ernie5_5LowLatencyGemm.HALOPS_LL_MAX_TOKENS
        ):
            return None
        return _swizzle_weight_sf(sfb)

    @classmethod
    def split_rows(cls, layer: torch.nn.Module, rows: int) -> tuple:
        plan = getattr(layer, cls.PLAN_ATTR)
        k = int(plan.weight.shape[1])
        out = []
        for s in (slice(rows), slice(rows, None)):
            w = plan.weight[s]
            sfb = plan.sfb[s]
            sfb_swz = cls._build_sfb_swz(sfb, int(w.shape[0]), k)
            out.append(cls(w, sfb, sfb_swz))
        return tuple(out)

    @classmethod
    def tc_swizzle_ready(cls, m: int, *targets, sm_count: int = -1) -> bool:
        """Whether a fused group-32 producer feeding ``targets`` (layers or split
        plans) should emit 128x4 SfAtom scales directly for the tcgen05 route."""
        if not envs.SGLANG_ERNIE55_LL_TC.get() or not 1 <= m <= TC_MAX_TOKENS:
            return False
        if not targets:
            return False
        for target in targets:
            plan = (
                target
                if isinstance(target, cls)
                else getattr(target, cls.PLAN_ATTR, None)
            )
            if plan is None or plan.sfb_swz is None:
                return False
            n, k = int(plan.weight.shape[0]), int(plan.weight.shape[1])
            tiles = -(-n // 128)
            if not _tc_split(
                _TC_SPLITS_BF16,
                (n, k),
                m,
                k,
                sm_count,
                tiles,
                force_above_ll=True,
            ):
                return False
        return _tc_runner() is not None

    def _try_tc(self, x, m: int, k: int, sm_count: int) -> Optional[torch.Tensor]:
        if not envs.SGLANG_ERNIE55_LL_TC.get() or self.sfb_swz is None:
            return None
        n = int(self.weight.shape[0])
        prequant = isinstance(x, tuple)
        swizzled = prequant and is_swizzled_sf(x[1], m)
        table = _TC_SPLITS_PREQUANT if prequant and not swizzled else _TC_SPLITS_BF16
        split = _tc_split(
            table,
            (n, k),
            m,
            k,
            sm_count,
            -(-n // 128),
            force_above_ll=True,
        )
        if not split or _tc_runner() is None:
            return None
        if swizzled:
            q, sfa = x[0].reshape(m, k), x[1]
            if (
                q.dtype != torch.float8_e4m3fn
                or sfa.dtype != torch.uint8
                or int(sfa.shape[1]) * 32 != k
                or not sfa.is_contiguous()
            ):
                return None
        elif prequant:
            q, sfa = x[0].reshape(m, k), x[1].reshape(m, -1)
            if (
                q.dtype != torch.float8_e4m3fn
                or sfa.dtype != torch.uint8
                or int(sfa.shape[1]) * 32 != k
                or sfa.stride(1) != 1
            ):
                return None
            sfa = _swizzle_act_sf(sfa, m)
        elif x.dtype == torch.bfloat16:
            from halops import group_wise_quant

            q, sfa = group_wise_quant(
                x.reshape(m, k).contiguous(), mode=HALOPS_MODE, use_swizzle=True
            )
        else:
            return None
        out = torch.empty((m, n), dtype=torch.bfloat16, device=q.device)
        _tc_gemm(q, sfa, self.weight, self.sfb_swz, out, split)
        return out

    def _run_dense_gemm(
        self, x, m: int, k: int, sm_count: int
    ) -> Optional[torch.Tensor]:
        """HALOps tcgen05 dense_gemm fallback for M > HALOPS_LL_MAX_TOKENS (17..32)."""
        n = int(self.weight.shape[0])
        if self.sfb_swz is None or n % 128 != 0 or k % 128 != 0:
            return None
        from halops import dense_gemm, group_wise_quant

        if isinstance(x, tuple):
            q = x[0].reshape(m, k)
            sfa = x[1]
            if not is_swizzled_sf(sfa, m):
                sfa = _swizzle_act_sf(sfa.reshape(m, -1), m)
        else:
            q, sfa = group_wise_quant(
                x.reshape(m, k).contiguous(), mode=HALOPS_MODE, use_swizzle=True
            )
        out = torch.empty(
            (m, int(self.weight.shape[0])), dtype=torch.bfloat16, device=q.device
        )
        dense_gemm(
            input=q,
            weight=self.weight,
            sfa=sfa,
            sfb=self.sfb_swz,
            output=out,
            sm_count=sm_count,
            mode=HALOPS_MODE,
        )
        return out

    def run(self, x: tuple, sm_count: int = -1) -> torch.Tensor:
        a = x[0] if isinstance(x, tuple) else x
        m = a.numel() // a.shape[-1]
        k = int(self.weight.shape[1])
        tc_out = self._try_tc(x, m, k, sm_count)
        if tc_out is not None:
            return tc_out
        # low_latency_mma_gemm keeps all of A (rows_a x K) resident in the
        # SM100 shared-memory budget.  Large-K shapes such as the dense MLP
        # down_proj (K=14336) fit only for the 8-row tier; route wider M to
        # the general dense_gemm fallback instead of failing the kernel check.
        rows_a = 8 if m <= 8 else self.HALOPS_LL_MAX_TOKENS
        if m > self.HALOPS_LL_MAX_TOKENS or rows_a * k > 160 * 1024:
            dense_out = self._run_dense_gemm(x, m, k, sm_count)
            if dense_out is not None:
                return dense_out
        from halops import low_latency_mma_gemm

        if isinstance(x, tuple):
            q = x[0].reshape(m, -1)
            sfa = x[1]
            if is_swizzled_sf(sfa, m):
                key = (int(self.weight.shape[0]), k, m)
                if key not in _SWZ_ON_LL_WARNED:
                    _SWZ_ON_LL_WARNED.add(key)
                    logger.warning(
                        "ERNIE5.5 LL GEMM N=%d K=%d M=%d received swizzled sf; unswizzling",
                        *key,
                    )
                sfa = _unswizzle_act_sf(sfa, m)
            else:
                sfa = sfa.reshape(m, -1)
        else:
            from halops import group_wise_quant

            q, sfa = group_wise_quant(
                x.reshape(m, -1).contiguous(), mode=HALOPS_MODE, use_swizzle=False
            )
        out = q.new_empty(m, self.weight.shape[0], dtype=torch.bfloat16)
        if m <= self.HALOPS_LL_MAX_TOKENS:
            low_latency_mma_gemm(q, self.weight, sfa, self.sfb, out, sm_count=sm_count)
        else:
            step = self.HALOPS_LL_MAX_TOKENS
            for start in range(0, m, step):
                end = min(start + step, m)
                low_latency_mma_gemm(
                    q[start:end],
                    self.weight,
                    sfa[start:end],
                    self.sfb,
                    out[start:end],
                    sm_count=sm_count,
                )
        return out

    @classmethod
    def _process_weights(cls, original_fn, method, layer):
        out = original_fn(method, layer)
        weight, scale = layer.weight.data, layer.weight_scale_inv.data
        if scale.dim() == 2:
            n, k = int(weight.shape[0]), int(weight.shape[1])
            sfb = cls.block_scale_group32(scale, n, k, method.weight_block_size)
            sfb_swz = cls._build_sfb_swz(sfb, n, k)
            setattr(layer, cls.PLAN_ATTR, cls(weight, sfb, sfb_swz))
        return out

    @staticmethod
    def _dp_tp_slice_view_active() -> bool:
        from sglang.srt.layers.cp.cp_decode_attn_tp import (
            get_cp_decode_attn_tp_ctx,
        )

        return get_cp_decode_attn_tp_ctx().use_decode_attn_tp

    @classmethod
    def _plan_for_current_view(
        cls,
        layer: torch.nn.Module,
        method,
        plan: "Ernie5_5LowLatencyGemm",
    ) -> "Ernie5_5LowLatencyGemm":
        """Use the layer's own plan unless the DP->TP slice swapped its weights."""
        weight = layer.weight.data
        if (
            weight.data_ptr() == plan.weight.data_ptr()
            and weight.shape == plan.weight.shape
        ):
            return plan
        scale = layer.weight_scale_inv.data
        key = (
            weight.data_ptr(),
            tuple(weight.shape),
            scale.data_ptr(),
            tuple(scale.shape),
            scale.dtype,
        )
        cache = getattr(layer, "_ll_dp_tp_sliced_plan_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        n, k = int(weight.shape[0]), int(weight.shape[1])
        sfb = cls.block_scale_group32(scale, n, k, method.weight_block_size)
        sfb_swz = cls._build_sfb_swz(sfb, n, k)
        sliced_plan = cls(weight, sfb, sfb_swz)
        setattr(layer, "_ll_dp_tp_sliced_plan_cache", (key, sliced_plan))
        return sliced_plan

    @classmethod
    def _apply(cls, original_fn, method, layer, x, bias=None):
        plan = getattr(layer, cls.PLAN_ATTR, None)
        if plan is None or bias is not None:
            return original_fn(method, layer, x, bias)
        if cls._dp_tp_slice_view_active():
            plan = cls._plan_for_current_view(layer, method, plan)
        elif not envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.get():
            # Plans are created globally when the hooks are registered; the DP
            # view of a DP->TP server must keep the stock linear path.
            return original_fn(method, layer, x, bias)
        a = x[0] if isinstance(x, tuple) else x
        m = a.numel() // a.shape[-1]
        if not isinstance(x, tuple):
            if not (get_is_capture_mode() and 1 <= m <= cls.max_tokens()):
                return original_fn(method, layer, x, bias)
        return plan.run(x).view(*a.shape[:-1], -1)
