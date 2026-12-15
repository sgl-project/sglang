"""D3 decode MoE (SGLANG_Q38_D3_MOE=1, default off).

For decode calls of SGLANG_Q38_D3_MIN_ROWS..SGLANG_Q38_D3_MAX_ROWS rows, Qwen3.8-Flash-Next's 512-expert NVFP4 MoE runs
FC1 + FC2 in one persistent CuTe-DSL launch (kernels/ops/moe/q38_tcg_moe.py: one CTA per SM, die-local job queues over
K39 die-placed weights, FC1 -> FC2 through per-tile flags) instead of K39's two trtllm-gen bodies. Routing metadata
comes from q38_fused_routing at tile 32 and the finalize is unchanged. FC1 accumulates in a different order from
trtllm-gen's FC1 (about 3 FP4 codes in 14.7 M one rounding step apart): nearly equivalent, not bitwise.
SGLANG_Q38_D3_OPTS passes kernel options (grp=1, split=N, prew=1).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_D3_MOE", "0") == "1"
MIN_ROWS = int(os.environ.get("SGLANG_Q38_D3_MIN_ROWS", "33"))
MAX_ROWS = min(int(os.environ.get("SGLANG_Q38_D3_MAX_ROWS", "512")), 512)
_OPTS = dict(kv.split("=") for kv in os.environ.get("SGLANG_Q38_D3_OPTS", "").split(",") if kv)
_NSLOT = 64  # prew: one ctrl / flag slot per MoE layer (48 layers)

_runner = None
_layer_ok: dict = {}
_slots: dict = {}

_PROBE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// Each block chases a pointer cycle in an LD 0 and an LD 1 buffer; per-SM min latency of each.
__global__ void ld_probe(const unsigned* __restrict__ b0, const unsigned* __restrict__ b1, unsigned n, int steps,
                         unsigned long long* lat) {
  unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  if (threadIdx.x != 0) return;
  const unsigned* bs[2] = {b0, b1};
  unsigned long long t[2];
  for (int d = 0; d < 2; ++d) {
    unsigned idx = (blockIdx.x * 104729u) % n;
    unsigned long long t0 = clock64();
    for (int i = 0; i < steps; ++i) { unsigned v; asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(bs[d] + idx)); idx = v; }
    t[d] = clock64() - t0 + (idx == 0xffffffffu ? 1 : 0);
  }
  atomicMin(&lat[2 * s], t[0]);
  atomicMin(&lat[2 * s + 1], t[1]);
}
void run_probe(torch::Tensor b0, torch::Tensor b1, int64_t n, int64_t steps, torch::Tensor lat, int64_t blocks) {
  ld_probe<<<(int)blocks, 32, 0, at::cuda::getCurrentCUDAStream()>>>((const unsigned*)b0.data_ptr(),
      (const unsigned*)b1.data_ptr(), (unsigned)n, (int)steps, (unsigned long long*)lat.data_ptr());
}
"""


@functools.lru_cache(maxsize=None)
def _log_once(message: str) -> None:
    logger.info(message)


def wants(num_tokens: int) -> bool:
    return ENABLED and MIN_ROWS <= num_tokens <= MAX_ROWS


def _die_table(dev) -> torch.Tensor:
    """smid -> locality domain (0 / 1, -1 if unclear) from a pointer-chase latency probe on LD-placed buffers."""
    from torch.utils.cpp_extension import load_inline

    from sglang.srt.layers.moe.moe_runner import k39_die_local as dl

    mod = load_inline("q38_d3_ldprobe", cpp_sources="void run_probe(torch::Tensor, torch::Tensor, int64_t, int64_t, "
                      "torch::Tensor, int64_t);", cuda_sources=_PROBE_SRC, functions=["run_probe"],
                      extra_cuda_cflags=["-O3"], verbose=False)
    half = 512 << 20  # past L2: 64 MB per die stays L2-resident on Rubin and leaves SMs unclassified
    base, c0, c1, o0, o1, _ = dl._module().ld_alloc2(2 * half)
    if (int(o0), int(o1)) != (0, 1):
        raise RuntimeError(f"D3 MoE: LD ordinals {o0}/{o1}")
    raw = dl._module().from_ptr(base, c0 + c1)
    dl._keep.append((base, raw))
    n = half // 4
    perm = (torch.arange(n, device=dev, dtype=torch.int64) * 1000003 + 12345) % n
    nxt = torch.empty(n, dtype=torch.int64, device=dev)
    nxt[perm] = torch.roll(perm, -1)
    raw[:half].view(torch.int32).copy_(nxt.to(torch.int32))
    raw[c0:c0 + half].view(torch.int32).copy_(nxt.to(torch.int32))
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    lat = torch.full((512,), 2**62, dtype=torch.int64, device=dev)
    mod.run_probe(raw[:half].view(torch.int32), raw[c0:c0 + half].view(torch.int32), n, 48, lat, sms * 6)
    torch.cuda.synchronize()
    lv = lat.view(256, 2).cpu()
    tab = torch.full((256,), -1, dtype=torch.int32)
    for sm in range(sms):
        a, b = int(lv[sm, 0]), int(lv[sm, 1])
        if a < 2**61 and b < 2**61:
            tab[sm] = 0 if a < 0.95 * b else (1 if b < 0.95 * a else -1)
    nd = [int((tab[:sms] == d).sum()) for d in (0, 1, -1)]
    logger.info("D3 MoE: SM -> die table die0 %d die1 %d unknown %d (of %d SMs)", nd[0], nd[1], nd[2], sms)
    return tab.to(dev)


def _get_runner(quant_info, dev):
    global _runner
    if _runner is None:
        from sglang.kernels.ops.moe import q38_tcg_moe as tk

        prew = _OPTS.get("prew", "0") == "1"
        _runner = tk.TcgRunner(dev, _die_table(dev), quant_info.g1_alphas, quant_info.g2_alphas,
                               quant_info.w2_input_scale_quant.reshape(1), grp=_OPTS.get("grp", "0") == "1",
                               split=int(_OPTS.get("split", 0)), prew=prew, nslot=_NSLOT if prew else 1)
        logger.info("D3 MoE: runner %s rows %d-%d (SGLANG_Q38_D3_MOE)", _runner.info(), MIN_ROWS, MAX_ROWS)
    return _runner


def _check_layer(quant_info) -> Optional[str]:
    from sglang.srt.layers.moe.moe_runner import k39_die_local

    w13 = quant_info.w13_weight
    if quant_info.local_num_experts != 512 or quant_info.global_num_experts != 512:
        return "not a 512-expert TP1 layer"
    if tuple(w13.shape[:2]) != (512, 1280) or tuple(quant_info.w2_weight.shape[:2]) != (512, 2560):
        return f"shapes {tuple(w13.shape)} / {tuple(quant_info.w2_weight.shape)}"
    if any(t is not None for t in (quant_info.gemm1_alpha, quant_info.gemm1_beta, quant_info.gemm1_clamp_limit)):
        return "gemm1 alpha / beta / clamp set"
    w2q = quant_info.w2_input_scale_quant
    if w2q is None or w2q.numel() != 1:
        return "no scalar w2_input_scale_quant"
    # the kernel scales up with the gate alpha: g1_scale_c must be w2q * g1_alphas exactly (g1_alphas_up == g1_alphas)
    if not torch.equal(quant_info.g1_scale_c.float(), (w2q.float() * quant_info.g1_alphas.float()).reshape(-1)):
        return "g1_scale_c != w2_input_scale_quant * g1_alphas (untied gate / up alphas)"
    if not k39_die_local.is_placed(w13):
        return "weights not die-placed (SGLANG_K39_MOE_DIE_LOCAL)"
    return None


def run(*, hidden_states, router_logits, quant_info, moe_kwargs: dict, ids, weights) -> Optional[list]:
    """The stock call's do_finalize=False result ([gemm2 rows, expert weights, expanded -> permuted index]), or None
    (the caller takes its next path). Graph capture only replays what an eager warmup call has set up."""
    from sglang.kernels.ops.moe import q38_fused_routing as op
    from sglang.kernels.ops.moe import q38_tcg_moe as tk

    w13 = quant_info.w13_weight
    key = w13.data_ptr()
    capturing = torch.cuda.is_current_stream_capturing()
    if key not in _layer_ok:
        if capturing:
            _log_once("D3 MoE not taken: first call of a layer under graph capture")
            return None
        reason = _check_layer(quant_info)
        if reason is not None:
            _log_once(f"D3 MoE not taken: {reason}")
        _layer_ok[key] = reason is None
    if not _layer_ok[key]:
        return None
    if capturing and (_runner is None or _runner.compiled is None or key not in _runner.tmaps):
        _log_once("D3 MoE not taken: runner / layer descriptors not built before graph capture")
        return None
    r = _get_runner(quant_info, hidden_states.device)
    slot = 0
    if r.nslot > 1:
        slot = _slots.setdefault(key, len(_slots))
        if slot >= r.nslot:
            _log_once("D3 MoE not taken: more MoE layers than prew slots")
            return None
    routed = op.fused_routing(
        router_logits,
        hidden_states,
        quant_info.w13_input_scale_quant,
        x_fp4=moe_kwargs["hidden_states"],
        x_sf=moe_kwargs["hidden_states_scale"],
        ids=ids,
        weights=weights,
        tile_tokens=tk.TT,
    )
    md = routed.metadata
    g2 = r(w13, quant_info.w13_weight_scale, quant_info.w2_weight, quant_info.w2_weight_scale,
           moe_kwargs["hidden_states"], moe_kwargs["hidden_states_scale"], md, slot=slot,
           a1=quant_info.g1_alphas, a2=quant_info.g2_alphas, norm=quant_info.w2_input_scale_quant)
    _log_once(f"D3 MoE engaged: rows={hidden_states.shape[0]} range {MIN_ROWS}-{MAX_ROWS} opts {_OPTS}")
    return [g2, weights, md.expanded_idx_to_permuted_idx]
