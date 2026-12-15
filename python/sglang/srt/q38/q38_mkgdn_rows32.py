# SPDX-License-Identifier: Apache-2.0
"""L3 G4 (TRTGAP): MK_GDN at 20/24/28/32 target-verify rows (5..8 requests x 4 draft tokens), TP4 only.

SGLANG_Q38_MK_GDN_ROWS32=1 lets the fused in-proj + conv front (one 32-token tile, q38_mkgdn_front.py) and the
ReplaySSM core with the fused gated norm (q38_mkgdn.py) take these rows, as SGLANG_Q38C_MK_GDN_WIDE does for 16.
SGLANG_Q38_MK_GDN_ROWS32_CHECK=1 compares the first eager call per row count with the stock path (G4_CHECK line;
G4_CHECK_FAIL and a raise above the BF16 tolerance). Engagement: G4_MKGDN_ENGAGED site=front|core rows=<R>.
"""
from __future__ import annotations

import os

import torch

ENABLED = os.environ.get("SGLANG_Q38_MK_GDN_ROWS32", "0") == "1"
CHECK = os.environ.get("SGLANG_Q38_MK_GDN_ROWS32_CHECK", "0") == "1"
ROWS = (20, 24, 28, 32)
_REF = [False]  # set while the check runs the stock path
_LOGGED: set = set()
_CHECKED: set = set()

#: A row / request / slot mapping fault is O(1) in relative L2; the two paths differ only at BF16 rounding points
#: (TGV vs cuBLAS in-proj sums, the core's FP32 sum orders, the fused norm).
CHECK_L2 = 3e-2
CHECK_L2_REQUEST = 5e-2
CHECK_MAX_REL = 2.0**-3


def admits(rows: int) -> bool:
    return ENABLED and rows in ROWS and not _REF[0]


def log_engaged(site: str, rows: int, detail: str = "") -> None:
    if (site, rows) not in _LOGGED:
        _LOGGED.add((site, rows))
        print(f"G4_MKGDN_ENGAGED site={site} rows={rows}{detail}", flush=True)


def _err(got, ref, groups):
    d = (got.float() - ref.float()).flatten(1)
    r = ref.float().flatten(1)
    per_group = (d.reshape(groups, -1).norm(dim=1) / r.reshape(groups, -1).norm(dim=1).clamp_min(1e-30)).max()
    return (d.abs().max().item(), (d.norm() / r.norm().clamp_min(1e-30)).item(), per_group.item(),
            r.abs().max().item(), int((got != ref).sum().item()))


def maybe_check(layer, hidden_states, forward_batch, backend) -> None:
    """Once per row count, eagerly: run the stock path, then MK_GDN, on a perturbed input with seeded per-request
    conv state and checkpoint rows, and compare the GDN output (out_proj's local part), the conv state and the conv
    windows. Warm-up batches share one state slot, so the check lends each request slot r (no request is live at
    graph capture) and restores the slots, the checkpoint rows and the index table afterwards."""
    rows = hidden_states.shape[0]
    if not CHECK or rows in _CHECKED or torch.cuda.is_current_stream_capturing():
        return
    _CHECKED.add(rows)
    batch = rows // 4
    dev = hidden_states.device
    meta = backend.forward_metadata
    params = backend.state_layer_cache(layer.attn.layer_id)
    conv, ckpt, window = params.conv[0], params.temporal, params.intermediate_conv_window[0]
    idx = meta.mamba_cache_indices[:batch]
    inter = backend.verify_intermediate_state_indices[:batch].long()
    saved_idx = idx.clone()
    slots = torch.arange(batch, device=idx.device, dtype=torch.long)
    saved_conv, saved_ckpt = conv[slots].clone(), ckpt[slots].clone()
    gen = torch.Generator(device=dev).manual_seed(4004 + rows)
    x = hidden_states.float()
    x = (x + torch.randn(x.shape, generator=gen, device=dev) * x.pow(2).mean().sqrt()).to(hidden_states.dtype)
    conv_seed = torch.randn(saved_conv.shape, generator=gen, device=dev).to(conv.dtype)
    ckpt_seed = (torch.randn(saved_ckpt.shape, generator=gen, device=dev) * 0.05).to(ckpt.dtype)

    idx.copy_(slots)
    conv[slots] = conv_seed
    ckpt[slots] = ckpt_seed
    _REF[0] = True
    ref = layer.forward(x, forward_batch)
    _REF[0] = False
    ref_state, ref_window = conv[slots].clone(), window[inter].clone()
    conv[slots] = conv_seed
    got = layer.forward(x, forward_batch)
    torch.cuda.synchronize()
    parts, ok = [], True
    for name, a, b in (("out", got, ref), ("conv_state", conv[slots], ref_state), ("window", window[inter], ref_window)):
        mx, l2, l2_req, scale, ndiff = _err(a, b, batch)
        good = l2 <= CHECK_L2 and mx <= CHECK_MAX_REL * max(scale, 1e-6) and (name != "out" or l2_req <= CHECK_L2_REQUEST)
        ok = ok and good
        parts.append(f"{name}_maxabs={mx:.4g} {name}_rel_l2={l2:.3g} {name}_rel_l2_req_max={l2_req:.3g} "
                     f"{name}_ref_max={scale:.4g} {name}_ndiff={ndiff}")
    conv[slots] = saved_conv
    ckpt[slots] = saved_ckpt
    idx.copy_(saved_idx)
    line = f"rows={rows} layer={layer.attn.layer_id} " + " ".join(parts)
    if not ok:
        print(f"G4_CHECK_FAIL {line}", flush=True)
        raise RuntimeError(f"L3 G4: MK_GDN at {rows} rows differs from the stock path above the BF16 tolerance: {line}")
    print(f"G4_CHECK {line} ok=1", flush=True)
