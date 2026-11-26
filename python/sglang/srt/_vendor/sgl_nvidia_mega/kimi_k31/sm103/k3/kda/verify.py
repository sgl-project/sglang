# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Dense, linear-chain KDA TARGET_VERIFY with host-owned ReplaySSM commit.

Unlike PreparedKda's snapshot ABI, state_slots contains one committed checkpoint
per request. Verify never modifies that checkpoint or persistent convolution.
The host must complete commit/restore before launching the next verify.
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake, layout, stream, to_cute
from .kernel import KdaSplit
from .prepared import decode_conv_weight

# GB300 (SM103) TP8 (12 heads per rank) verify schedules (early, lanes per state row, minimum CTAs per SM, CTAs per
# head) by (requests, queries), from a TP8 sweep (cold L2, the KDA kernel gates): from Breq 2, 4 CTAs per head beat
# the default 8 (Breq 4: 9.4 vs 14.7 us). Q5 Breq 3 (15 rows): the KDA layer 34.278 -> 31.189 us on GB300 TP8.
# Q5 Breq 4-8 take Q8's schedules (in-proj GEMM -> verify, cold weights and state: Breq 4 26.5 -> 23.0 us, Breq 8
# 34.4 -> 26.1 us; Q5 Breq 2 stays at 8, which is faster behind the GEMM). 4 CTAs per head are bitwise vs the
# default 8 (output, conv window and every ReplaySSM record); 2 CTAs per head are not (the decays).
SM103_TP8_HEADS = 12
SM103_TP8_VERIFY: dict = {
    (3, 5): (0, 8, 2, 4),
    (4, 5): (0, 8, 2, 4),
    (5, 5): (0, 8, 2, 4),
    (6, 5): (0, 8, 4, 4),
    (7, 5): (0, 8, 3, 4),
    (8, 5): (0, 8, 3, 4),
    # Q5 Breq 9-12 (45-60 rows; verify_contract serves Q5 up to 64 rows): Breq 8's schedule, not swept.
    (9, 5): (0, 8, 3, 4),
    (10, 5): (0, 8, 3, 4),
    (11, 5): (0, 8, 3, 4),
    (12, 5): (0, 8, 3, 4),
    (2, 8): (0, 8, 2, 4),
    (3, 8): (0, 8, 2, 4),
    (4, 8): (0, 8, 2, 4),
    (5, 8): (0, 8, 2, 4),
    (6, 8): (0, 8, 4, 4),
    (7, 8): (0, 8, 3, 4),
    (8, 8): (0, 8, 3, 4),
}


# ReplaySSM raw V/K record dtypes the verify stores (KdaSplit casts each FP32 value to the
# ring's element type). SGLang's pool declares the dtype: FP32 when the records follow the
# FP32 SSM state, BF16 when they follow the conv dtype.
RECORD_DTYPES = (torch.bfloat16, torch.float32)


def ring_reasons(rings, heads):
    """Every reason the verify cannot write these ReplaySSM rings (rawv, rawk, g, beta):
    [S,H,L,128] x 3 and [S,H,L] with packed inner axes (the stock commit's layout); raw V/K
    one dtype of RECORD_DTYPES, g and beta FP32. Empty when they fit."""
    if len(rings) != 4:
        return ["ReplaySSM needs rawv, rawk, g and beta"]
    reasons = []
    rawv, rawk, g, beta = rings
    if rawv.dtype not in RECORD_DTYPES or rawk.dtype not in RECORD_DTYPES:
        reasons.append(
            f"ReplaySSM raw V/K records must be BF16 or FP32, got rawv {rawv.dtype}, "
            f"rawk {rawk.dtype}"
        )
    elif rawv.dtype != rawk.dtype:
        reasons.append(
            f"ReplaySSM rawv ({rawv.dtype}) and rawk ({rawk.dtype}) records must share a dtype"
        )
    for name, tensor in (("g", g), ("beta", beta)):
        if tensor.dtype != torch.float32:
            reasons.append(f"ReplaySSM {name} must be FP32, got {tensor.dtype}")
    length = rawv.shape[2] if rawv.ndim > 2 else None
    tails = ((heads, length, 128),) * 3 + ((heads, length),)
    for name, tensor, tail in zip(("rawv", "rawk", "g", "beta"), rings, tails):
        if tuple(tensor.shape[1:]) != tail:
            reasons.append(
                f"ReplaySSM {name} shape {tuple(tensor.shape)} is not [S,{','.join(map(str, tail))}]"
            )
            continue
        packed = (length * 128, 128, 1) if len(tail) == 3 else (length, 1)
        if tensor.stride()[1:] != packed:
            reasons.append(f"stock commit requires packed ring inner axes ({name})")
    return reasons


def verify_schedule(requests, queries, device, heads=None):
    """GB300: (0, 8, 1 if Q > 8 else 2, 8), and the TP8 table above."""
    capability = torch.cuda.get_device_capability(device)
    if capability == (10, 3) and heads == SM103_TP8_HEADS:
        tactic = SM103_TP8_VERIFY.get((requests, queries))
        if tactic is not None:
            return tactic
    return (0, 8, 1 if queries > 8 else 2, 8)


@cache
def executable(specs, heads, requests, queries, mode, has_bias, device, schedule=None):
    args = tuple(fake(*spec) for spec in specs)
    kernel = KdaSplit(
        heads,
        requests,
        mode,
        has_bias,
        schedule or (0, 8, 1 if queries > 8 else 2, 8),
        queries,
        replayssm=True,
    )
    scalars = tuple(cutlass.Float32(v) for v in (-5, 128**-0.5, 1e-6))
    with torch.accelerator.device_index(device):
        return cute.compile(
            kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
        )


class PreparedKdaVerify:
    """Policies map (Breq, Q) to (packed projection pitch, gate MMA mode).

    Pool views, including nonstandard slot/conv pitches, are fixed at prepare.
    caches = (conv [S,3,3D] or [S,3D,3], temporal FP32[S,H,128,128]);
    conv_window = BF16[spec_rows,Qcap,3,3D]; rings = (rawv,rawk,g,beta),
    shaped [S,H,L,128] for the first three and [S,H,L] for beta.
    Raw V/K are records in the dtype SGLang's pool declares (BF16 or FP32, the
    same for both), g/beta FP32; L >= Q. Metadata is int32[Breq],
    state slot 0 is valid and a negative state/scratch row is padding.
    """

    def __init__(
        self,
        *,
        conv_weight,
        f_b_weight,
        a_log,
        dt_bias,
        norm_weight,
        lower_bound,
        eps,
        policies,
        conv_dim_first=False,
    ):
        if any(not isinstance(key, tuple) or len(key) != 2 for key in policies):
            raise ValueError("KDA verify policies require explicit (Breq, Q) keys")
        if any(mode not in (0, 1) for _, mode in policies.values()):
            raise ValueError("KDA verify requires gate MMA mode 0 or 1")
        self.heads = a_log.numel()
        self.dim, self.device = self.heads * 128, dt_bias.device
        self.has_bias = False  # K31 conv has no bias.
        self.weights = (
            decode_conv_weight(conv_weight),
            dt_bias,
            f_b_weight.detach().contiguous(),
            a_log.detach().reshape(-1),
            dt_bias.detach().reshape(-1),
            norm_weight.detach().float(),
        )
        self.scalars = tuple(map(cutlass.Float32, (lower_bound, 128**-0.5, eps)))
        self.policies, self.conv_dim_first, self.kernels = policies, conv_dim_first, {}

    def _verify_operands(
        self, caches, projected, state_slots, out, scratch_rows, conv_window, rings
    ):
        conv, state = caches
        conv = conv if self.conv_dim_first else conv.transpose(-1, -2)
        w, bias, fb, a_log, dt, norm = self.weights
        d, h = self.dim, self.heads
        p = lambda start, width: projected[:, start : start + width]
        return (
            p(0, 3 * d),
            w,
            bias,
            conv,
            p(4 * d, 128),
            p(4 * d + 128, h),
            a_log,
            dt,
            state_slots,
            state,
            out,
            p(3 * d, d),
            norm,
            fb,
            scratch_rows,
            conv_window.transpose(-1, -2),
            *rings,
        )

    def cache_reasons(self, caches, *, conv_window, rings):
        """Every reason these SGLang pools do not fit the verify; empty when they fit."""
        h, d = self.heads, self.dim
        reasons = []
        if caches[0].dtype != torch.bfloat16 or caches[1].dtype != torch.float32:
            reasons.append("KDA verify requires BF16 conv and FP32 temporal pools")
        if self.weights[0].dtype != torch.float32:
            reasons.append("K31 verify requires FP32 convolution weights")
        if tuple(caches[1].shape[1:]) != (h, 128, 128):
            reasons.append("expected temporal [S,H,128,128]")
        elif caches[1].stride()[1:] != (128 * 128, 128, 1):
            reasons.append("stock commit requires packed temporal H/V/K axes")
        if tuple(conv_window.shape[-2:]) != (3, 3 * d):
            reasons.append("expected conv_window [spec_rows,Qcap,3,3D]")
        if conv_window.dtype != torch.bfloat16:
            reasons.append("conv_window must preserve BF16 input taps")
        return reasons + ring_reasons(rings, h)

    def prepare_caches(self, caches, *, conv_window, rings):
        reasons = self.cache_reasons(caches, conv_window=conv_window, rings=rings)
        if reasons:
            raise ValueError(
                "K31 KDA verify cannot use these pools: " + "; ".join(reasons)
            )
        h, d = self.heads, self.dim
        length = rings[0].shape[2]
        for (requests, queries), (pitch, mode) in self.policies.items():
            if requests < 1 or queries < 2 or queries > 16:
                raise ValueError("KDA ReplaySSM verify covers Q=2..16")
            if queries > min(length, conv_window.shape[1]):
                raise ValueError("verify Q exceeds ring/conv-window capacity")
            if pitch < 4 * d + 128 + h or pitch % 8:
                raise ValueError(
                    "packed projection needs its full payload and 16-byte row alignment"
                )
            projected = torch.empty(
                requests * queries, pitch, device="meta", dtype=torch.bfloat16
            )
            out = torch.empty(
                requests * queries, d, device="meta", dtype=torch.bfloat16
            )
            indices = torch.empty(requests, device="meta", dtype=torch.int32)
            ops = self._verify_operands(
                caches, projected, indices, out, indices, conv_window, rings
            )
            self.kernels[requests, queries] = executable(
                tuple(map(layout, ops)),
                h,
                requests,
                queries,
                mode,
                self.has_bias,
                self.device.index,
                verify_schedule(requests, queries, self.device, heads=h),
            )
        return self

    def run(
        self,
        projected,
        out,
        *,
        caches,
        state_slots,
        scratch_rows,
        conv_window,
        rings,
        query_width,
    ):
        requests = projected.shape[0] // query_width
        ops = self._verify_operands(
            caches,
            projected,
            state_slots[:requests],
            out,
            scratch_rows[:requests],
            conv_window,
            rings,
        )
        views = tuple(to_cute(t, 16) for t in ops)
        self.kernels[requests, query_width](
            *views[:13], *self.scalars, *views[13:], stream(self.device)
        )
        return out
