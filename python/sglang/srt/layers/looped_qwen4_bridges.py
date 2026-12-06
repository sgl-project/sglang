"""Between-pass bridges for looped (recurrent-depth) Qwen4-Exp.

Looping runs a frozen window of decoder layers ``T`` times. The window's weights are
never duplicated; the only added parameters are these bridges, which teach the
untouched layers how to read their own prior-pass hidden state.

Both bridges operate on the *widened* HyperConnection state of shape
``[..., hc_count * hidden_size]`` and reshape internally to
``[..., hc_count, hidden_size]`` for the per-stream RMS operations.

``HCWorkspaceEntry`` sits at the seam between the last core layer and the first
one: it blends the frozen prelude exit (``anchor``) with the previous pass's core
exit (``s_prev``) to produce the input of the next pass.

``HCCrossPassMixer`` sits in front of selected core layers on pass ``p >= 1`` and
injects the previous pass's core exit into that layer's input.

Reference: ``sliderforthewin/Looped-Qwen4-35B-A3B`` (MIT), whose pre-folded
sidecar stores every gate already ``tanh``-applied and the low-rank factors
transposed, so no folding happens at load time.
"""

from __future__ import annotations

import torch
from torch import nn


def _rms_per_stream(x: torch.Tensor, hc_count: int, eps: float) -> torch.Tensor:
    """Per-(token, stream) RMS broadcast back to ``x``'s shape."""
    d = x.shape[-1] // hc_count
    g = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt((g * g).mean(-1, keepdim=True) + eps)
    return rms.expand_as(g).reshape(x.shape)


def _rms_match_per_stream(
    src: torch.Tensor, ref: torch.Tensor, hc_count: int, eps: float
) -> torch.Tensor:
    """Scale ``src`` so each of its (token, stream) RMS equals ``ref``'s."""
    d = src.shape[-1] // hc_count
    s = src.reshape(*src.shape[:-1], hc_count, d)
    r = ref.reshape(*ref.shape[:-1], hc_count, d)
    s_rms = torch.sqrt((s * s).mean(-1, keepdim=True) + eps)
    r_rms = torch.sqrt((r * r).mean(-1, keepdim=True) + eps)
    return (s * (r_rms / s_rms)).reshape(src.shape)


class GroupedStandardRMSNorm(nn.Module):
    """RMS norm over ``hc_count`` groups of ``hidden_size``, weight 1.0-centered.

    The sidecar stores the weight as ``[hc_count, hidden_size]`` (per stream) and
    already centered at 1.0, so it multiplies directly. This differs from
    ``GroupedGemmaRMSNorm`` in ``sglang.srt.layers.hyperconnection``, which uses a
    ``1 + w`` parameterization over a flat ``[hc_count * hidden_size]`` vector.
    """

    def __init__(self, hc_count: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(hc_count, hidden_size, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x.reshape(*x.shape[:-1], self.hc_count, self.hidden_size)
        g = g * torch.rsqrt((g * g).mean(-1, keepdim=True) + self.eps)
        return (g * self.weight).flatten(-2)


class HCWorkspaceEntry(nn.Module):
    """Blend the prelude exit with the previous pass's core exit.

    ``out = anchor + gs * (s_hat - anchor) + gm * delta_eff`` where ``s_hat`` is the
    normalized previous-pass state rescaled to the anchor's per-stream RMS, and
    ``delta_eff`` is a rank-``r`` update of ``cat([norm(s_prev), norm(anchor)])``.
    """

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int,
        eps: float = 1e-6,
        delta_rms_match: bool = True,
        s_hat_mode: str = "rms_match",
    ):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.rank = rank
        self.eps = eps
        wide = hc_count * hidden_size
        if s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(
                f"s_hat_mode must be 'rms_match' or 'mul_ref_rms', got {s_hat_mode!r}"
            )
        self.s_hat_mode = s_hat_mode

        self.norm_s = GroupedStandardRMSNorm(hc_count, hidden_size, eps)
        self.norm_a = GroupedStandardRMSNorm(hc_count, hidden_size, eps)
        # Pre-folded and transposed by the exporter: [2 * wide, rank] and [rank, wide].
        self.entry_a_t = nn.Parameter(
            torch.zeros(2 * wide, rank, dtype=torch.bfloat16), requires_grad=False
        )
        self.entry_b_t = nn.Parameter(
            torch.zeros(rank, wide, dtype=torch.bfloat16), requires_grad=False
        )
        # Gates arrive already tanh-applied; see load_sidecar().
        self.gs_tanh = nn.Parameter(
            torch.zeros(hc_count, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.gm = nn.Parameter(
            torch.zeros(hc_count, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        # Scalar so one compiled graph serves both v3 (0) and v4 (1) without a branch.
        self.register_buffer(
            "rms_flag",
            torch.ones(1, dtype=torch.float32) if delta_rms_match else torch.zeros(1),
            persistent=False,
        )

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()

        ns = self.norm_s(sf)
        na = self.norm_a(af)
        if self.s_hat_mode == "mul_ref_rms":
            # Scale the normalized previous-pass state by the anchor's per-stream
            # RMS, keeping the normalization's own scale.
            s_hat = ns * _rms_per_stream(af, self.hc_count, self.eps)
        else:
            # Rescale the normalized state onto the anchor's per-stream RMS.
            # The two differ by about 2% of output scale, so the adapter's choice
            # is honoured rather than assumed.
            s_hat = _rms_match_per_stream(ns, af, self.hc_count, self.eps)

        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t.float()) @ self.entry_b_t.float()
        delta_matched = _rms_match_per_stream(delta, af, self.hc_count, self.eps)
        delta_eff = delta + self.rms_flag * (delta_matched - delta)

        # Gates are per stream: [hc_count, hidden_size] against a flat [..., wide].
        gs = self.gs_tanh.flatten()
        gm = self.gm.flatten()
        out = af + gs * (s_hat - af) + gm * delta_eff
        return out.to(orig_dtype)


class HCCrossPassMixer(nn.Module):
    """Inject the previous pass's core exit into a core layer's input.

    ``out = (1 + dk) * x + g * delta_eff`` where ``delta_eff`` is a rank-``r``
    update of the normalized previous-pass state.
    """

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int,
        eps: float = 1e-6,
        delta_rms_match: bool = True,
    ):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.rank = rank
        self.eps = eps
        wide = hc_count * hidden_size

        self.norm = GroupedStandardRMSNorm(hc_count, hidden_size, eps)
        self.mix_a_t = nn.Parameter(
            torch.zeros(wide, rank, dtype=torch.bfloat16), requires_grad=False
        )
        self.mix_b_t = nn.Parameter(
            torch.zeros(rank, wide, dtype=torch.bfloat16), requires_grad=False
        )
        # Exported as one_plus_dkappa, i.e. already 1 + tanh(dk).
        self.one_plus_dkappa = nn.Parameter(
            torch.zeros(hc_count, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.gamma = nn.Parameter(
            torch.zeros(hc_count, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer(
            "rms_flag",
            torch.ones(1, dtype=torch.float32) if delta_rms_match else torch.zeros(1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t.float()) @ self.mix_b_t.float()
        xf = x.float()
        delta_matched = _rms_match_per_stream(delta, xf, self.hc_count, self.eps)
        delta_eff = delta + self.rms_flag * (delta_matched - delta)
        # Gates are per stream, so flatten to broadcast against the flat state.
        dk = self.one_plus_dkappa.flatten()
        g = self.gamma.flatten()
        out = dk * xf + g * delta_eff
        return out.to(orig_dtype)


def apply_loop_cd_hidden(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    hc_count: int,
    eps: float = 1e-6,
    rms_match: bool = True,
) -> torch.Tensor:
    """LoopCD-Hidden: extrapolate the last pass away from ``ref``, then re-match RMS.

    ``omega == 0`` is the identity, so the default configuration leaves the loop
    output untouched. Returns ``final`` unchanged in that case to keep the graph
    free of an extra kernel.
    """
    if omega == 0.0:
        return final
    orig_dtype = final.dtype
    mf = final.float()
    rf = ref.float()
    extrap = mf + omega * (mf - rf)
    if rms_match:
        extrap = _rms_match_per_stream(extrap, mf, hc_count, eps)
    return extrap.to(orig_dtype)
