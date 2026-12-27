import importlib
import sys
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.gemm.hc_seam import (
    HC,
    HS,
    LOWRANK,
    hc_gated_combine,
    hc_seam,
)
from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.environ import envs
from sglang.srt.layers.hyperconnection import GatedResidual
from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpLayerExtensionMixin,
    _MixStreams,
    _SeamRead,
)
from sglang.srt.runtime_context import ParallelContext, RuntimeContext, use_context
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.parallel_groups import parallel_scope
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not is_gfx95_supported(), reason="the HC seam runs on gfx950 only"
)

EPS = 1e-6
D = HC * HS


def _stage(gen):
    def rnd(*shape, std):
        return (torch.randn(*shape, generator=gen, device="cuda") * std).to(
            torch.bfloat16
        )

    return dict(
        norm_w=rnd(D, std=0.1),
        w_down=rnd(LOWRANK, D, std=0.04),
        w_up=rnd(D, LOWRANK, std=0.1),
        w_inject=rnd(HC, D, std=0.04),
    )


def _activations(gen, rows):
    y = torch.randn(rows, HS, generator=gen, device="cuda").to(torch.bfloat16)
    r = (torch.randn(rows, D, generator=gen, device="cuda") * 3.0).to(torch.bfloat16)
    gate = 2.0 * torch.sigmoid(torch.randn(rows, HC, generator=gen, device="cuda"))
    return y, r, gate.contiguous()


def _reference(y, residual, gate_prev, s):
    """fp64 seam from the same bf16 inputs; R' and the gate's xn are rounded to bf16 as in the stock kernels."""
    f = torch.float64
    rows = residual.shape[0]
    if y is not None:
        a = gate_prev.to(f).repeat_interleave(HS, dim=1)
        residual = (residual.to(f) + a * y.to(f).repeat(1, HC)).to(torch.bfloat16)
    x = residual.to(f).view(rows, HC, HS)
    rs = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    xn = (x * rs * (1.0 + s["norm_w"].to(f).view(HC, HS))).view(rows, D)
    d = xn @ s["w_down"].to(f).t() / HC
    g = torch.sigmoid((d * torch.sigmoid(d)) @ s["w_up"].to(f).t()).view(rows, HC, HS)
    mixed = (g * xn.view(rows, HC, HS)).mean(1)
    gate = 2.0 * torch.sigmoid(
        xn.to(torch.bfloat16).to(f) @ s["w_inject"].to(f).t() / HC
    )
    return residual, mixed, gate


def _rel_l2(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm()).item()


# K_a and K_b run one row tile at 1-64 rows and several at 65+; K_f runs its gate
# programs in blocks of 8 rows (9, 17 and 65 end in a partial block) and one per
# row from 129 rows.
@pytest.mark.parametrize("rows", [1, 9, 17, 64, 65, 193])
@pytest.mark.parametrize("combine", [True, False])
def test_hc_seam_matches_fp64_reference(rows, combine):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    s = _stage(gen)
    y, r, gate_prev = _activations(gen, rows)
    if not combine:
        y = gate_prev = None
    r_new, mixed, gate = hc_seam(
        y, r, gate_prev, s["norm_w"], s["w_down"], s["w_up"], s["w_inject"], EPS
    )
    r_ref, mixed_ref, gate_ref = _reference(y, r, gate_prev, s)
    # R' is one fma and one bf16 rounding of the same fp32 operands.
    assert torch.equal(r_new.view(torch.int16), r_ref.view(torch.int16))
    assert _rel_l2(mixed, mixed_ref) < 6e-3
    assert (gate.double() - gate_ref).abs().max().item() < 2e-4


@pytest.mark.parametrize("rows", [17, 193])
def test_fused_combine_equals_separate_combine(rows):
    """seam_combine_mix's fused form must equal hc_gated_combine plus a mix-only
    seam bit for bit, so either form can serve a boundary."""
    gen = torch.Generator(device="cuda").manual_seed(rows)
    s = _stage(gen)
    y, r, gate_prev = _activations(gen, rows)
    w = (s["norm_w"], s["w_down"], s["w_up"], s["w_inject"], EPS)
    fused = hc_seam(y, r, gate_prev, *w)
    r_split = hc_gated_combine(y, r, gate_prev)
    _, mixed, gate = hc_seam(None, r_split, None, *w)
    for a, b in zip(fused, (r_split, mixed, gate)):
        assert torch.equal(a, b)


def test_first_call_compiles_every_tile_config_once(monkeypatch):
    """The first call compiles all 12 tile configurations (down 6, reduce 3, up 3), and
    no later row count, decode or extend, compiles another."""
    mod = importlib.import_module("sglang.kernels.ops.gemm.hc_seam")
    kernels = (
        mod._hc_seam_down_kernel,
        mod._hc_seam_reduce_kernel,
        mod._hc_seam_up_kernel,
    )
    for k in kernels:
        monkeypatch.setattr(k, "device_caches", defaultdict(k.create_binder))
    monkeypatch.setattr(mod, "_warmed", set())
    device = torch.cuda.current_device()

    def variants():
        return [len(k.device_caches[device][0]) for k in kernels]

    gen = torch.Generator(device="cuda").manual_seed(0)
    s = _stage(gen)
    w = (s["norm_w"], s["w_down"], s["w_up"])

    y, r, gate_prev = _activations(gen, 1)
    hc_seam(y, r, gate_prev, *w, s["w_inject"], EPS)
    assert variants() == [6, 3, 3]
    for rows in (1, 2, 16, 17, 33, 64, 129, 137, 160, 193):
        y, r, gate_prev = _activations(gen, rows)
        hc_seam(y, r, gate_prev, *w, s["w_inject"], EPS)
        hc_seam(None, r, None, *w, s["w_inject"], EPS)
        hc_seam(None, r, None, *w, None, EPS)
    assert variants() == [6, 3, 3]


class _Layer(Qwen4ExpLayerExtensionMixin, torch.nn.Module):
    """The model's hyper-connection wiring around an attention and an FFN that return
    their input."""

    def __init__(self, layer_id):
        super().__init__()
        self.attn = self.mlp = torch.nn.Identity()
        config = Qwen4ExpTextConfig(hidden_size=HS, hc_count=HC, hc_lowrank=LOWRANK)
        self._init_qwen4_exp_layer_extensions(config, layer_id)

    def forward(self, hidden_states, batch):
        hidden_states = self._prepare_attn_stage(hidden_states, batch, None)
        hidden_states = self.attn_boundary.finish(self.attn(hidden_states), batch)
        return self._run_ffn_stage(hidden_states, batch)


def _layers_and_mixer(seam):
    """Two layers and the final mixer; their weights do not depend on ``seam``."""
    default = torch.get_default_dtype()
    # The model loader builds layers under a bf16 default dtype.
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (
            envs.SGLANG_ENABLE_QWEN4_HC_SEAM.override(seam),
            torch.device("cuda"),
            layer_stack(),
        ):
            layers = [_Layer(i) for i in range(2)]
            mixer = GatedResidual(
                layers[0].attn_hyper_connection.config, use_combine=False
            )
    finally:
        torch.set_default_dtype(default)
    gen = torch.Generator(device="cuda").manual_seed(0)
    for p in torch.nn.ModuleList([*layers, mixer]).parameters():
        p.normal_(std=0.04, generator=gen)
    return layers, mixer


@pytest.fixture
def single_gpu():
    with use_context(RuntimeContext(ParallelContext())):
        publish_build_topology()
        yield


@pytest.mark.parametrize("relayed", [True, False])
@torch.no_grad()
def test_layers_on_the_seam_match_stock(single_gpu, relayed):
    """Every write-back lands once, whether the next layer's read folds the FFN's in
    or, as before a PLE layer, a combine of its own writes it."""

    def run(seam):
        layers, mixer = _layers_and_mixer(seam)
        _, hidden_states, _ = _activations(torch.Generator("cuda").manual_seed(1), 32)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        residual_batch.start(batch)
        prepared = None
        reads = [layer.attn_hyper_connection for layer in layers[1:]] + [mixer]
        for layer, next_hc in zip(layers, reads):
            with layer.hc_norms(prepared, next_hc if relayed else None) as norms:
                hidden_states = layer(hidden_states, batch)
            prepared = norms.output
        return hidden_states, _MixStreams(mixer, prepared)(hidden_states), prepared

    streams, mixed, prepared = run(seam=True)
    assert isinstance(prepared, _SeamRead) == relayed
    stock_streams, stock_mixed, _ = run(seam=False)
    assert _rel_l2(streams, stock_streams) < 1e-2
    assert _rel_l2(mixed, stock_mixed) < 1e-2


@pytest.mark.parametrize("min_rows", [1, 20])
@torch.no_grad()
def test_attn_tp_slice_carries_the_seam_gate(single_gpu, min_rows):
    """A rank that keeps its slice of the attention's rows writes both outputs back
    with the gates of those rows, also where the slice falls below the row window."""
    y, r, _ = _activations(torch.Generator("cuda").manual_seed(1), 32)
    groups = ("tp", "attn_tp", "moe_tp")
    rank_1_of_2 = {f"{g}_rank": 1 for g in groups} | {f"{g}_size": 2 for g in groups}

    def run(seam):
        with envs.SGLANG_QWEN4_HC_SEAM_MIN_ROWS.override(min_rows):
            layer = _layers_and_mixer(seam)[0][0]
        attn, ffn = layer.attn_boundary.declaration, layer.ffn_boundary.declaration
        with layer.hc_norms(None, None):
            _, residual = attn.read.read(r, None)
            with parallel_scope(**rank_1_of_2):
                residual = attn.update.slice_residual_attn_tp(residual)
            mixed, residual = ffn.read.update_and_read(
                attn.update, y[16:], residual, None
            )
            return mixed, ffn.update.update(y[:16], residual)

    for got, stock in zip(run(seam=True), run(seam=False)):
        assert _rel_l2(got, stock) < 1e-2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
