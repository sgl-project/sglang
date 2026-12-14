"""CPU tests for architecture-independent whole-forward FX planning."""

from __future__ import annotations

import importlib.util

import pytest
import torch
from packaging.version import Version

from sglang.srt.hardware_backend.mlx.fx_lowering import (
    MlxFxCaptureBackend,
    MlxFxLoweringRegistry,
    MlxLowering,
    build_mlx_fx_plan,
    make_mlx_fx_executor,
    strip_export_guards,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_mlx_ci


@torch.library.custom_op("sglang_mlx_fx_test::kv_commit", mutates_args={"cache"})
def _kv_commit(cache: torch.Tensor, value: torch.Tensor) -> None:
    cache.copy_(value)


@_kv_commit.register_fake
def _kv_commit_fake(cache: torch.Tensor, value: torch.Tensor) -> None:
    return None


def _lower_kv_commit(mx, args, kwargs):
    # The functional form of ``cache.copy_(value)``: the committed cache is
    # the value itself.
    return args[1]


_KV_COMMIT_LOWERING = MlxLowering(name="kv_commit", fn=_lower_kv_commit)


register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_mlx_ci(est_time=1, suite="extra-unit-test-mlx")

# The Torch/MLX bridge needs Torch >= 2.13 and MLX on MPS; the parity suite
# gates on the same floor.
_HAS_MLX_RUNTIME = (
    torch.backends.mps.is_available()
    and importlib.util.find_spec("mlx") is not None
    and Version(torch.__version__) >= Version("2.13")
)
_HAS_WHOLE_GRAPH_MLX_RUNTIME = _HAS_MLX_RUNTIME


class _TinyMlp(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.RMSNorm(8)
        self.gate_up = torch.nn.Linear(8, 16, bias=False)
        self.down = torch.nn.Linear(8, 8, bias=False)

    def forward(self, value):
        gate, up = self.gate_up(self.norm(value)).chunk(2, dim=-1)
        return self.down(torch.nn.functional.silu(gate) * up)


@pytest.mark.skipif(
    not _HAS_WHOLE_GRAPH_MLX_RUNTIME,
    reason="requires Torch 2.13 and MLX on MPS",
)
def test_generic_mlx_executor_matches_torch_in_one_region():
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = _TinyMlp().to(device="mps", dtype=torch.bfloat16).eval()
    backend = MlxFxCaptureBackend(
        executor_factory=make_mlx_fx_executor,
    )
    value = torch.randn(4, 8, device="mps", dtype=torch.bfloat16)
    expected = model(value)
    actual = torch.compile(model, backend=backend, fullgraph=True)(value)

    torch.mps.synchronize()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0.008, rtol=0.03)
    assert len(backend.plans) == 1
    assert backend.plans[0].fully_supported


@pytest.mark.skipif(
    not _HAS_WHOLE_GRAPH_MLX_RUNTIME,
    reason="requires Torch 2.13 and MLX on MPS",
)
def test_generic_mlx_executor_reuses_one_torch_graph_across_token_counts():
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = _TinyMlp().to(device="mps", dtype=torch.bfloat16).eval()
    backend = MlxFxCaptureBackend(
        executor_factory=make_mlx_fx_executor,
    )
    first = torch.randn(4, 8, device="mps", dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(first, 0, min=2, max=16)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)

    for value in (
        first,
        torch.randn(7, 8, device="mps", dtype=torch.bfloat16),
        torch.randn(12, 8, device="mps", dtype=torch.bfloat16),
    ):
        expected = model(value)
        actual = compiled(value)
        torch.mps.synchronize()
        torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0.008, rtol=0.03)

    assert len(backend.plans) == 1


def _exported_executor(model, args):
    """The executor over a non-strict export, the way serving builds it."""
    graph_module = strip_export_guards(
        torch.export.export(model, args, strict=False).module()
    )
    plan = build_mlx_fx_plan(
        graph_module, MlxFxLoweringRegistry.standard_export_decoder()
    )
    plan.require_fully_supported()
    return graph_module, make_mlx_fx_executor(plan, list(args))


@pytest.mark.skipif(not _HAS_MLX_RUNTIME, reason="requires Torch 2.13 and MLX on MPS")
@pytest.mark.parametrize("tokens,hidden,rank", [(1, 32, 7), (9, 48, 13)])
def test_exported_four_stream_gated_residual(tokens, hidden, rank):
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gr = GatedResidual(
                HyperConnectionConfig(
                    hidden_size=hidden, hc_lowrank=rank, hc_per_branch_norm=True
                )
            )

        def forward(self, x, block):
            mixed, residuals = self.gr.mix(x)
            return (
                residuals[1],
                mixed,
                self.gr.combine(block, residuals),
                self.gr.combine(mixed, residuals),
            )

    torch.manual_seed(27)
    model = Block().eval().bfloat16()
    with torch.no_grad():
        model.gr.hc_norm.weight.normal_(std=0.25)
        model.to("mps")
        inputs = tuple(
            torch.randn(tokens, width).to("mps", torch.bfloat16)
            for width in (4 * hidden, hidden)
        )
        # Core wraps its projection helpers in torch.compile. Use the actual
        # eager ATen operations as the oracle, including each BF16 rounding.
        with torch.compiler.set_stance("force_eager"):
            reference = model(*inputs)
        graph, execute = _exported_executor(model, inputs)
        assert {torch.ops.aten.div.Tensor, torch.ops.aten.unflatten.int} <= {
            n.target for n in graph.graph.nodes
        }
        for actual, expected in zip(execute(*inputs), reference, strict=True):
            assert actual.dtype == expected.dtype == torch.bfloat16
            torch.testing.assert_close(
                actual.cpu(), expected.cpu(), atol=0.001, rtol=0.008
            )


@pytest.mark.skipif(
    not _HAS_WHOLE_GRAPH_MLX_RUNTIME,
    reason="requires Torch 2.13 and MLX on MPS",
)
def test_executor_observes_weight_mutation_and_replacement_through_its_views():
    # Called directly, so no Dynamo recapture can hide a stale borrowed view:
    # an in-place update is seen through the existing view, and a parameter
    # replaced with new storage on the graph the executor was built from is
    # re-borrowed on the next call.
    torch.manual_seed(0)
    model = _TinyMlp().to(device="mps", dtype=torch.bfloat16).eval()
    value = torch.randn(4, 8, device="mps", dtype=torch.bfloat16)
    graph_module, executor = _exported_executor(model, (value,))

    (first,) = executor(value)
    with torch.no_grad():
        graph_module.gate_up.weight.add_(0.25)
        model.gate_up.weight.copy_(graph_module.gate_up.weight)
    mutated_expected = model(value)
    (mutated_actual,) = executor(value)

    replacement = torch.nn.Parameter(
        torch.randn_like(model.gate_up.weight) * 0.05,
        requires_grad=False,
    )
    graph_module.gate_up.weight = replacement
    model.gate_up.weight = replacement
    replaced_expected = model(value)
    (replaced_actual,) = executor(value)

    torch.mps.synchronize()
    assert not torch.allclose(first.cpu(), mutated_actual.cpu())
    torch.testing.assert_close(
        mutated_actual.cpu(), mutated_expected.cpu(), atol=0.008, rtol=0.03
    )
    torch.testing.assert_close(
        replaced_actual.cpu(), replaced_expected.cpu(), atol=0.008, rtol=0.03
    )


@pytest.mark.skipif(
    not _HAS_WHOLE_GRAPH_MLX_RUNTIME,
    reason="requires Torch 2.13 and MLX on MPS",
)
def test_review_flagged_ops_match_eager_through_the_export_path():
    """mm routing, add/sub alpha, slice bounds, and plain-attribute get_attr.

    Each construct was flagged in review: a bare ``mm`` must compute
    ``a @ b`` rather than ride the transposing linear lowering; ``add`` and
    ``sub`` must honour ``alpha``; negative and sentinel slice bounds must
    match Torch's normalization; and a constant tensor hung directly on the
    module (neither parameter nor registered buffer) must resolve as a
    ``get_attr``.
    """

    class ReviewOps(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shift = torch.full((4, 4), 0.25, device="mps", dtype=torch.bfloat16)

        def forward(self, x, w):
            product = torch.mm(x, w)
            subbed = torch.sub(product, self.shift, alpha=2.0)
            added = torch.add(product, self.shift, alpha=0.5)
            return added, subbed, x[:, :-1], x[:, 1:], x[:, -3:]

    torch.manual_seed(0)
    model = ReviewOps().eval()
    x = torch.randn(4, 8, device="mps", dtype=torch.bfloat16)
    w = torch.randn(8, 4, device="mps", dtype=torch.bfloat16)
    expected = model(x, w)

    _, executor = _exported_executor(model, (x, w))
    actual = executor(x, w)

    torch.mps.synchronize()
    assert len(actual) == len(expected)
    for actual_item, expected_item in zip(actual, expected):
        torch.testing.assert_close(
            actual_item.cpu(), expected_item.cpu(), atol=0.008, rtol=0.03
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
