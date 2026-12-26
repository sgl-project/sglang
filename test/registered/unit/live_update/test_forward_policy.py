"""Exercise the output policy boundaries using real tensors, without initializing TP."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.live_update import plan, recorder
from sglang.srt.live_update.plan import FileChange, Level
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.mark.parametrize("exact", [False, True])
def test_registry_copy_destination_and_hooks(exact):
    from sglang.srt.model_executor.cuda_graph_buffer_registry import (
        CudaGraphBufferRegistry,
        GraphSlot,
        PaddingPolicy,
    )

    reg = CudaGraphBufferRegistry(
        device=torch.device("cpu"), max_bs=4, max_num_tokens=4
    )
    buf = torch.arange(4)
    post = Mock()
    slot = GraphSlot(
        "tokens",
        lambda bs, n: (n,),
        torch.long,
        post_fill=post,
        padding_policy=PaddingPolicy.FILL_SENTINEL,
        pad_value=-1,
    )
    reg.register_slot(slot, bind=buf)
    source = buf[:2] if exact else torch.tensor([43, 17])
    expected = source.clone()
    initial = buf._version
    reg.fill_from(
        SimpleNamespace(tokens=source),
        raw_bs=2,
        padded_bs=4,
        raw_num_tokens=2,
        padded_num_tokens=4,
    )
    torch.testing.assert_close(buf[:2], expected)
    assert buf[2:].tolist() == [-1, -1]
    post.assert_called_once()
    # Padding writes once. An identical copy must not perform a second write.
    assert buf._version - initial == (1 if exact else 2)


@pytest.mark.parametrize("rank,skip", [(0, False), (1, False), (0, True)])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("into", [False, True])
def test_row_bias_is_applied_once_to_the_declared_output(
    monkeypatch, rank, skip, symmetric, into
):
    from sglang.srt.layers import linear

    class Symmetric(nullcontext):
        pass

    context = Symmetric() if symmetric else nullcontext()
    monkeypatch.setattr(linear, "SymmetricMemoryContext", Symmetric)
    monkeypatch.setattr(linear, "get_group_rank_size", lambda group: (rank, 2))
    monkeypatch.setattr(linear, "get_forward", lambda: SimpleNamespace(sp_active=False))
    monkeypatch.setattr(linear, "use_symmetric_memory", lambda *a, **kw: context)
    monkeypatch.setattr(
        linear, "get_parallel", lambda: SimpleNamespace(tp_group=object())
    )

    passed = []

    def gemm(layer, x, output=None, *, bias):
        passed.append(bias)
        val = torch.nn.functional.linear(x, layer.weight, bias)
        return val if output is None else output.copy_(val)

    layer = SimpleNamespace(
        tp_group=None,
        input_is_parallel=True,
        skip_bias_add=skip,
        quant_method=SimpleNamespace(apply=gemm, apply_into=gemm),
        _defer_bias=linear.RowParallelLinear._defer_bias,
        bias=torch.tensor([1.0, 2.0]),
        weight=torch.eye(2),
        use_dp_attention_reduce=False,
        reduce_results=False,
        use_decode_attn_tp=False,
    )
    x = torch.tensor([[7.0, 9.0]])
    out = torch.empty_like(x) if into else None
    saved = [v.clone() for v in (x, layer.weight, layer.bias)]
    result, extra = linear.RowParallelLinear.forward(layer, x, output_tensor=out)
    use_bias = not rank and not skip
    assert len(passed) == 1 and (passed[0] is None) == (symmetric or not use_bias)
    torch.testing.assert_close(result, x + layer.bias if use_bias else x)
    if into:
        assert result is out
    assert extra is (layer.bias if skip else None)
    for v, old in zip((x, layer.weight, layer.bias), saved):
        torch.testing.assert_close(v, old)


def test_dspine_refresh_keeps_nonpersistent_buffers():
    from sglang.srt.models.dspine import DSpineDraftModel

    m = torch.nn.Module()
    m.config = SimpleNamespace(vocab_size=4, hidden_size=2)
    m._refinement_ready = False
    bridge = SimpleNamespace(
        codebook=torch.zeros(1),
        feature_write_weights=[torch.eye(2)],
        gate=SimpleNamespace(bias=torch.zeros(2)),
        predecessor_gate=SimpleNamespace(weight=torch.ones(2, 2)),
        prev=SimpleNamespace(weight=torch.eye(2)),
    )
    m.norm = SimpleNamespace(weight=torch.ones(2))
    m.selected_prefix_bridge = bridge
    head = SimpleNamespace(weight=torch.ones(4, 2))
    DSpineDraftModel.prepare_refinement(m, head)
    buffers = dict(m.named_buffers())
    assert len(buffers) == 8 and not m.state_dict()
    bridge.feature_write_weights[-1] = 3 * torch.eye(2)
    m._refinement_ready = False
    DSpineDraftModel.prepare_refinement(m, head)
    assert all(m.get_buffer(n) is value for n, value in buffers.items())
    torch.testing.assert_close(m.write_gram_f32, 9 * torch.eye(2))


@pytest.mark.parametrize(
    "path,old,new",
    [
        (
            "srt/model_executor/cuda_graph_buffer_registry.py",
            "if skip_redundant and same_tensor_view(dst, src):",
            "if dst.shape == src.shape:",
        ),
        (
            "srt/layers/linear.py",
            "output_parallel.add_(bias_)",
            "input_parallel.add_(bias_)",
        ),
    ],
)
def test_output_policy_does_not_grant_new_write_targets(path, old, new):
    from pathlib import Path

    src = (Path(recorder.__file__).parents[2] / path).read_text()
    assert old in src
    rec = recorder.StageRecord(
        role=recorder.ProcessRole.RANK,
        rank=0,
        pid=1,
        coverage_complete=True,
        loaded_files=(path,),
    )
    result = plan.plan(
        [FileChange(path=path, old=src, new=src.replace(old, new, 1))],
        [rec],
        allow_live_runtime=True,
        backend_certified=True,
    )
    assert not result.live_eligible and result.level in (
        Level.WARM_RESTART,
        Level.WEIGHT,
        Level.FULL_RESTART,
    )
    assert any(d.code == "LU_PERSISTENT_EFFECT" for d in result.diagnostics)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
