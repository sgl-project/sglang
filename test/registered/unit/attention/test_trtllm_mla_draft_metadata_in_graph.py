"""TRTLLMMLABackend: the draft runner's target-verify graph metadata is computed inside the graph
(init_forward_metadata_in_graph) and not by the eager out-of-graph prep; every other runner, mode,
DCP and translating runner ids keep the eager prep."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import sglang.srt.layers.attention.trtllm_mla_backend as trtllm_mla_backend
from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _backend(monkeypatch, *, draft=True, dcp=False, translating=False):
    backend = object.__new__(TRTLLMMLABackend)
    backend.is_draft_runner = draft
    backend.runner_ids = SimpleNamespace(is_translating=translating)
    backend._init_cuda_graph_metadata = mock.Mock()
    backend._apply_cuda_graph_metadata = mock.Mock()
    monkeypatch.setattr(
        trtllm_mla_backend, "get_parallel", lambda: SimpleNamespace(dcp_enabled=dcp)
    )
    return backend


def _batch(mode):
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=2,
        seq_lens=torch.tensor([5, 9]),
        req_pool_indices=torch.tensor([1, 2]),
        iteration_ids=None,
    )


@pytest.mark.parametrize(
    "draft,dcp,translating,mode,expected",
    [
        (True, False, False, ForwardMode.TARGET_VERIFY, True),
        (False, False, False, ForwardMode.TARGET_VERIFY, False),  # the target runner
        (True, True, False, ForwardMode.TARGET_VERIFY, False),  # DCP
        (
            True,
            False,
            True,
            ForwardMode.TARGET_VERIFY,
            False,
        ),  # host-planned page table
        (True, False, False, ForwardMode.DECODE, False),
    ],
)
def test_metadata_in_graph_predicate(
    monkeypatch, draft, dcp, translating, mode, expected
):
    backend = _backend(monkeypatch, draft=draft, dcp=dcp, translating=translating)
    assert backend._metadata_in_graph(mode) is expected


@pytest.mark.parametrize("in_capture", [True, False])
def test_draft_target_verify_skips_eager_prep(monkeypatch, in_capture):
    backend = _backend(monkeypatch)
    batch = _batch(ForwardMode.TARGET_VERIFY)
    backend.init_forward_metadata_out_graph(batch, in_capture=in_capture)
    assert (
        backend._init_cuda_graph_metadata.called is in_capture
    )  # buffers still sized at capture
    backend._apply_cuda_graph_metadata.assert_not_called()
    backend.init_forward_metadata_in_graph(batch)
    backend._apply_cuda_graph_metadata.assert_called_once()
    kwargs = backend._apply_cuda_graph_metadata.call_args.kwargs
    assert kwargs["bs"] == 2 and kwargs["forward_mode"] == ForwardMode.TARGET_VERIFY
    assert (
        kwargs["seq_lens"] is batch.seq_lens
        and kwargs["req_pool_indices"] is batch.req_pool_indices
    )


@pytest.mark.parametrize("in_capture", [True, False])
def test_other_runners_keep_eager_prep(monkeypatch, in_capture):
    backend = _backend(monkeypatch, translating=True)
    batch = _batch(ForwardMode.TARGET_VERIFY)
    backend.init_forward_metadata_out_graph(batch, in_capture=in_capture)
    backend._apply_cuda_graph_metadata.assert_called_once()
    parent = mock.Mock()
    monkeypatch.setattr(
        trtllm_mla_backend.FlashInferMLAAttnBackend,
        "init_forward_metadata_in_graph",
        parent,
    )
    backend.init_forward_metadata_in_graph(batch)
    parent.assert_called_once()
    backend._apply_cuda_graph_metadata.assert_called_once()  # not again in the graph
