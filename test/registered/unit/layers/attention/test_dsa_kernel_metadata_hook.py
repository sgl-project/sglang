"""Custom metadata must stay fresh without adding work to default DSA replay."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

DSA = dsa_backend.DeepseekSparseAttnBackend


@pytest.mark.parametrize("multistep", [False, True])
def test_custom_metadata_is_never_frozen_in_glue_graph(multistep):
    from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph

    class CustomDSA(DSA):
        def init_kernel_metadata(self, batch):
            self.observed.append(list(batch.requests))

        def init_forward_metadata_out_graph(self, batch):
            self.init_kernel_metadata(batch)

    child = CustomDSA.__new__(CustomDSA)
    child.observed = []
    backend = (
        SimpleNamespace(
            requires_eager_metadata=False,
            requires_eager_metadata_for=lambda mode: False,
            attn_backend_list=[child],
            init_forward_metadata_out_graph=child.init_forward_metadata_out_graph,
        )
        if multistep
        else child
    )
    glue = MetadataGlueGraph("cpu")
    for requests in ([2, 0], [1, 3], [3, 2], [0, 1]):
        glue.run(backend, SimpleNamespace(requests=requests, forward_mode=None), (2,))
    assert child.observed == [[2, 0], [1, 3], [3, 2], [0, 1]]
    assert glue.disabled
    assert not glue.is_captured((2,))
    assert not DSA.__new__(DSA).requires_eager_metadata


MULTI = dsa_backend.DeepseekSparseAttnMultiStepBackend


class _Step:
    """A draft step's attention backend, as the multi-step backend drives it."""

    draft_decode_len = 0
    experimental_kpool_metadata_fusion = False
    requires_eager_metadata = False

    def __init__(self, model_runner, speculative_step_id, **kwargs):
        self.decode_cuda_graph_metadata = {}
        self.forward_metadata = None
        self.calls = []

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        self.calls.append("capture")
        self.decode_cuda_graph_metadata[fb.batch_size] = object()
        self.forward_metadata = self.decode_cuda_graph_metadata[fb.batch_size]

    def _precompute_replay_metadata(self, **kwargs):
        return "precomputed"

    def init_forward_metadata_replay_cuda_graph_from_precomputed(
        self, *, bs, precomputed, forward_mode
    ):
        self.calls.append(("replay", bs, precomputed))
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def _apply_cuda_graph_metadata(
        self, bs, req_pool_indices, seq_lens, seq_lens_cpu, forward_mode, spec_info
    ):
        self.calls.append(("apply", bs, seq_lens_cpu))

    def set_dsa_prefill_impl(self, forward_batch):
        pass


def _multi_step_backend(monkeypatch):
    """Three draft steps, built through the multi-step backend's constructor."""
    monkeypatch.setattr(dsa_backend, "DeepseekSparseAttnBackend", _Step)
    return MULTI(SimpleNamespace(runner_ids=None), topk=1, speculative_num_steps=4)


def test_shared_step_metadata_is_built_and_filled_once(monkeypatch):
    """Outside a chain draft, capture builds one metadata object that every draft step
    reads, and replay fills only that object (no per-step copy)."""
    from sglang.srt.model_executor import forward_batch_info

    backend = _multi_step_backend(monkeypatch)
    assert backend._shares_step_metadata
    monkeypatch.setattr(
        forward_batch_info, "build_inner_fb_view", lambda fb, **kwargs: fb
    )
    batch = SimpleNamespace(batch_size=2, req_pool_indices=None, seq_lens=None)
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    steps = backend.attn_backends
    built = steps[0].decode_cuda_graph_metadata[2]
    assert [s.calls for s in steps] == [["capture"], [], []]
    assert all(s.decode_cuda_graph_metadata[2] is built for s in steps)
    assert all(s.forward_metadata is built for s in steps)

    backend._init_forward_metadata_replay(batch)
    assert steps[0].calls[1:] == [("replay", 2, "precomputed")]
    assert steps[1].calls == [] and steps[2].calls == []
    assert all(s.forward_metadata is built for s in steps)


@pytest.mark.parametrize(
    "chain, kpool, eager, shares",
    [
        (0, False, False, True),
        (1, False, False, False),
        (0, True, False, False),
        (0, False, True, False),
    ],
)
def test_shared_step_metadata_needs_identical_steps(
    monkeypatch, chain, kpool, eager, shares
):
    """Chain draft steps attend to different lengths, KPool fusion copies its own fields
    per step and a step with eager metadata (a custom init_kernel_metadata hook) may keep
    per-step state: each keeps per-step metadata."""
    monkeypatch.setattr(_Step, "draft_decode_len", chain)
    monkeypatch.setattr(_Step, "experimental_kpool_metadata_fusion", kpool)
    monkeypatch.setattr(_Step, "requires_eager_metadata", eager)
    backend = _multi_step_backend(monkeypatch)
    assert backend._shares_step_metadata is shares
    if chain:
        fb = SimpleNamespace(
            batch_size=2, req_pool_indices="r", seq_lens="s", seq_lens_cpu="sc"
        )
        backend._init_forward_metadata_replay(fb)
        assert [s.calls for s in backend.attn_backends] == [[("apply", 2, "sc")]] * 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
