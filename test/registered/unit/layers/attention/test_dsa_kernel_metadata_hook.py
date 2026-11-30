"""Custom metadata must stay fresh without adding work to default DSA replay."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DSA = dsa_backend.DeepseekSparseAttnBackend


def test_default_multistep_replay_does_not_allocate_hook_batch(monkeypatch):
    """Default DSA replay must not allocate a batch view for empty hooks."""
    from sglang.srt.model_executor import forward_batch_info

    backend = dsa_backend.DeepseekSparseAttnMultiStepBackend.__new__(
        dsa_backend.DeepseekSparseAttnMultiStepBackend
    )
    backend.speculative_num_steps = 3
    backend.attn_backends = [DSA.__new__(DSA), DSA.__new__(DSA)]
    refreshed = []
    backend._init_forward_metadata_replay = refreshed.append

    def unexpected_view(*args, **kwargs):
        pytest.fail("default replay allocated a hook batch view")

    monkeypatch.setattr(forward_batch_info, "build_inner_fb_view", unexpected_view)
    batch = SimpleNamespace(batch_size=2)
    backend.init_forward_metadata_out_graph(batch)
    assert refreshed == [batch]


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
            attn_backend_list=[child],
            init_forward_metadata_out_graph=child.init_forward_metadata_out_graph,
        )
        if multistep
        else child
    )
    glue = MetadataGlueGraph("cpu")
    for requests in ([2, 0], [1, 3], [3, 2], [0, 1]):
        glue.run(backend, SimpleNamespace(requests=requests), (2,))
    assert child.observed == [[2, 0], [1, 3], [3, 2], [0, 1]]
    assert glue.disabled
    assert not glue.is_captured((2,))
    assert not DSA.__new__(DSA).requires_eager_metadata


MULTI = dsa_backend.DeepseekSparseAttnMultiStepBackend


def _step_backends(n):
    steps = []
    for _ in range(n):
        step = DSA.__new__(DSA)
        step.decode_cuda_graph_metadata = {}
        step.calls = []
        steps.append(step)
    return steps


def test_shared_step_metadata_is_built_and_filled_once(monkeypatch):
    """With SGLANG_OPT_DSA_DRAFT_SHARED_STEP_METADATA, capture builds one metadata object that
    every draft step reads, and replay fills only that object (no per-step copy)."""
    from sglang.srt.model_executor import forward_batch_info

    backend = MULTI.__new__(MULTI)
    backend.speculative_num_steps = 4
    backend.attn_backends = _step_backends(3)
    backend._shares_step_metadata = True
    built = object()

    def out_graph(self, fb, in_capture=False):
        self.calls.append("capture")
        self.decode_cuda_graph_metadata[fb.batch_size] = built
        self.forward_metadata = built

    def replay(self, *, bs, precomputed, forward_mode):
        self.calls.append(("replay", bs, precomputed))
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    monkeypatch.setattr(DSA, "init_forward_metadata_out_graph", out_graph)
    monkeypatch.setattr(DSA, "set_dsa_prefill_impl", lambda self, forward_batch: None)
    monkeypatch.setattr(
        DSA, "init_forward_metadata_replay_cuda_graph_from_precomputed", replay
    )
    monkeypatch.setattr(
        DSA, "_precompute_replay_metadata", lambda self, **kwargs: "precomputed"
    )
    monkeypatch.setattr(
        forward_batch_info, "build_inner_fb_view", lambda fb, **kwargs: fb
    )
    batch = SimpleNamespace(
        batch_size=2, req_pool_indices=None, seq_lens=None, seq_lens_cpu=None
    )
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    steps = backend.attn_backends
    assert [s.calls for s in steps] == [["capture"], [], []]
    assert all(s.decode_cuda_graph_metadata[2] is built for s in steps)
    assert all(s.forward_metadata is built for s in steps)

    backend._init_forward_metadata_replay(batch)
    assert steps[0].calls[1:] == [("replay", 2, "precomputed")]
    assert steps[1].calls == [] and steps[2].calls == []
    assert all(s.forward_metadata is built for s in steps)


@pytest.mark.parametrize(
    "chain, kpool, shares", [(0, False, True), (1, False, False), (0, True, False)]
)
def test_shared_step_metadata_needs_identical_steps(chain, kpool, shares):
    """Chain draft steps attend to different lengths and KPool fusion copies its own
    fields per step: either keeps per-step metadata even with the flag on."""
    from sglang.srt.environ import envs

    backend = MULTI.__new__(MULTI)
    backend.attn_backends = _step_backends(3)
    for step in backend.attn_backends:
        step.draft_decode_len = chain
        step.experimental_kpool_metadata_fusion = kpool
    with envs.SGLANG_OPT_DSA_DRAFT_SHARED_STEP_METADATA.override(True):
        assert backend._decide_shared_step_metadata() is shares


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
