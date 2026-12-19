"""Custom metadata must stay fresh without adding work to default DSA replay."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
    batch = SimpleNamespace(
        batch_size=2, req_pool_indices=None, seq_lens=None, seq_lens_cpu=None
    )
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


@pytest.mark.parametrize(
    (
        "adaptive",
        "cfg_data",
        "draft_tokens",
        "max_reqs",
        "capture_rows",
        "disable_cg_legacy",
        "route_cg_bs",
        "mlp_sync_tp",
        "expected",
    ),
    [
        # DEFAULT_ADAPTIVE_CONFIG: R=2048, graph_max_bs=256 -> 2048 (not 16384).
        (True, None, 4, 2048, 2048, False, None, 1, 2048),
        # R=512, graph_max_bs=256 -> capture_max_rows=2048 protects steps=7.
        (True, None, 4, 512, 2048, False, None, 1, 2048),
        # Legacy disable_cuda_graph=True overridden by decode.backend=FULL still
        # includes capture_max_rows (matching capture_decode_graph precedence).
        (True, None, 4, 512, 2048, True, None, 1, 2048),
        # Single full-width tier with low startup (steps=1, draft_tokens=2).
        (True, {"1": {"candidate_steps": [1, 7]}}, 2, 12, None, False, None, 1, 96),
        # b_0 > R clamps to slot 0 (_find_closest_bs); b_1 > R is skipped.
        (
            True,
            {"16": {"candidate_steps": [1, 7]}, "32": {"candidate_steps": [0]}},
            2,
            4,
            None,
            False,
            None,
            1,
            32,
        ),
        # Eager MLP-sync alignment: R=64 -> bs=63 at width=2 gives 126 -> 128.
        (True, None, 4, 64, None, False, None, 8, 128),
        # Non-monotonic config where cuda_graph_bs_decode pads raw_bs=32 -> 64.
        (
            True,
            {"1": {"candidate_steps": [0]}, "64": {"candidate_steps": [3]}},
            4,
            32,
            4,
            False,
            [64],
            1,
            128,
        ),
        # Non-adaptive and non-speculative paths keep the original formula.
        (False, None, 4, 10, None, False, None, 1, 40),
        (False, None, None, 0, None, False, None, 1, 1),
    ],
)
def test_dcp_sharded_topk_max_rows_bound(
    tmp_path,
    adaptive,
    cfg_data,
    draft_tokens,
    max_reqs,
    capture_rows,
    disable_cg_legacy,
    route_cg_bs,
    mlp_sync_tp,
    expected,
):
    from sglang.srt.layers import dp_attention
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.runtime_context import get_context

    cfg_path = None
    if cfg_data is not None:
        cfg_file = tmp_path / "adaptive.json"
        cfg_file.write_text(json.dumps(cfg_data))
        cfg_path = str(cfg_file)
    cg_backend = Backend.DISABLED if capture_rows is None else Backend.FULL
    cg_bs = None if capture_rows is None else [1, 256]
    args = {
        "speculative_adaptive": adaptive,
        "speculative_adaptive_config": cfg_path,
        "disable_cuda_graph": disable_cg_legacy,
        "cuda_graph_bs_decode": route_cg_bs,
        "cuda_graph_config": CudaGraphConfig(
            decode=PhaseConfig(backend=cg_backend, bs=cg_bs)
        ),
    }
    if draft_tokens is not None:
        args.update(
            speculative_algorithm="EAGLE", speculative_num_draft_tokens=draft_tokens
        )
    runner = SimpleNamespace(
        max_running_requests=max_reqs,
        max_decode_logits_rows=MagicMock(
            return_value=capture_rows if capture_rows is not None else 999999
        ),
    )
    backend = DSA.__new__(DSA)
    backend.speculative_num_draft_tokens = draft_tokens
    backend.dsa_index_topk = 2048
    backend.physical_page_size = 64
    backend.max_kv_len = 8192
    with (
        get_context().override_server_args(**args),
        patch.object(dp_attention, "require_mlp_sync", return_value=mlp_sync_tp > 1),
        patch.object(
            dsa_backend,
            "get_parallel",
            return_value=SimpleNamespace(attn_tp_size=mlp_sync_tp),
        ),
        patch.object(dsa_backend, "init_dcp_topk_merge", return_value=False) as merge,
        patch.object(dsa_backend, "init_dcp_candidate_all_gather") as gather,
        patch.object(dsa_backend, "init_dcp_fused_topk") as fused,
        patch.object(dsa_backend, "_IS_GFX95", False),
        dsa_backend.envs.SGLANG_ENABLE_DSA_DCP_FUSED_TOPK.override(True),
    ):
        backend._init_dcp_sharded_topk(runner)
    merge.assert_called_once_with(expected, 2048)
    gather.assert_called_once_with(expected, 2048)
    fused.assert_called_once_with(expected, 2048, 64, 8192)
    if capture_rows is None:
        runner.max_decode_logits_rows.assert_not_called()
if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
