import math
import sys
import types
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.kernels.ops.sampling.renorm_triton import (
    top_k_renorm_probs_triton,
    top_p_renorm_probs_triton,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_utils import (
    _can_use_sparse_rejection_target_probs,
    _sparse_rejection_target_probs,
    compact_verify_max_top_k,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

ROWS_PER_REQUEST = 4


def _sampling_info(top_ks, top_ps, temperatures):
    return types.SimpleNamespace(
        temperatures=torch.tensor(temperatures, device="cuda").view(-1, 1),
        top_ks=torch.tensor(top_ks, device="cuda", dtype=torch.int32),
        top_ps=torch.tensor(top_ps, device="cuda"),
        facts=SamplingFacts(need_top_k=True, need_top_p=any(p < 1.0 for p in top_ps)),
    )


def _dense_target_probs(logits, info):
    probs = sampling_softmax(
        logits, temperatures=info.temperatures, rows_per_request=ROWS_PER_REQUEST
    )
    # top-p on the full distribution first, then top-k, as _apply_joint_top_k_top_p
    if info.facts.need_top_p:
        probs = top_p_renorm_probs_triton(
            probs, info.top_ps.repeat_interleave(ROWS_PER_REQUEST)
        )
    return top_k_renorm_probs_triton(
        probs, info.top_ks.repeat_interleave(ROWS_PER_REQUEST)
    )


@pytest.mark.parametrize("vocab_size", [151936, 248320])
@pytest.mark.parametrize(
    "top_ks, top_ps, temperatures",
    [
        ([20] * 8, [0.95] * 8, [1.0] * 8),
        ([20, 64, 128, 2], [0.95, 0.8, 1.0, 0.5], [1.0, 0.7, 1.3, 0.5]),
        ([5, 40], [1.0, 1.0], [0.6, 1.0]),
        # greedy requests, a top-k of 1, next to sampled ones
        ([1, 20, 1], [1.0, 0.95, 0.95], [1.0, 1.0, 1.0]),
    ],
)
def test_sparse_rejection_target_probs_match_dense(
    vocab_size, top_ks, top_ps, temperatures
):
    torch.manual_seed(0)
    info = _sampling_info(top_ks, top_ps, temperatures)
    rows = len(top_ks) * ROWS_PER_REQUEST
    # bf16-rounded logits tie at the k-th value and at the top-p pivot, as in serving.
    logits = (torch.randn(rows, vocab_size, device="cuda") * 4).bfloat16().float()
    logits[0, 7] += 30.0

    dense = _dense_target_probs(logits, info)
    sparse = _sparse_rejection_target_probs(logits, info, ROWS_PER_REQUEST)

    assert torch.equal(dense > 0, sparse > 0)
    total_variation = 0.5 * (dense - sparse).abs().sum(-1)
    assert total_variation.max().item() < 1e-5


def test_a_request_gets_the_same_probs_alone_and_in_a_batch():
    torch.manual_seed(0)
    vocab_size = 151936
    logits = (torch.randn(2 * ROWS_PER_REQUEST, vocab_size, device="cuda") * 4).float()
    # 64 tied maxima in the first request, more than its top_k of 20
    logits[:ROWS_PER_REQUEST, :64] = 50.0
    alone_info = _sampling_info([20], [1.0], [1.0])
    batch_info = _sampling_info([20, 64], [1.0, 1.0], [1.0, 1.0])

    alone = _sparse_rejection_target_probs(
        logits[:ROWS_PER_REQUEST], alone_info, ROWS_PER_REQUEST
    )
    batched = _sparse_rejection_target_probs(logits, batch_info, ROWS_PER_REQUEST)

    assert torch.equal(alone, batched[:ROWS_PER_REQUEST])
    dense = _dense_target_probs(logits[:ROWS_PER_REQUEST], alone_info)
    assert torch.equal(dense > 0, alone > 0)
    assert (alone > 0).sum(-1).eq(64).all()


def _verify_target_probs(logits, top_ks):
    """Dispatch as _tree_accept does: the batch gate, then the sparse or dense path."""
    reqs = [
        types.SimpleNamespace(sampling_params=types.SimpleNamespace(top_k=k))
        for k in top_ks
    ]
    batch = types.SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, reqs=reqs)
    info = _sampling_info(top_ks, [1.0] * len(top_ks), [1.0] * len(top_ks))
    spec = types.SimpleNamespace(speculative_use_rejection_sampling=True)
    with (
        patch.object(eagle_utils, "get_spec", return_value=spec),
        patch.object(eagle_utils, "_use_aiter", True),
        patch.object(eagle_utils, "_COMPACT_VERIFY_SAMPLING", False),
        patch.object(eagle_utils, "_COMPACT_VERIFY_SAMPLING_SET", False),
    ):
        max_top_k = compact_verify_max_top_k(batch)
    if _can_use_sparse_rejection_target_probs(max_top_k, info):
        return _sparse_rejection_target_probs(logits, info, ROWS_PER_REQUEST)
    return _dense_target_probs(logits, info)


def test_a_tie_wider_than_the_window_depends_on_whether_the_batch_is_compact():
    """A tie group at the k-th value wider than the 160-logit window is cut to the
    window on the compact path and kept whole on the dense path, so a peer that sends
    the batch dense (top_k above 128, or the whole vocabulary) changes the row."""
    torch.manual_seed(0)
    vocab_size = 151936
    logits = (torch.randn(2 * ROWS_PER_REQUEST, vocab_size, device="cuda") * 4).float()
    logits[:ROWS_PER_REQUEST] = float("-inf")
    logits[:ROWS_PER_REQUEST, :256] = 0.0
    row = slice(0, ROWS_PER_REQUEST)

    alone = _verify_target_probs(logits[row], [20])
    compact_peer = _verify_target_probs(logits, [20, 64])[row]
    dense_peer = _verify_target_probs(logits, [20, TOP_K_ALL])[row]

    assert torch.equal(alone, compact_peer)
    assert (alone > 0).sum(-1).eq(160).all()
    assert (dense_peer > 0).sum(-1).eq(256).all()


def test_a_top_p_boundary_group_differs_from_dense_only_at_the_exact_boundary():
    """Weights 1 (x12), 1/2 (x7) and 1/4 (x2) put the seven half-weight tokens exactly
    at the top_p=0.75 cutoff, where the rescaled FP32 threshold may drop the group that
    the dense cutoff keeps. One FP32 step to either side the two paths agree."""
    vocab_size = 151936
    logits = torch.full((ROWS_PER_REQUEST, vocab_size), float("-inf"), device="cuda")
    logits[:, :12] = 0.0
    logits[:, 12:19] = -math.log(2.0)
    logits[:, 19:21] = -math.log(4.0)

    def supports(top_p):
        info = _sampling_info([19], [top_p], [1.0])
        sparse = _sparse_rejection_target_probs(logits, info, ROWS_PER_REQUEST) > 0
        return sparse, _dense_target_probs(logits, info) > 0

    boundary = torch.tensor(0.75)
    for neighbor in (0.0, 1.0):
        top_p = torch.nextafter(boundary, torch.tensor(neighbor)).item()
        sparse, dense = supports(top_p)
        assert torch.equal(sparse, dense), top_p

    sparse, dense = supports(0.75)
    assert not (sparse & ~dense).any()
    kept = sparse.sum(-1)
    assert ((kept == 12) | (kept == 19)).all()
    assert dense.sum(-1).eq(19).all()


@pytest.mark.parametrize(
    "stage", [None, "need_min_p", "watermark", "logit_bias", "custom_logit_processor"]
)
def test_logit_editing_stages_keep_the_dense_path(stage):
    facts = SamplingFacts(need_top_k=True, **({stage: True} if stage else {}))
    info = types.SimpleNamespace(facts=facts)
    assert _can_use_sparse_rejection_target_probs(20, info) == (stage is None)
    assert not _can_use_sparse_rejection_target_probs(None, info)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
