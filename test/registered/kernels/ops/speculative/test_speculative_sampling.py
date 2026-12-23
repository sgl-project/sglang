import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.srt.speculative.eagle_utils import _apply_joint_top_k_top_p
from sglang.srt.speculative.spec_sampling_mask import build_tree_sampling_mask
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

if torch.version.cuda is not None:
    from flashinfer.sampling import top_k_renorm_probs, top_p_renorm_probs

    from sglang.kernels.ops.speculative.sampling import (
        tree_speculative_sampling_target_only,
    )
    from sglang.srt.speculative.uno_utils import _build_sparse_target_support_tensors
else:
    if torch.version.hip is not None:
        # the Triton port of the CUDA kernel, which gfx950 resolves the name to
        from sglang.kernels.ops.speculative.target_only_sampling import (
            tree_speculative_sampling_target_only_triton as tree_speculative_sampling_target_only,
        )
    else:
        from sgl_kernel import tree_speculative_sampling_target_only

    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_probs,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_probs,
    )

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: gfx950 serves this kernel with its Triton port
register_amd_ci(est_time=16, stage="base-a-jit-kernel-unit", runner_config="amd")

test_cases = [
    (
        1,
        1,
        [3, -1, -1, 4, 5, 18, 11, -1, -1, -1, 12, 18],
        [[0, 3, 4, 5], [6, 10, 11, -1]],
        [3, 2],
    ),
    (
        0,  # threshold_single
        0,  # threshold_acc
        [3, -1, -1, 4, 5, 18, 11, -1, -1, -1, 12, 18],
        [[0, 3, 4, 5], [6, 10, 11, -1]],
        [3, 2],
    ),
]


@pytest.mark.parametrize(
    "threshold_single, threshold_acc, expected_predicts, expected_accept_index, expected_accept_token_num",
    test_cases,
)
def test_tree_speculative_sampling_target_only(
    threshold_single,
    threshold_acc,
    expected_predicts,
    expected_accept_index,
    expected_accept_token_num,
):
    """
    Tests the tree_speculative_sampling_target_only function using Pytest parameterization.
    """
    device = "cuda"

    candidates = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [7, 8, 9, 10, 11, 12],
        ],
        dtype=torch.int64,
        device=device,
    )
    retrive_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10, 11],
        ],
        dtype=torch.int64,
        device=device,
    )
    retrive_next_token = torch.tensor(
        [
            [1, 2, -1, 4, 5, -1],
            [4, 2, 3, -1, 5, -1],
        ],
        dtype=torch.int64,
        device=device,
    )
    retrive_next_sibling = torch.tensor(
        [
            [-1, 3, -1, -1, -1, -1],
            [-1, -1, -1, -1, 1, -1],
        ],
        dtype=torch.int64,
        device=device,
    )

    target_logits = torch.full((2, 6, 20), 1, dtype=torch.float32, device=device)
    target_logits[0, 0, 3] = 10
    target_logits[0, 3, 4] = 10
    target_logits[0, 4, 5] = 10
    target_logits[1, 0, 11] = 10
    target_logits[1, 4, 12] = 10

    for i in range(target_logits.shape[0]):
        for j in range(target_logits.shape[1]):
            if torch.max(target_logits[i, j]) < 10:
                target_logits[i, j, 18] = 10

    temperatures = torch.tensor([0.01, 0.01], dtype=torch.float32, device=device)
    bs, num_draft_tokens = candidates.shape
    num_spec_step = len(expected_accept_index[0])
    predict_shape = (len(expected_predicts),)

    predicts = torch.full(predict_shape, -1, dtype=torch.int32, device=device)
    accept_index = torch.full((bs, num_spec_step), -1, dtype=torch.int32, device=device)
    accept_token_num = torch.full((bs,), 0, dtype=torch.int32, device=device)

    expanded_temperature = temperatures.unsqueeze(1).unsqueeze(1)
    target_probs = F.softmax(target_logits / expanded_temperature, dim=-1)
    draft_probs = torch.full_like(target_probs, 0, dtype=torch.float32, device=device)
    coins = torch.rand(bs, num_draft_tokens, device=device, dtype=torch.float32)
    coins_for_final_sampling = torch.rand(bs, device=device).to(torch.float32)

    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_for_final_sampling,
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        deterministic=True,
    )

    assert predicts.tolist() == expected_predicts, (
        f"Predicts mismatch for thresholds ({threshold_single}, {threshold_acc})"
    )
    assert accept_index.tolist() == expected_accept_index, (
        f"Accept index mismatch for thresholds ({threshold_single}, {threshold_acc})"
    )
    assert accept_token_num.tolist() == expected_accept_token_num, (
        f"Accept token num mismatch for thresholds ({threshold_single}, {threshold_acc})"
    )


@pytest.mark.parametrize(
    "candidate_tokens,target_probabilities,coin,threshold_single,expected_token,expected_accept_token_num",
    [
        ([2], [0.0, 1.0, 0.0], 0.0, 0.0, 1, 0),
        ([2], [0.0, 1.0, 0.0], 0.0, 1.0, 1, 0),
        ([1, 2, 3], [0.0, 0.25, 0.0, 0.75], 0.25, 1.0, 3, 1),
        ([1], [0.0, 0.25, 0.75], 0.0, 1.0, 1, 1),
        ([1], [0.0, 1.0], 1.0 - 2**-24, 1.0, 1, 1),
    ],
    ids=[
        "zero-mass-zero-threshold",
        "zero-mass-default-threshold",
        "interior-boundary",
        "lower-endpoint",
        "upper-endpoint",
    ],
)
def test_target_only_sampling_cdf_boundaries(
    candidate_tokens,
    target_probabilities,
    coin,
    threshold_single,
    expected_token,
    expected_accept_token_num,
):
    num_candidates = len(candidate_tokens)
    candidates = torch.tensor(
        [[0, *candidate_tokens]], dtype=torch.int64, device="cuda"
    )
    num_draft_tokens = candidates.shape[1]
    retrive_index = torch.arange(
        num_draft_tokens, dtype=torch.int64, device="cuda"
    ).unsqueeze(0)
    retrive_next_token = torch.full_like(retrive_index, -1)
    retrive_next_token[0, 0] = 1
    retrive_next_sibling = torch.full_like(retrive_index, -1)
    if num_candidates > 1:
        retrive_next_sibling[0, 1:num_candidates] = torch.arange(
            2, num_candidates + 1, dtype=torch.int64, device="cuda"
        )

    target_probs = torch.zeros(
        (1, num_draft_tokens, len(target_probabilities)),
        dtype=torch.float32,
        device="cuda",
    )
    target_probs[0, 0] = torch.tensor(
        target_probabilities, dtype=torch.float32, device="cuda"
    )
    target_probs[0, 1:, 0] = 1.0
    draft_probs = torch.zeros_like(target_probs)
    predicts = torch.full((num_draft_tokens,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((1, 2), -1, dtype=torch.int32, device="cuda")
    accept_token_num = torch.zeros((1,), dtype=torch.int32, device="cuda")
    coins = torch.zeros((1, num_draft_tokens), dtype=torch.float32, device="cuda")
    coins[0, 0] = coin

    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=torch.zeros(
            (1,), dtype=torch.float32, device="cuda"
        ),
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=threshold_single,
        threshold_acc=1.0,
        deterministic=True,
    )

    assert predicts[0].item() == expected_token
    assert accept_token_num.item() == expected_accept_token_num


@pytest.fixture
def joint_top_k_top_p_case(request):
    override = get_context().override_server_args(tp_size=1)
    override.install()
    request.addfinalizer(override.restore)
    original_probs = torch.tensor(
        [[0.35, 0.25, 0.20, 0.05, 0.03, 0.03, 0.03, 0.03, 0.03]],
        device="cuda",
    )
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((1, 1), device="cuda"),
        facts=SamplingFacts(need_top_k=True, need_top_p=True),
        top_ks=torch.tensor([4], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([0.82], device="cuda"),
        sampling_seeds=None,
    )
    expected_probs = torch.zeros_like(original_probs)
    expected_probs[0, :4] = original_probs[0, :4] / original_probs[0, :4].sum()
    return original_probs, sampling_info, expected_probs


def test_eagle_preserves_original_top_p_nucleus(joint_top_k_top_p_case):
    """Production renormalizers must retain token 3: its original preceding
    mass is 0.80 < top_p, while its top-k-normalized mass exceeds top_p."""
    original_probs, sampling_info, expected_probs = joint_top_k_top_p_case
    filtered_probs = _apply_joint_top_k_top_p(
        original_probs,
        sampling_info,
        draft_token_num=1,
        top_k_renorm_prob=top_k_renorm_probs,
        top_p_renorm_prob=top_p_renorm_probs,
    )
    torch.testing.assert_close(filtered_probs, expected_probs)


@pytest.mark.parametrize("use_sparse_topk", [False, True], ids=["dense", "sparse"])
def test_speculative_target_preserves_original_top_p_nucleus(
    joint_top_k_top_p_case, use_sparse_topk
):
    """Dense and sparse targets must retain token 3 using its original
    preceding mass of 0.80, not its top-k-normalized mass of 0.80 / 0.85."""
    original_probs, sampling_info, expected_probs = joint_top_k_top_p_case
    filtered_probs = build_speculative_verify_target_probs(
        next_token_logits=original_probs.log(),
        sampling_info=sampling_info,
        draft_token_num=1,
        bs=1,
        max_top_k=4,
        uniform_top_k_value=4,
        use_sparse_topk=use_sparse_topk,
    ).view_as(original_probs)
    torch.testing.assert_close(filtered_probs, expected_probs)


@pytest.mark.skipif(torch.version.cuda is None, reason="UNO compact path requires CUDA")
def test_uno_compact_preserves_original_top_p_nucleus(joint_top_k_top_p_case):
    """Compact support must retain token 3 using its original preceding
    mass of 0.80, not its top-k-normalized mass of 0.80 / 0.85."""
    original_probs, sampling_info, expected_probs = joint_top_k_top_p_case
    support_ids, support_probs = _build_sparse_target_support_tensors(
        next_token_logits=original_probs.log(),
        temperatures=sampling_info.temperatures,
        top_ks=sampling_info.top_ks,
        top_ps=sampling_info.top_ps,
        batch_size=1,
        forward_width=1,
        max_top_k=4,
    )
    torch.testing.assert_close(
        support_ids,
        torch.tensor([[[0, 1, 2, 3]]], dtype=support_ids.dtype, device="cuda"),
    )
    torch.testing.assert_close(support_probs, expected_probs[:, :4].view(1, 1, 4))


@pytest.mark.skipif(torch.version.cuda is None, reason="CUDA tree mask producer")
def test_tree_sampling_mask_follows_the_actual_accept_and_bonus():
    device = "cuda"
    # The first request rejects child 1 then accepts sibling 2. The second
    # rejects both and samples its final token from the residual at the root.
    probs = torch.tensor(
        [[[0.0, 0.125, 0.375, 0.5], [1.0, 0, 0, 0], [0.25, 0, 0.75, 0]]],
        device=device,
    ).repeat(2, 1, 1)
    predicts = torch.full((6,), -1, device=device, dtype=torch.int32)
    indices = torch.full((2, 2), -1, device=device, dtype=torch.int32)
    num_drafts = torch.zeros(2, device=device, dtype=torch.int32)
    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=indices,
        accept_token_num=num_drafts,
        candidates=torch.tensor([[0, 1, 2]] * 2, device=device),
        retrive_index=torch.arange(6, device=device).view(2, 3),
        retrive_next_token=torch.tensor([[1, -1, -1]] * 2, device=device),
        retrive_next_sibling=torch.tensor([[-1, 2, -1]] * 2, device=device),
        uniform_samples=torch.tensor([[0.25, 0, 0], [0.75, 0, 0]], device=device),
        uniform_samples_for_final_sampling=torch.tensor([0.125, 0.5], device=device),
        target_probs=probs,
        draft_probs=torch.zeros_like(probs),
    )
    out = build_tree_sampling_mask(
        SimpleNamespace(
            sampling_mask_batch_indices=torch.arange(2, device=device),
            top_ks=torch.full((2,), 3, device=device),
            sampling_support_logprobs_capture_indices=torch.arange(2, device=device),
        ),
        probs,
        predicts,
        indices,
        num_drafts + 1,
        max_tokens=3,
    )
    assert indices.tolist() == [[0, 2], [3, -1]]
    assert out.num_accept_tokens.tolist() == [2, 1]
    assert predicts[indices[0]].tolist() == [2, 0]
    assert predicts[indices[1, 0]].item() == 3
    for request, slot, selected_p, support in (
        (0, 0, 0.375, [0, 0.125, 0.375, 0.5]),
        (0, 1, 0.25, [0.25, 0, 0.75, 0]),
        (1, 0, 0.5, [0, 0.125, 0.375, 0.5]),
    ):
        length = out.lengths[request, slot].item()
        ids = out.token_ids[request, slot, :length].long()
        values = out.support_logprobs[request, slot, :length].exp()
        dense = torch.zeros(4, device=device).scatter_(0, ids, values)
        torch.testing.assert_close(dense, torch.tensor(support, device=device))
        assert out.selected_logprobs[request, slot].exp().item() == pytest.approx(
            selected_p
        )
        assert out.statuses[request, slot].item() == 0


def _reference(candidates, coins, final_coins, target_probs, draft_probs):
    """The CUDA kernel on single-chain trees with in-order slots, at the default
    thresholds 1: accept a node iff its coin is below its token's target prob, then
    draw the bonus token by inverting the CDF of relu(target - draft), or of the
    target row alone once every slot is filled. Returns predicts, accept_index,
    accept_token_num and the updated draft_probs."""
    bs, num_nodes = candidates.shape
    predicts = torch.full((bs * num_nodes,), -1, dtype=torch.int32)
    accept_index = torch.full((bs, num_nodes), -1, dtype=torch.int32)
    accept_token_num = torch.zeros(bs, dtype=torch.int32)
    draft_probs = draft_probs.clone()
    for b in range(bs):
        row, last, accepted = 0, b * num_nodes, 0
        accept_index[b, 0] = last
        for node in range(1, num_nodes):
            token = int(candidates[b, node])
            prob = target_probs[b, row, token]
            if not coins[b, row] < prob:
                draft_probs[b, row, token] = prob
                break
            predicts[last] = token
            row, last, accepted = node, b * num_nodes + node, accepted + 1
            accept_index[b, accepted] = last
        accept_token_num[b] = accepted
        residual = target_probs[b, row]
        if accepted < num_nodes - 1:
            residual = (residual - draft_probs[b, row]).clamp(min=0)
        above = (residual.cumsum(0) > final_coins[b] * residual.sum()) & (residual > 0)
        predicts[last] = int(above.nonzero()[0])
    return predicts, accept_index, accept_token_num, draft_probs


@pytest.mark.skipif(torch.version.hip is None, reason="ROCm Triton port")
def test_target_only_triton_matches_reference():
    """Two 3-node chains over a vocabulary past two 4096-wide blocks. Request 0
    fills every slot and draws its bonus token from the second block; request 1
    rejects its first node and draws from the third, carrying the CDF across the
    block its rejection emptied. Dyadic probabilities keep every fp32 sum exact."""
    bs, num_nodes, vocab = 2, 3, 8200
    target_probs = torch.zeros(bs, num_nodes, vocab)
    target_probs[..., [1, 4097, 8193]] = torch.tensor([0.25, 0.25, 0.5])
    operands = {
        "candidates": torch.tensor([[0, 8193, 4097], [0, 4097, 1]]),
        "uniform_samples": torch.tensor([[0.1, 0.1, 0.0], [0.6, 0.0, 0.0]]),
        "uniform_samples_for_final_sampling": torch.tensor([0.3, 0.5]),
        "target_probs": target_probs,
        "draft_probs": torch.zeros_like(target_probs),
    }
    expected = _reference(*operands.values())
    actual = {name: t.cuda() for name, t in operands.items()}
    actual.update(
        retrive_index=torch.arange(bs * num_nodes, device="cuda").view(bs, num_nodes),
        retrive_next_token=torch.tensor([[1, 2, -1]] * bs, device="cuda"),
        retrive_next_sibling=torch.full((bs, num_nodes), -1, device="cuda"),
        predicts=torch.full((bs * num_nodes,), -1, dtype=torch.int32, device="cuda"),
        accept_index=torch.full((bs, num_nodes), -1, dtype=torch.int32, device="cuda"),
        accept_token_num=torch.zeros(bs, dtype=torch.int32, device="cuda"),
    )
    tree_speculative_sampling_target_only(**actual, deterministic=True)
    for name, want in zip(
        ("predicts", "accept_index", "accept_token_num", "draft_probs"), expected
    ):
        assert torch.equal(actual[name].cpu(), want), name


@pytest.mark.skipif(torch.version.cuda is None, reason="UNO compact path requires CUDA")
@pytest.mark.parametrize(
    "requests, vocab, dtype",
    [
        (1, 248320, torch.float32),
        (16, 248320, torch.float32),
        (68, 248320, torch.float32),
        (16, 32000, torch.float32),
        (16, 151936, torch.bfloat16),
        (16, 100003, torch.bfloat16),  # not a multiple of the 4096-entry block
    ],
)
@pytest.mark.parametrize("case", ["random", "masked", "top_k_1"])
def test_uno_fused_top_p_mass_matches_the_compiled_bound(
    requests, vocab, dtype, case, monkeypatch
):
    """SGLANG_OPT_SPEC_FUSED_TOP_P_MASS: the compiled bound up to fp32 summation order,
    and the same kept supports from the same top-k, including -inf (masked) logits,
    top_k = 1 and bf16 logits."""
    from sglang.kernels.ops.speculative.top_p_mass import top_p_for_top_k_support
    from sglang.srt.speculative import uno_utils
    from sglang.srt.speculative.dflash_utils import _adjust_top_p_for_top_k

    width, max_top_k = 4, 20
    rows = requests * width
    g = torch.Generator(device="cuda").manual_seed(requests * 7 + vocab)
    logits = torch.randn(rows, vocab, generator=g, device="cuda") * 2.5
    peaks = torch.randint(0, vocab, (rows, 8), generator=g, device="cuda")
    logits.scatter_add_(1, peaks, torch.rand(rows, 8, generator=g, device="cuda") * 12)
    if case == "masked":
        # a masked vocabulary tail, and a first request with three allowed tokens
        logits[:, vocab - vocab // 10 :] = float("-inf")
        logits[:width, 3:] = float("-inf")
    logits = logits.to(dtype)
    temperatures = 0.5 + torch.rand(requests, 1, generator=g, device="cuda")
    top_ks = torch.randint(2, max_top_k + 1, (requests,), generator=g, device="cuda")
    if case == "top_k_1":
        top_ks.fill_(1)
    top_ps = 0.6 + 0.4 * torch.rand(requests, generator=g, device="cuda")

    topk_logits, topk_ids = torch.topk(logits, max_top_k, dim=-1)
    expanded_t = temperatures.repeat_interleave(width, dim=0)
    valid = torch.arange(max_top_k, device="cuda")[None, :] < top_ks.repeat_interleave(
        width
    ).view(rows, 1)
    scaled = (topk_logits / expanded_t).masked_fill(~valid, float("-inf"))
    want = _adjust_top_p_for_top_k(
        scaled, logits, top_ps.repeat_interleave(width).view(rows, 1), expanded_t
    )
    got = top_p_for_top_k_support(
        topk_logits, logits, temperatures, top_ks, top_ps, width
    )
    torch.testing.assert_close(got, want, rtol=1e-5, atol=0)

    (ids, base), (fused_ids, fused) = (
        uno_utils._sparse_target_support_from_topk(
            topk_logits=topk_logits,
            topk_ids=topk_ids,
            next_token_logits=logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            batch_size=requests,
            forward_width=width,
            max_top_k=max_top_k,
            adjusted_top_ps=adjusted,
        )
        for adjusted in (None, got)
    )
    assert torch.equal(ids, fused_ids)
    assert torch.equal(base > 0, fused > 0)
    torch.testing.assert_close(fused, base, rtol=1e-5, atol=1e-7)

    # Builder level, switch off vs on. Main's FlashInfer top-k has a known fault
    # (misaligned address) on rows that are not whole 16-byte words, so skip those.
    if vocab * logits.element_size() % 16:
        return
    # one FlashInfer top-k for both arms: its tie order is not deterministic
    real_top_k, top_k_out, calls = uno_utils._flashinfer_top_k, [], []

    def top_k_once(*args, **kwargs):
        if not top_k_out:
            top_k_out.append(real_top_k(*args, **kwargs))
        return top_k_out[0]

    def fused_bound(*args):
        calls.append(args)
        return top_p_for_top_k_support(*args)

    monkeypatch.setattr(uno_utils, "_flashinfer_top_k", top_k_once)
    monkeypatch.setattr(uno_utils, "top_p_for_top_k_support", fused_bound)
    supports = {}
    for fused in (False, True):
        monkeypatch.setattr(uno_utils, "_FUSED_TOP_P_MASS", fused)
        supports[fused] = _build_sparse_target_support_tensors(
            next_token_logits=logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            batch_size=requests,
            forward_width=width,
            max_top_k=max_top_k,
        )
    assert len(calls) == 1
    assert torch.equal(supports[False][0], supports[True][0])
    assert torch.equal(supports[False][1] > 0, supports[True][1] > 0)
    torch.testing.assert_close(
        supports[True][1], supports[False][1], rtol=1e-5, atol=1e-7
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
