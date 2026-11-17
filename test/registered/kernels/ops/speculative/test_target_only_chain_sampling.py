"""Target-only chain verify (``chain_speculative_sampling_target_only_triton``).

The reference below is a line-by-line PyTorch/NumPy transcription of the CUDA
``TreeSpeculativeSamplingTargetOnly`` kernel (including its draft_probs mutation
and relu(p - q) residual), so the Triton kernel is checked against the CUDA
semantics on any device. The acceptance walk is compared exactly in float32; the
final token is compared by CDF interval, because the two kernels reduce the
vocabulary in a different order.
"""

import itertools
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

if torch.cuda.is_available():
    DEVICE = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    DEVICE = None
needs_triton = pytest.mark.skipif(
    DEVICE is None, reason="needs a GPU or TRITON_INTERPRET=1"
)
needs_gpu = pytest.mark.skipif(DEVICE != "cuda", reason="needs a GPU")


def _chain_tree(batch, slots):
    """The retrive_* tensors build_tree_kernel_efficient makes for a topk=1 chain."""
    index = torch.arange(batch * slots).view(batch, slots)
    next_token = torch.arange(1, slots + 1).repeat(batch, 1)
    next_token[:, -1] = -1
    next_sibling = torch.full((batch, slots), -1)
    return index, next_token, next_sibling


def _reference(
    candidates,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,
    coins,
    final_coins,
    target,
    threshold_single=1.0,
    threshold_acc=1.0,
    num_spec_tokens=None,
):
    """TreeSpeculativeSamplingTargetOnly, one row at a time, in float32."""
    batch, slots = candidates.shape
    num_spec_tokens = num_spec_tokens or slots
    vocab = target.shape[-1]
    target = target.float().numpy()
    draft = np.zeros_like(target)
    coins = coins.float().numpy()
    final_coins = final_coins.float().numpy()
    candidates, retrive_index = candidates.numpy(), retrive_index.numpy()
    next_token, next_sibling = retrive_next_token.numpy(), retrive_next_sibling.numpy()
    t_single = np.float32(threshold_single)
    t_acc = np.float32(max(threshold_acc, 1e-9))

    predicts = np.full(batch * slots, -1, dtype=np.int64)
    accept_index = np.full((batch, num_spec_tokens), -1, dtype=np.int64)
    accept_num = np.zeros(batch, dtype=np.int64)
    rows = np.zeros(batch, dtype=np.int64)
    residuals = np.zeros((batch, vocab), dtype=np.float64)
    for b in range(batch):
        prob_acc = np.float32(0.0)
        row = 0
        coin = coins[b, 0]
        last = retrive_index[b, 0]
        accept_index[b, 0] = last
        num = 0
        cur = 0
        for _ in range(1, num_spec_tokens):
            cur = next_token[b, cur]
            while cur != -1:
                token = candidates[b, cur]
                p = target[b, row, token]
                prob_acc = np.float32(prob_acc + p)
                if p > 0 and (coin < prob_acc / t_acc or p >= t_single):
                    prob_acc = np.float32(0.0)
                    row = cur
                    coin = coins[b, cur]
                    predicts[last] = token
                    num += 1
                    accept_index[b, num] = retrive_index[b, cur]
                    last = retrive_index[b, cur]
                    break
                draft[b, row, token] = target[b, row, token]
                cur = next_sibling[b, cur]
            if cur == -1:
                break
        accept_num[b] = num
        rows[b] = row
        q = target[b, row].astype(np.float64)
        if num != num_spec_tokens - 1:
            q = np.maximum(q - draft[b, row], 0.0)
        residuals[b] = q
        cdf = np.cumsum(q)
        hits = np.nonzero((cdf > final_coins[b] * cdf[-1]) & (q > 0))[0]
        valid = np.nonzero(q > 0)[0]
        if len(hits):
            final = hits[0]
        else:
            final = valid[-1] if len(valid) else vocab - 1
        predicts[last] = final
    return dict(
        predicts=torch.from_numpy(predicts),
        accept_index=torch.from_numpy(accept_index),
        accept_num=torch.from_numpy(accept_num),
        rows=torch.from_numpy(rows),
        residuals=torch.from_numpy(residuals),
    )


def _kernel(
    candidates,
    coins,
    final_coins,
    target,
    threshold_single=1.0,
    threshold_acc=1.0,
    draft_probs=None,
):
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_target_only_triton,
    )

    batch, slots = candidates.shape
    index, next_token, next_sibling = (
        t.to(target.device) for t in _chain_tree(batch, slots)
    )
    predicts = torch.full((batch * slots,), -1, dtype=torch.int32, device=target.device)
    accept_index = torch.full(
        (batch, slots), -1, dtype=torch.int32, device=target.device
    )
    accept_num = torch.empty(batch, dtype=torch.int32, device=target.device)
    chain_speculative_sampling_target_only_triton(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=candidates,
        retrive_index=index,
        retrive_next_token=next_token,
        retrive_next_sibling=next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=target,
        draft_probs=draft_probs,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        deterministic=True,
    )
    if target.is_cuda:
        torch.cuda.synchronize()
    return predicts.cpu().long(), accept_index.cpu().long(), accept_num.cpu().long()


def _inputs(batch, slots, vocab, seed, *, zero_frac=0.0):
    g = torch.Generator().manual_seed(seed)
    target = torch.rand((batch, slots, vocab), generator=g) ** 4
    if zero_frac:
        target[torch.rand(target.shape, generator=g) < zero_frac] = 0
        target[..., 0] += 1e-3
    target /= target.sum(-1, keepdim=True)
    # Half the drafts are the target argmax (likely accepted), half are random.
    candidates = torch.randint(0, vocab, (batch, slots), generator=g)
    argmax = target.argmax(-1)
    use_argmax = torch.rand((batch, slots), generator=g) < 0.5
    candidates[:, 1:] = torch.where(
        use_argmax[:, 1:], argmax[:, :-1], candidates[:, 1:]
    )
    coins = torch.rand((batch, slots), generator=g)
    final_coins = torch.rand((batch,), generator=g)
    return candidates, coins, final_coins, target


def _check_against_reference(inputs, got, ref, threshold_single=1.0, threshold_acc=1.0):
    candidates, coins, final_coins, target = inputs
    predicts, accept_index, accept_num = got
    batch, slots = candidates.shape
    assert torch.equal(accept_num, ref["accept_num"])
    assert torch.equal(accept_index, ref["accept_index"])
    index = torch.arange(batch * slots).view(batch, slots)
    for b in range(batch):
        n = int(ref["accept_num"][b])
        # Accepted drafts are written exactly.
        assert torch.equal(predicts[index[b, :n]], ref["predicts"][index[b, :n]])
        final = int(predicts[index[b, n]])
        weights = ref["residuals"][b]
        assert weights[final] > 0, f"row {b}: sampled a zero-probability token"
        cdf = weights.cumsum(0) / weights.sum()
        upper = cdf[final].item()
        lower = cdf[final - 1].item() if final > 0 else 0.0
        u = float(final_coins[b])
        assert lower - 1e-6 <= u <= upper + 1e-6, (b, final, lower, u, upper)


def test_reference_hand_case():
    # Row 0: draft 2 has p=0.5, coin 0.3 accepts it. Row 1: draft 1 has p=0.1,
    # coin 0.6 rejects it, so the residual is row 1 with token 1 removed.
    target = torch.tensor(
        [[[0.2, 0.3, 0.5, 0.0], [0.4, 0.1, 0.0, 0.5], [0.25, 0.25, 0.25, 0.25]]]
    )
    candidates = torch.tensor([[7, 2, 1]])
    coins = torch.tensor([[0.3, 0.6, 0.0]])
    final_coins = torch.tensor([0.5])
    ref = _reference(candidates, *_chain_tree(1, 3), coins, final_coins, target)
    assert ref["accept_num"].tolist() == [1]
    assert ref["accept_index"].tolist() == [[0, 1, -1]]
    torch.testing.assert_close(
        ref["residuals"][0], torch.tensor([0.4, 0.0, 0.0, 0.5], dtype=torch.float64)
    )
    # 0.5 * 0.9 = 0.45 > 0.4, so token 3.
    assert ref["predicts"][:2].tolist() == [2, 3]


def test_reference_is_lossless_for_a_greedy_chain_draft():
    """Target-only verify of a deterministic draft must emit the target
    distribution, with acceptance probability p(draft)."""
    rng = np.random.default_rng(0)
    batch, slots = 20000, 3
    first = torch.tensor([0.1, 0.5, 0.15, 0.25])
    target = first.expand(batch, slots, 4).clone()
    candidates = torch.full((batch, slots), 1)
    coins = torch.from_numpy(rng.random((batch, slots), dtype=np.float32))
    final_coins = torch.from_numpy(rng.random(batch, dtype=np.float32))
    ref = _reference(candidates, *_chain_tree(batch, slots), coins, final_coins, target)
    first_token = ref["predicts"].view(batch, slots)[:, 0]
    observed = torch.bincount(first_token, minlength=4).double() / batch
    assert (observed - first.double()).abs().max() < 0.012
    assert abs((ref["accept_num"] >= 1).double().mean() - 0.5) < 0.012


@needs_triton
@pytest.mark.parametrize(
    "slots,vocab",
    [(1, 5), (2, 7), (4, 17), (4, 4099), (6, 4096), (4, 12288)],
)
@pytest.mark.parametrize("zero_frac", [0.0, 0.5])
def test_kernel_matches_cuda_reference(slots, vocab, zero_frac):
    batch = 9
    inputs = _inputs(batch, slots, vocab, seed=slots * 31 + vocab, zero_frac=zero_frac)
    candidates, coins, final_coins, target = inputs
    ref = _reference(candidates, *_chain_tree(batch, slots), coins, final_coins, target)
    # Non-contiguous probability, candidate and coin tensors must honor strides.
    strided = [
        torch.stack([x, x], dim=-1).to(DEVICE)[..., 0]
        for x in (candidates, coins, target)
    ]
    got = _kernel(strided[0], strided[1], final_coins.to(DEVICE), strided[2])
    _check_against_reference(inputs, got, ref)


@needs_triton
@pytest.mark.parametrize(
    "threshold_single,threshold_acc", [(0.3, 1.0), (1.0, 0.4), (0.0, 0.0)]
)
def test_kernel_honors_accept_thresholds(threshold_single, threshold_acc):
    batch, slots, vocab = 16, 4, 33
    inputs = _inputs(batch, slots, vocab, seed=7)
    candidates, coins, final_coins, target = inputs
    ref = _reference(
        candidates,
        *_chain_tree(batch, slots),
        coins,
        final_coins,
        target,
        threshold_single,
        threshold_acc,
    )
    got = _kernel(
        *(x.to(DEVICE) for x in inputs),
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
    )
    _check_against_reference(inputs, got, ref)


@needs_triton
def test_kernel_accept_boundary_and_zero_mass():
    # coin == p rejects (strict <); a zero-probability draft is never accepted, even
    # with coin 0; a rejected token is removed from the residual.
    p = torch.tensor(0.375)
    target = torch.tensor([[[0.625, 0.375, 0.0]] * 3]).repeat(4, 1, 1)
    candidates = torch.tensor([[0, 1, 1], [0, 1, 1], [0, 2, 1], [0, 1, 1]])
    coins = torch.zeros(4, 3)
    coins[0, 0] = torch.nextafter(p, torch.tensor(0.0))
    coins[1, 0] = p
    coins[3, :] = 0.0
    final_coins = torch.tensor([0.99, 0.99, 0.99, 0.99])
    got = _kernel(*(x.to(DEVICE) for x in (candidates, coins, final_coins, target)))
    predicts, _, accept_num = got
    assert accept_num.tolist() == [2, 0, 0, 2]
    # Rejected token 1 at row 0 leaves [0.625, 0, 0] -> token 0.
    assert int(predicts[3]) == 0
    # Rejected zero-mass token 2 leaves the full row -> 0.99 lands on token 1.
    assert int(predicts[6]) == 1


@needs_triton
def test_draft_probs_are_ignored():
    inputs = _inputs(5, 4, 129, seed=3)
    a = _kernel(*(x.to(DEVICE) for x in inputs))
    garbage = torch.full_like(inputs[3], float("nan")).to(DEVICE)
    b = _kernel(*(x.to(DEVICE) for x in inputs), draft_probs=garbage)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


@needs_gpu
@pytest.mark.parametrize("batch", [1, 7, 64])
@pytest.mark.parametrize("vocab", [8192, 262144])
def test_split_path_matches_stock_bitwise(batch, vocab, monkeypatch):
    from sglang.kernels.ops.speculative import reject_sampling

    inputs = [x.to(DEVICE) for x in _inputs(batch, 4, vocab, seed=batch + vocab)]
    original = reject_sampling._should_split_final_sampling
    monkeypatch.setattr(
        reject_sampling, "_should_split_final_sampling", lambda *a: False
    )
    stock = _kernel(*inputs)
    monkeypatch.setattr(reject_sampling, "_should_split_final_sampling", original)
    split = _kernel(*inputs)
    for a, b in zip(stock, split):
        assert torch.equal(a, b)


@needs_gpu
@pytest.mark.parametrize("steps", [2, 5])
def test_kernel_output_distribution_is_the_target(steps):
    """Context-dependent target, greedy draft from a different model: the
    committed tokens, completed from the target, must follow the target joint."""
    torch.manual_seed(456)
    batch = 65536
    target_initial = torch.tensor([0.4, 0.6], device=DEVICE)
    target_transition = torch.tensor([[0.25, 0.75], [0.65, 0.35]], device=DEVICE)
    draft_initial_argmax = 0
    draft_transition_argmax = torch.tensor([1, 0], device=DEVICE)
    tokens = [torch.full((batch,), draft_initial_argmax, device=DEVICE)]
    for _ in range(1, steps):
        tokens.append(draft_transition_argmax[tokens[-1]])
    candidates = torch.stack([torch.zeros_like(tokens[0]), *tokens], dim=1)
    target = torch.stack(
        [target_initial.expand(batch, -1)]
        + [target_transition[token] for token in tokens],
        dim=1,
    ).contiguous()
    coins = torch.rand(batch, steps + 1, device=DEVICE)
    final_coins = torch.rand(batch, device=DEVICE)
    predicts, _, accept_num = _kernel(candidates, coins, final_coins, target)
    output = predicts.view(batch, steps + 1).to(DEVICE)
    lengths = accept_num.to(DEVICE)
    for step in range(1, steps + 1):
        completion = torch.multinomial(
            target_transition[output[:, step - 1]], 1
        ).squeeze(1)
        output[:, step] = torch.where(step <= lengths, output[:, step], completion)
    for sequence in itertools.product(range(2), repeat=steps + 1):
        observed = (output == torch.tensor(sequence, device=DEVICE)).all(-1)
        expected = target_initial[sequence[0]]
        for previous, token in zip(sequence, sequence[1:]):
            expected = expected * target_transition[previous, token]
        assert abs(observed.float().mean().item() - expected.item()) < 0.008


def _expected_sampling_distribution(logits, temperature, top_k, top_p):
    """softmax(logits / T), top-p on it, then top-k on the result, both
    renormalized: the order eagle_sample's _apply_joint_top_k_top_p uses."""
    probs = torch.softmax(logits.double() / temperature, -1)
    if top_p < 1.0:
        sorted_probs, order = probs.sort(descending=True)
        keep = sorted_probs.cumsum(-1) - sorted_probs < top_p
        probs = torch.zeros_like(probs).scatter(-1, order, sorted_probs * keep)
        probs /= probs.sum()
    if 0 < top_k < probs.numel():
        threshold = probs.topk(top_k).values[-1]
        probs = torch.where(probs >= threshold, probs, 0.0)
        probs /= probs.sum()
    return probs


@needs_gpu
@pytest.mark.parametrize(
    "temperature,top_k,top_p",
    [(1.0, 64, 0.95), (0.7, -1, 1.0), (1.0, -1, 1.0)],
)
def test_verify_pipeline_samples_the_target_distribution(temperature, top_k, top_p):
    """The verify pipeline on HIP (temperature softmax, platform top-p / top-k
    renorm, target-only chain sampler) with a greedy draft must commit tokens from
    the target sampling distribution. The first committed token is accepted with
    p(draft) or resampled from p without the draft, so its marginal is p."""
    _check_verify_pipeline(
        temperature, top_k, top_p, batch=200000, vocab=2048, tol=0.004
    )


def _check_verify_pipeline(temperature, top_k, top_p, *, batch, vocab, tol):
    from sglang.kernels.ops.sampling import renorm
    from sglang.kernels.ops.sampling import softmax as sampling_softmax
    from sglang.srt.speculative.eagle_utils import _apply_joint_top_k_top_p

    torch.manual_seed(0)
    slots = 4
    row_logits = torch.randn(vocab, device=DEVICE) * 3
    logits = row_logits.expand(batch * slots, vocab).contiguous()
    temperatures = torch.full((batch, 1), temperature, device=DEVICE)
    sampling_info = SimpleNamespace(
        facts=SimpleNamespace(need_top_p=top_p < 1.0, need_top_k=top_k > 0),
        top_ps=torch.full((batch,), top_p, device=DEVICE),
        top_ks=torch.full((batch,), top_k, dtype=torch.int32, device=DEVICE),
    )
    probs = sampling_softmax(logits, temperatures=temperatures, rows_per_request=slots)
    probs = _apply_joint_top_k_top_p(
        probs,
        sampling_info,
        slots,
        renorm.top_k_renorm_prob,
        renorm.top_p_renorm_prob,
    ).view(batch, slots, vocab)
    expected = _expected_sampling_distribution(row_logits, temperature, top_k, top_p)
    # Greedy draft: the target argmax, as a well-trained MTP head would propose.
    candidates = torch.full(
        (batch, slots), int(row_logits.argmax()), dtype=torch.long, device=DEVICE
    )
    coins = torch.rand(batch, slots, device=DEVICE)
    final_coins = torch.rand(batch, device=DEVICE)
    predicts, _, accept_num = _kernel(candidates, coins, final_coins, probs)
    first = predicts.view(batch, slots)[:, 0]
    observed = torch.bincount(first, minlength=vocab).double() / batch
    assert observed[expected.cpu() == 0].sum() == 0, "sampled outside the support"
    assert (observed - expected.cpu()).abs().max() < tol
    p_draft = expected[int(row_logits.argmax())].item()
    assert abs((accept_num >= 1).double().mean().item() - p_draft) < 1.25 * tol


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.cuda is not None),
    reason="compares against the CUDA kernel",
)
def test_matches_cuda_target_only_kernel():
    from sglang.kernels.ops.speculative.sampling import (
        tree_speculative_sampling_target_only,
    )

    batch, slots, vocab = 32, 4, 4099
    inputs = [x.to(DEVICE) for x in _inputs(batch, slots, vocab, seed=11)]
    candidates, coins, final_coins, target = inputs
    index, next_token, next_sibling = (t.to(DEVICE) for t in _chain_tree(batch, slots))
    predicts = torch.full((batch * slots,), -1, dtype=torch.int32, device=DEVICE)
    accept_index = torch.full((batch, slots), -1, dtype=torch.int32, device=DEVICE)
    accept_num = torch.empty(batch, dtype=torch.int32, device=DEVICE)
    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=candidates,
        retrive_index=index,
        retrive_next_token=next_token,
        retrive_next_sibling=next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=target,
        draft_probs=torch.zeros_like(target),
    )
    got = _kernel(*inputs)
    assert torch.equal(got[2], accept_num.cpu().long())
    assert torch.equal(got[1], accept_index.cpu().long())
    assert torch.equal(got[0], predicts.cpu().long())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
