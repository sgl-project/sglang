import pytest
import torch

from sglang.kernels.ops.speculative.reject_sampling import (
    chain_speculative_sampling_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# With this vocabulary the per-request offsets of a contiguous [bs, slots, VOCAB]
# tensor reach 2**31 at the smallest batch sizes.
VOCAB = 262_144
_GiB = 1 << 30


def _require_free_gpu_memory(gib):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    # Release memory cached by an earlier test so that mem_get_info counts it.
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < gib * _GiB:
        pytest.skip(f"needs about {gib} GiB of free GPU memory")


def _one_hot_probs(tokens, rows):
    """Probabilities of shape [bs, rows, VOCAB] with all mass on tokens[i] in every row."""
    bs = tokens.numel()
    probs = torch.zeros(bs, rows, VOCAB, device=tokens.device)
    probs[torch.arange(bs, device=tokens.device), :, tokens] = 1.0
    return probs


def _run(target, draft, candidates):
    bs, slots = candidates.shape
    dev = candidates.device
    retrive_index = torch.arange(bs * slots, device=dev).view(bs, slots)
    predicts = torch.full((bs * slots,), -1, dtype=torch.int32, device=dev)
    accept_index = torch.full((bs, slots), -1, dtype=torch.int32, device=dev)
    accept_num = torch.zeros(bs, dtype=torch.int32, device=dev)
    chain_speculative_sampling_triton(
        predicts,
        accept_index,
        accept_num,
        candidates,
        retrive_index,
        None,
        None,
        torch.rand(bs, slots, device=dev),
        torch.rand(bs, device=dev),
        target,
        draft,
        1.0,
        1.0,
        True,
    )
    torch.cuda.synchronize()
    return predicts, accept_index, accept_num, retrive_index


def test_target_offset_past_int32():
    # (bs - 1) * slots * VOCAB = 2**31: the last request's target rows start past
    # int32. target_probs is 8 GiB in fp32; draft_probs is a stride-0 view.
    _require_free_gpu_memory(9)
    bs, slots = 2049, 4
    tokens = torch.arange(bs, device="cuda") * 37 % (VOCAB - 1) + 1
    target = _one_hot_probs(tokens, slots)
    draft = torch.zeros(1, slots - 1, VOCAB, device="cuda").expand(bs, -1, -1)
    # Every candidate is token 0, which has target probability 0, so each request
    # rejects its first draft and samples from the residual, which is the target.
    candidates = torch.zeros(bs, slots, dtype=torch.int64, device="cuda")
    predicts, _, accept_num, retrive_index = _run(target, draft, candidates)
    assert (accept_num == 0).all()
    assert torch.equal(predicts[retrive_index[:, 0]].long(), tokens)


def test_target_and_draft_offsets_past_int32():
    # (bs - 1) * slots * VOCAB = 1.5 * 2**31 on the target side and
    # (bs - 1) * (slots - 1) * VOCAB = 2**31 on the draft side. 12 + 8 GiB in fp32.
    _require_free_gpu_memory(21)
    bs, slots = 4097, 3
    tokens = torch.arange(bs, device="cuda") * 37 % (VOCAB - 1) + 1
    target = _one_hot_probs(tokens, slots)
    draft = _one_hot_probs(tokens, slots - 1)
    # q == p, so every draft is accepted and the bonus token comes from the last
    # target row.
    candidates = tokens[:, None].expand(bs, slots).contiguous()
    predicts, accept_index, accept_num, _ = _run(target, draft, candidates)
    assert (accept_num == slots - 1).all()
    assert torch.equal(predicts[accept_index[:, slots - 1].long()].long(), tokens)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
