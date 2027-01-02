"""Vocabulary projection for batched SDAR LowConfidence on a single CUDA rank."""

import torch

BLOCK_SIZE = 64


def valid(ids, prompt, mask_id):
    mask = ids.view(-1, BLOCK_SIZE) == mask_id
    return mask if prompt is None else mask & ~prompt


def project(hidden, weight, mask, k):
    # Capacity is a CPU upper bound. Exclude literal prompt masks before packing.
    idx = torch.nonzero_static(mask.flatten(), size=k, fill_value=-1).flatten()
    packed = hidden.index_select(0, idx.clamp_min(0))
    return idx, torch.mm(packed, weight.T).float()


def propose(logits):
    labels = logits.argmax(dim=-1)
    probs = logits.softmax(dim=-1)
    return labels, probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def scatter(idx, x, c, n):
    # Padding writes to private scratch positions outside the live block.
    dst = torch.where(
        idx >= 0, idx, torch.arange(n, n + idx.numel(), device=idx.device)
    )
    size = n + idx.numel()
    labels = x.new_zeros(size).scatter_(0, dst, x)
    conf = c.new_full((size,), -float("inf")).scatter_(0, dst, c)
    return labels[:n].view(-1, BLOCK_SIZE), conf[:n].view(-1, BLOCK_SIZE)


def choose(mask, _labels, confidence, threshold):
    # scatter already initialized all ineligible positions to negative infinity.
    accepted = confidence > threshold
    best = confidence.argmax(dim=1, keepdim=True)
    fallback = torch.arange(BLOCK_SIZE, device=confidence.device) == best
    return torch.where(accepted.any(dim=1, keepdim=True), accepted, fallback) & mask


def apply(ids, mask, x, c, threshold):
    rows = ids.view_as(mask)
    rows.copy_(torch.where(choose(mask, x, c, threshold), x, rows))
    # Only a forward that started with no masks can commit the block's KV.
    return ~mask.any(dim=1)


def compact(ids, hidden, weight, k, prompt, *, mask_id, threshold):
    mask = valid(ids, prompt, mask_id)
    if k == 0:
        return ~mask.any(dim=1)
    idx, logits = project(hidden, weight, mask, k)
    labels, confidence = propose(logits)
    x, c = scatter(idx, labels, confidence, ids.numel())
    return apply(ids, mask, x, c, threshold)


def enabled(config):
    return (
        config is not None
        and config.algorithm_config.get("sdar_compact") is True
        and config.algorithm == "LowConfidence"
        and config.first_done_first_out_mode
        and config.block_size == BLOCK_SIZE
        and config.mask_id == 151669
        and config.algorithm_config.get("threshold", 0.95) == 0.95
    )


def supports_head(model):
    from sglang.srt.models.sdar import SDARForCausalLM

    if type(model) is not SDARForCausalLM or model.quant_config is not None:
        return False
    head = model.logits_processor
    weight = model.lm_head.weight
    return (
        weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.shape == (151936, 2048)
        and head.vocab_size == weight.shape[0]
        and head.valid_vocab_size in (None, head.vocab_size)
        and head.return_full_logits
        and not head.use_fp32_lm_head
        and not head.use_fp32_lm_head_output
        and not head.do_tensor_parallel_all_gather
        and not head.final_logit_softcapping
        and head.logit_scale in (None, 1.0)
    )
