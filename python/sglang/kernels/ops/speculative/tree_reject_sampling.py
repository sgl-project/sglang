"""Rejection-sampling verify of an EAGLE draft tree whose children were sampled.

A node's children are draws without replacement from the draft distribution q of
that node, in sibling order (the draft's stochastic beam search). The verify walks
the tree from the root. At a node with target distribution p it tests the children
in order by recursive rejection sampling:

* child i is accepted with probability min(1, p_i(x_i) / q_i(x_i));
* on a reject, p_{i+1} = normalize(relu(p_i - q_i)) and q_{i+1} is q_i without
  x_i, renormalized: q_i = c_i * q off the earlier children, c_i = 1 / (1 - the
  earlier children's q mass).

An accepted child becomes the next node. When every child of a node is rejected,
or the node has none, the request's last token is sampled from that node's current
p_i. The committed tokens are distributed as the target's own sampling.

A chain is the one-child case: the standard speculative rejection sampling.

The levels of a node are kept as two short vectors in registers (Z_i and c_i);
p_i of a token is recomputed from p and q with them, so nothing the kernel writes
is read back.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _level_probs(
    TargetProbs,
    DraftRows,
    p_off,
    q_off,
    offs,
    vocab_size,
    zs,
    cs,
    level,
    load_q,
    MAX_CHILDREN: tl.constexpr,
):
    """(p_level, q) over the tokens ``offs``: p_0 = p, p_{j+1} = relu(p_j - c_j q) / Z_j.
    q is read only with ``load_q`` (level 0 of a node without a draft row needs none)."""
    mask = offs < vocab_size
    p = tl.load(TargetProbs + p_off + offs, mask=mask, other=0.0)
    q = tl.load(DraftRows + q_off + offs, mask=mask & load_q, other=0.0)
    ks = tl.arange(0, MAX_CHILDREN)
    for j in tl.static_range(MAX_CHILDREN):
        cj = tl.sum(tl.where(ks == j, cs, 0.0), axis=0)
        zj = tl.sum(tl.where(ks == j, zs, 0.0), axis=0)
        zj = tl.where(j < level, zj, 1.0)
        p = tl.where(j < level, tl.maximum(p - cj * q, 0.0) / zj, p)
    return p, q


@triton.jit
def tree_rejection_sampling_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    RetriveNextToken,
    RetriveNextSibling,
    NodeRow,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftRows,
    num_spec_tokens,
    num_draft_tokens,
    num_rows,
    vocab_size,
    BLOCK_V: tl.constexpr,
    MAX_CHILDREN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tree_base = pid * num_draft_tokens
    accept_base = pid * num_spec_tokens
    ks = tl.arange(0, MAX_CHILDREN)

    last_accepted = tl.load(RetriveIndex + tree_base)
    tl.store(AcceptIndex + accept_base, last_accepted.to(tl.int32))

    num_accepted = tl.zeros((), dtype=tl.int32)
    cur = tl.zeros((), dtype=tl.int64)
    # The node the last token is sampled at, and how many of its children were rejected.
    zs = tl.full([MAX_CHILDREN], 1.0, tl.float32)
    cs = tl.full([MAX_CHILDREN], 1.0, tl.float32)
    level = tl.zeros((), dtype=tl.int32)
    step = 1
    walking = 1
    while (step < num_spec_tokens) and (walking == 1):
        row = tl.load(NodeRow + tree_base + cur).to(tl.int64)
        child = tl.load(RetriveNextToken + tree_base + cur)
        # a node without a draft row was not expanded: it has no children
        child = tl.where(row >= 0, child, -1)
        p_off = (tree_base + cur) * vocab_size
        q_off = (pid * num_rows + tl.maximum(row, 0)) * vocab_size
        zs = tl.full([MAX_CHILDREN], 1.0, tl.float32)
        cs = tl.full([MAX_CHILDREN], 1.0, tl.float32)
        level = tl.zeros((), dtype=tl.int32)
        removed = tl.zeros((), dtype=tl.float32)
        accepted = 0
        while (child != -1) and (accepted == 0) and (level < MAX_CHILDREN):
            token = tl.load(Candidates + tree_base + child)
            pv = tl.load(TargetProbs + p_off + token)
            qv = tl.load(DraftRows + q_off + token)
            c = 1.0 / tl.maximum(1.0 - removed, 1e-20)
            for j in tl.static_range(MAX_CHILDREN):
                cj = tl.sum(tl.where(ks == j, cs, 0.0), axis=0)
                zj = tl.sum(tl.where(ks == j, zs, 0.0), axis=0)
                zj = tl.where(j < level, zj, 1.0)
                pv = tl.where(j < level, tl.maximum(pv - cj * qv, 0.0) / zj, pv)
            coin = tl.load(UniformSamples + tree_base + child)
            if coin * c * qv < pv:
                draft_index = tl.load(RetriveIndex + tree_base + child)
                tl.store(Predicts + last_accepted, token.to(tl.int32))
                num_accepted += 1
                tl.store(
                    AcceptIndex + accept_base + num_accepted,
                    draft_index.to(tl.int32),
                )
                last_accepted = draft_index
                cur = child
                accepted = 1
            else:
                child = tl.load(RetriveNextSibling + tree_base + child)
                # Z of this level; the last level's only scales the final sample
                z = tl.full((), 1.0, tl.float32)
                if child != -1:
                    z = tl.zeros((), dtype=tl.float32)
                    for v_start in range(0, vocab_size, BLOCK_V):
                        offs = v_start + tl.arange(0, BLOCK_V)
                        p_now, q_tok = _level_probs(
                            TargetProbs,
                            DraftRows,
                            p_off,
                            q_off,
                            offs,
                            vocab_size,
                            zs,
                            cs,
                            level,
                            True,
                            MAX_CHILDREN,
                        )
                        z += tl.sum(tl.maximum(p_now - c * q_tok, 0.0), axis=0)
                    z = tl.maximum(z, 1e-30)
                zs = tl.where(ks == level, z, zs)
                cs = tl.where(ks == level, c, cs)
                removed += qv
                level += 1
        if accepted == 0:
            walking = 0
        step += 1
    tl.store(AcceptTokenNum + pid, num_accepted)

    # The walk ended on an accepted node at the last slot: sample its own p.
    level = tl.where(walking == 1, 0, level)
    row = tl.load(NodeRow + tree_base + cur).to(tl.int64)
    p_off = (tree_base + cur) * vocab_size
    q_off = (pid * num_rows + tl.maximum(row, 0)) * vocab_size

    # CDF inversion, as tree_speculative_sampling_target_only samples its residual.
    norm = tl.zeros((), dtype=tl.float32)
    for v_start in range(0, vocab_size, BLOCK_V):
        offs = v_start + tl.arange(0, BLOCK_V)
        val, _ = _level_probs(
            TargetProbs,
            DraftRows,
            p_off,
            q_off,
            offs,
            vocab_size,
            zs,
            cs,
            level,
            level > 0,
            MAX_CHILDREN,
        )
        norm += tl.sum(val, axis=0)
    u = tl.load(UniformSamplesFinal + pid) * norm

    sampled_id = vocab_size + tl.zeros((), dtype=tl.int32)
    last_valid_id = tl.full((), -1, dtype=tl.int32)
    aggregate = tl.zeros((), dtype=tl.float32)
    stop = 0
    for v_start in range(0, vocab_size, BLOCK_V):
        if stop == 0:
            offs = v_start + tl.arange(0, BLOCK_V)
            val, _ = _level_probs(
                TargetProbs,
                DraftRows,
                p_off,
                q_off,
                offs,
                vocab_size,
                zs,
                cs,
                level,
                level > 0,
                MAX_CHILDREN,
            )
            valid = val > 0.0
            chunk_sum = tl.sum(val, axis=0)
            if aggregate + chunk_sum > u:
                above = ((aggregate + tl.cumsum(val, axis=0)) > u) & valid
                if tl.max(above.to(tl.int32), axis=0) > 0:
                    sampled_id = v_start + tl.argmax(above.to(tl.int32), axis=0)
            last_valid_id = tl.maximum(
                last_valid_id, tl.max(tl.where(valid, offs, -1), axis=0)
            )
            aggregate += chunk_sum
            if aggregate > u:
                stop = 1
    if sampled_id == vocab_size:
        sampled_id = tl.where(last_valid_id == -1, vocab_size - 1, last_valid_id)
    tl.store(Predicts + last_accepted, sampled_id)


def _check_operand(name, tensor, shape, dtype, device):
    if tuple(tensor.shape) != shape or tensor.dtype != dtype:
        raise ValueError(
            f"{name}: expected shape {shape} and dtype {dtype}, got "
            f"{tuple(tensor.shape)} and {tensor.dtype}"
        )
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")


def tree_rejection_sampling(
    predicts: torch.Tensor,  # mutable
    accept_index: torch.Tensor,  # mutable
    accept_token_num: torch.Tensor,  # mutable
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    node_row: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_rows: torch.Tensor,
    max_children: int,
) -> None:
    """The operands of ``tree_speculative_sampling_target_only``, with the draft's
    distributions: ``draft_rows`` [bs, rows, vocab] holds one per forwarded draft
    row and ``node_row`` [bs, num_draft_tokens] the row a node's children were
    drawn from (-1: the node was not expanded). ``max_children`` bounds a node's
    children (the draft's topk). One program per request; nothing is allocated."""
    bs, num_draft_tokens = candidates.shape
    num_spec_tokens = accept_index.shape[-1]
    vocab_size = target_probs.shape[-1]
    num_rows = draft_rows.shape[1]
    tree = (bs, num_draft_tokens)
    for name, tensor, shape, dtype in (
        ("candidates", candidates, tree, torch.int64),
        ("retrive_index", retrive_index, tree, torch.int64),
        ("retrive_next_token", retrive_next_token, tree, torch.int64),
        ("retrive_next_sibling", retrive_next_sibling, tree, torch.int64),
        ("node_row", node_row, tree, torch.int32),
        ("accept_index", accept_index, (bs, num_spec_tokens), torch.int32),
        ("accept_token_num", accept_token_num, (bs,), torch.int32),
        ("predicts", predicts, (bs * num_draft_tokens,), torch.int32),
        ("uniform_samples", uniform_samples, tree, torch.float32),
        (
            "uniform_samples_for_final_sampling",
            uniform_samples_for_final_sampling,
            (bs,),
            torch.float32,
        ),
        ("target_probs", target_probs, (*tree, vocab_size), torch.float32),
        ("draft_rows", draft_rows, (bs, num_rows, vocab_size), torch.float32),
    ):
        _check_operand(name, tensor, shape, dtype, candidates.device)
    if num_draft_tokens <= 0 or num_spec_tokens <= 0 or vocab_size <= 0:
        raise ValueError("draft, speculative and vocab sizes must be positive")
    if bs == 0:
        return
    tree_rejection_sampling_kernel[(bs,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        node_row,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_rows,
        num_spec_tokens,
        num_draft_tokens,
        num_rows,
        vocab_size,
        BLOCK_V=4096,
        MAX_CHILDREN=max(triton.next_power_of_2(int(max_children)), 2),
        num_warps=4,
    )
