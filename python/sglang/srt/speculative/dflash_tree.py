"""Calibrated DFlash-2 Tree-16 and Bellman/Viterbi reference builders and helpers."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode

TREE_MAX_W = 16
TREE_MAX_ROWS = 15
UNUSED_PARENT = -2


class DFlashTreePlan(msgspec.Struct, frozen=True):
    token_ids: list[int]
    parent: list[int]
    depth: list[int]
    attn_mask: list[int]
    node_prob: list[float]
    cand_idx: list[int]
    count: int


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _row_alpha_scale(
    row_alpha: Optional[Sequence[float]],
    row: int,
    logz_power: float,
) -> float:
    lp = _clamp(float(logz_power), 0.0, 2.0)
    if row_alpha is None or lp <= 0.0:
        return 1.0
    alpha = _clamp(float(row_alpha[row]), 1e-4, 1.0)
    if lp == 1.0:
        return alpha
    if lp == 0.5:
        return math.sqrt(alpha)
    return alpha**lp


def _softmax_row_ref(
    raw_scores: Sequence[float],
    cand_ids: Sequence[int],
    cand_scores: Sequence[float],
    row_cnt: int,
    vocab_size: int,
    inv_tau: float,
) -> tuple[list[float], list[bool]]:
    top_k = len(cand_ids)
    real = [False] * top_k
    probs = [0.0] * top_k
    mx = -math.inf
    valid_n = 0
    for c in range(top_k):
        cid = int(cand_ids[c])
        rs = float(raw_scores[c])
        cs = float(cand_scores[c])
        ok = (
            c < row_cnt
            and 0 <= cid < vocab_size
            and not math.isnan(cs)
            and math.isfinite(rs)
        )
        real[c] = ok
        if ok:
            z = rs * inv_tau
            if valid_n == 0 or z > mx:
                mx = z
            valid_n += 1
    if valid_n == 0:
        return probs, real
    total = 0.0
    for c in range(top_k):
        if real[c]:
            e = math.exp(float(raw_scores[c]) * inv_tau - mx)
            probs[c] = e
            total += e
    inv_sum = (1.0 / total) if total > 0.0 else 0.0
    for c in range(top_k):
        probs[c] *= inv_sum
    return probs, real


def build_tree_from_scores_ref(
    *,
    cand_ids: Sequence[Sequence[int]],
    cand_scores: Sequence[Sequence[float]],
    scores: Sequence[Sequence[Sequence[float]]],
    anchor_id: int,
    vocab_size: int,
    tau: float = 1.5,
    gamma: float = 1.0,
    row_alpha: Optional[Sequence[float]] = None,
    cand_cnt: Optional[Sequence[int]] = None,
    tau_ramp: float = 0.0,
    logz_power: float = 0.0,
    max_w: Optional[int] = None,
) -> DFlashTreePlan:
    """Reference best-first draft tree expansion maximizing sum_{v!=0} P(v).

    Tie-break: higher score, smaller parent index u, smaller token ID, smaller c.
    Unused slots carry parent == UNUSED_PARENT (-2) so verifiers never match them.
    """
    num_rows = len(cand_ids)
    top_k = len(cand_ids[0])
    width = (num_rows + 1) if max_w is None else int(max_w)
    if not (2 <= width <= TREE_MAX_W):
        raise ValueError(f"max_w must be in [2, {TREE_MAX_W}], got {width}.")
    if num_rows < 1 or num_rows > TREE_MAX_ROWS:
        raise ValueError(f"num_rows must be in [1, {TREE_MAX_ROWS}], got {num_rows}.")

    base_tau = _clamp(float(tau), 0.1, 10.0)
    tr_clamped = _clamp(float(tau_ramp), 0.0, 1.0)
    g_clamped = _clamp(float(gamma), 0.1, 1.0)
    safe_anchor = int(anchor_id) if (0 <= int(anchor_id) < vocab_size) else 0

    real: list[list[bool]] = []
    prob: list[list[list[float]]] = []
    for r in range(num_rows):
        cnt_r = int(cand_cnt[r]) if cand_cnt is not None else top_k
        row_tau = _clamp(base_tau + tr_clamped * float(r), 0.1, 10.0)
        inv_tau = 1.0 / row_tau
        alpha = _row_alpha_scale(row_alpha, r, logz_power)
        if r == 0:
            p0, r0 = _softmax_row_ref(
                scores[0][0], cand_ids[0], cand_scores[0], cnt_r, vocab_size, inv_tau
            )
            prob.append([[x * alpha for x in p0]])
            real.append(r0)
        else:
            row_probs: list[list[float]] = []
            for p in range(top_k):
                rp, _ = _softmax_row_ref(
                    scores[r][p],
                    cand_ids[r],
                    cand_scores[r],
                    cnt_r,
                    vocab_size,
                    inv_tau,
                )
                row_probs.append([x * alpha for x in rp])
            prob.append(row_probs)
            real.append(
                [
                    (
                        c < cnt_r
                        and 0 <= int(cand_ids[r][c]) < vocab_size
                        and not math.isnan(float(cand_scores[r][c]))
                    )
                    for c in range(top_k)
                ]
            )

    token_ids = [0] * width
    parent = [UNUSED_PARENT] * width
    depth = [1] * width
    attn_mask = [0] * width
    node_prob = [0.0] * width
    cand_idx = [-1] * width
    expanded = [0] * width

    token_ids[0] = safe_anchor
    parent[0] = -1
    depth[0] = 0
    attn_mask[0] = 1
    node_prob[0] = 1.0
    cand_idx[0] = -1
    count = 1

    for step in range(1, width):
        found = False
        best_score = -1.0
        best_u = 0
        best_c = 0
        best_id = 0
        for u in range(step):
            d = depth[u]
            if d >= num_rows:
                continue
            np_u = node_prob[u]
            pc = 0 if d == 0 else cand_idx[u]
            for c in range(top_k):
                if ((expanded[u] >> c) & 1) != 0:
                    continue
                if not real[d][c]:
                    continue
                trans = prob[d][pc][c] * g_clamped
                sc = np_u * trans
                cid = int(cand_ids[d][c])
                if (
                    not found
                    or sc > best_score
                    or (
                        sc == best_score
                        and (
                            u < best_u
                            or (
                                u == best_u
                                and (cid < best_id or (cid == best_id and c < best_c))
                            )
                        )
                    )
                ):
                    found = True
                    best_score = sc
                    best_u = u
                    best_c = c
                    best_id = cid
        if not found:
            break
        d = depth[best_u]
        token_ids[step] = best_id if (0 <= best_id < vocab_size) else 0
        parent[step] = best_u
        depth[step] = d + 1
        attn_mask[step] = attn_mask[best_u] | (1 << step)
        node_prob[step] = best_score
        cand_idx[step] = best_c
        expanded[best_u] |= 1 << best_c
        expanded[step] = 0
        count = step + 1

    for s in range(count, width):
        token_ids[s] = 0
        parent[s] = UNUSED_PARENT
        depth[s] = 1
        attn_mask[s] = 1 | (1 << s)
        node_prob[s] = 0.0
        cand_idx[s] = -1

    return DFlashTreePlan(
        token_ids=token_ids,
        parent=parent,
        depth=depth,
        attn_mask=attn_mask,
        node_prob=node_prob,
        cand_idx=cand_idx,
        count=count,
    )


def bellman_from_scores_ref(
    *,
    cand_ids: Sequence[Sequence[int]],
    cand_scores: Sequence[Sequence[float]],
    scores: Sequence[Sequence[Sequence[float]]],
    anchor_id: int,
    vocab_size: int,
    tau: float = 1.5,
    viterbi_log: bool = False,
    cand_cnt: Optional[Sequence[int]] = None,
) -> tuple[list[int], list[float]]:
    """Reference Expected-Acceptance Bellman DP (or log-prob Viterbi) over lattice."""
    num_rows = len(cand_ids)
    top_k = len(cand_ids[0])
    inv_tau = 1.0 / _clamp(float(tau), 0.1, 10.0)
    safe_anchor = int(anchor_id) if (0 <= int(anchor_id) < vocab_size) else 0

    real: list[list[bool]] = []
    prob: list[list[list[float]]] = []
    for r in range(num_rows):
        cnt_r = int(cand_cnt[r]) if cand_cnt is not None else top_k
        if r == 0:
            p0, r0 = _softmax_row_ref(
                scores[0][0], cand_ids[0], cand_scores[0], cnt_r, vocab_size, inv_tau
            )
            prob.append([p0])
            real.append(r0)
        else:
            row_probs: list[list[float]] = []
            for p in range(top_k):
                rp, _ = _softmax_row_ref(
                    scores[r][p],
                    cand_ids[r],
                    cand_scores[r],
                    cnt_r,
                    vocab_size,
                    inv_tau,
                )
                row_probs.append(rp)
            prob.append(row_probs)
            real.append(
                [
                    (
                        c < cnt_r
                        and 0 <= int(cand_ids[r][c]) < vocab_size
                        and not math.isnan(float(cand_scores[r][c]))
                    )
                    for c in range(top_k)
                ]
            )

    v_cur = [0.0] * top_k
    arg_c: list[list[int]] = [[-1] * top_k for _ in range(num_rows)]
    for r in range(num_rows - 1, 0, -1):
        v_nxt = [0.0] * top_k
        for p in range(top_k):
            has_win = False
            best_v = -math.inf
            best_c = -1
            best_id = 0
            for c in range(top_k):
                if not real[r][c]:
                    continue
                pr = prob[r][p][c]
                val = (
                    (math.log(max(pr, 1e-30)) + v_cur[c])
                    if viterbi_log
                    else (pr * (1.0 + v_cur[c]))
                )
                cid = int(cand_ids[r][c])
                if not has_win or val > best_v or (val == best_v and cid < best_id):
                    has_win = True
                    best_v = val
                    best_c = c
                    best_id = cid
            v_nxt[p] = best_v if has_win else 0.0
            arg_c[r][p] = best_c if has_win else -1
        v_cur = v_nxt

    has_w0 = False
    best_v0 = -math.inf
    c0 = -1
    best_id0 = 0
    for c in range(top_k):
        if not real[0][c]:
            continue
        pr = prob[0][0][c]
        val = (
            (math.log(max(pr, 1e-30)) + v_cur[c])
            if viterbi_log
            else (pr * (1.0 + v_cur[c]))
        )
        cid = int(cand_ids[0][c])
        if not has_w0 or val > best_v0 or (val == best_v0 and cid < best_id0):
            has_w0 = True
            best_v0 = val
            c0 = c
            best_id0 = cid

    out_ids = [safe_anchor]
    out_surv = [1.0]
    prev_c = c0
    cum_p = 1.0
    for r in range(num_rows):
        chosen_c = c0 if r == 0 else (arg_c[r][prev_c] if prev_c >= 0 else -1)
        ok = chosen_c >= 0 and real[r][chosen_c]
        tok = int(cand_ids[r][chosen_c]) if ok else 0
        out_ids.append(tok if (0 <= tok < vocab_size) else 0)
        if ok:
            step_p = prob[0][0][chosen_c] if r == 0 else prob[r][prev_c][chosen_c]
            cum_p *= step_p
        else:
            cum_p = 0.0
        out_surv.append(cum_p)
        prev_c = chosen_c if ok else -1
    return out_ids, out_surv


def emit_tree_verify_metadata_ref(
    *,
    plans: Sequence[DFlashTreePlan],
    prefix_lens: Sequence[int],
    mask_mode: TreeMaskMode,
    width: int,
    device: torch.device | str = "cpu",
    mask_dtype: torch.dtype = torch.bool,
) -> dict[str, torch.Tensor]:
    """Build EagleVerifyInput-compatible tensors from DFlashTreePlan objects."""
    bs = len(plans)
    draft_tokens = torch.zeros((bs, width), dtype=torch.int64, device=device)
    positions = torch.zeros((bs * width,), dtype=torch.int64, device=device)
    retrieve_index = torch.zeros((bs, width), dtype=torch.int64, device=device)
    retrieve_next_token = torch.full((bs, width), -1, dtype=torch.int64, device=device)
    retrieve_next_sibling = torch.full(
        (bs, width), -1, dtype=torch.int64, device=device
    )
    mask_chunks: list[torch.Tensor] = []

    for b, plan in enumerate(plans):
        prefix = int(prefix_lens[b])
        draft_tokens[b] = torch.tensor(
            plan.token_ids[:width], dtype=torch.int64, device=device
        )
        positions[b * width : (b + 1) * width] = torch.tensor(
            [prefix + plan.depth[v] for v in range(width)],
            dtype=torch.int64,
            device=device,
        )
        retrieve_index[b] = torch.arange(
            b * width, (b + 1) * width, dtype=torch.int64, device=device
        )
        children: list[list[int]] = [[] for _ in range(width)]
        for v in range(1, plan.count):
            p = plan.parent[v]
            if 0 <= p < width:
                children[p].append(v)
        for u in range(width):
            ch = children[u]
            if ch:
                retrieve_next_token[b, u] = ch[0]
                for i in range(len(ch) - 1):
                    retrieve_next_sibling[b, ch[i]] = ch[i + 1]

        if mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
            mask_chunks.append(
                torch.tensor(plan.attn_mask[:width], dtype=torch.uint16, device=device)
            )
        elif mask_mode == TreeMaskMode.QLEN_ONLY:
            q_rows = [
                [((plan.attn_mask[q] >> k) & 1) != 0 for k in range(width)]
                for q in range(width)
            ]
            mask_chunks.append(
                torch.tensor(q_rows, dtype=mask_dtype, device=device).reshape(-1)
            )
        elif mask_mode == TreeMaskMode.FULL_MASK:
            full_rows = [
                ([True] * prefix)
                + [((plan.attn_mask[q] >> k) & 1) != 0 for k in range(width)]
                for q in range(width)
            ]
            mask_chunks.append(
                torch.tensor(full_rows, dtype=mask_dtype, device=device).reshape(-1)
            )
        else:
            raise NotImplementedError(f"Unsupported TreeMaskMode: {mask_mode}")

    return {
        "draft_tokens": draft_tokens,
        "positions": positions,
        "retrieve_index": retrieve_index,
        "retrieve_next_token": retrieve_next_token,
        "retrieve_next_sibling": retrieve_next_sibling,
        "custom_mask": torch.cat(mask_chunks, dim=0),
    }


def verify_tree_sampled_target_only_torch(
    *,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch mirror of TreeSpeculativeSamplingTargetOnly with zero draft_probs."""
    bs, width = candidates.shape
    vocab = int(target_probs.shape[-1])
    cand_cpu = candidates.detach().cpu().tolist()
    ret_cpu = retrieve_index.detach().cpu().tolist()
    nxt_cpu = retrieve_next_token.detach().cpu().tolist()
    sib_cpu = retrieve_next_sibling.detach().cpu().tolist()
    u_cpu = uniform_samples.detach().float().cpu().tolist()
    uf_cpu = uniform_samples_for_final_sampling.detach().float().cpu().tolist()
    tp_cpu = target_probs.detach().float().cpu()

    pred_out = predicts.detach().clone().cpu()
    acc_idx_out = accept_index.detach().clone().cpu()
    acc_num_out = accept_token_num.detach().clone().cpu()

    for b in range(bs):
        draft_row_mask = [[0.0] * vocab for _ in range(width)]
        prob_acc = 0.0
        cur_node = 0
        coin = float(u_cpu[b][0])
        last_ret = int(ret_cpu[b][0])
        acc_idx_out[b, 0] = last_ret
        num_accepted = 0

        for _ in range(1, width):
            cur_idx = int(nxt_cpu[b][cur_node])
            while cur_idx != -1:
                draft_ret = int(ret_cpu[b][cur_idx])
                tok = int(cand_cpu[b][cur_idx])
                tp = float(tp_cpu[b, cur_node, tok].item())
                prob_acc += tp
                if tp > 0.0 and (
                    coin < prob_acc / threshold_acc or tp >= threshold_single
                ):
                    prob_acc = 0.0
                    cur_node = cur_idx
                    coin = float(u_cpu[b][cur_idx])
                    pred_out[last_ret] = tok
                    num_accepted += 1
                    acc_idx_out[b, num_accepted] = draft_ret
                    last_ret = draft_ret
                    break
                draft_row_mask[cur_node][tok] = tp
                cur_idx = int(sib_cpu[b][cur_idx])
            if cur_idx == -1:
                break

        q_row = tp_cpu[b, cur_node].clone()
        if num_accepted < width - 1:
            mask_t = torch.tensor(draft_row_mask[cur_node], dtype=torch.float32)
            residual = torch.clamp(q_row - mask_t, min=0.0)
        else:
            residual = torch.clamp(q_row, min=0.0)

        total = float(residual.sum().item())
        u_final = float(uf_cpu[b]) * total
        sampled_id = -1
        if total > 0.0:
            csum = torch.cumsum(residual, dim=0)
            hits = torch.nonzero(csum > u_final, as_tuple=False)
            if hits.numel() > 0:
                sampled_id = int(hits[0].item())
            else:
                nz = torch.nonzero(residual > 0.0, as_tuple=False)
                sampled_id = int(nz[-1].item()) if nz.numel() > 0 else (vocab - 1)
        else:
            sampled_id = vocab - 1
        pred_out[last_ret] = sampled_id
        acc_num_out[b] = num_accepted

    predicts.copy_(pred_out.to(predicts.device))
    accept_index.copy_(acc_idx_out.to(accept_index.device))
    accept_token_num.copy_(acc_num_out.to(accept_token_num.device))
    return predicts, accept_index, accept_token_num
