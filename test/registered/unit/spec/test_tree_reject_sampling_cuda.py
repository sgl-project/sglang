"""CUDA/ROCm kernel unit tests for ``tree_speculative_sampling_triton`` (RRSw & Tree HSD).

Verifies:
1. Exact coin-matched equivalence against pure-Python RRSw and Tree HSD
   references across tree depths (S = 1, 2, 3, 5), branching factors
   (k = 2, 3, 4), truncated leaves, and non-multiple-of-BLOCK_V vocabs.
2. Zero-scatter ``target_to_draft_id`` lookup matches full-vocab scattered ``Q``
   bit-for-bit for both RRSw and Tree HSD.
3. Low-batch split paths (``_force_split=True``, including Tree HSD's
   ``_tree_hsd_first_spine_mass_kernel`` across all early-exit branches) match
   the single-CTA kernel (``_force_split=False``) bit-for-bit, including
   multi-tile edge cases (all-zero tiles, boundary coins 0.0 and 1 - 2^-24).
4. ``topk=1`` chain equivalence with ``chain_speculative_sampling_triton`` for
   both ``block_verification=False`` and ``block_verification=True``.
5. Degenerate / edge cases (0-step trivial tree, ``P == Q`` residual fallback,
   ``top_p``-zeroed target entries, mixed greedy one-hot + sampled rows,
   peaked ``q`` sum drift, non-probability ``q`` guards).
6. Monte Carlo lossless fidelity on GPU with reduced draft vocabulary (``t2d``),
   including joint depth-2 ``(x_1, x_2)`` fidelity and Tree HSD >= RRSw accept
   length on identical trees.
7. CUDA Graph capture and replay bitwise equivalence for both RRSw and Tree HSD.
"""

import unittest

import torch

from sglang.kernels.ops.speculative.reject_sampling import (
    chain_speculative_sampling_triton,
)
from sglang.kernels.ops.speculative.tree_reject_sampling import (
    softmax_gumbel_topk_triton,
    tree_speculative_sampling_triton,
)
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=25, stage="stage-b", runner_config="1-gpu-small-amd")


def _build_tree_links(children_per_node: list[list[int]]):
    """Build (retrieve_next_token, retrieve_next_sibling) from ordered child lists."""
    n = len(children_per_node)
    nt = [-1] * n
    ns = [-1] * n
    for u, kids in enumerate(children_per_node):
        if kids:
            nt[u] = kids[0]
            for j in range(len(kids) - 1):
                ns[kids[j]] = kids[j + 1]
    return nt, ns


def _python_rrsw_verify_one(
    cands: list[int],
    nt: list[int],
    ns: list[int],
    coins: list[float],
    coin_final: float,
    target_probs: torch.Tensor,
    draft_probs_full: torch.Tensor,
    draft_probs_row: list[int],
):
    """Pure-Python reference matching RRSw on one tree (fp32 arithmetic)."""
    u = 0
    r = target_probs[0].float().clone()
    accepted_nodes = []
    sib = nt[0]
    qrow = draft_probs_row[0]
    used: list[int] = []
    z_q = 1.0
    while sib != -1 and qrow != -1:
        tok = cands[sib]
        q_raw = float(draft_probs_full[qrow, tok])
        if tok in used or not (0.0 < q_raw <= 1.0) or z_q <= 0.0:
            break
        q_cur = q_raw / z_q
        if coins[sib] * q_cur < float(r[tok]):
            accepted_nodes.append(sib)
            u = sib
            r = target_probs[u].float().clone()
            sib = nt[u]
            qrow = draft_probs_row[u]
            used = []
            z_q = 1.0
        else:
            q_vec = draft_probs_full[qrow].float().clone()
            for prev in used:
                q_vec[prev] = 0.0
            q_vec = q_vec / z_q
            diff = torch.clamp(r - q_vec, min=0.0)
            s = float(diff.sum())
            next_sib = ns[sib]
            if next_sib != -1:
                if s > 0.0:
                    r = diff / s
                    used.append(tok)
                    z_q -= q_raw
                    sib = next_sib
                else:
                    break
            else:
                if s > 0.0:
                    r = diff / s
                break

    # CDF inversion
    norm = float(r.sum())
    if norm <= 0.0:
        r = target_probs[u].float().clone()
        norm = float(r.sum())
    target_u = coin_final * norm
    cs = torch.cumsum(r, dim=0)
    above = (cs > target_u) & (r > 0.0)
    if above.any():
        bonus = int(torch.argmax(above.to(torch.int32)).item())
    else:
        pos = torch.nonzero(r > 0.0, as_tuple=False)
        bonus = int(pos[-1].item()) if pos.numel() > 0 else target_probs.shape[-1] - 1
    return accepted_nodes, bonus


def _python_hsd_verify_one(
    cands: list[int],
    nt: list[int],
    ns: list[int],
    coins: list[float],
    coin_final: float,
    target_probs: torch.Tensor,
    draft_probs_full: torch.Tensor,
    draft_probs_row: list[int],
):
    """Pure-Python reference matching Tree HSD (Algorithm 3) on one tree."""
    import math

    u = 0
    r = target_probs[0].float().clone()
    accepted_nodes: list[int] = []
    sib = nt[0]
    qrow = draft_probs_row[0]
    used: list[int] = []
    z_q = 1.0

    while sib != -1 and qrow != -1:
        # Trace first-child spine starting at `sib`.
        spine = []
        cur = sib
        while cur != -1:
            spine.append(cur)
            cur = nt[cur]
        g = len(spine)

        tok0 = cands[sib]
        q0_raw = float(draft_probs_full[qrow, tok0])
        if tok0 in used or not (0.0 < q0_raw <= 1.0) or z_q <= 0.0:
            break

        q0_cur = q0_raw / z_q
        r0_x = float(r[tok0])
        rho = [1.0]
        cs = 0.0
        mx = 0.0
        if r0_x > 0.0 and q0_cur > 0.0:
            cs = math.log(r0_x) - math.log(q0_cur)
            mx = max(0.0, cs)
            rho.append(math.exp(cs - mx))
            alive = True
        else:
            rho.append(0.0)
            alive = False

        for m in range(1, g):
            prev_node = spine[m - 1]
            cur_node = spine[m]
            tok_m = cands[cur_node]
            qr_prev = draft_probs_row[prev_node]
            p_m = float(target_probs[prev_node, tok_m])
            q_m = float(draft_probs_full[qr_prev, tok_m]) if qr_prev >= 0 else 0.0
            if alive and p_m > 0.0 and (0.0 < q_m <= 1.0):
                cs += math.log(p_m) - math.log(q_m)
                mx = max(mx, cs)
                rho.append(math.exp(cs - mx))
            else:
                rho.append(0.0)
                alive = False

        if float(coins[spine[g - 1]]) < rho[g]:
            accepted_nodes.extend(spine)
            u = spine[g - 1]
            r = target_probs[u].float().clone()
            break

        stopped_j = 0
        for j in range(g - 1, 0, -1):
            w = spine[j - 1]
            coin_j = float(coins[w])
            if rho[j] >= 1.0:
                stopped_j = j
                break
            if coin_j < rho[j]:
                w_qrow = draft_probs_row[w]
                if w_qrow >= 0:
                    res_j = torch.clamp(
                        float(torch.tensor(rho[j], dtype=torch.float32))
                        * target_probs[w].float()
                        - draft_probs_full[w_qrow].float(),
                        min=0.0,
                    )
                    s_j = float(res_j.sum())
                else:
                    s_j = 0.0
                if coin_j * (s_j + (1.0 - rho[j])) < s_j:
                    stopped_j = j
                    break

        if stopped_j >= 1:
            accepted_nodes.extend(spine[:stopped_j])
            w = spine[stopped_j - 1]
            tried = spine[stopped_j]
            tok_tried = cands[tried]
            w_qrow = draft_probs_row[w]
            next_sib = ns[tried]
            rho_f32 = float(torch.tensor(rho[stopped_j], dtype=torch.float32))
            if w_qrow >= 0:
                res_j = torch.clamp(
                    rho_f32 * target_probs[w].float()
                    - draft_probs_full[w_qrow].float(),
                    min=0.0,
                )
                s_j = float(res_j.sum())
            else:
                res_j = target_probs[w].float().clone()
                s_j = 0.0
            u = w
            qrow = w_qrow
            if next_sib != -1 and w_qrow >= 0 and s_j > 0.0:
                r = res_j / s_j
                used = [tok_tried]
                z_q = 1.0 - float(draft_probs_full[w_qrow, tok_tried])
                sib = next_sib
            else:
                r = (res_j / s_j) if s_j > 0.0 else target_probs[w].float().clone()
                break
        else:
            q_vec = draft_probs_full[qrow].float().clone()
            for prev in used:
                q_vec[prev] = 0.0
            q_vec = q_vec / z_q
            diff = torch.clamp(r - q_vec, min=0.0)
            s0 = float(diff.sum())
            next_sib = ns[sib]
            if next_sib != -1 and s0 > 0.0:
                r = diff / s0
                used.append(tok0)
                z_q -= q0_raw
                sib = next_sib
            else:
                if s0 > 0.0:
                    r = diff / s0
                break

    norm = float(r.sum())
    if norm <= 0.0:
        r = target_probs[u].float().clone()
        norm = float(r.sum())
    target_u = coin_final * norm
    cs = torch.cumsum(r, dim=0)
    above = (cs > target_u) & (r > 0.0)
    if above.any():
        bonus = int(torch.argmax(above.to(torch.int32)).item())
    else:
        pos = torch.nonzero(r > 0.0, as_tuple=False)
        bonus = int(pos[-1].item()) if pos.numel() > 0 else target_probs.shape[-1] - 1
    return accepted_nodes, bonus


def _make_random_tree_batch(
    bs: int,
    steps: int,
    topk: int,
    vocab: int,
    *,
    hot_vocab: int | None = None,
    truncate_leaves: int = 0,
    seed: int = 0,
    device: str = "cuda",
):
    """Synthesize a batch of valid sampled draft trees and matching target/draft probs."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_full = 1 + topk + max(steps - 1, 0) * topk * topk
    n_nodes = n_full - truncate_leaves
    r_rows = 1 + max(steps - 1, 0) * topk

    if hot_vocab is not None:
        hot_ids = torch.randperm(vocab, generator=gen)[:hot_vocab].sort().values
        t2d = torch.full((vocab,), -1, dtype=torch.int32)
        t2d[hot_ids] = torch.arange(hot_vocab, dtype=torch.int32)
        v_d = hot_vocab
    else:
        hot_ids = None
        t2d = None
        v_d = vocab

    target_probs = torch.softmax(
        torch.randn((bs, n_nodes, vocab), generator=gen), dim=-1
    )
    draft_probs = torch.softmax(torch.randn((bs, r_rows, v_d), generator=gen), dim=-1)

    cands = torch.zeros((bs, n_nodes), dtype=torch.int64)
    nt_all = torch.full((bs, n_nodes), -1, dtype=torch.int64)
    ns_all = torch.full((bs, n_nodes), -1, dtype=torch.int64)
    row_all = torch.full((bs, n_nodes), -1, dtype=torch.int32)

    for b in range(bs):
        cands[b, 0] = int(torch.randint(0, vocab, (1,), generator=gen).item())
        children = [[] for _ in range(n_nodes)]
        row_all[b, 0] = 0
        next_node = 1
        # Level 0: children of root
        frontier = []
        drawn0 = torch.multinomial(
            draft_probs[b, 0], topk, replacement=False, generator=gen
        )
        for c in drawn0.tolist():
            if next_node >= n_nodes:
                break
            tok = int(hot_ids[c].item()) if hot_ids is not None else c
            cands[b, next_node] = tok
            children[0].append(next_node)
            frontier.append(next_node)
            next_node += 1
        row_cursor = 1
        for _lvl in range(1, steps):
            next_frontier = []
            for parent_node in frontier[:topk]:
                row_all[b, parent_node] = row_cursor
                drawn = torch.multinomial(
                    draft_probs[b, row_cursor], topk, replacement=False, generator=gen
                )
                row_cursor += 1
                for c in drawn.tolist():
                    if next_node >= n_nodes:
                        break
                    tok = int(hot_ids[c].item()) if hot_ids is not None else c
                    cands[b, next_node] = tok
                    children[parent_node].append(next_node)
                    next_frontier.append(next_node)
                    next_node += 1
            # Pick arbitrary subset of next_frontier as next expanded frontier (unbiased)
            if len(next_frontier) > topk:
                perm = torch.randperm(len(next_frontier), generator=gen)[:topk].tolist()
                frontier = [next_frontier[i] for i in perm]
            else:
                frontier = next_frontier
        nt, ns = _build_tree_links(children)
        nt_all[b] = torch.tensor(nt, dtype=torch.int64)
        ns_all[b] = torch.tensor(ns, dtype=torch.int64)

    ret_idx = torch.arange(bs * n_nodes, dtype=torch.int64).view(bs, n_nodes)
    coins = torch.rand((bs, n_nodes), generator=gen)
    coins_final = torch.rand((bs,), generator=gen)

    return (
        cands.to(device),
        ret_idx.to(device),
        nt_all.to(device),
        ns_all.to(device),
        coins.to(device),
        coins_final.to(device),
        target_probs.to(device),
        draft_probs.to(device),
        row_all.to(device),
        hot_ids.to(device) if hot_ids is not None else None,
        t2d.to(device) if t2d is not None else None,
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm GPU required")
class TestTreeRejectSamplingTriton(CustomTestCase):
    def _run_kernel(
        self,
        cands,
        ret_idx,
        nt,
        ns,
        coins,
        coins_final,
        tp,
        dp,
        dp_row,
        t2d,
        max_depth,
        max_topk,
        force_split=None,
        block_v=None,
    ):
        bs, nd = cands.shape
        device = cands.device
        predicts = torch.full((bs * nd,), -1, dtype=torch.int32, device=device)
        accept_index = torch.full((bs, max_depth), -1, dtype=torch.int32, device=device)
        accept_num = torch.zeros((bs,), dtype=torch.int32, device=device)
        tree_speculative_sampling_triton(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=cands,
            retrive_index=ret_idx,
            retrive_next_token=nt,
            retrive_next_sibling=ns,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_final,
            target_probs=tp,
            draft_probs=dp,
            draft_probs_row=dp_row,
            target_to_draft_id=t2d,
            max_topk=max_topk,
            _force_split=force_split,
            _block_v=block_v,
        )
        return predicts, accept_index, accept_num

    def test_matches_python_reference_across_shapes(self):
        configs = [
            # (bs, steps, topk, vocab, hot_vocab, truncate_leaves)
            (4, 1, 3, 17, None, 0),
            (4, 1, 4, 17, 7, 1),
            (4, 2, 2, 17, 6, 0),
            (4, 3, 2, 65, 16, 2),
            (3, 3, 3, 4100, 512, 3),
        ]
        for idx, (bs, steps, topk, vocab, hot_v, trunc) in enumerate(configs):
            with self.subTest(cfg=configs[idx]):
                (
                    cands,
                    ret_idx,
                    nt,
                    ns,
                    coins,
                    coins_final,
                    tp,
                    dp,
                    dp_row,
                    hot_ids,
                    t2d,
                ) = _make_random_tree_batch(
                    bs,
                    steps,
                    topk,
                    vocab,
                    hot_vocab=hot_v,
                    truncate_leaves=trunc,
                    seed=100 + idx,
                )
                pred_single, acc_single, num_single = self._run_kernel(
                    cands,
                    ret_idx,
                    nt,
                    ns,
                    coins,
                    coins_final,
                    tp,
                    dp,
                    dp_row,
                    t2d,
                    max_depth=steps + 1,
                    max_topk=topk,
                    force_split=False,
                    block_v=16 if vocab < 128 else None,
                )
                pred_split, acc_split, num_split = self._run_kernel(
                    cands,
                    ret_idx,
                    nt,
                    ns,
                    coins,
                    coins_final,
                    tp,
                    dp,
                    dp_row,
                    t2d,
                    max_depth=steps + 1,
                    max_topk=topk,
                    force_split=True,
                    block_v=16 if vocab < 128 else None,
                )
                # Split vs single-CTA bitwise equality.
                self.assertTrue(torch.equal(pred_single, pred_split))
                self.assertTrue(torch.equal(acc_single, acc_split))
                self.assertTrue(torch.equal(num_single, num_split))

                # Compare against scattered full-vocab Q when using t2d.
                if t2d is not None:
                    dp_full = torch.zeros(
                        (bs, dp.shape[1], vocab), dtype=torch.float32, device=dp.device
                    )
                    dp_full.index_copy_(-1, hot_ids, dp)
                    pred_full, acc_full, num_full = self._run_kernel(
                        cands,
                        ret_idx,
                        nt,
                        ns,
                        coins,
                        coins_final,
                        tp,
                        dp_full,
                        dp_row,
                        None,
                        max_depth=steps + 1,
                        max_topk=topk,
                        force_split=False,
                        block_v=16 if vocab < 128 else None,
                    )
                    self.assertTrue(torch.equal(pred_single, pred_full))
                    self.assertTrue(torch.equal(acc_single, acc_full))
                    self.assertTrue(torch.equal(num_single, num_full))
                else:
                    dp_full = dp

                # Coin-matched comparison against pure-Python RRSw reference.
                for b in range(bs):
                    ref_nodes, ref_bonus = _python_rrsw_verify_one(
                        cands[b].cpu().tolist(),
                        nt[b].cpu().tolist(),
                        ns[b].cpu().tolist(),
                        coins[b].cpu().tolist(),
                        float(coins_final[b].item()),
                        tp[b].cpu(),
                        dp_full[b].cpu(),
                        dp_row[b].cpu().tolist(),
                    )
                    k_acc = int(num_single[b].item())
                    self.assertEqual(k_acc, len(ref_nodes))
                    got_nodes = [
                        int(acc_single[b, j].item()) - int(ret_idx[b, 0].item())
                        for j in range(1, k_acc + 1)
                    ]
                    self.assertEqual(got_nodes, ref_nodes)
                    last_global = int(acc_single[b, k_acc].item())
                    self.assertEqual(int(pred_single[last_global].item()), ref_bonus)

    def test_large_vocab_split_vs_single_and_cuda_graph(self):
        bs, steps, topk, vocab, hot_v = 4, 3, 4, 32773, 4096
        (cands, ret_idx, nt, ns, coins, coins_final, tp, dp, dp_row, hot_ids, t2d) = (
            _make_random_tree_batch(bs, steps, topk, vocab, hot_vocab=hot_v, seed=42)
        )
        # Stress extreme boundary coins (0.0 and 1 - 2^-24).
        coins_final[0] = 0.0
        coins_final[1] = 1.0 - 2**-24

        p_s, a_s, n_s = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_depth=steps + 1,
            max_topk=topk,
            force_split=False,
        )
        p_p, a_p, n_p = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_depth=steps + 1,
            max_topk=topk,
            force_split=True,
        )
        self.assertTrue(torch.equal(p_s, p_p))
        self.assertTrue(torch.equal(a_s, a_p))
        self.assertTrue(torch.equal(n_s, n_p))

        # Capture & replay split path inside a CUDA Graph.
        nd = cands.shape[1]
        g_pred = torch.full((bs * nd,), -1, dtype=torch.int32, device="cuda")
        g_acc = torch.full((bs, steps + 1), -1, dtype=torch.int32, device="cuda")
        g_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        # Warmup before capture.
        tree_speculative_sampling_triton(
            g_pred,
            g_acc,
            g_num,
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_topk=topk,
            _force_split=True,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tree_speculative_sampling_triton(
                g_pred,
                g_acc,
                g_num,
                cands,
                ret_idx,
                nt,
                ns,
                coins,
                coins_final,
                tp,
                dp,
                dp_row,
                t2d,
                max_topk=topk,
                _force_split=True,
            )
        g_pred.fill_(-1)
        g_acc.fill_(-1)
        g_num.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(g_pred, p_p))
        self.assertTrue(torch.equal(g_acc, a_p))
        self.assertTrue(torch.equal(g_num, n_p))

    def test_topk1_chain_equivalence(self):
        bs, steps, vocab = 8, 4, 257
        (cands, ret_idx, nt, ns, coins, coins_final, tp, dp, dp_row, _, _) = (
            _make_random_tree_batch(bs, steps, 1, vocab, seed=77)
        )
        # chain_speculative_sampling_triton uses coins[:, step - 1] for slot `step`,
        # while tree uses coins[:, step]; align coins to verify exact equivalence.
        tree_coins = torch.zeros_like(coins)
        tree_coins[:, 1:] = coins[:, :-1]

        p_tree, a_tree, n_tree = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            tree_coins,
            coins_final,
            tp,
            dp,
            dp_row,
            None,
            max_depth=steps + 1,
            max_topk=1,
            force_split=False,
        )
        p_chain = torch.full_like(p_tree, -1)
        a_chain = torch.full_like(a_tree, -1)
        n_chain = torch.zeros_like(n_tree)
        chain_speculative_sampling_triton(
            p_chain,
            a_chain,
            n_chain,
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            1.0,
            1.0,
            True,
            block_verification=False,
        )
        self.assertTrue(torch.equal(p_tree, p_chain))
        self.assertTrue(torch.equal(a_tree, a_chain))
        self.assertTrue(torch.equal(n_tree, n_chain))

    def test_edge_cases_trivial_and_degenerate_and_mixed_greedy(self):
        vocab = 32
        # 1) Trivial 1-node tree (spec_steps == 0)
        bs = 2
        cands = torch.tensor([[3], [7]], dtype=torch.int64, device="cuda")
        ret_idx = torch.tensor([[0], [1]], dtype=torch.int64, device="cuda")
        nt = torch.full((bs, 1), -1, dtype=torch.int64, device="cuda")
        ns = torch.full((bs, 1), -1, dtype=torch.int64, device="cuda")
        coins = torch.zeros((bs, 1), dtype=torch.float32, device="cuda")
        coins_final = torch.tensor([0.5, 0.5], dtype=torch.float32, device="cuda")
        tp = torch.zeros((bs, 1, vocab), dtype=torch.float32, device="cuda")
        tp[0, 0, 12] = 1.0
        tp[1, 0, 25] = 1.0
        dp = torch.empty((bs, 1, vocab), dtype=torch.float32, device="cuda")
        dp_row = torch.full((bs, 1), -1, dtype=torch.int32, device="cuda")
        pred, acc, num = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            None,
            max_depth=1,
            max_topk=4,
            force_split=False,
        )
        self.assertEqual(num.tolist(), [0, 0])
        self.assertEqual(pred.tolist(), [12, 25])

        # 2) Mixed batch: row 0 greedy one-hot matching sibling 1, row 1 greedy
        #    one-hot matching NO sibling, row 2 degenerate P == Q forced reject.
        bs = 3
        cands = torch.tensor(
            [[0, 2, 5, 9], [0, 2, 5, 9], [0, 2, 5, 9]], dtype=torch.int64, device="cuda"
        )
        ret_idx = torch.arange(bs * 4, dtype=torch.int64, device="cuda").view(bs, 4)
        nt = torch.tensor([[1, -1, -1, -1]] * bs, dtype=torch.int64, device="cuda")
        ns = torch.tensor([[-1, 2, 3, -1]] * bs, dtype=torch.int64, device="cuda")
        dp_row = torch.tensor([[0, -1, -1, -1]] * bs, dtype=torch.int32, device="cuda")
        dp = torch.full((bs, 1, vocab), 1.0 / vocab, dtype=torch.float32, device="cuda")
        tp = torch.zeros((bs, 4, vocab), dtype=torch.float32, device="cuda")
        tp[0, 0, 5] = 1.0  # greedy matches sibling 1 (node 2, token 5)
        tp[0, 2, 19] = 1.0  # bonus after node 2
        tp[1, 0, 21] = 1.0  # greedy matches none of {2, 5, 9} -> bonus must be 21
        tp[2, 0] = dp[2, 0]  # degenerate P == Q
        coins = torch.tensor(
            [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.5, 1.0, 1.0, 1.0]],
            dtype=torch.float32,
            device="cuda",
        )
        coins_final = torch.tensor([0.3, 0.7, 0.4], dtype=torch.float32, device="cuda")
        for split in (False, True):
            pred, acc, num = self._run_kernel(
                cands,
                ret_idx,
                nt,
                ns,
                coins,
                coins_final,
                tp,
                dp,
                dp_row,
                None,
                max_depth=2,
                max_topk=3,
                force_split=split,
                block_v=8,
            )
            self.assertEqual(num[0].item(), 1)
            self.assertEqual(pred[0].item(), 5)
            self.assertEqual(pred[2].item(), 19)
            self.assertEqual(num[1].item(), 0)
            self.assertEqual(pred[4].item(), 21)
            # Row 2 fallback must sample a valid token in [0, vocab)
            self.assertEqual(num[2].item(), 0)
            self.assertTrue(0 <= pred[8].item() < vocab)

    def test_gpu_monte_carlo_lossless_with_t2d(self):
        torch.manual_seed(123)
        n_trials = 100_000
        vocab, hot_v, topk = 8, 5, 3
        p = torch.tensor(
            [0.24, 0.20, 0.16, 0.12, 0.10, 0.08, 0.06, 0.04],
            dtype=torch.float32,
            device="cuda",
        )
        hot_ids = torch.tensor([0, 1, 2, 4, 6], dtype=torch.int64, device="cuda")
        t2d = torch.full((vocab,), -1, dtype=torch.int32, device="cuda")
        t2d[hot_ids] = torch.arange(hot_v, dtype=torch.int32, device="cuda")
        q_hot = torch.tensor(
            [0.35, 0.25, 0.20, 0.12, 0.08], dtype=torch.float32, device="cuda"
        )

        # Draw n_trials batches of k=3 without-replacement children from q_hot.
        gumbel = (
            -torch.empty((n_trials, hot_v), device="cuda")
            .exponential_(1.0)
            .clamp_min_(1e-30)
            .log()
        )
        drawn_hot = (q_hot.log().unsqueeze(0) + gumbel).topk(topk, dim=-1).indices
        drawn_tok = hot_ids[drawn_hot]

        cands = torch.cat(
            [torch.zeros((n_trials, 1), dtype=torch.int64, device="cuda"), drawn_tok],
            dim=1,
        )
        ret_idx = torch.arange(
            n_trials * (topk + 1), dtype=torch.int64, device="cuda"
        ).view(n_trials, topk + 1)
        nt = (
            torch.tensor([[1, -1, -1, -1]], dtype=torch.int64, device="cuda")
            .expand(n_trials, -1)
            .contiguous()
        )
        ns = (
            torch.tensor([[-1, 2, 3, -1]], dtype=torch.int64, device="cuda")
            .expand(n_trials, -1)
            .contiguous()
        )
        dp_row = (
            torch.tensor([[0, -1, -1, -1]], dtype=torch.int32, device="cuda")
            .expand(n_trials, -1)
            .contiguous()
        )
        # Use broadcast-strided views (stride 0 on batch dim!) to save memory.
        tp = p.view(1, 1, vocab).expand(n_trials, topk + 1, vocab)
        dp = q_hot.view(1, 1, hot_v).expand(n_trials, 1, hot_v)
        coins = torch.rand((n_trials, topk + 1), device="cuda")
        coins_final = torch.rand((n_trials,), device="cuda")

        pred, _, _ = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_depth=2,
            max_topk=topk,
            force_split=False,
        )
        first_tokens = pred[ret_idx[:, 0]].to(torch.int64)
        counts = torch.bincount(first_tokens, minlength=vocab).double()
        emp = counts / n_trials
        p_d = p.double()
        se = (p_d * (1.0 - p_d) / n_trials).sqrt().max()
        self.assertLess(float((emp - p_d).abs().max()), 4.5 * float(se))

    def test_fused_softmax_gumbel_topk_exactness_and_cuda_graph(self):
        # 1) Exact without-replacement joint (X_1, X_2) law on 120K GPU draws.
        torch.manual_seed(2026)
        n = 120_000
        logits = torch.tensor(
            [[1.2, 0.4, -0.3, -1.1, 0.8, -0.7]], dtype=torch.float32, device="cuda"
        )
        batch_logits = logits.expand(n, -1).contiguous()
        temps = torch.ones((n, 1), dtype=torch.float32, device="cuda")
        probs, topk_p, topk_idx = softmax_gumbel_topk_triton(
            batch_logits, temps, num_samples=3
        )
        ref_p = torch.softmax(logits[0].float(), dim=-1)
        torch.testing.assert_close(probs[0], ref_p, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(topk_p, probs.gather(1, topk_idx))
        self.assertTrue((topk_idx[:, 0] != topk_idx[:, 1]).all())
        self.assertTrue((topk_idx[:, 0] != topk_idx[:, 2]).all())
        self.assertTrue((topk_idx[:, 1] != topk_idx[:, 2]).all())

        p0 = torch.softmax(logits[0].double(), dim=-1)
        flat = topk_idx[:, 0] * 6 + topk_idx[:, 1]
        emp = torch.bincount(flat, minlength=36).double().view(6, 6) / n
        expected = torch.zeros((6, 6), dtype=torch.float64, device="cuda")
        for i in range(6):
            for j in range(6):
                if i != j:
                    expected[i, j] = p0[i] * p0[j] / (1.0 - p0[i])
        se = (expected * (1.0 - expected) / n).sqrt().max()
        self.assertLess(float((emp - expected).abs().max()), 4.5 * float(se))

        # 2) Peaked row (nnz < k), mixed greedy+sampled, and k=6 (> 4 slot path).
        peaked = torch.tensor(
            [
                [0.0, -40.0, -200.0, -200.0, -200.0, -200.0, -200.0, -200.0],
                [0.1, 5.0, 3.0, 2.0, 1.0, 0.5, -1.0, -2.0],
            ],
            dtype=torch.bfloat16,
            device="cuda",
        )
        tks = torch.tensor([TOP_K_ALL, 1], dtype=torch.int32, device="cuda")
        for k in (4, 6):
            p_out, kp_out, ki_out = softmax_gumbel_topk_triton(
                peaked, torch.ones((2, 1), device="cuda"), tks, num_samples=k
            )
            # Row 0: positive-support tokens {0, 1} come first, all k indices distinct.
            self.assertEqual(set(ki_out[0, :2].tolist()), {0, 1})
            self.assertEqual(len(set(ki_out[0].tolist())), k)
            # Row 1: greedy deterministic descending order [1, 2, 3, 4, ...].
            self.assertEqual(ki_out[1].tolist(), [1, 2, 3, 4, 5, 0][:k])
            torch.testing.assert_close(kp_out, p_out.gather(1, ki_out))

        # 3) CUDA Graph capture & replay: RNG advances across replays on sampled rows,
        #    while greedy rows remain deterministic.
        g_logits = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.1
        g_temps = torch.ones((8, 1), dtype=torch.float32, device="cuda")
        g_tks = torch.tensor(
            [1, TOP_K_ALL, TOP_K_ALL, TOP_K_ALL, 1, TOP_K_ALL, TOP_K_ALL, TOP_K_ALL],
            dtype=torch.int32,
            device="cuda",
        )
        # Warmup
        _ = softmax_gumbel_topk_triton(g_logits, g_temps, g_tks, num_samples=4)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gp, gkp, gki = softmax_gumbel_topk_triton(
                g_logits, g_temps, g_tks, num_samples=4
            )
        graph.replay()
        torch.cuda.synchronize()
        draw1 = gki.clone()
        graph.replay()
        torch.cuda.synchronize()
        draw2 = gki.clone()
        # Greedy rows match exactly across replays; sampled rows advance RNG!
        self.assertTrue(torch.equal(draw1[0], draw2[0]))
        self.assertTrue(torch.equal(draw1[4], draw2[4]))
        self.assertFalse(
            torch.equal(draw1[[1, 2, 3, 5, 6, 7]], draw2[[1, 2, 3, 5, 6, 7]])
        )

    def test_low_temperature_sharp_q_sibling_fallback(self):
        """Sharp low-T distributions where q(top0) rounds to fp32 1.0 must still
        evaluate remaining siblings without 1 - q(top0) == 0 cancellation."""
        bs, nd, vocab, hot_v = 2, 5, 32, 8
        hot_ids = torch.tensor([2, 5, 9, 13, 17, 21, 25, 29], device="cuda")
        t2d = torch.full((vocab,), -1, dtype=torch.int32, device="cuda")
        t2d[hot_ids] = torch.arange(hot_v, dtype=torch.int32, device="cuda")

        # Siblings 1..4 of root 0 propose hot tokens [2, 5, 9, 13].
        cands = torch.tensor(
            [[0, 2, 5, 9, 13], [0, 2, 5, 9, 13]], dtype=torch.int64, device="cuda"
        )
        ret_idx = torch.arange(bs * nd, dtype=torch.int64, device="cuda").view(bs, nd)
        nt = torch.tensor([[1, -1, -1, -1, -1]] * bs, dtype=torch.int64, device="cuda")
        ns = torch.tensor([[-1, 2, 3, 4, -1]] * bs, dtype=torch.int64, device="cuda")
        dp_row = torch.tensor(
            [[0, -1, -1, -1, -1]] * bs, dtype=torch.int32, device="cuda"
        )

        # Low-T draft distribution: q(tok 2) == 1.0f, q(tok 5) = 2e-9, q(tok 9) = 4e-18.
        dp_hot = torch.zeros((bs, 1, hot_v), dtype=torch.float32, device="cuda")
        dp_hot[:, 0, 0] = 1.0
        dp_hot[:, 0, 1] = 2e-9
        dp_hot[:, 0, 2] = 4e-18
        dp_hot[:, 0, 3] = 8e-27
        dp_full = torch.zeros((bs, 1, vocab), dtype=torch.float32, device="cuda")
        dp_full.index_copy_(-1, hot_ids, dp_hot)

        # Row 0 target wants sibling 1 (tok 5); row 1 target wants sibling 2 (tok 9).
        tp = torch.zeros((bs, nd, vocab), dtype=torch.float32, device="cuda")
        tp[0, 0, 5] = 1.0
        tp[0, 2, 17] = 1.0  # bonus after accepting node 2 (tok 5)
        tp[1, 0, 9] = 1.0
        tp[1, 3, 21] = 1.0  # bonus after accepting node 3 (tok 9)

        coins = torch.full((bs, nd), 0.5, dtype=torch.float32, device="cuda")
        coins_final = torch.full((bs,), 0.5, dtype=torch.float32, device="cuda")

        for use_t2d in (False, True):
            for split in (False, True):
                pred, acc, num = self._run_kernel(
                    cands,
                    ret_idx,
                    nt,
                    ns,
                    coins,
                    coins_final,
                    tp,
                    dp_hot if use_t2d else dp_full,
                    dp_row,
                    t2d if use_t2d else None,
                    max_depth=2,
                    max_topk=4,
                    force_split=split,
                    block_v=16,
                )
                self.assertEqual(num.tolist(), [1, 1])
                self.assertEqual(pred[0].item(), 5)
                self.assertEqual(pred[2].item(), 17)
                self.assertEqual(pred[5].item(), 9)
                self.assertEqual(pred[8].item(), 21)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm GPU required")
class TestTreeHSDTriton(CustomTestCase):
    def _run_kernel(
        self,
        cands,
        ret_idx,
        nt,
        ns,
        coins,
        coins_final,
        tp,
        dp,
        dp_row,
        t2d,
        max_depth,
        max_topk,
        block_verification=True,
        force_split=None,
        block_v=None,
    ):
        bs, nd = cands.shape
        device = cands.device
        predicts = torch.full((bs * nd,), -1, dtype=torch.int32, device=device)
        accept_index = torch.full((bs, max_depth), -1, dtype=torch.int32, device=device)
        accept_num = torch.zeros((bs,), dtype=torch.int32, device=device)
        tree_speculative_sampling_triton(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=cands,
            retrive_index=ret_idx,
            retrive_next_token=nt,
            retrive_next_sibling=ns,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_final,
            target_probs=tp,
            draft_probs=dp,
            draft_probs_row=dp_row,
            target_to_draft_id=t2d,
            max_topk=max_topk,
            block_verification=block_verification,
            _force_split=force_split,
            _block_v=block_v,
        )
        return predicts, accept_index, accept_num

    def test_matches_python_hsd_reference_across_shapes(self):
        configs = [
            # (bs, steps, topk, vocab, hot_vocab, truncate_leaves)
            (4, 1, 3, 17, None, 0),
            (4, 1, 4, 17, 7, 1),
            (4, 2, 2, 17, 6, 0),
            (4, 3, 2, 65, 16, 2),
            (4, 4, 3, 257, 64, 4),
            (3, 5, 4, 4100, 512, 9),
        ]
        for idx, (bs, steps, topk, vocab, hot_v, trunc) in enumerate(configs):
            with self.subTest(cfg=configs[idx]):
                (
                    cands,
                    ret_idx,
                    nt,
                    ns,
                    coins,
                    coins_final,
                    tp,
                    dp,
                    dp_row,
                    hot_ids,
                    t2d,
                ) = _make_random_tree_batch(
                    bs,
                    steps,
                    topk,
                    vocab,
                    hot_vocab=hot_v,
                    truncate_leaves=trunc,
                    seed=500 + idx,
                )
                bv = 16 if vocab < 128 else None
                pred_single, acc_single, num_single = self._run_kernel(
                    cands,
                    ret_idx,
                    nt,
                    ns,
                    coins,
                    coins_final,
                    tp,
                    dp,
                    dp_row,
                    t2d,
                    max_depth=steps + 1,
                    max_topk=topk,
                    force_split=False,
                    block_v=bv,
                )
                pred_split, acc_split, num_split = self._run_kernel(
                    cands,
                    ret_idx,
                    nt,
                    ns,
                    coins,
                    coins_final,
                    tp,
                    dp,
                    dp_row,
                    t2d,
                    max_depth=steps + 1,
                    max_topk=topk,
                    force_split=True,
                    block_v=bv,
                )
                # Split (with first-spine precompute) vs single-CTA bitwise equality.
                self.assertTrue(torch.equal(pred_single, pred_split))
                self.assertTrue(torch.equal(acc_single, acc_split))
                self.assertTrue(torch.equal(num_single, num_split))

                if t2d is not None:
                    dp_full = torch.zeros(
                        (bs, dp.shape[1], vocab), dtype=torch.float32, device=dp.device
                    )
                    dp_full.index_copy_(-1, hot_ids, dp)
                    pred_full, acc_full, num_full = self._run_kernel(
                        cands,
                        ret_idx,
                        nt,
                        ns,
                        coins,
                        coins_final,
                        tp,
                        dp_full,
                        dp_row,
                        None,
                        max_depth=steps + 1,
                        max_topk=topk,
                        force_split=False,
                        block_v=bv,
                    )
                    self.assertTrue(torch.equal(pred_single, pred_full))
                    self.assertTrue(torch.equal(acc_single, acc_full))
                    self.assertTrue(torch.equal(num_single, num_full))
                else:
                    dp_full = dp

                for b in range(bs):
                    ref_nodes, ref_bonus = _python_hsd_verify_one(
                        cands[b].cpu().tolist(),
                        nt[b].cpu().tolist(),
                        ns[b].cpu().tolist(),
                        coins[b].cpu().tolist(),
                        float(coins_final[b].item()),
                        tp[b].cpu(),
                        dp_full[b].cpu(),
                        dp_row[b].cpu().tolist(),
                    )
                    k_acc = int(num_single[b].item())
                    self.assertEqual(k_acc, len(ref_nodes))
                    got_nodes = [
                        int(acc_single[b, j].item()) - int(ret_idx[b, 0].item())
                        for j in range(1, k_acc + 1)
                    ]
                    self.assertEqual(got_nodes, ref_nodes)
                    last_global = int(acc_single[b, k_acc].item())
                    self.assertEqual(int(pred_single[last_global].item()), ref_bonus)

    def test_first_spine_mass_all_early_exit_paths(self):
        """Exercise every branch of _tree_hsd_first_spine_mass_kernel in one batch."""
        # Depth-4 tree (root 0, first spine 1->3->5->7, plus sibling 2 of root,
        # sibling 4 of node 3, sibling 6 of node 5, sibling 8 of node 7).
        # Node 5 has 2 children (7, 8) for all reqs EXCEPT req 2 where 8 is truncated.
        bs, nd, vocab = 6, 9, 65
        cands = torch.tensor(
            [[0, 1, 2, 3, 4, 5, 6, 7, 8]] * bs, dtype=torch.int64, device="cuda"
        )
        ret_idx = torch.arange(bs * nd, dtype=torch.int64, device="cuda").view(bs, nd)
        children_full = [[1, 2], [3, 4], [], [5, 6], [], [7, 8], [], [], []]
        children_trunc = [[1, 2], [3, 4], [], [5], [], [7, 8], [], [], []]
        nt_rows, ns_rows = [], []
        for b in range(bs):
            nt_b, ns_b = _build_tree_links(children_trunc if b == 2 else children_full)
            nt_rows.append(nt_b)
            ns_rows.append(ns_b)
        nt = torch.tensor(nt_rows, dtype=torch.int64, device="cuda")
        ns = torch.tensor(ns_rows, dtype=torch.int64, device="cuda")
        dp_row = torch.tensor(
            [[0, 1, -1, 2, -1, 3, -1, -1, -1]] * bs, dtype=torch.int32, device="cuda"
        )

        # Base distributions with distinct densities.
        dp = torch.full((bs, 4, vocab), 1.0 / vocab, dtype=torch.float32, device="cuda")
        tp = torch.full(
            (bs, nd, vocab), 1.0 / vocab, dtype=torch.float32, device="cuda"
        )

        def set_peaked(b, node, tok, val):
            tp[b, node].fill_((1.0 - val) / (vocab - 1))
            tp[b, node, tok] = val

        def set_q(b, row, tok, val):
            dp[b, row].fill_((1.0 - val) / (vocab - 1))
            dp[b, row, tok] = val

        # Req 0: Full-spine accept (rho_4 == 1.0, coin_g = 0.2 < 1.0).
        for node, row, tok in ((0, 0, 1), (1, 1, 3), (3, 2, 5), (5, 3, 7)):
            set_peaked(0, node, tok, 0.4)
            set_q(0, row, tok, 0.2)

        # Req 1: rho_3 >= 1.0 with next_sib >= 0 (node 5 has sibling 8 -> wait,
        # at j=3, w=node 5, tried=node 7, next_sib=node 8 >= 0!), rho_4 < coin_g.
        set_peaked(1, 0, 1, 0.4)
        set_q(1, 0, 1, 0.2)
        set_peaked(1, 1, 3, 0.4)
        set_q(1, 1, 3, 0.2)
        set_peaked(1, 3, 5, 0.4)
        set_q(1, 2, 5, 0.2)
        set_peaked(1, 5, 7, 0.01)
        set_q(1, 3, 7, 0.5)

        # Req 2: rho_2 >= 1.0 with next_sib == -1 (node 3 has ONLY child 5).
        set_peaked(2, 0, 1, 0.4)
        set_q(2, 0, 1, 0.2)
        set_peaked(2, 1, 3, 0.4)
        set_q(2, 1, 3, 0.2)
        set_peaked(2, 3, 5, 0.01)
        set_q(2, 2, 5, 0.5)

        # Req 3: 0 < rho_2 < 1 and coin_2 >= rho_2 (skip prefix 2), stops at prefix 1.
        set_peaked(3, 0, 1, 0.15)
        set_q(3, 0, 1, 0.30)  # rho_1 = 0.5
        set_peaked(3, 1, 3, 0.10)
        set_q(3, 1, 3, 0.25)  # rho_2 = 0.2
        set_peaked(3, 3, 5, 0.01)
        set_q(3, 2, 5, 0.50)

        # Req 4: top_p-zeroed target at level 2 (P[node 1, tok 3] == 0.0 -> rho_2=rho_3=rho_4=0).
        set_peaked(4, 0, 1, 0.20)
        set_q(4, 0, 1, 0.30)  # rho_1 = 2/3
        tp[4, 1, 3] = 0.0
        tp[4, 1] /= tp[4, 1].sum()

        # Req 5: All backward levels fail -> stop at position 0, try sibling 2 of root!
        set_peaked(5, 0, 1, 0.05)
        set_q(5, 0, 1, 0.40)  # rho_1 = 0.125
        set_peaked(5, 0, 2, 0.50)  # sibling 2 will accept on second spine!

        coins = torch.full((bs, nd), 0.95, dtype=torch.float32, device="cuda")
        coins[0, 7] = 0.20  # req 0 full accept
        coins[1, 7] = 0.90  # req 1 fail full, stop at j=3 (rho_3 >= 1)
        coins[1, 8] = 0.01  # req 1 accept sibling 8 on second spine
        coins[2, 7] = 0.90  # req 2 fail full, stop at j=2 (rho_2 >= 1, no sib)
        coins[3, 7] = 0.90  # req 3 fail full
        coins[3, 5] = 0.90  # req 3 fail j=3
        coins[3, 3] = 0.90  # req 3 coin_2 >= rho_2 -> skip j=2
        coins[3, 1] = 0.05  # req 3 coin_1 < rho_1 -> stop at j=1
        coins[4, 7] = 0.90
        coins[4, 1] = 0.05  # req 4 stop at j=1 despite zeroed level 2
        coins[5, 7] = 0.90
        coins[5, 1] = 0.90  # req 5 fail j=1 -> stop at pos 0
        coins[5, 2] = 0.05  # req 5 accept root sibling 2 on spine 2
        coins_final = torch.full((bs,), 0.42, dtype=torch.float32, device="cuda")

        p_s, a_s, n_s = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            None,
            max_depth=5,
            max_topk=2,
            force_split=False,
            block_v=16,
        )
        p_p, a_p, n_p = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            None,
            max_depth=5,
            max_topk=2,
            force_split=True,
            block_v=16,
        )
        self.assertTrue(torch.equal(p_s, p_p))
        self.assertTrue(torch.equal(a_s, a_p))
        self.assertTrue(torch.equal(n_s, n_p))

        # Check expected accept lengths & exact match with Python reference.
        self.assertEqual(n_s[0].item(), 4)  # full spine
        self.assertEqual(n_s[1].item(), 4)  # j=3 + sibling 8
        self.assertEqual(n_s[2].item(), 2)  # j=2 no sibling
        self.assertEqual(n_s[5].item(), 1)  # root sibling 2
        for b in range(bs):
            ref_nodes, ref_bonus = _python_hsd_verify_one(
                cands[b].cpu().tolist(),
                nt[b].cpu().tolist(),
                ns[b].cpu().tolist(),
                coins[b].cpu().tolist(),
                float(coins_final[b].item()),
                tp[b].cpu(),
                dp[b].cpu(),
                dp_row[b].cpu().tolist(),
            )
            k_acc = int(n_s[b].item())
            self.assertEqual(k_acc, len(ref_nodes))
            got_nodes = [
                int(a_s[b, j].item()) - int(ret_idx[b, 0].item())
                for j in range(1, k_acc + 1)
            ]
            self.assertEqual(got_nodes, ref_nodes)
            self.assertEqual(int(p_s[int(a_s[b, k_acc].item())].item()), ref_bonus)

    def test_topk1_chain_block_verification_equivalence(self):
        bs, steps, vocab = 8, 5, 257
        (cands, ret_idx, nt, ns, coins, coins_final, tp, dp, dp_row, _, _) = (
            _make_random_tree_batch(bs, steps, 1, vocab, seed=777)
        )
        tree_coins = torch.zeros_like(coins)
        tree_coins[:, 1:] = coins[:, :-1]

        p_chain = torch.full((bs * (steps + 1),), -1, dtype=torch.int32, device="cuda")
        a_chain = torch.full((bs, steps + 1), -1, dtype=torch.int32, device="cuda")
        n_chain = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        chain_speculative_sampling_triton(
            p_chain,
            a_chain,
            n_chain,
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            1.0,
            1.0,
            True,
            block_verification=True,
        )
        for split in (False, True):
            p_tree, a_tree, n_tree = self._run_kernel(
                cands,
                ret_idx,
                nt,
                ns,
                tree_coins,
                coins_final,
                tp,
                dp,
                dp_row,
                None,
                max_depth=steps + 1,
                max_topk=1,
                force_split=split,
            )
            self.assertTrue(torch.equal(p_tree, p_chain))
            self.assertTrue(torch.equal(a_tree, a_chain))
            self.assertTrue(torch.equal(n_tree, n_chain))

    def test_large_vocab_split_vs_single_and_cuda_graph_hsd(self):
        bs, steps, topk, vocab, hot_v = 4, 5, 4, 32773, 4096
        (cands, ret_idx, nt, ns, coins, coins_final, tp, dp, dp_row, _, t2d) = (
            _make_random_tree_batch(
                bs, steps, topk, vocab, hot_vocab=hot_v, truncate_leaves=9, seed=99
            )
        )
        coins_final[0] = 0.0
        coins_final[1] = 1.0 - 2**-24

        p_s, a_s, n_s = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_depth=steps + 1,
            max_topk=topk,
            force_split=False,
        )
        p_p, a_p, n_p = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_depth=steps + 1,
            max_topk=topk,
            force_split=True,
        )
        self.assertTrue(torch.equal(p_s, p_p))
        self.assertTrue(torch.equal(a_s, a_p))
        self.assertTrue(torch.equal(n_s, n_p))

        nd = cands.shape[1]
        g_pred = torch.full((bs * nd,), -1, dtype=torch.int32, device="cuda")
        g_acc = torch.full((bs, steps + 1), -1, dtype=torch.int32, device="cuda")
        g_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        tree_speculative_sampling_triton(
            g_pred,
            g_acc,
            g_num,
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_topk=topk,
            block_verification=True,
            _force_split=True,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tree_speculative_sampling_triton(
                g_pred,
                g_acc,
                g_num,
                cands,
                ret_idx,
                nt,
                ns,
                coins,
                coins_final,
                tp,
                dp,
                dp_row,
                t2d,
                max_topk=topk,
                block_verification=True,
                _force_split=True,
            )
        g_pred.fill_(-1)
        g_acc.fill_(-1)
        g_num.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(g_pred, p_p))
        self.assertTrue(torch.equal(g_acc, a_p))
        self.assertTrue(torch.equal(g_num, n_p))

    def test_gpu_monte_carlo_lossless_hsd_depth2_with_t2d(self):
        """120K depth-2 trees verify exact joint (x_1, x_2) and Tree HSD >= RRSw."""
        torch.manual_seed(321)
        n_trials = 120_000
        vocab, hot_v, topk = 6, 4, 2
        hot_ids = torch.tensor([0, 1, 2, 4], dtype=torch.int64, device="cuda")
        t2d = torch.full((vocab,), -1, dtype=torch.int32, device="cuda")
        t2d[hot_ids] = torch.arange(hot_v, dtype=torch.int32, device="cuda")

        p0 = torch.tensor(
            [0.30, 0.25, 0.18, 0.12, 0.09, 0.06], dtype=torch.float32, device="cuda"
        )
        p1 = torch.tensor(
            [
                [0.40, 0.00, 0.25, 0.15, 0.12, 0.08],
                [0.10, 0.45, 0.20, 0.10, 0.10, 0.05],
                [0.20, 0.25, 0.25, 0.15, 0.10, 0.05],
                [0.25, 0.20, 0.15, 0.15, 0.15, 0.10],
                [0.15, 0.30, 0.20, 0.15, 0.10, 0.10],
                [0.20, 0.20, 0.20, 0.20, 0.10, 0.10],
            ],
            dtype=torch.float32,
            device="cuda",
        )
        q0 = torch.tensor([0.45, 0.30, 0.15, 0.10], dtype=torch.float32, device="cuda")
        q1 = torch.tensor(
            [
                [0.55, 0.25, 0.12, 0.08],
                [0.15, 0.55, 0.20, 0.10],
                [0.30, 0.30, 0.25, 0.15],
                [0.40, 0.25, 0.20, 0.15],
                [0.25, 0.35, 0.25, 0.15],
                [0.30, 0.30, 0.20, 0.20],
            ],
            dtype=torch.float32,
            device="cuda",
        )

        def draw_wor2(q_rows):
            g = -torch.empty_like(q_rows).exponential_(1.0).clamp_min_(1e-30).log()
            return hot_ids[(q_rows.log() + g).topk(topk, dim=-1).indices]

        lvl1 = draw_wor2(q0.unsqueeze(0).expand(n_trials, -1))  # (N, 2)
        lvl2_a = draw_wor2(q1[lvl1[:, 0]])  # (N, 2)
        lvl2_b = draw_wor2(q1[lvl1[:, 1]])  # (N, 2)

        # Tree nodes: 0=root, 1=lvl1[0], 2=lvl1[1], 3,4=kids(1), 5,6=kids(2).
        cands = torch.cat(
            [
                torch.zeros((n_trials, 1), dtype=torch.int64, device="cuda"),
                lvl1,
                lvl2_a,
                lvl2_b,
            ],
            dim=1,
        )
        nd = 7
        ret_idx = torch.arange(n_trials * nd, dtype=torch.int64, device="cuda").view(
            n_trials, nd
        )
        nt = (
            torch.tensor([[1, 3, 5, -1, -1, -1, -1]], dtype=torch.int64, device="cuda")
            .expand(n_trials, -1)
            .contiguous()
        )
        ns = (
            torch.tensor([[-1, 2, -1, 4, -1, 6, -1]], dtype=torch.int64, device="cuda")
            .expand(n_trials, -1)
            .contiguous()
        )
        dp_row = (
            torch.tensor([[0, 1, 2, -1, -1, -1, -1]], dtype=torch.int32, device="cuda")
            .expand(n_trials, -1)
            .contiguous()
        )
        tp = torch.empty((n_trials, nd, vocab), dtype=torch.float32, device="cuda")
        tp[:, 0] = p0
        tp[:, 1] = p1[lvl1[:, 0]]
        tp[:, 2] = p1[lvl1[:, 1]]
        tp[:, 3:] = p0  # leaf bonus (unused for (x_1, x_2))
        dp = torch.stack(
            [q0.unsqueeze(0).expand(n_trials, -1), q1[lvl1[:, 0]], q1[lvl1[:, 1]]],
            dim=1,
        )
        coins = torch.rand((n_trials, nd), device="cuda")
        coins_final = torch.rand((n_trials,), device="cuda")

        pred_hsd, acc_hsd, num_hsd = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_depth=3,
            max_topk=topk,
            block_verification=True,
            force_split=False,
        )
        _, _, num_rrsw = self._run_kernel(
            cands,
            ret_idx,
            nt,
            ns,
            coins,
            coins_final,
            tp,
            dp,
            dp_row,
            t2d,
            max_depth=3,
            max_topk=topk,
            block_verification=False,
            force_split=False,
        )

        # Reconstruct emitted (x_1, x_2) from pred_hsd and acc_hsd.
        x1 = pred_hsd[acc_hsd[:, 0]].to(torch.int64)
        # When num_hsd == 0, only x_1 was emitted; draw x_2 ~ p1[x_1] to check joint.
        x2_from_target = torch.multinomial(p1[x1], 1).squeeze(-1)
        x2_from_tree = pred_hsd[acc_hsd[:, 1].clamp_min(0)].to(torch.int64)
        x2 = torch.where(num_hsd >= 1, x2_from_tree, x2_from_target)

        flat_pair = x1 * vocab + x2
        emp_joint = (
            torch.bincount(flat_pair, minlength=vocab * vocab)
            .double()
            .view(vocab, vocab)
            / n_trials
        )
        expected_joint = p0.double()[:, None] * p1.double()
        se = (expected_joint * (1.0 - expected_joint) / n_trials).sqrt().max()
        self.assertLess(
            float((emp_joint - expected_joint).abs().max()), 4.5 * float(se)
        )
        # Tree HSD dominates or matches RRSw accept length on identical sampled trees.
        self.assertGreaterEqual(
            float(num_hsd.float().mean().item()),
            float(num_rrsw.float().mean().item()) - 0.01,
        )

    def test_low_temperature_sharp_q_hsd_sibling_fallback(self):
        """Sharp low-T distributions where q(top0) rounds to fp32 1.0 must still
        evaluate siblings in BOTH pos-0 rejection and stopped_j >= 1 transitions."""
        # Depth-2 tree (5 nodes):
        # root 0 -> children [1, 2]; node 1 -> children [3, 4].
        bs, nd, vocab, hot_v = 2, 5, 32, 8
        hot_ids = torch.tensor([2, 5, 9, 13, 17, 21, 25, 29], device="cuda")
        t2d = torch.full((vocab,), -1, dtype=torch.int32, device="cuda")
        t2d[hot_ids] = torch.arange(hot_v, dtype=torch.int32, device="cuda")

        # Node tokens: root=0, n1=2, n2=5, n3=9, n4=13.
        cands = torch.tensor([[0, 2, 5, 9, 13]] * bs, dtype=torch.int64, device="cuda")
        ret_idx = torch.arange(bs * nd, dtype=torch.int64, device="cuda").view(bs, nd)
        nt, ns = _build_tree_links([[1, 2], [3, 4], [], [], []])
        nt_t = torch.tensor([nt] * bs, dtype=torch.int64, device="cuda")
        ns_t = torch.tensor([ns] * bs, dtype=torch.int64, device="cuda")
        dp_row = torch.tensor(
            [[0, 1, -1, -1, -1]] * bs, dtype=torch.int32, device="cuda"
        )

        # Row 0 (root): q(tok 2) == 1.0f, q(tok 5) = 2e-9f.
        # Row 1 (node 1): q(tok 9) == 1.0f, q(tok 13) = 2e-9f.
        dp_hot = torch.zeros((bs, 2, hot_v), dtype=torch.float32, device="cuda")
        dp_hot[:, 0, 0] = 1.0
        dp_hot[:, 0, 1] = 2e-9
        dp_hot[:, 1, 2] = 1.0
        dp_hot[:, 1, 3] = 2e-9
        dp_full = torch.zeros((bs, 2, vocab), dtype=torch.float32, device="cuda")
        dp_full.index_copy_(-1, hot_ids, dp_hot)

        tp = torch.zeros((bs, nd, vocab), dtype=torch.float32, device="cuda")
        # Req 0: pos-0 rejection at root -> accepts root sibling 2 (tok 5), bonus 17.
        tp[0, 0, 5] = 1.0
        tp[0, 2, 17] = 1.0
        # Req 1: accepts node 1 (tok 2) via stopped_j=1 (rho_1 == 1.0, rho_2 == 0),
        # transitions to node 1's sibling 4 (tok 13) despite q(tok 9)==1.0f, bonus 21.
        tp[1, 0, 2] = 1.0
        tp[1, 1, 13] = 1.0
        tp[1, 4, 21] = 1.0

        coins = torch.full((bs, nd), 0.5, dtype=torch.float32, device="cuda")
        coins_final = torch.full((bs,), 0.5, dtype=torch.float32, device="cuda")

        for use_t2d in (False, True):
            for split in (False, True):
                pred, acc, num = self._run_kernel(
                    cands,
                    ret_idx,
                    nt_t,
                    ns_t,
                    coins,
                    coins_final,
                    tp,
                    dp_hot if use_t2d else dp_full,
                    dp_row,
                    t2d if use_t2d else None,
                    max_depth=3,
                    max_topk=2,
                    block_verification=True,
                    force_split=split,
                    block_v=16,
                )
                self.assertEqual(num.tolist(), [1, 2])
                self.assertEqual(pred[0].item(), 5)
                self.assertEqual(pred[2].item(), 17)
                self.assertEqual(pred[5].item(), 2)
                self.assertEqual(pred[6].item(), 13)
                self.assertEqual(pred[9].item(), 21)


if __name__ == "__main__":
    unittest.main()
