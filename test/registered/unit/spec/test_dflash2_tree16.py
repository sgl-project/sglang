"""Invariants for calibrated DFlash-2 Tree-16 drafting, verification, and compaction.

Guards: bilinear beta0/beta_deep edge scaling, prefix optimality and deterministic
tie-breaks, UNUSED_PARENT (-2) padding under NaNs/OOB IDs, SGLang tree metadata
and HostVerifyTree parity, greedy and target-only sampled verification losslessness,
hazard-free winning-path compaction, Tree-16 >= Bellman >= Greedy dominance, and
ServerArgs resolution and fallback blockers.
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.models.dflash import CandidateSelector
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_tree import (
    TREE_MAX_ROWS,
    TREE_MAX_W,
    UNUSED_PARENT,
    bellman_from_scores_ref,
    build_tree_from_scores_ref,
    emit_tree_verify_metadata_ref,
    verify_tree_sampled_target_only_torch,
)
from sglang.srt.speculative.dflash_utils import resolve_dflash_tree_verify_blocker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _make_random_lattice(
    rng: random.Random,
    num_rows: int = TREE_MAX_ROWS,
    top_k: int = 16,
    vocab: int = 500,
):
    cand_ids = []
    cand_scores = []
    for _ in range(num_rows):
        ids = rng.sample(range(vocab), top_k)
        sc = [rng.gauss(0.0, 2.0) for _ in range(top_k)]
        pairs = sorted(zip(ids, sc), key=lambda x: (-x[1], x[0]))
        cand_ids.append([p[0] for p in pairs])
        cand_scores.append([p[1] for p in pairs])
    scores = []
    for r in range(num_rows):
        if r == 0:
            row = [rng.gauss(0.0, 2.5) for _ in range(top_k)]
            scores.append([row] + [[0.0] * top_k for _ in range(top_k - 1)])
        else:
            scores.append(
                [[rng.gauss(0.0, 2.5) for _ in range(top_k)] for _ in range(top_k)]
            )
    return cand_ids, cand_scores, scores


def _softmax_row(raw_scores, inv_tau):
    mx = max(x * inv_tau for x in raw_scores)
    exps = [math.exp(x * inv_tau - mx) for x in raw_scores]
    s = sum(exps)
    return [e / s for e in exps]


def _greedy_chain_expected_accepted(cand_ids, scores, tau):
    inv_tau = 1.0 / max(0.1, min(10.0, tau))
    p0 = _softmax_row(scores[0][0], inv_tau)
    best_c = max(range(len(p0)), key=lambda c: (p0[c], -cand_ids[0][c]))
    cum = p0[best_c]
    expected = cum
    prev_c = best_c
    for r in range(1, len(cand_ids)):
        pr = _softmax_row(scores[r][prev_c], inv_tau)
        best_c = max(range(len(pr)), key=lambda c: (pr[c], -cand_ids[r][c]))
        cum *= pr[best_c]
        expected += cum
        prev_c = best_c
    return expected


def _verify_tree_greedy_parent(tree_toks, tree_parent, target_argmax, width):
    cur = 0
    accepted = 0
    src = [0]
    verified = [target_argmax[0]]
    while True:
        want = target_argmax[cur]
        match = -1
        for v in range(cur + 1, width):
            if tree_parent[v] == cur and tree_toks[v] == want:
                match = v
                break
        if match < 0:
            break
        accepted += 1
        src.append(match)
        verified.append(target_argmax[match])
        cur = match
    return accepted, verified, src


def _verify_tree_greedy_linked(cands, ret_idx, nxt_tok, nxt_sib, target_predict):
    cur = 0
    accepted = 0
    last_ret = ret_idx[0]
    acc_idx = [last_ret]
    predicts = [0] * len(cands)
    while True:
        nxt = nxt_tok[cur]
        matched = -1
        while nxt != -1:
            if cands[nxt] == target_predict[cur]:
                matched = nxt
                break
            nxt = nxt_sib[nxt]
        if matched == -1:
            break
        draft_ret = ret_idx[matched]
        predicts[last_ret] = cands[matched]
        accepted += 1
        acc_idx.append(draft_ret)
        last_ret = draft_ret
        cur = matched
    predicts[last_ret] = target_predict[cur]
    return accepted, [predicts[i] for i in acc_idx], acc_idx


class TestDFlash2Tree16CPU(CustomTestCase):
    def test_candidate_selector_calibrated_edge_weights(self):
        torch.manual_seed(101)
        bs, slots, top_k, rank, hidden_size, vocab = 2, 4, 4, 8, 12, 32
        sel = CandidateSelector(
            hidden_size=hidden_size,
            vocab_size=vocab,
            state_rank=rank,
            top_k=top_k,
        )
        sel.predecessor_codebook.copy_(torch.randn(vocab, rank, dtype=torch.float32))
        sel.successor_codebook.copy_(torch.randn(vocab, rank, dtype=torch.float32))
        sel.hidden_projection.weight.data.copy_(
            torch.randn(rank, hidden_size, dtype=torch.float32)
        )
        cand_ids = torch.randint(0, vocab, (bs, slots, top_k))
        unary = torch.randn(bs, slots, top_k, dtype=torch.float32)
        hidden = torch.randn(bs, slots, hidden_size, dtype=torch.float32)
        anchor = torch.randint(0, vocab, (bs,))

        stock = sel.build_lattice(
            candidate_ids=cand_ids,
            unary_logits=unary,
            hidden_states=hidden,
            anchor_token_ids=anchor,
            beta0=1.0,
            beta_deep=1.0,
        )
        default = sel.build_lattice(
            candidate_ids=cand_ids,
            unary_logits=unary,
            hidden_states=hidden,
            anchor_token_ids=anchor,
        )
        self.assertTrue(torch.equal(stock, default))

        unary_only = sel.build_lattice(
            candidate_ids=cand_ids,
            unary_logits=unary,
            hidden_states=hidden,
            anchor_token_ids=anchor,
            beta0=0.0,
            beta_deep=0.0,
        )
        torch.testing.assert_close(
            unary_only, unary[:, :, None].expand_as(stock), atol=1e-6, rtol=1e-6
        )

        cal = sel.build_lattice(
            candidate_ids=cand_ids,
            unary_logits=unary,
            hidden_states=hidden,
            anchor_token_ids=anchor,
            beta0=0.25,
            beta_deep=0.75,
        )
        edge = stock - unary[:, :, None]
        expected = torch.cat(
            [
                unary[:, :1, None] + 0.25 * edge[:, :1],
                unary[:, 1:, None] + 0.75 * edge[:, 1:],
            ],
            dim=1,
        )
        torch.testing.assert_close(cal, expected, atol=1e-6, rtol=1e-6)

    def test_tree_structural_and_prefix_invariants(self):
        rng = random.Random(2026)
        vocab = 500
        for width in (8, TREE_MAX_W):
            num_rows = width - 1
            for _ in range(40):
                cand_ids, cand_scores, scores = _make_random_lattice(
                    rng, num_rows=num_rows, top_k=16, vocab=vocab
                )
                anchor = rng.randrange(vocab)
                plan = build_tree_from_scores_ref(
                    cand_ids=cand_ids,
                    cand_scores=cand_scores,
                    scores=scores,
                    anchor_id=anchor,
                    vocab_size=vocab,
                    tau=1.5,
                    gamma=1.0,
                    max_w=width,
                )
                self.assertEqual(plan.count, width)
                self.assertEqual(plan.token_ids[0], anchor)
                self.assertEqual(plan.parent[0], -1)
                self.assertEqual(plan.depth[0], 0)
                self.assertEqual(plan.attn_mask[0], 1)
                self.assertEqual(plan.node_prob[0], 1.0)
                seen = set()
                for v in range(1, width):
                    p = plan.parent[v]
                    self.assertTrue(0 <= p < v)
                    self.assertEqual(plan.depth[v], plan.depth[p] + 1)
                    self.assertEqual(plan.attn_mask[v], plan.attn_mask[p] | (1 << v))
                    self.assertEqual(plan.attn_mask[v] >> (v + 1), 0)
                    key = (p, plan.token_ids[v])
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    if v >= 2:
                        self.assertLessEqual(
                            plan.node_prob[v], plan.node_prob[v - 1] + 1e-12
                        )

    def test_tree_exhaustive_prefix_optimality(self):
        rng = random.Random(7)
        num_rows, top_k, vocab = 5, 4, 100
        tau = 1.5
        inv_tau = 1.0 / tau
        for trial in range(4):
            cand_ids, cand_scores, scores = _make_random_lattice(
                rng, num_rows=num_rows, top_k=top_k, vocab=vocab
            )
            p0 = _softmax_row(scores[0][0], inv_tau)
            prob = [
                [_softmax_row(scores[r][p], inv_tau) for p in range(top_k)]
                for r in range(1, num_rows)
            ]
            plan = build_tree_from_scores_ref(
                cand_ids=cand_ids,
                cand_scores=cand_scores,
                scores=scores,
                anchor_id=0,
                vocab_size=vocab,
                tau=tau,
                gamma=1.0,
                max_w=6,
            )
            for w in range(2, 7):
                best_opt = -1.0

                def dfs(nodes, frontier, start_idx, acc_sum):
                    nonlocal best_opt
                    if len(nodes) == w:
                        if acc_sum > best_opt:
                            best_opt = acc_sum
                        return
                    for idx in range(start_idx, len(frontier)):
                        _, cd, cc, cp = frontier[idx]
                        new_pos = len(nodes)
                        nodes.append((cd, cc, cp))
                        added = []
                        if cd < num_rows:
                            for nc in range(top_k):
                                added.append(
                                    (new_pos, cd + 1, nc, cp * prob[cd - 1][cc][nc])
                                )
                        frontier.extend(added)
                        dfs(nodes, frontier, idx + 1, acc_sum + cp)
                        del frontier[len(frontier) - len(added) :]
                        nodes.pop()

                dfs([(0, -1, 1.0)], [(0, 1, c, p0[c]) for c in range(top_k)], 0, 0.0)
                self.assertAlmostEqual(
                    sum(plan.node_prob[1:w]),
                    best_opt,
                    places=12,
                    msg=f"trial={trial} w={w}",
                )

    def test_tree_deterministic_tie_breaking(self):
        num_rows, top_k, vocab = 3, 4, 50
        cand_ids = [[20, 10, 30, 5] for _ in range(num_rows)]
        cand_scores = [[1.0] * top_k for _ in range(num_rows)]
        scores = [[[0.0] * top_k for _ in range(top_k)] for _ in range(num_rows)]
        plan = build_tree_from_scores_ref(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            scores=scores,
            anchor_id=1,
            vocab_size=vocab,
            tau=1.5,
            gamma=1.0,
            max_w=7,
        )
        self.assertEqual(plan.parent[1:5], [0, 0, 0, 0])
        self.assertEqual(plan.token_ids[1:5], [5, 10, 20, 30])
        self.assertEqual(plan.parent[5:7], [1, 1])
        self.assertEqual(plan.token_ids[5:7], [5, 10])

    def test_tree_unused_slot_padding_and_nans(self):
        vocab = 3
        cand_ids = [
            [0, 1, 99, 2],
            [1, 2, -1, 0],
            [0, 0, 0, 0],
            [2, 1, 0, 2],
        ]
        cand_scores = [
            [1.0, 0.5, 1.0, math.nan],
            [1.0, 0.5, 1.0, 0.1],
            [1.0, math.nan, math.nan, math.nan],
            [1.0, 0.5, 0.2, 0.1],
        ]
        scores = [
            [[2.0, 1.0, 9.0, 9.0]] + [[0.0] * 4 for _ in range(3)],
            [[1.0, 0.5, math.inf, 0.2] for _ in range(4)],
            [[1.0, math.nan, 0.0, 0.0] for _ in range(4)],
            [[0.5, 0.4, 0.3, 0.2] for _ in range(4)],
        ]
        plan = build_tree_from_scores_ref(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            scores=scores,
            anchor_id=999,
            vocab_size=vocab,
            cand_cnt=[4, 3, 0, 0],
            max_w=16,
        )
        self.assertEqual(plan.token_ids[0], 0)
        self.assertLess(plan.count, 16)
        for s in range(plan.count, 16):
            self.assertEqual(plan.parent[s], UNUSED_PARENT)
            self.assertEqual(plan.token_ids[s], 0)
            self.assertEqual(plan.attn_mask[s], 1 | (1 << s))

    def test_tau_ramp_and_logz_power_scaling(self):
        cand_ids = [[1, 2, 3, 4] for _ in range(3)]
        cand_scores = [[2.0, 1.0, 0.5, 0.1] for _ in range(3)]
        scores = [
            [[4.0, 1.0, 0.0, -1.0]] + [[0.0] * 4 for _ in range(3)],
            [[3.0, 1.0, 0.0, -1.0] for _ in range(4)],
            [[2.0, 1.0, 0.0, -1.0] for _ in range(4)],
        ]
        base = build_tree_from_scores_ref(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            scores=scores,
            anchor_id=0,
            vocab_size=10,
            tau=1.0,
            max_w=6,
        )
        ramped = build_tree_from_scores_ref(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            scores=scores,
            anchor_id=0,
            vocab_size=10,
            tau=1.0,
            tau_ramp=1.0,
            max_w=6,
        )
        # Depth-1 probabilities flatten with tau_ramp > 0.
        d1_base = [p for d, p in zip(base.depth[1:], base.node_prob[1:]) if d == 1]
        d1_ramp = [p for d, p in zip(ramped.depth[1:], ramped.node_prob[1:]) if d == 1]
        self.assertEqual(d1_base[0], d1_ramp[0])
        scaled = build_tree_from_scores_ref(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            scores=scores,
            anchor_id=0,
            vocab_size=10,
            tau=1.0,
            row_alpha=[0.25, 1.0, 1.0],
            logz_power=0.5,
            max_w=6,
        )
        self.assertAlmostEqual(scaled.node_prob[1], base.node_prob[1] * 0.5, places=10)

    def test_sglang_metadata_and_host_verify_tree_parity(self):
        rng = random.Random(55)
        cand_ids, cand_scores, scores = _make_random_lattice(rng, vocab=200)
        plan = build_tree_from_scores_ref(
            cand_ids=cand_ids,
            cand_scores=cand_scores,
            scores=scores,
            anchor_id=7,
            vocab_size=200,
        )
        for mode in (
            TreeMaskMode.QLEN_ONLY,
            TreeMaskMode.FULL_MASK,
            TreeMaskMode.QLEN_ONLY_BITPACKING,
        ):
            meta = emit_tree_verify_metadata_ref(
                plans=[plan],
                prefix_lens=[12],
                mask_mode=mode,
                width=TREE_MAX_W,
            )
            self.assertEqual(meta["draft_tokens"].shape, (1, TREE_MAX_W))
            self.assertEqual(meta["positions"].shape, (TREE_MAX_W,))
            if mode == TreeMaskMode.QLEN_ONLY:
                self.assertEqual(meta["custom_mask"].numel(), TREE_MAX_W * TREE_MAX_W)
            elif mode == TreeMaskMode.FULL_MASK:
                self.assertEqual(
                    meta["custom_mask"].numel(), TREE_MAX_W * (12 + TREE_MAX_W)
                )
            else:
                self.assertEqual(meta["custom_mask"].dtype, torch.uint16)
                self.assertEqual(meta["custom_mask"].numel(), TREE_MAX_W)

            ht = HostVerifyTree.from_host(
                meta["retrieve_next_token"],
                meta["retrieve_next_sibling"],
                meta["draft_tokens"],
            )
            prefixes = ht.uncommitted_output_ids([[99]])
            for v in range(TREE_MAX_W):
                chain = []
                cur = v
                while cur > 0:
                    chain.append(plan.token_ids[cur])
                    cur = plan.parent[cur]
                chain.reverse()
                self.assertEqual(prefixes[v], [99] + chain)

    def test_greedy_parent_vs_sglang_linked_list_parity(self):
        rng = random.Random(99)
        for _ in range(30):
            cand_ids, cand_scores, scores = _make_random_lattice(rng, vocab=40)
            plan = build_tree_from_scores_ref(
                cand_ids=cand_ids,
                cand_scores=cand_scores,
                scores=scores,
                anchor_id=3,
                vocab_size=40,
            )
            meta = emit_tree_verify_metadata_ref(
                plans=[plan],
                prefix_lens=[5],
                mask_mode=TreeMaskMode.QLEN_ONLY,
                width=TREE_MAX_W,
            )
            target_argmax = [rng.randrange(40) for _ in range(TREE_MAX_W)]
            # Force occasional deep matches.
            if rng.random() < 0.7:
                v = 0
                for _ in range(rng.randint(1, 5)):
                    children = [
                        c for c in range(v + 1, TREE_MAX_W) if plan.parent[c] == v
                    ]
                    if not children:
                        break
                    nxt = rng.choice(children)
                    target_argmax[v] = plan.token_ids[nxt]
                    v = nxt
            a1, t1, idx1 = _verify_tree_greedy_parent(
                plan.token_ids, plan.parent, target_argmax, TREE_MAX_W
            )
            a2, t2, idx2 = _verify_tree_greedy_linked(
                meta["draft_tokens"][0].tolist(),
                meta["retrieve_index"][0].tolist(),
                meta["retrieve_next_token"][0].tolist(),
                meta["retrieve_next_sibling"][0].tolist(),
                target_argmax,
            )
            self.assertEqual((a1, t1, idx1), (a2, t2, idx2))

    def test_sampled_verify_lossless_and_onehot(self):
        # 2-child root: children tokens 1 and 2; vocab 5.
        candidates = torch.tensor([[0, 1, 2]], dtype=torch.int64)
        ret_idx = torch.tensor([[0, 1, 2]], dtype=torch.int64)
        nxt_tok = torch.tensor([[1, -1, -1]], dtype=torch.int64)
        nxt_sib = torch.tensor([[-1, 2, -1]], dtype=torch.int64)
        probs = torch.tensor(
            [[[0.10, 0.35, 0.25, 0.20, 0.10]] * 3], dtype=torch.float32
        )
        rng = random.Random(1234)
        counts = [0] * 5
        draws = 20000
        for _ in range(draws):
            pred = torch.zeros(3, dtype=torch.int32)
            acc_idx = torch.full((1, 3), -1, dtype=torch.int32)
            acc_num = torch.zeros(1, dtype=torch.int32)
            u = torch.tensor([[rng.random(), rng.random(), rng.random()]])
            uf = torch.tensor([rng.random()])
            verify_tree_sampled_target_only_torch(
                predicts=pred,
                accept_index=acc_idx,
                accept_token_num=acc_num,
                candidates=candidates,
                retrieve_index=ret_idx,
                retrieve_next_token=nxt_tok,
                retrieve_next_sibling=nxt_sib,
                uniform_samples=u,
                uniform_samples_for_final_sampling=uf,
                target_probs=probs,
            )
            counts[int(pred[int(acc_idx[0, 0])].item())] += 1
        target_row = probs[0, 0].tolist()
        tv = 0.5 * sum(abs(counts[v] / draws - target_row[v]) for v in range(5))
        self.assertLess(tv, 0.02)

        # One-hot parity check on leaf rejection residual.
        one_hot = torch.zeros_like(probs)
        one_hot[0, 0, 3] = 1.0
        one_hot[0, 1, 4] = 1.0
        one_hot[0, 2, 0] = 1.0
        pred = torch.zeros(3, dtype=torch.int32)
        acc_idx = torch.full((1, 3), -1, dtype=torch.int32)
        acc_num = torch.zeros(1, dtype=torch.int32)
        verify_tree_sampled_target_only_torch(
            predicts=pred,
            accept_index=acc_idx,
            accept_token_num=acc_num,
            candidates=candidates,
            retrieve_index=ret_idx,
            retrieve_next_token=nxt_tok,
            retrieve_next_sibling=nxt_sib,
            uniform_samples=torch.tensor([[0.5, 0.5, 0.5]]),
            uniform_samples_for_final_sampling=torch.tensor([0.5]),
            target_probs=one_hot,
        )
        self.assertEqual(int(acc_num[0].item()), 0)
        self.assertEqual(int(pred[0].item()), 3)

    def test_compaction_hazard_free_topological_paths(self):
        rng = random.Random(42)
        for _ in range(40):
            cand_ids, cand_scores, scores = _make_random_lattice(rng, vocab=50)
            plan = build_tree_from_scores_ref(
                cand_ids=cand_ids,
                cand_scores=cand_scores,
                scores=scores,
                anchor_id=1,
                vocab_size=50,
            )
            leaf = rng.randrange(TREE_MAX_W)
            path = []
            cur = leaf
            while cur >= 0:
                path.append(cur)
                cur = plan.parent[cur]
            path.reverse()
            for i, src in enumerate(path):
                self.assertGreaterEqual(src, i)
            slots = list(range(100, 100 + TREE_MAX_W))
            ref = [slots[s] for s in path]
            inplace = list(slots)
            for i, s in enumerate(path):
                inplace[i] = inplace[s]
            self.assertEqual(inplace[: len(path)], ref)

    def test_expected_acceptance_dominance(self):
        rng = random.Random(314)
        for _ in range(25):
            cand_ids, cand_scores, scores = _make_random_lattice(rng, vocab=200)
            plan = build_tree_from_scores_ref(
                cand_ids=cand_ids,
                cand_scores=cand_scores,
                scores=scores,
                anchor_id=0,
                vocab_size=200,
                tau=1.5,
            )
            _, bellman_surv = bellman_from_scores_ref(
                cand_ids=cand_ids,
                cand_scores=cand_scores,
                scores=scores,
                anchor_id=0,
                vocab_size=200,
                tau=1.5,
                viterbi_log=False,
            )
            e_tree = sum(plan.node_prob[1:])
            e_bellman = sum(bellman_surv[1:])
            e_greedy = _greedy_chain_expected_accepted(cand_ids, scores, 1.5)
            self.assertGreaterEqual(e_bellman + 1e-12, e_greedy)
            self.assertGreaterEqual(e_tree + 1e-12, e_bellman)

    @patch("sglang.srt.arg_groups.speculative_hook.current_platform", CudaSRTPlatform())
    def test_server_args_resolution_and_blocker_matrix(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            draft_dir = Path(tmpdir)
            (draft_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3",
                        "architectures": ["DFlash2DraftModel"],
                        "dflash_config": {
                            "block_size": 16,
                            "selector_rank": 256,
                            "selector_top_k": 16,
                        },
                    }
                ),
                encoding="utf-8",
            )
            base = dict(
                model_path="Qwen/Qwen3-8B",
                device="cuda",
                speculative_algorithm="DFLASH",
                speculative_draft_model_path=str(draft_dir),
                speculative_num_draft_tokens=16,
            )

            def _resolve(**extra):
                cfg = ServerArgs(**base, **extra)
                handle_speculative_decoding(cfg)
                return resolving_view(cfg)

            cfg_g = _resolve()
            self.assertEqual(cfg_g.speculative_dflash_selector, "greedy")
            self.assertEqual(cfg_g.speculative_dflash_tau, 1.0)
            self.assertEqual(cfg_g.speculative_dflash_beta0, 1.0)
            self.assertEqual(cfg_g.speculative_dflash_beta_deep, 1.0)
            self.assertEqual(cfg_g.speculative_eagle_topk, 1)

            cfg_t = _resolve(speculative_dflash_selector="tree")
            self.assertEqual(cfg_t.speculative_dflash_tau, 1.5)
            self.assertEqual(cfg_t.speculative_dflash_beta0, 0.5)
            self.assertEqual(cfg_t.speculative_dflash_beta_deep, 0.5)
            self.assertEqual(cfg_t.speculative_dflash_gamma, 1.0)
            # Global eagle_topk stays 1 so draft attention remains flat bidirectional.
            self.assertEqual(cfg_t.speculative_eagle_topk, 1)

            with pytest.raises(ValueError, match="speculative-dflash-tau"):
                _resolve(speculative_dflash_tau=0.01)
            with pytest.raises(ValueError, match="speculative-dflash-gamma"):
                _resolve(speculative_dflash_gamma=1.5)

        ok_cfg = SimpleNamespace(
            dflash_config={"selector_rank": 256, "selector_top_k": 16, "block_size": 16}
        )
        no_sel_cfg = SimpleNamespace(dflash_config={"block_size": 16})
        self.assertIsNone(
            resolve_dflash_tree_verify_blocker(
                selector_mode="tree",
                is_draft_worker=False,
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                block_size=16,
                model_config=None,
                draft_hf_config=ok_cfg,
                attn_backend_name="FlashInferAttnBackend",
                page_size=1,
            )
        )
        self.assertIsNotNone(
            resolve_dflash_tree_verify_blocker(
                selector_mode="tree",
                is_draft_worker=True,
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                block_size=16,
                model_config=None,
                draft_hf_config=ok_cfg,
                attn_backend_name="FlashInferAttnBackend",
                page_size=1,
            )
        )
        self.assertIsNotNone(
            resolve_dflash_tree_verify_blocker(
                selector_mode="tree",
                is_draft_worker=False,
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                block_size=32,
                model_config=None,
                draft_hf_config=ok_cfg,
                attn_backend_name="TritonAttnBackend",
                page_size=1,
            )
        )
        self.assertIsNotNone(
            resolve_dflash_tree_verify_blocker(
                selector_mode="tree",
                is_draft_worker=False,
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                block_size=16,
                model_config=None,
                draft_hf_config=no_sel_cfg,
                attn_backend_name="FlashInferAttnBackend",
                page_size=1,
            )
        )
        self.assertIsNotNone(
            resolve_dflash_tree_verify_blocker(
                selector_mode="tree",
                is_draft_worker=False,
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                block_size=16,
                model_config=None,
                draft_hf_config=ok_cfg,
                attn_backend_name="FlashInferAttnBackend",
                page_size=1,
                need_mamba_verify_commit=True,
            )
        )


class TestDFlash2Tree16ReviewFixes(CustomTestCase):
    def test_triton_swa_blocked_fail_closed(self):
        ok_cfg = SimpleNamespace(
            dflash_config={"selector_rank": 256, "selector_top_k": 16, "block_size": 16}
        )
        for swa in (2048, 0):
            model_cfg = SimpleNamespace(
                get_attention_sliding_window_size=lambda s=swa: s
            )
            with patch(
                "sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None
            ):
                reason = resolve_dflash_tree_verify_blocker(
                    selector_mode="tree",
                    is_draft_worker=False,
                    spec_algorithm=SpeculativeAlgorithm.DFLASH,
                    block_size=16,
                    model_config=model_cfg,
                    draft_hf_config=ok_cfg,
                    attn_backend_name="TritonAttnBackend",
                    page_size=1,
                )
            self.assertIsNotNone(reason)
            self.assertIn("Triton", reason)

        for swa in (-1, None):
            model_cfg = SimpleNamespace(
                get_attention_sliding_window_size=lambda s=swa: s
            )
            with patch(
                "sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None
            ):
                self.assertIsNone(
                    resolve_dflash_tree_verify_blocker(
                        selector_mode="tree",
                        is_draft_worker=False,
                        spec_algorithm=SpeculativeAlgorithm.DFLASH,
                        block_size=16,
                        model_config=model_cfg,
                        draft_hf_config=ok_cfg,
                        attn_backend_name="TritonAttnBackend",
                        page_size=1,
                    )
                )

    def test_flash_attn_tree_verify_gates(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        def make_stub(use_tree: bool):
            return SimpleNamespace(
                fa_impl_ver=4,
                runner_ids=SimpleNamespace(reads_are_translated=True),
                topk=0,
                _use_target_tree_verify=use_tree,
                speculative_num_draft_tokens=16,
                speculative_num_steps=1,
                speculative_step_id=0,
            )

        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            encoder_lens=None,
            ragged_verify_layout=None,
        )
        self.assertFalse(
            FlashAttentionBackend._capture_unified_verify_metadata(make_stub(True), fb)
        )
        self.assertTrue(
            FlashAttentionBackend._capture_unified_verify_metadata(make_stub(False), fb)
        )
        self.assertEqual(
            FlashAttentionBackend._spec_read_seq_len_delta(
                make_stub(True), ForwardMode.TARGET_VERIFY, object()
            ),
            0,
        )
        self.assertEqual(
            FlashAttentionBackend._spec_read_seq_len_delta(
                make_stub(False), ForwardMode.TARGET_VERIFY, object()
            ),
            16,
        )

    def test_flash_attn_apply_cuda_graph_handles_none_custom_mask(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        bs, width = 1, 4
        normal_meta = SimpleNamespace(
            cache_seqlens_int32=torch.zeros(bs, dtype=torch.int32),
            cu_seqlens_k=torch.zeros(bs + 1, dtype=torch.int32),
            page_table=torch.zeros((bs, 8), dtype=torch.int32),
            max_seq_len_k=0,
        )
        expand_meta = SimpleNamespace(
            cache_seqlens_int32=torch.full((bs * width,), 7, dtype=torch.int32),
            cu_seqlens_k=torch.zeros(bs * width + 1, dtype=torch.int32),
            page_table=torch.full((bs * width, width), 9, dtype=torch.int32),
        )
        backend = SimpleNamespace(
            _use_target_tree_verify=True,
            target_verify_metadata_topk_normal={bs: normal_meta},
            target_verify_metadata_topk_expand={bs: expand_meta},
            max_kv_len=8,
            req_to_token=torch.zeros((2, 8), dtype=torch.int32),
            page_size=1,
            speculative_num_draft_tokens=width,
            has_swa=False,
        )
        spec_info = SimpleNamespace(custom_mask=None, positions=None)
        with (
            patch(
                "sglang.srt.layers.attention.flashattention_backend.build_trtllm_mha_page_table"
            ),
            patch(
                "sglang.srt.layers.attention.flashattention_backend.prepare_tree_spec_metadata",
                side_effect=AssertionError("must not call with custom_mask=None"),
            ),
        ):
            FlashAttentionBackend._apply_cuda_graph_metadata(
                backend,
                plan=None,
                bs=bs,
                req_pool_indices=torch.zeros(bs, dtype=torch.int32),
                seq_lens=torch.tensor([2], dtype=torch.int32),
                encoder_lens=None,
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=spec_info,
                ragged_verify_layout=None,
                seq_lens_cpu=None,
                out_cache_loc=None,
            )
        self.assertTrue(
            torch.equal(
                expand_meta.page_table, torch.zeros_like(expand_meta.page_table)
            )
        )
        self.assertTrue(
            torch.equal(
                expand_meta.cache_seqlens_int32,
                torch.zeros_like(expand_meta.cache_seqlens_int32),
            )
        )

    def test_muse_spark_fa3_guards_skip_tree_verify(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.layers.muse_spark.fused import glue
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        class _FakeFABackend(FlashAttentionBackend):
            def __init__(self, use_tree: bool):
                self.use_mla = False
                self.fa_impl_ver = 3
                self.topk = 0
                self._use_target_tree_verify = use_tree
                self.page_size = 1
                self.kv_cache_dtype = torch.float8_e4m3fn

        module = SimpleNamespace(
            _fused_attn=True,
            attn=SimpleNamespace(k_scale=None, v_scale=None),
        )
        self.assertFalse(glue._fa3_ok(module, _FakeFABackend(use_tree=True)))
        self.assertTrue(glue._fa3_ok(module, _FakeFABackend(use_tree=False)))

        spec = DFlashVerifyInput(
            draft_token=None,
            positions=None,
            draft_token_num=16,
            custom_mask=None,
            is_tree=True,
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec,
        )
        with (
            patch.object(glue, "is_cp_active", return_value=False),
            patch.object(
                glue,
                "_run_verify_attention",
                side_effect=AssertionError("must skip FA3 verify for tree input"),
            ),
        ):
            self.assertIsNone(glue.run_attention(module, None, None, fb))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
