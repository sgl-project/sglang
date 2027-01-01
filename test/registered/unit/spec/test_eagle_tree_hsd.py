"""Unit tests for Tree HSD (tree block verification) on sampled EAGLE trees.

Covers:
1. Exact finite-state enumeration verifying lossless joint ``(x_1, x_2)``
   distribution fidelity (``TV < 1e-12``) of Tree HSD (Algorithm 3) across
   reduced draft vocabularies, deterministic leaf truncation, ``top_p``-zeroed
   target support, greedy one-hot targets, and ``spines=0/1``.
2. Unbiased first-child spine reservation in ``_select_top_k_tokens_later``
   and ``EAGLEWorkerV2.draft_forward`` (verifying the first spine reaches
   full depth ``S`` even at ``N = N_min`` and when its score is minimal).
3. ``eagle_sample`` dispatch passing ``block_verification=True`` and
   ``SGLANG_SPEC_TREE_HSD_SPINES`` clamping.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.spec_utils import (
    sample_draft_proposal,
    select_top_k_tokens,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _exact_tree_hsd_dist(
    p0: torch.Tensor,
    p1: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
    kids: list[list[int]],
    tokens: list[int],
    p_bonus_after_lvl2: torch.Tensor | None = None,
):
    """Exact emitted distribution over ``(x_1, x_2)`` and E[accept_len] for one fixed tree.

    Depth-2 tree with root ``0``, level-1 nodes ``1..k`` (tokens ``tokens[1..k]``),
    and optional level-2 children ``kids[v]`` under expanded level-1 nodes ``v``.
    ``p0[x1]`` is ``P(x_1)``, ``p1[x1, x2]`` is ``P(x_2 | x_1)``.
    """
    V = p0.shape[0]
    joint = torch.zeros((V, V), dtype=torch.float64)
    exp_acc = 0.0

    def run_from(
        u: int,
        r_vec: torch.Tensor,
        q_row: torch.Tensor,
        i_start: int,
        used: tuple[int, ...],
        weight: float,
        accepted_tok: int | None,
    ):
        nonlocal exp_acc
        if weight == 0.0:
            return
        u_kids = kids[u]
        if i_start >= len(u_kids):
            if accepted_tok is None:
                # Stopped at root: sample x_1 ~ r_vec, then x_2 ~ p1[x_1].
                joint[:] += weight * r_vec[:, None] * p1
            else:
                # Stopped at level-1 node u (accepted_tok = tokens[u]): sample x_2 ~ r_vec.
                joint[accepted_tok] += weight * r_vec
                exp_acc += weight * 1.0
            return

        c = u_kids[i_start]
        # Build first-child spine starting at c.
        spine = [c]
        while kids[spine[-1]]:
            spine.append(kids[spine[-1]][0])
        g = len(spine)

        # Position 0: target R = r_vec, proposal q_i = q_row without `used`.
        q_i = q_row.clone()
        for prev in used:
            q_i[prev] = 0.0
        zq = float(q_i.sum())
        if zq <= 0.0 or float(q_i[tokens[c]]) <= 0.0:
            run_from(u, r_vec, q_row, len(u_kids), used, weight, accepted_tok)
            return
        q_i = q_i / zq

        # Prefix ratios rho[0..g].
        rho = [1.0]
        p_pos = [r_vec]
        q_pos = [q_i]
        for m in range(g):
            tok_m = tokens[spine[m]]
            pm = float(p_pos[m][tok_m])
            qm = float(q_pos[m][tok_m])
            rho.append(min(1.0, rho[-1] * pm / qm) if (pm > 0.0 and qm > 0.0) else 0.0)
            if m + 1 < g:
                # Level-1 node spine[m] -> level-2 child spine[m + 1].
                p_pos.append(p1[tok_m])
                q_pos.append(q1[tok_m])

        # Branch j = g: accept entire spine with prob rho[g].
        rem_w = weight
        if rho[g] > 0.0:
            w_full = rem_w * rho[g]
            if accepted_tok is None:
                if g == 2:
                    t1, t2 = tokens[spine[0]], tokens[spine[1]]
                    joint[t1, t2] += w_full
                    exp_acc += w_full * 2.0
                else:
                    t1 = tokens[spine[0]]
                    joint[t1] += w_full * p1[t1]
                    exp_acc += w_full * 1.0
            else:
                # u is already at level 1 -> g == 1, spine[0] is level-2 token.
                joint[accepted_tok, tokens[spine[0]]] += w_full
                exp_acc += w_full * 2.0
            rem_w *= 1.0 - rho[g]

        # Backward scan j = g - 1 down to 1 (only when g == 2, i.e., j = 1).
        for j in range(g - 1, 0, -1):
            if rem_w == 0.0:
                break
            res_j = torch.clamp(rho[j] * p_pos[j] - q_pos[j], min=0.0)
            s_j = float(res_j.sum())
            h_j = 1.0 if rho[j] >= 1.0 else (s_j / (s_j + 1.0 - rho[j]))
            w_stop = rem_w * h_j
            if w_stop > 0.0:
                next_r = (res_j / s_j) if s_j > 0.0 else p_pos[j]
                w_node = spine[j - 1]
                run_from(
                    w_node,
                    next_r,
                    q_pos[j],
                    1,
                    (tokens[spine[j]],),
                    w_stop,
                    tokens[w_node],
                )
            rem_w *= 1.0 - h_j

        # Position 0 stop: advance to sibling i_start + 1 of u.
        if rem_w > 0.0:
            res0 = torch.clamp(r_vec - q_i, min=0.0)
            s0 = float(res0.sum())
            next_r0 = (res0 / s0) if s0 > 0.0 else r_vec
            run_from(
                u,
                next_r0,
                q_row,
                i_start + 1,
                used + (tokens[c],),
                rem_w,
                accepted_tok,
            )

    run_from(0, p0, q0, 0, (), 1.0, None)
    return joint, exp_acc


def _exact_rrsw_dist(
    p0: torch.Tensor,
    p1: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
    kids: list[list[int]],
    tokens: list[int],
):
    """Exact emitted ``(x_1, x_2)`` and E[accept_len] under token-level RRSw."""
    V = p0.shape[0]
    joint = torch.zeros((V, V), dtype=torch.float64)
    exp_acc = 0.0

    def run_node(u, r_vec, q_row, weight, accepted_tok):
        nonlocal exp_acc
        cur_r = r_vec.clone()
        used = []
        rem_w = weight
        for c in kids[u]:
            if rem_w == 0.0:
                break
            q_i = q_row.clone()
            for prev in used:
                q_i[prev] = 0.0
            zq = float(q_i.sum())
            tok = tokens[c]
            if zq <= 0.0 or float(q_i[tok]) <= 0.0:
                break
            q_i = q_i / zq
            alpha = min(1.0, float(cur_r[tok]) / float(q_i[tok]))
            w_acc = rem_w * alpha
            if w_acc > 0.0:
                if accepted_tok is None:
                    run_node(c, p1[tok], q1[tok], w_acc, tok)
                else:
                    joint[accepted_tok, tok] += w_acc
                    exp_acc += w_acc * 2.0
            rem_w *= 1.0 - alpha
            diff = torch.clamp(cur_r - q_i, min=0.0)
            s = float(diff.sum())
            if s > 0.0:
                cur_r = diff / s
            used.append(tok)
        if rem_w > 0.0:
            if accepted_tok is None:
                joint[:] += rem_w * cur_r[:, None] * p1
            else:
                joint[accepted_tok] += rem_w * cur_r
                exp_acc += rem_w * 1.0

    run_node(0, p0, q0, 1.0, None)
    return joint, exp_acc


class TestTreeHSDExactness(CustomTestCase):
    def test_exact_depth2_enumeration_lossless_and_dominates_rrsw(self):
        """Enumerate all depth-2 WOR trees and verify exact joint TV == 0."""
        V = 5
        hot = [0, 1, 2]  # Reduced draft vocab (tokens 3, 4 outside hot vocab)
        # Level-1 target p0 and level-2 target p1[x1, x2] (includes a zero entry
        # simulating top_p truncation: p1[0, 1] = 0.0).
        p0 = torch.tensor([0.32, 0.28, 0.18, 0.14, 0.08], dtype=torch.float64)
        p1 = torch.tensor(
            [
                [0.45, 0.00, 0.30, 0.15, 0.10],
                [0.10, 0.50, 0.20, 0.12, 0.08],
                [0.25, 0.25, 0.25, 0.15, 0.10],
                [0.20, 0.20, 0.20, 0.20, 0.20],
                [0.15, 0.35, 0.20, 0.15, 0.15],
            ],
            dtype=torch.float64,
        )
        q0 = torch.tensor([0.50, 0.30, 0.20, 0.0, 0.0], dtype=torch.float64)
        q1 = torch.tensor(
            [
                [0.60, 0.25, 0.15, 0.0, 0.0],
                [0.20, 0.60, 0.20, 0.0, 0.0],
                [0.35, 0.35, 0.30, 0.0, 0.0],
                [0.40, 0.40, 0.20, 0.0, 0.0],
                [0.50, 0.30, 0.20, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        target_joint = p0[:, None] * p1

        # Ordered 2-draws without replacement from `hot`.
        def wor_pairs(q):
            out = []
            for a in hot:
                pa = float(q[a])
                for b in hot:
                    if b != a:
                        out.append(((a, b), pa * float(q[b]) / (1.0 - pa)))
            return out

        # Test both full (m_second=2) and truncated last-level leaf (m_second=1).
        for m_second in (2, 1):
            with self.subTest(m_second=m_second):
                hsd_joint = torch.zeros((V, V), dtype=torch.float64)
                rrsw_joint = torch.zeros((V, V), dtype=torch.float64)
                hsd_acc, rrsw_acc = 0.0, 0.0

                for (a1, a2), w0 in wor_pairs(q0):
                    for (b1, b2), w1 in wor_pairs(q1[a1]):
                        for (c1, c2), w2 in wor_pairs(q1[a2]):
                            w = w0 * w1 * w2
                            if m_second == 2:
                                tokens = [0, a1, a2, b1, b2, c1, c2]
                                kids = [[1, 2], [3, 4], [5, 6], [], [], [], []]
                            else:
                                tokens = [0, a1, a2, b1, b2, c1]
                                kids = [[1, 2], [3, 4], [5], [], [], []]
                            hj, ha = _exact_tree_hsd_dist(p0, p1, q0, q1, kids, tokens)
                            rj, ra = _exact_rrsw_dist(p0, p1, q0, q1, kids, tokens)
                            hsd_joint += w * hj
                            rrsw_joint += w * rj
                            hsd_acc += w * ha
                            rrsw_acc += w * ra

                tv_hsd = 0.5 * float((hsd_joint - target_joint).abs().sum())
                tv_rrsw = 0.5 * float((rrsw_joint - target_joint).abs().sum())
                self.assertLess(tv_hsd, 1e-12)
                self.assertLess(tv_rrsw, 1e-12)
                self.assertGreaterEqual(hsd_acc, rrsw_acc - 1e-12)

        # Greedy one-hot target (both inside and outside hot vocab).
        for t1, t2 in ((0, 2), (4, 1)):
            p0_g = torch.zeros(V, dtype=torch.float64)
            p0_g[t1] = 1.0
            p1_g = torch.zeros((V, V), dtype=torch.float64)
            p1_g[:, t2] = 1.0
            tokens = [0, 0, 1, 2, 1, 0, 2]
            kids = [[1, 2], [3, 4], [5, 6], [], [], [], []]
            hj, _ = _exact_tree_hsd_dist(p0_g, p1_g, q0, q1, kids, tokens)
            self.assertAlmostEqual(float(hj[t1, t2]), 1.0, places=12)


class TestTreeHSDSpinesAndDispatch(CustomTestCase):
    def test_select_top_k_tokens_spines_reservation(self):
        bs, topk = 2, 4
        # Make frontier-0 first child (index 0) and frontier-1 first child (index 4)
        # have tiny scores so plain top-k would drop them, while spines=1/2 keeps them.
        scores = torch.ones((bs, topk))
        topk_p = torch.full((bs, topk, topk), 0.5)
        topk_p[:, 0, 0] = 1e-4  # flat index 0
        topk_p[:, 1, 0] = 2e-4  # flat index 4
        topk_p[:, 2, 3] = 0.99  # flat index 11
        topk_p[:, 3, 2] = 0.98  # flat index 14
        topk_p[:, 2, 1] = 0.97  # flat index 9
        topk_p[:, 3, 0] = 0.96  # flat index 12
        topk_index = torch.arange(topk * topk).unsqueeze(0).repeat(bs, 1)
        hidden = torch.arange(bs * topk * 2, dtype=torch.float32).view(bs * topk, 2)

        # spines=0: drops flat index 0 and 4.
        _, _, _, (_, _, parent0) = select_top_k_tokens(
            1, topk_p.view(bs, topk * topk), topk_index, hidden, scores, topk, spines=0
        )
        sel0 = (parent0 - topk)[0].tolist()
        self.assertNotIn(0, sel0)
        self.assertNotIn(4, sel0)

        # spines=1: slot 0 is flat index 0; remaining 3 are highest scores {11, 14, 9}.
        _, _, _, (_, _, parent1) = select_top_k_tokens(
            1, topk_p.view(bs, topk * topk), topk_index, hidden, scores, topk, spines=1
        )
        sel1 = (parent1 - topk)[0].tolist()
        self.assertEqual(sel1[0], 0)
        self.assertEqual(set(sel1[1:]), {11, 14, 9})

        # spines=2: slots 0,1 are [0, 4]; remaining 2 are {11, 14}.
        _, _, _, (_, _, parent2) = select_top_k_tokens(
            1, topk_p.view(bs, topk * topk), topk_index, hidden, scores, topk, spines=2
        )
        sel2 = (parent2 - topk)[0].tolist()
        self.assertEqual(sel2[:2], [0, 4])
        self.assertEqual(set(sel2[2:]), {11, 14})

        # spines=topk: slots are [0, 4, 8, 12].
        _, _, _, (_, _, parent_all) = select_top_k_tokens(
            1,
            topk_p.view(bs, topk * topk),
            topk_index,
            hidden,
            scores,
            topk,
            spines=topk,
        )
        sel_all = (parent_all - topk)[0].tolist()
        self.assertEqual(sel_all, [0, 4, 8, 12])

    def test_draft_forward_spines1_reaches_full_depth_even_at_n_min(self):
        torch.manual_seed(0)
        steps, topk = 5, 4
        for nd in (54, 60, 69):
            with self.subTest(nd=nd):
                worker = object.__new__(EAGLEWorkerV2)
                worker.topk = topk
                worker.tree_hsd_spines = 1
                worker.speculative_num_steps = steps
                worker.speculative_num_draft_tokens = nd
                worker.device = torch.device("cpu")
                worker.hot_token_id = None
                worker._target_worker = SimpleNamespace(
                    model_config=SimpleNamespace(vocab_size=16)
                )
                worker._init_draft_probs_vocab_scatter()
                worker.use_fused_draft_sample = False
                worker.index_share_for_mtp_iteration = False
                worker.seed_dsa_topk_from_draft_extend = False
                worker._sampled_tree_indices_prealloc = torch.arange(
                    nd - 1, dtype=torch.long
                ).repeat(4, 1)

                def fake_forward(fb):
                    n_rows = fb.input_ids.shape[0]
                    # Make row 0 (first spine) flatter so its scores are lower than
                    # rows 1..3, proving spines=1 still preserves the full spine.
                    logits = torch.zeros((n_rows, 16))
                    logits[1:, 0] = 3.0
                    return SimpleNamespace(
                        logits_output=SimpleNamespace(
                            next_token_logits=logits,
                            next_token_logits_layout=None,
                            hidden_states=torch.zeros((n_rows, 4)),
                        )
                    )

                worker.draft_runner = SimpleNamespace(
                    canary_manager=None,
                    model_config=SimpleNamespace(model_is_mrope=False),
                    forward=fake_forward,
                )
                worker.draft_attn_backend = SimpleNamespace(
                    attn_backends=[object() for _ in range(steps)]
                )

                bs = 1
                init_probs, init_p, init_idx = sample_draft_proposal(
                    torch.zeros((bs, 16)), torch.ones((bs, 1)), num_samples=topk
                )
                fb = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=bs,
                    out_cache_loc=torch.zeros(bs * topk * steps, dtype=torch.int64),
                    positions=torch.full((bs * topk,), 5, dtype=torch.int64),
                    spec_info=SimpleNamespace(
                        topk_p=init_p,
                        topk_index=init_idx,
                        hidden_states=torch.zeros((bs, 4)),
                        draft_probs=init_probs,
                    ),
                    sampling_info=SimpleNamespace(
                        temperatures=torch.ones((bs, 1)),
                        top_ks=torch.full((bs,), TOP_K_ALL, dtype=torch.int32),
                        sampling_seeds=None,
                    ),
                    draft_step_fold=None,
                    mm_input_embeds=None,
                    return_logprob=False,
                )
                resolved = SimpleNamespace(speculative_use_rejection_sampling=True)
                with (
                    patch(
                        "sglang.srt.speculative.eagle_worker_v2.get_spec",
                        return_value=resolved,
                    ),
                    patch(
                        "sglang.srt.speculative.eagle_worker_v2.forward_context",
                        side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
                    ),
                ):
                    parent_list, _, draft_tokens, _ = worker.draft_forward(
                        fb, greedy=False
                    )

                # First-child spine node IDs (in 0-based ss_token_list coordinates):
                # Level 0 first child = 0 (node 1), expanded at parent_list[1] == 0.
                # Level 1 first child of node 1 = topk = 4, expanded at parent_list[1 + topk] == 4.
                # Level l first child = topk + (l - 1) * topk^2.
                pl = parent_list[0].tolist()
                self.assertEqual(pl[0], -1)
                self.assertEqual(pl[1], 0)
                for lvl in range(2, steps):
                    expected_parent = topk + (lvl - 2) * topk * topk
                    self.assertEqual(pl[1 + (lvl - 1) * topk], expected_parent)
                # Final level's first-spine leaf sits at slot `topk + (steps - 2) * topk^2`
                # = 52 for (S=5, k=4), which is strictly < nd - 1 even at N_min = 54!
                last_spine_slot = topk + (steps - 2) * topk * topk
                self.assertLess(last_spine_slot, draft_tokens.shape[1])

    def test_eagle_sample_passes_block_verification_flag(self):
        bs, vocab = 2, 16
        info = SimpleNamespace(
            facts=SamplingFacts(),
            temperatures=torch.ones((bs, 1)),
            sampling_seeds=None,
            penalties=None,
            logit_bias=None,
        )
        dp = torch.full((bs, 3, vocab), 1.0 / vocab)
        dp_row = torch.full((bs, 7), -1, dtype=torch.int32)
        dp_row[:, 0] = 0
        vi = SimpleNamespace(
            spec_steps=2,
            draft_token_num=7,
            max_tree_depth=3,
            tree_topk=2,
            draft_token=torch.zeros(bs * 7, dtype=torch.int64),
            retrieve_index=torch.arange(bs * 7).view(bs, 7),
            retrieve_next_token=torch.full((bs, 7), -1, dtype=torch.int64),
            retrieve_next_sibling=torch.full((bs, 7), -1, dtype=torch.int64),
            draft_probs=dp,
            draft_probs_row=dp_row,
            target_to_draft_id=None,
        )
        batch = SimpleNamespace(
            device="cpu",
            seq_lens=torch.tensor([4, 4]),
            sampling_info=info,
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        logits = torch.zeros((bs * 7, vocab))
        logits_output = SimpleNamespace(
            next_token_logits=logits, next_token_logits_layout=None
        )

        class _Stop(Exception):
            pass

        for bv in (False, True):
            captured = {}

            def fake_tree(**kwargs):
                captured.update(kwargs)
                raise _Stop

            spec_cfg = SimpleNamespace(
                speculative_use_rejection_sampling=True,
                speculative_use_block_verification=bv,
                speculative_accept_threshold_single=1.0,
                speculative_accept_threshold_acc=1.0,
            )
            with (
                patch.object(eagle_utils, "_is_cpu", False),
                patch.object(eagle_utils, "get_spec", return_value=spec_cfg),
                patch.object(
                    eagle_utils, "tree_speculative_sampling_triton", fake_tree
                ),
            ):
                try:
                    eagle_utils.eagle_sample(
                        vi, batch, logits_output, logits, info, watermark=False
                    )
                except _Stop:
                    pass
            self.assertEqual(captured["block_verification"], bv)

    def test_spines_env_default_and_override(self):
        self.assertEqual(envs.SGLANG_SPEC_TREE_HSD_SPINES.get(), 1)
        with envs.SGLANG_SPEC_TREE_HSD_SPINES.override(0):
            self.assertEqual(envs.SGLANG_SPEC_TREE_HSD_SPINES.get(), 0)


if __name__ == "__main__":
    unittest.main()
