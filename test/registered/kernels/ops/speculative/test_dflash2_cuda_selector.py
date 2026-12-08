"""Unit and CUDA parity tests for DFlash2 CUDA selector/walk kernels and draft caching."""

import ast
import math
import random
import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

try:
    import torch

    _HAS_NVIDIA_CUDA = torch.cuda.is_available() and torch.version.cuda is not None
except ImportError:
    torch = None
    _HAS_NVIDIA_CUDA = False

REPO_ROOT = Path(__file__).resolve().parents[5]


def _ref_score_and_walk_greedy(pred_tbl, succ_tbl, cand_ids, unary, hidden, anchor_id):
    """Pure-Python reference matching CandidateSelector.build_lattice + greedy walk."""
    slots = len(cand_ids)
    top_k = len(cand_ids[0])
    scores = []
    for s in range(slots):
        preds = [anchor_id] * top_k if s == 0 else cand_ids[s - 1]
        slot_mat = []
        for p_id in preds:
            row = []
            pred_valid = 0 <= p_id < len(pred_tbl)
            for c_idx, c_id in enumerate(cand_ids[s]):
                if pred_valid and 0 <= c_id < len(succ_tbl):
                    dot = sum(
                        pred_tbl[p_id][r] * hidden[s][r] * succ_tbl[c_id][r]
                        for r in range(len(hidden[s]))
                    )
                else:
                    dot = 0.0
                row.append(unary[s][c_idx] + dot)
            slot_mat.append(row)
        scores.append(slot_mat)

    prev = 0
    picked = []
    for s in range(slots):
        row = scores[s][prev]
        nan_indices = [i for i, v in enumerate(row) if math.isnan(v)]
        if nan_indices:
            best_idx = nan_indices[0]
        else:
            best_val = max(row)
            best_idx = next(i for i, v in enumerate(row) if v == best_val)
        picked.append(cand_ids[s][best_idx])
        prev = best_idx
    return scores, picked


def _ref_walk_stochastic(scores, cand_ids, uniforms, temp):
    """Pure-Python inverse-CDF reference matching walk_k16_kernel."""
    prev = 0
    picked = []
    q_rows = []
    for s, mat in enumerate(scores):
        row = [v / temp for v in mat[prev]]
        mx = max(row)
        exps = [math.exp(v - mx) for v in row]
        total = sum(exps)
        probs = [e / total for e in exps]
        cdf = []
        acc = 0.0
        for p in probs:
            acc += p
            cdf.append(acc)
        u = uniforms[s]
        idx = min(sum(1 for c in cdf if u >= c), len(probs) - 1)
        picked.append(cand_ids[s][idx])
        q_rows.append(probs)
        prev = idx
    return picked, q_rows


def test_dflash2_greedy_and_stochastic_walk_reference():
    rng = random.Random(2026)
    vocab, rank, slots, top_k = 32, 8, 4, 16
    pred_tbl = [[rng.uniform(-1, 1) for _ in range(rank)] for _ in range(vocab)]
    succ_tbl = [[rng.uniform(-1, 1) for _ in range(rank)] for _ in range(vocab)]
    cand_ids = [[rng.randrange(vocab) for _ in range(top_k)] for _ in range(slots)]
    unary = [[rng.uniform(-2, 2) for _ in range(top_k)] for _ in range(slots)]
    hidden = [[rng.uniform(-1, 1) for _ in range(rank)] for _ in range(slots)]

    scores, picked = _ref_score_and_walk_greedy(
        pred_tbl, succ_tbl, cand_ids, unary, hidden, 3
    )
    assert len(scores) == slots and len(picked) == slots
    assert all(len(r) == top_k for mat in scores for r in mat)

    # First-NaN tie break matches torch.argmax and walk_k16_kernel.
    unary_nan = [list(r) for r in unary]
    unary_nan[0][5] = float("nan")
    unary_nan[0][9] = float("nan")
    _, picked_nan = _ref_score_and_walk_greedy(
        pred_tbl, succ_tbl, cand_ids, unary_nan, hidden, 3
    )
    assert picked_nan[0] == cand_ids[0][5]

    # Stochastic walk probabilities sum to 1 and pick valid candidates.
    uniforms = [rng.random() for _ in range(slots)]
    s_picked, q_rows = _ref_walk_stochastic(scores, cand_ids, uniforms, temp=0.7)
    assert len(s_picked) == slots
    for row in q_rows:
        assert abs(sum(row) - 1.0) < 1e-6

    # Out-of-bounds sentinel IDs degrade cleanly to unary logits (0 edge dot).
    oob_cids = [list(r) for r in cand_ids]
    oob_cids[0][2] = -1
    oob_cids[1][7] = vocab + 5
    oob_scores, _ = _ref_score_and_walk_greedy(
        pred_tbl, succ_tbl, oob_cids, unary, hidden, -1
    )
    for p_idx in range(top_k):
        for c_idx in range(top_k):
            assert oob_scores[0][p_idx][c_idx] == unary[0][c_idx]
        assert oob_scores[1][p_idx][7] == unary[1][7]


def test_dflash2_cuda_selector_files_parse_and_have_guards():
    selector_cuh = (
        REPO_ROOT / "python/sglang/kernels/jit/csrc/speculative/dflash2_selector.cuh"
    ).read_text(encoding="utf-8")
    assert "score_edges_bf16_kernel" in selector_cuh
    assert "walk_k16_kernel" in selector_cuh
    assert "alignas(16)" in selector_cuh
    assert "__CUDA_ARCH__ >= 800" in selector_cuh
    assert "CHECK_HOST(vocab.unwrap() > 0);" in selector_cuh
    assert "CHECK_HOST(sl <= 65535);" in selector_cuh
    assert "int64_t vocab_size" in selector_cuh
    assert "pid >= 0 && pid < vocab_size" in selector_cuh
    assert "cid >= 0 && cid < vocab_size" in selector_cuh

    ops_src = (REPO_ROOT / "python/sglang/kernels/ops/speculative/dflash.py").read_text(
        encoding="utf-8"
    )
    ast.parse(ops_src)
    assert "def dflash2_score_edges_cuda(" in ops_src
    assert "_is_nvidia_cuda" in ops_src
    assert "DFLASH2_SELECTOR_TOP_K = 16" in ops_src
    assert "DFLASH2_SELECTOR_STATE_RANK = 128" in ops_src
    assert ".view(torch.uint8)" in ops_src
    assert "top_k == DFLASH2_SELECTOR_TOP_K" in ops_src

    mod_src = (REPO_ROOT / "python/sglang/srt/models/dflash.py").read_text(
        encoding="utf-8"
    )
    ast.parse(mod_src)
    assert "dflash2_score_edges_cuda(" in mod_src
    assert "hidden.shape[-1] == DFLASH2_SELECTOR_STATE_RANK" in mod_src
    assert "UNPACKED_MERGE_MAX_COLS" in mod_src
    assert "unpacked_unary_transform=" in mod_src
    assert "_is_cuda" in mod_src
    assert "isinstance(self.lm_head, nn.Embedding)" in mod_src

    topk_src = (
        REPO_ROOT / "python/sglang/srt/speculative/dflash_candidate_topk.py"
    ).read_text(encoding="utf-8")
    ast.parse(topk_src)
    assert "UNPACKED_MERGE_MAX_COLS = 512" in topk_src
    assert "and k <= 32" in topk_src
    assert "merge_unpacked_candidates" in topk_src
    assert "unpacked_unary_transform" in topk_src
    assert "_is_cuda" in topk_src
    assert "sglang.srt.models" not in topk_src

    worker_src = (
        REPO_ROOT / "python/sglang/srt/speculative/dflash_worker_v2.py"
    ).read_text(encoding="utf-8")
    ast.parse(worker_src)
    assert "def _get_num_token_non_padded(" in worker_src
    assert "_NUM_TOKEN_NON_PADDED_CACHE_MAX_ENTRIES = 256" in worker_src
    assert "dev = torch.device(device)" in worker_src
    assert "is_current_stream_capturing()" in worker_src
    assert "with torch.cuda.device(dev_idx):" in worker_src
    # Preserve exact non-Triton compact-rebuild length bound (draft_prefix_lens can exceed block_size).
    assert "max_len = int(lengths.max().item())" in worker_src


@pytest.mark.skipif(torch is None, reason="PyTorch required")
def test_num_token_non_padded_cache_normalizes_str_and_device():
    from types import SimpleNamespace

    from sglang.srt.speculative.dflash_worker_v2 import (
        _NUM_TOKEN_NON_PADDED_CACHE_MAX_ENTRIES,
        DFlashWorkerV2,
    )

    worker = SimpleNamespace(_num_token_non_padded_cache={})
    buf_str = DFlashWorkerV2._get_num_token_non_padded(worker, "cpu", 32)
    buf_dev = DFlashWorkerV2._get_num_token_non_padded(worker, torch.device("cpu"), 32)
    assert buf_str is buf_dev
    assert buf_str.dtype == torch.int32
    assert buf_str.shape == ()
    assert int(buf_str.item()) == 32
    buf_other = DFlashWorkerV2._get_num_token_non_padded(worker, "cpu", 64)
    assert buf_other is not buf_str
    assert int(buf_other.item()) == 64

    # Verify cache stays strictly bounded at _NUM_TOKEN_NON_PADDED_CACHE_MAX_ENTRIES.
    capped_worker = SimpleNamespace(_num_token_non_padded_cache={})
    total = _NUM_TOKEN_NON_PADDED_CACHE_MAX_ENTRIES + 16
    for count in range(total):
        buf = DFlashWorkerV2._get_num_token_non_padded(capped_worker, "cpu", count)
        assert int(buf.item()) == count
    assert (
        len(capped_worker._num_token_non_padded_cache)
        == _NUM_TOKEN_NON_PADDED_CACHE_MAX_ENTRIES
    )
    assert (torch.device("cpu"), 0) not in capped_worker._num_token_non_padded_cache
    assert (
        torch.device("cpu"),
        total - 1,
    ) in capped_worker._num_token_non_padded_cache


@pytest.mark.skipif(torch is None, reason="PyTorch required")
def test_num_token_non_padded_cuda_device_norm_and_scoped_capture(monkeypatch):
    import contextlib
    from types import SimpleNamespace

    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    state = {
        "current_device": 1,
        "capturing_by_dev": {0: False, 1: False},
        "compiling": False,
        "alloc_calls": 0,
    }

    @contextlib.contextmanager
    def _fake_dev_ctx(idx):
        prev = state["current_device"]
        state["current_device"] = idx
        try:
            yield
        finally:
            state["current_device"] = prev

    def _fake_full(shape, fill_value, *, dtype=None, device=None):
        state["alloc_calls"] += 1
        return SimpleNamespace(
            shape=shape, value=fill_value, dtype=dtype, device=device
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current_device"])
    monkeypatch.setattr(torch.cuda, "device", _fake_dev_ctx)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: state["capturing_by_dev"].get(state["current_device"], False),
    )
    monkeypatch.setattr(
        torch,
        "compiler",
        SimpleNamespace(is_compiling=lambda: state["compiling"]),
        raising=False,
    )
    monkeypatch.setattr(torch, "full", _fake_full)

    worker = SimpleNamespace(_num_token_non_padded_cache={})
    # Implicit "cuda" normalizes to cuda:<current_device> (1) and shares cache slot.
    b1 = DFlashWorkerV2._get_num_token_non_padded(worker, "cuda", 32)
    b2 = DFlashWorkerV2._get_num_token_non_padded(worker, torch.device("cuda:1"), 32)
    assert b1 is b2
    assert (torch.device("cuda", 1), 32) in worker._num_token_non_padded_cache
    assert state["alloc_calls"] == 1

    # Multi-GPU capture scoping: current_device=0 eager while cuda:1 is capturing.
    state["current_device"] = 0
    state["capturing_by_dev"] = {0: False, 1: True}
    cap_buf = DFlashWorkerV2._get_num_token_non_padded(worker, "cuda:1", 64)
    assert cap_buf.device == torch.device("cuda", 1)
    assert (torch.device("cuda", 1), 64) not in worker._num_token_non_padded_cache
    assert state["current_device"] == 0

    # torch.compiler.is_compiling() bypasses cache unconditionally.
    state["capturing_by_dev"] = {0: False, 1: False}
    state["compiling"] = True
    comp_buf = DFlashWorkerV2._get_num_token_non_padded(worker, "cuda:0", 16)
    assert comp_buf.device == torch.device("cuda", 0)
    assert (torch.device("cuda", 0), 16) not in worker._num_token_non_padded_cache


@pytest.mark.skipif(
    not _HAS_NVIDIA_CUDA,
    reason="NVIDIA CUDA device required for DFlash2 CUDA selector parity",
)
@pytest.mark.parametrize("batch,slots", [(1, 1), (4, 7), (8, 15)])
def test_dflash2_score_edges_cuda_parity(batch, slots):
    from sglang.kernels.ops.speculative.dflash import dflash2_score_edges_cuda
    from sglang.srt.models.dflash import CandidateSelector, _score_edges

    dev = torch.device("cuda:0")
    vocab, rank, top_k = 1024, 128, 16
    torch.manual_seed(2026 + batch * 31 + slots)
    pred_tbl = torch.randn((vocab, rank), dtype=torch.bfloat16, device=dev) * 0.25
    succ_tbl = torch.randn((vocab, rank), dtype=torch.bfloat16, device=dev) * 0.25
    cand_ids = torch.randint(
        0, vocab, (batch, slots, top_k), dtype=torch.int64, device=dev
    )
    unary_logits = torch.randn((batch, slots, top_k), dtype=torch.float32, device=dev)
    hidden = torch.randn((batch, slots, rank), dtype=torch.bfloat16, device=dev) * 0.25
    anchor_ids = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=dev)

    ref = _score_edges(
        predecessor_table=pred_tbl,
        successor_table=succ_tbl,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        hidden=hidden,
        anchor_token_ids=anchor_ids,
        top_k=top_k,
    )
    out1 = dflash2_score_edges_cuda(
        predecessor_table=pred_tbl,
        successor_table=succ_tbl,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        hidden=hidden,
        anchor_token_ids=anchor_ids,
    )
    out2 = dflash2_score_edges_cuda(
        predecessor_table=pred_tbl,
        successor_table=succ_tbl,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        hidden=hidden,
        anchor_token_ids=anchor_ids,
    )
    torch.testing.assert_close(out1, ref, rtol=2e-2, atol=2e-2)
    # Scores must be bit-identical across calls/TP ranks.
    assert torch.equal(out1, out2)

    # Exercise CandidateSelector.build_lattice dispatch end-to-end.
    selector = CandidateSelector(
        hidden_size=rank, vocab_size=vocab, state_rank=rank, top_k=top_k
    ).to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        selector.predecessor_codebook.copy_(pred_tbl)
        selector.successor_codebook.copy_(succ_tbl)
        selector.hidden_projection.weight.copy_(
            torch.eye(rank, device=dev, dtype=torch.bfloat16)
        )
    out_module = selector.build_lattice(
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        hidden_states=hidden,
        anchor_token_ids=anchor_ids,
    )
    assert torch.equal(out_module, out1)

    # Out-of-bounds sentinel IDs (-1 and >= vocab) must not fault and zero edge dots.
    if batch >= 2 and slots >= 3:
        oob_cand = cand_ids.clone()
        oob_anchor = anchor_ids.clone()
        oob_anchor[0] = -1
        oob_cand[0, 0, 3] = -1
        oob_cand[1, 2, 15] = vocab + 7
        oob_out = dflash2_score_edges_cuda(
            predecessor_table=pred_tbl,
            successor_table=succ_tbl,
            candidate_ids=oob_cand,
            unary_logits=unary_logits,
            hidden=hidden,
            anchor_token_ids=oob_anchor,
        )
        torch.testing.assert_close(
            oob_out[0, 0],
            unary_logits[0, 0].unsqueeze(0).expand(top_k, -1),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            oob_out[1, 2, :, 15],
            unary_logits[1, 2, 15].expand(top_k),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.skipif(
    not _HAS_NVIDIA_CUDA,
    reason="NVIDIA CUDA device required for DFlash2 CUDA walk parity",
)
def test_dflash2_walk_cuda_parity():
    from sglang.kernels.ops.speculative.dflash import selector_walk_triton
    from sglang.srt.models.dflash import CandidateSelector

    dev = torch.device("cuda:0")
    batch, slots, top_k = 6, 15, 16
    torch.manual_seed(4242)
    scores = torch.randn((batch, slots, top_k, top_k), dtype=torch.float32, device=dev)
    # Row 0: greedy with ties; Row 1: greedy with NaN; Row 2: greedy all -inf;
    # Rows 3..5: stochastic at varied temperatures.
    scores[0, :, :, :] = 0.0
    scores[1, 0, 0, 7] = float("nan")
    scores[1, 0, 0, 12] = float("nan")
    scores[2, :, :, :] = float("-inf")
    cand_ids = torch.arange(batch * slots * top_k, dtype=torch.int64, device=dev).view(
        batch, slots, top_k
    )
    uniforms = torch.rand((batch, slots), dtype=torch.float32, device=dev)
    temps = torch.tensor(
        [1.0, 1.0, 1.0, 0.5, 0.8, 1.2], dtype=torch.float32, device=dev
    )
    greedy_mask = torch.tensor(
        [True, True, True, False, False, False], dtype=torch.bool, device=dev
    )

    tokens_cuda, q_cuda = selector_walk_triton(
        candidate_ids=cand_ids,
        scores=scores,
        uniforms=uniforms,
        temperatures=temps,
        greedy_mask=greedy_mask,
    )
    selector = CandidateSelector(
        hidden_size=4, vocab_size=32, state_rank=2, top_k=top_k
    )
    tokens_ref, q_ref = selector.sample_path(
        candidate_ids=cand_ids.cpu(),
        scores=scores.cpu(),
        uniforms=uniforms.cpu(),
        temperatures=temps.cpu(),
        greedy_mask=greedy_mask.cpu(),
    )
    assert torch.equal(tokens_cuda.cpu(), tokens_ref)
    torch.testing.assert_close(q_cuda.cpu(), q_ref, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
