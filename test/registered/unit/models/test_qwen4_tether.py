import json
from dataclasses import asdict, replace

import pytest
import torch

from sglang.srt.speculative.tether_model import (
    Qwen4TetherConfig,
    TrilinearCandidateSelector,
    compute_qwen4_ple_ngram_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "field,bad",
    [
        ("tether_version", 3),
        ("target_gdn_layer_ids", [10, 18, 26, 34, 39]),
        ("target_kv_layer_ids", [11, 19, 27, 35, 40]),
        ("hc_count", 1),
        ("kv_sink_tokens", 1024),
        ("max_block_size", 9),
    ],
)
def test_tether_rejects_incompatible_geometry(tmp_path, field, bad):
    data = asdict(Qwen4TetherConfig())
    data[field] = bad
    (tmp_path / "config.json").write_text(json.dumps(data))
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match=field):
        Qwen4TetherConfig.from_pretrained(tmp_path)


def test_tether_resets_lexical_history_after_eos():
    ids = compute_qwen4_ple_ngram_ids(
        torch.tensor([1, 2, 3]),
        torch.tensor([7, 7, 1]),
        torch.tensor([5, 5, 5]),
        torch.tensor([3, 5, 7]),
        torch.tensor([17, 19]),
        torch.tensor([0, 17]),
        eos_token_id=7,
        heads_per_ngram=1,
    )
    assert ids.tolist() == [
        [(15 ^ 35) % 17, (15 ^ 35 ^ 49) % 19 + 17],
        [(15 ^ 35) % 17, (15 ^ 35 ^ 49) % 19 + 17],
        [(15 ^ 5) % 17, (15 ^ 5 ^ 21) % 19 + 17],
    ]


@torch.no_grad()
def test_tether_selector_chains_predecessors():
    cfg = replace(
        Qwen4TetherConfig(), selector_rank=1, d_draft=1, selector_top_k=2, vocab_size=3
    )
    selector = TrilinearCandidateSelector(cfg)
    selector.hidden_projection.weight.fill_(1)
    selector.predecessor_codebook.weight[:, 0].copy_(torch.tensor([2.0, -2.0, 0.0]))
    selector.successor_codebook.weight[:, 0].copy_(torch.tensor([-1.0, 1.0, 0.0]))
    ids, _ = selector.select_greedy(
        torch.ones(2, 3, 1),
        torch.tensor([0.0, 0.5, -1.0]).expand(2, 3, 3),
        torch.tensor([0, 1]),
    )
    assert ids.tolist() == [[1, 0, 1], [0, 1, 0]]


def test_tether_acceptance_excludes_rejected_suffix_and_never_crosses_requests():
    from sglang.srt.speculative.tether_worker import accepted_history

    rows, last, previous = accepted_history(
        torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32]]),
        torch.tensor([3, 1, 2]),
        torch.tensor([9, 19, 29]),
    )
    assert rows.tolist() == [2, 3, 7]
    assert last.tolist() == [12, 20, 31]
    assert previous.tolist() == [11, 19, 30]


def test_tether_does_not_reserve_a_second_kv_pool():
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algo = SpeculativeAlgorithm.from_string("TETHER")
    assert algo.uses_block_verify()
    assert not algo.has_draft_kv()
    assert not algo.has_draft_model()
    assert SpeculativeAlgorithm.DFLASH.has_draft_kv()
