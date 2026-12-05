import pytest
import torch

from sglang.srt.hardware_backend.npu.attention.dsv41_a3_paged_indexer import (
    build_a3_candidate_page_plan,
    score_a3_candidate_pages,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture
def page_plan():
    candidates = torch.tensor([8, 2, 0, 1, -1, 31, 16, 32], dtype=torch.int32)
    return build_a3_candidate_page_plan(
        candidate_blocks=candidates.repeat(3, 1, 1),
        query_offsets=torch.tensor([0, 0, 2], dtype=torch.int32),
        final_kv_lengths=torch.tensor([0, 18], dtype=torch.int32),
        block_table=torch.tensor([[3, 0, 1, 2], [2, -1, 6, 0]], dtype=torch.int32),
        num_key_pages=4,
    )


def test_plan_packs_the_causal_tail_after_complete_blocks(page_plan):
    # The first request is empty. The next two packed queries see 17 and 18
    # tokens, while the last row is graph padding.
    assert page_plan.logical_blocks[:2, :3].tolist() == [[0, 1, 2]] * 2
    assert page_plan.physical_pages[:2, :3].tolist() == [[16, 17, 18]] * 2
    assert page_plan.used_key_rows.tolist() == [34, 36, 0]
    assert page_plan.launch_key_rows.tolist() == [34, 36, 1]


def test_plan_skips_missing_and_out_of_range_physical_pages():
    plan = build_a3_candidate_page_plan(
        candidate_blocks=torch.tensor([[[8, 0, 16, -1]]], dtype=torch.int32),
        query_offsets=torch.tensor([0, 1], dtype=torch.int32),
        final_kv_lengths=torch.tensor([136], dtype=torch.int32),
        block_table=torch.tensor([[1, -1, 2]], dtype=torch.int32),
        num_key_pages=2,
    )

    assert plan.used_key_rows.tolist() == [16]
    assert plan.logical_blocks[0, 0].item() == 0
    assert plan.physical_pages[0, 0].item() == 8


def test_scoring_orders_distinct_causal_tokens_and_masks_padding(page_plan):
    keys = torch.zeros(4, 64, 1, 128, dtype=torch.bfloat16)
    keys[2, :8, 0, 0] = torch.arange(8, dtype=torch.bfloat16)

    def indexer(query, paged_keys, weights, topk, **kwargs):
        assert topk == 6
        assert kwargs["cu_seqlens_q"].tolist() == [0, 1, 2, 3]
        assert kwargs["seqused_k"].tolist() == [34, 36, 1]
        assert paged_keys[16, :, 0, 0].tolist() == [
            0,
            0,
            1,
            1,
            2,
            2,
            3,
            3,
            4,
            4,
            5,
            5,
            6,
            6,
            7,
            7,
        ]
        # LI V2 slots can be unordered. The highest score in the first row
        # belongs to a future key, and both copies of a key can be returned.
        selected = torch.tensor(
            [[17, 34, 32, 2, 16, 33], [35, 15, 0, 34, -1, 14], [0, -1, -1, -1, -1, -1]],
            dtype=torch.int32,
        )
        scores = torch.tensor(
            [[9, 1000, 8, 10, 9, 8], [3, 9, 12, 3, 1000, 9], [1, 0, 0, 0, 0, 0]],
            dtype=torch.float32,
        )
        return selected.unsqueeze(1), scores.unsqueeze(1)

    result = score_a3_candidate_pages(
        indexer,
        q=torch.zeros(3, 1, 128, dtype=torch.bfloat16),
        k=keys,
        weights=torch.ones(3, 1, dtype=torch.float32),
        plan=page_plan,
        topk=3,
    )

    assert result.tolist() == [[1, 8, 16], [0, 7, 17], [-1, -1, -1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
