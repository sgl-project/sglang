from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.dsa.sail.topk import topk_prefill_bf16
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="BF16 streaming top-k requires a CUDA SM80+ device",
)


def _check(scores, starts, ends, table, output, raw, page_size):
    for row in range(scores.shape[0]):
        start, end = starts[row].item(), ends[row].item()
        count = min(output.shape[1], max(0, end - start))
        selected = raw[row, :count].long()
        assert selected.unique().numel() == count
        assert ((selected >= 0) & (selected < end - start)).all()
        actual = scores[row, start:end][selected].sort().values
        expected = scores[row, start:end].topk(count).values.sort().values
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        mapped = table[row, selected // page_size] * page_size + selected % page_size
        torch.testing.assert_close(output[row, :count], mapped.int(), rtol=0, atol=0)
        assert (output[row, count:] == -1).all()
        assert (raw[row, count:] == -1).all()


@pytest.mark.parametrize("topk", [300, 512, 2048])
@pytest.mark.parametrize("length", [1000, 16383, 16389, 32771])
@pytest.mark.parametrize("ties", [False, True])
def test_windows_and_ties(topk, length, ties):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("cp.async requires SM80+")
    torch.manual_seed(42)
    width = length + 9
    # Odd row strides and starts exercise both register and streaming boundaries.
    scores = torch.randn(3, width + 2, dtype=torch.bfloat16, device="cuda")[:, :width]
    if ties:
        scores.fill_(1)
    starts = torch.tensor([1, 3, 7], dtype=torch.int32, device="cuda")
    ends = torch.tensor(
        [1, 3 + length, 7 + min(length, topk - 1)], dtype=torch.int32, device="cuda"
    )
    pages = (length + 63) // 64
    table = (
        torch.arange(3 * pages, dtype=torch.int32, device="cuda")
        .reshape(3, pages)
        .flip(1)
    )
    output = torch.full((3, topk), -99, dtype=torch.int32, device="cuda")
    raw = torch.empty_like(output)
    topk_prefill_bf16(scores, starts, ends, table, output, 64, raw)
    _check(scores, starts, ends, table, output, raw, 64)


def test_graph_replay_and_empty_batch():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("cp.async requires SM80+")
    scores = torch.randn(2, 17000, dtype=torch.bfloat16, device="cuda")
    starts = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    ends = torch.tensor([16000, 16999], dtype=torch.int32, device="cuda")
    table = torch.arange(2 * 266, dtype=torch.int32, device="cuda").reshape(2, 266)
    output = torch.empty(2, 512, dtype=torch.int32, device="cuda")
    raw = torch.empty_like(output)
    topk_prefill_bf16(scores, starts, ends, table, output, 64, raw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        topk_prefill_bf16(scores, starts, ends, table, output, 64, raw)
    ends.copy_(torch.tensor([1, 500], dtype=torch.int32, device="cuda"))
    graph.replay()
    _check(scores, starts, ends, table, output, raw, 64)
    topk_prefill_bf16(scores[:0], starts[:0], ends[:0], table[:0], output[:0], 64)


@pytest.mark.parametrize("rows", [0, 1, 4])
@pytest.mark.parametrize("explicit_owners", [False, True])
def test_paged_decode_query_owners_graph_replay(rows, explicit_owners):
    from sglang.srt.hardware_backend.sail.attention.dsa_indexer import SailIndexer
    from sglang.srt.model_executor.forward_mode import ForwardMode

    device = torch.device("cuda")
    supplied = torch.arange(rows + 2, dtype=torch.int32, device=device).flip(0)
    metadata = SimpleNamespace(
        get_token_to_batch_idx=lambda: supplied if explicit_owners else None,
        get_dsa_extend_len_cpu=lambda: [1] * rows,
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    owners_out = torch.empty(rows, dtype=torch.int32, device=device)
    tables_out = torch.empty_like(owners_out)

    def run():
        owners, table_rows = SailIndexer._paged_query_owners(
            batch, metadata, rows, device
        )
        owners_out.copy_(owners)
        tables_out.copy_(table_rows)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    supplied.add_(3)
    for _ in range(2):
        graph.replay()
        expected = (
            supplied[:rows]
            if explicit_owners
            else torch.arange(rows, dtype=torch.int32, device=device)
        )
        torch.testing.assert_close(owners_out, expected, rtol=0, atol=0)
        torch.testing.assert_close(tables_out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("explicit_owners", [False, True])
@pytest.mark.parametrize("speculative", [False, True])
def test_paged_query_owners_preserve_variable_request_lengths(
    explicit_owners, speculative
):
    from sglang.srt.hardware_backend.sail.attention.dsa_indexer import SailIndexer
    from sglang.srt.model_executor.forward_mode import ForwardMode

    device = torch.device("cuda")
    expected = torch.tensor([1, 1, 2], dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        get_token_to_batch_idx=lambda: expected if explicit_owners else None,
        get_dsa_extend_len_cpu=lambda: [0, 2, 1],
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY if speculative else ForwardMode.EXTEND
    )
    with patch(
        "sglang.srt.hardware_backend.sail.attention.dsa_indexer.get_spec",
        return_value=SimpleNamespace(speculative_num_draft_tokens=4),
    ):
        owners, table_rows = SailIndexer._paged_query_owners(batch, metadata, 3, device)
    torch.testing.assert_close(owners, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        table_rows, expected * (4 if speculative else 1), rtol=0, atol=0
    )


@pytest.mark.parametrize("explicit_owners", [False, True])
@pytest.mark.parametrize("use_native", [False, True])
def test_metadata_query_owners(explicit_owners, use_native):
    from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
        SailDSAIndexerMetadata,
    )
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    # Equal query/request counts do not imply identity ownership: request 0 is empty.
    table = torch.tensor([[10], [20]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    metadata = SailDSAIndexerMetadata(
        attn_metadata=SimpleNamespace(
            real_page_table=table,
            page_table_1=(
                table[:, :, None] * 64
                + torch.arange(64, dtype=torch.int32, device="cuda")
            ).flatten(1),
            page_size=64,
            cu_seqlens_q=torch.tensor([0, 0, 2], dtype=torch.int32, device="cuda"),
            dsa_seqlens_expanded=lengths,
            topk_indices_offset=None,
            token_to_batch_idx=None,
        ),
        topk_transform_method=TopkTransformMethod.PAGED,
    )
    kwargs = {}
    if explicit_owners:
        kwargs["batch_idx_list"] = torch.tensor(
            [1, 1], dtype=torch.int32, device="cuda"
        )
    with (
        envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.override(use_native),
        envs.SGLANG_DSA_FUSE_TOPK.override(True),
        envs.SGLANG_OPT_USE_TOPK_V2.override(False),
    ):
        result = metadata.topk_transform(
            torch.ones(2, 8, dtype=torch.bfloat16, device="cuda"), 2048, **kwargs
        )
    expected = torch.full_like(result, -1)
    expected[0, :2] = torch.tensor([1280, 1281], dtype=torch.int32, device="cuda")
    expected[1, :3] = torch.tensor([1280, 1281, 1282], dtype=torch.int32, device="cuda")
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_unfused_dtype_contract(dtype):
    from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
        SailDSAIndexerMetadata,
    )
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    scores = torch.arange(14, dtype=dtype, device="cuda").reshape(2, 7)
    metadata = SailDSAIndexerMetadata(
        attn_metadata=SimpleNamespace(
            cu_seqlens_q=torch.arange(3, dtype=torch.int32, device=scores.device),
            topk_indices_offset=None,
            dsa_seqlens_expanded=torch.full(
                (2,), 7, dtype=torch.int32, device=scores.device
            ),
        ),
        topk_transform_method=TopkTransformMethod.RAGGED,
        force_unfused_topk=True,
    )

    def consume(self, *, logits, topk, **kwargs):
        assert logits.dtype == torch.float32
        if dtype == torch.bfloat16:
            assert logits.stride(0) % 4 == 0
        else:
            assert logits is scores
        return logits[:, :topk]

    # Keep the SAIL conversion intact and inspect the downstream FP32 ABI.
    with patch.object(DSAIndexerMetadata, "_topk_transform", consume):
        result = metadata.topk_transform(scores, 3)
    torch.testing.assert_close(result, scores[:, :3].float(), rtol=0, atol=0)


class TestSailBF16Candidates(CustomTestCase):
    def test_odd_stride_candidates_preserve_scores_and_global_positions(self):
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_candidates_v2

        for width in (3011, 17003, 33007):
            with self.subTest(width=width):
                scores = torch.randn(
                    (3, width + 2), device="cuda", dtype=torch.bfloat16
                )[:, :width]
                before = scores.clone()
                starts = torch.tensor([1, 3, 5], device="cuda", dtype=torch.int32)
                lengths = torch.tensor(
                    [width - 5, 27, 0], device="cuda", dtype=torch.int32
                )
                output = torch.empty((3, 512, 2), device="cuda", dtype=torch.int32)
                topk_transform_candidates_v2(
                    scores,
                    lengths,
                    out_candidates=output,
                    dcp_size=8,
                    dcp_rank=3,
                    row_starts=starts,
                    deterministic=True,
                )
                torch.testing.assert_close(scores, before, rtol=0, atol=0)
                for row, count in enumerate((512, 27, 0)):
                    positions = output[row, :count, 1]
                    self.assertTrue(torch.all(positions % 8 == 3))
                    local = (positions.long() - 3) // 8
                    self.assertEqual(local.unique().numel(), count)
                    actual = output[row, :count, 0].contiguous().view(torch.float32)
                    window = scores[
                        row, starts[row] : starts[row] + lengths[row]
                    ].float()
                    torch.testing.assert_close(actual, window[local], rtol=0, atol=0)
                    torch.testing.assert_close(
                        actual.sort().values,
                        window.topk(count).values.sort().values,
                        rtol=0,
                        atol=0,
                    )
                    self.assertTrue(torch.all(output[row, count:, 1] == -1))
                    self.assertTrue(torch.all(output[row, count:, 0] == 0))

    def test_no_simt_prefill_keeps_the_selection_contract(self):
        from sglang.srt.runtime_context import get_platform

        if not get_platform().is_sail:
            self.skipTest("--no-simt requires the SAIL compiler")
        scores = torch.randn((2, 17011), device="cuda", dtype=torch.bfloat16)
        starts = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
        ends = torch.tensor([17000, 47], device="cuda", dtype=torch.int32)
        table = torch.arange(2 * 266, device="cuda", dtype=torch.int32).reshape(2, 266)
        output = torch.empty((2, 512), device="cuda", dtype=torch.int32)
        raw = torch.empty_like(output)
        with envs.SGLANG_DSA_TOPK_NO_SIMT.override(True):
            topk_prefill_bf16(scores, starts, ends, table, output, 64, raw)
        _check(scores, starts, ends, table, output, raw, 64)

    def test_deepselect_paged_owner_mapping_and_masked_rows(self):
        from sglang.kernels.ops.attention.dsa.sail.topk import (
            topk_transform_paged_slots,
        )
        from sglang.srt.runtime_context import get_platform

        if not get_platform().is_sail:
            self.skipTest("requires the SAIL DeepSelect wheel")
        scores = torch.randn((4, 8192), device="cuda", dtype=torch.bfloat16)
        lengths = torch.tensor([8192, 17, 3000, 100], device="cuda", dtype=torch.int32)
        owners = torch.tensor([1, 0, 1, -1], device="cuda", dtype=torch.int32)
        table = torch.arange(2 * 8192, device="cuda", dtype=torch.int32).reshape(
            2, 8192
        )
        before = scores.clone()
        result = topk_transform_paged_slots(scores, lengths, 512, table, owners)
        if result is None:
            self.skipTest("DeepSelect wheel unavailable or incompatible")
        torch.testing.assert_close(scores, before, rtol=0, atol=0)
        for row, count in enumerate((512, 17, 512)):
            logical = result[row, :count].long() - owners[row] * 8192
            self.assertEqual(logical.unique().numel(), count)
            self.assertTrue(torch.all((logical >= 0) & (logical < lengths[row])))
            torch.testing.assert_close(
                scores[row, logical].sort().values,
                scores[row, : lengths[row]].topk(count).values.sort().values,
                rtol=0,
                atol=0,
            )
            self.assertTrue(torch.all(result[row, count:] == -1))
        self.assertTrue(torch.all(result[3] == -1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
