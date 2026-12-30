from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.dsa.sail.topk import topk_prefill_bf16
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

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
        forward_mode=ForwardMode.TARGET_VERIFY if speculative else ForwardMode.EXTEND,
        batch_size=3,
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


@pytest.mark.parametrize("batch_size", [0, 1, 10])
@pytest.mark.parametrize("mode", ["TARGET_VERIFY", "DRAFT_EXTEND_V2"])
@pytest.mark.parametrize("explicit_owners", [False, True])
def test_paged_speculative_capture_query_rows_graph_replay(
    batch_size, mode, explicit_owners
):
    from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
        SailDSAIndexerMetadata,
    )
    from sglang.srt.hardware_backend.sail.attention.dsa_indexer import SailIndexer
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.model_executor.forward_mode import ForwardMode

    draft_tokens = 6
    rows = batch_size * draft_tokens
    supplied = torch.arange(rows, dtype=torch.int32, device="cuda")
    table = torch.arange(rows * 2, dtype=torch.int32, device="cuda").view(rows, 2)
    metadata = SailDSAIndexerMetadata(
        attn_metadata=SimpleNamespace(
            real_page_table=table,
            dsa_extend_seq_lens_list=[1] * rows,
            token_to_batch_idx=supplied if explicit_owners else None,
        ),
        topk_transform_method=TopkTransformMethod.PAGED,
    )
    batch = SimpleNamespace(
        forward_mode=getattr(ForwardMode, mode), batch_size=batch_size
    )
    output = torch.empty_like(table)

    def run():
        _, table_rows = SailIndexer._paged_query_owners(
            batch, metadata, rows, table.device
        )
        output.copy_(metadata.get_page_table_64().index_select(0, table_rows.long()))

    with patch(
        "sglang.srt.hardware_backend.sail.attention.dsa_indexer.get_spec",
        return_value=SimpleNamespace(speculative_num_draft_tokens=draft_tokens),
    ):
        _, table_rows = SailIndexer._paged_query_owners(
            batch, metadata, rows, table.device
        )
        # Check indices on the host first so a failing regression cannot poison later GPU tests.
        torch.testing.assert_close(table_rows.cpu(), supplied.cpu(), rtol=0, atol=0)
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        table.add_(100)
        if explicit_owners:
            supplied.copy_(supplied.flip(0))
        for _ in range(2):
            graph.replay()
            expected = (
                table.index_select(0, supplied.long()) if explicit_owners else table
            )
            torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["TARGET_VERIFY", "DRAFT_EXTEND_V2"])
@pytest.mark.parametrize("chunk_rows", [2, 12])
@pytest.mark.parametrize("use_topk_v2", [False, True])
def test_sail_kpool_speculative_capture_paged_graph_replay(
    mode, chunk_rows, use_topk_v2
):
    from sglang.kernels.ops.quantization.act_quant_triton import act_quant
    from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
        SailDSAIndexerMetadata,
    )
    from sglang.srt.hardware_backend.sail.attention.dsa_indexer import SailIndexerKPool
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.model_executor.forward_mode import ForwardMode

    batch_size, draft_tokens, rows, kpool = 2, 6, 12, 4
    table_64 = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    table_64 = table_64.repeat_interleave(draft_tokens, dim=0)
    table_1 = (
        (table_64[:, :, None] * 64 + torch.arange(64, device="cuda")).flatten(1).int()
    )
    lengths = torch.arange(63, 75, dtype=torch.int32, device="cuda")
    lengths[:draft_tokens] = 0
    attn = SimpleNamespace(
        real_page_table=table_64,
        page_table_1=table_1,
        dsa_seqlens_expanded=lengths,
        dsa_extend_seq_lens_list=[1] * rows,
        token_to_batch_idx=None,
        kpool_write_plan=None,
        pooled_index_kpool=1,
        pooled_cache_seqlens_int32=None,
        pooled_real_page_table=None,
        pooled_paged_mqa_schedule_metadata=None,
        pooled_topk_v2_plan=None,
    )
    metadata = SailDSAIndexerMetadata(attn, TopkTransformMethod.PAGED)
    # Exercise the same format selection and query quantization as model startup.
    with (
        patch(
            "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.get_exec",
            return_value=SimpleNamespace(
                kernel=SimpleNamespace(dsa_paged_mqa_logits_backend="auto")
            ),
        ),
        patch(
            "sglang.srt.hardware_backend.sail.attention.dsa_indexer.get_parallel",
            return_value=SimpleNamespace(pp_size=1),
        ),
    ):
        indexer = SailIndexerKPool(
            hidden_size=128,
            index_n_heads=32,
            index_head_dim=128,
            rope_head_dim=64,
            index_topk=2048,
            q_lora_rank=128,
            max_position_embeddings=512,
            rope_theta=10000.0,
            layer_id=3,
            scale_fmt=None,
            skip_rope=True,
            config=SimpleNamespace(
                index_kpool=kpool,
                index_kpool_always_select_tail=True,
                index_kpool_compress=True,
            ),
        )
    expected_dtype = (
        torch.int8
        if torch.cuda.get_device_capability() < (8, 9)
        else torch.float8_e4m3fn
    )
    assert indexer._index_k_dtype == expected_dtype
    cache = torch.zeros(2, 64 * 132, dtype=torch.uint8, device="cuda")
    pool = SimpleNamespace(
        index_page_size=64,
        index_k_dtype=expected_dtype,
        get_broadcastable_index_k_with_scale_buffer=lambda layer_id: cache,
    )
    q, scales = indexer._quantize_query(
        torch.ones(rows + 2, 32, 128, dtype=torch.bfloat16, device="cuda"),
        act_quant,
    )
    assert q.dtype == expected_dtype
    assert scales.shape == (rows + 2, 32, 1)
    q[:, 0, 0] = torch.arange(rows + 2, device="cuda")
    weights = torch.ones(rows + 2, 32, 1, device="cuda")
    batch = SimpleNamespace(
        forward_mode=getattr(ForwardMode, mode), batch_size=batch_size
    )
    seen_tables = torch.empty(rows, 1, dtype=torch.int32, device="cuda")
    seen_contexts = torch.empty(rows, 1, dtype=torch.int32, device="cuda")
    output = torch.empty(
        rows + 2, indexer.topk_output_width, dtype=torch.int32, device="cuda"
    )

    def logits(q, cache, gate, contexts, tables, schedule, width):
        assert q.dtype == expected_dtype
        if chunk_rows == rows:
            assert schedule.config[4] == expected_dtype
        else:
            assert schedule is None
        row_ids = q[:, 0, 0, 0].long()
        seen_tables.index_copy_(0, row_ids, tables)
        seen_contexts.index_copy_(0, row_ids, contexts)
        return (
            torch.arange(width, dtype=torch.float32, device=q.device)
            .expand(q.shape[0], -1)
            .contiguous()
        )

    def run():
        output.copy_(indexer._get_topk_paged(batch, 3, q, weights, metadata))

    with (
        envs.SGLANG_DSA_FUSE_TOPK.override(True),
        envs.SGLANG_OPT_USE_TOPK_V2.override(use_topk_v2),
        patch(
            "sglang.srt.hardware_backend.sail.attention.dsa_indexer.get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=draft_tokens),
        ),
        patch(
            "sglang.srt.hardware_backend.sail.attention.dsa_indexer.get_token_to_kv_pool",
            return_value=pool,
        ),
        patch.object(SailIndexerKPool, "_logits_chunk_rows", return_value=chunk_rows),
        patch(
            "sglang.srt.hardware_backend.sail.attention.dsa_indexer.paged_mqa_logits",
            logits,
        ),
    ):
        # Replace only MQA scoring; keep real page-table compression, owners, fused TopK and graphs.
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        table_64.add_(8)
        table_1.add_(8 * 64)
        lengths.copy_(torch.arange(60, 72, dtype=torch.int32, device="cuda"))
        lengths[:draft_tokens] = 0
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(
                seen_tables, table_64[:, :1] // kpool, rtol=0, atol=0
            )
            torch.testing.assert_close(
                seen_contexts[:, 0], lengths // kpool, rtol=0, atol=0
            )
            for row, length in enumerate(lengths.cpu().tolist()):
                selected = output[row][output[row] >= 0].sort().values
                torch.testing.assert_close(
                    selected, table_1[row, :length].sort().values, rtol=0, atol=0
                )
            assert (output[rows:] == -1).all()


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


@pytest.mark.parametrize("rows", [0, 3])
def test_sail_dcp_all_visible_preserves_slot_mapping(rows):
    from sglang.kernels.ops.attention.dsa.sail.topk import dcp_all_visible

    lengths = torch.tensor([0, 17, 20], dtype=torch.int32, device="cuda")[:rows]
    table = torch.tensor([[7, 3], [4, 9], [2, 5]], dtype=torch.int32, device="cuda")[
        :rows
    ]
    output = dcp_all_visible(lengths, table, 512, 8, 2)
    assert output.shape == (rows, 512)
    for row in range(rows):
        count = int(lengths[row])
        logical = torch.arange(count, device="cuda")
        expected = table[row, logical // 16] * 16 + logical % 16
        torch.testing.assert_close(
            output[row, :count].sort().values, expected.int().sort().values
        )
        assert (output[row, count:] == -1).all()


def test_sail_dcp_occupancy_hook_uses_the_vendor_kernel():
    from sglang.srt.hardware_backend.sail.attention import dcp_push_combine_num_blocks
    from sglang.srt.runtime_context import get_platform

    if not get_platform().is_sail:
        pytest.skip("Requires the SAIL compiler")
    for world_size in (2, 4, 8):
        blocks = dcp_push_combine_num_blocks(world_size)
        assert isinstance(blocks, int) and blocks > 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sail_fp8_empty_dispatch_survives_module_isolation(dtype):
    from sglang.kernels.jit.utils.common import is_sail_runtime
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8

    if not is_sail_runtime() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Requires a SAIL device with FP8 support")
    x = torch.empty(0, 1024, dtype=dtype, device="cuda")
    q = torch.full((4, 1024), 1, dtype=torch.float8_e4m3fn, device="cuda")
    s = torch.full((4, 1), 2, dtype=torch.float32, device="cuda")
    assert per_token_quant_fp8(x, q, s) is None
    allocated_q, allocated_s = sglang_per_token_group_quant_fp8(x, 1024)
    assert allocated_q.shape == (0, 1024) and allocated_q.dtype == q.dtype
    assert allocated_s.shape == (0, 1) and allocated_s.dtype == s.dtype
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        per_token_quant_fp8(x, q, s)
    q.fill_(3)
    s.fill_(4)
    for _ in range(2):
        graph.replay()
        assert (q.float() == 3).all() and (s == 4).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
