"""Compare fused draft replay writes with the stock DSA metadata path."""

from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=12, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    "bucket,prefix",
    [(1, 127), (8, 4096), (16, 16384), (32, 16384), (128, 65536)],
)
def test_draft_metadata_matches_stock_across_replays(bucket, prefix):
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
        AscendDSAAttnBackend,
        AscendDSAForwardMetadata,
    )
    from sglang.srt.hardware_backend.npu.attention.dsa_draft_metadata import (
        destination_buffers,
        refresh_draft_metadata,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode

    page_size = 128
    width = (prefix + page_size) // page_size + 2
    slots = torch.arange(bucket, 0, -1, dtype=torch.int64, device="npu")
    base_pages = torch.arange(
        (bucket + 1) * width, dtype=torch.int32, device="npu"
    ).view(bucket + 1, width)
    table = base_pages.repeat_interleave(page_size, dim=1) * page_size

    def metadata():
        return AscendDSAForwardMetadata(
            seq_lens=torch.zeros(bucket, dtype=torch.int32, device="npu"),
            cache_lens_int32=torch.zeros(bucket, dtype=torch.int32, device="npu"),
            block_tables=torch.full(
                (bucket, width), -19, dtype=torch.int32, device="npu"
            ),
            real_page_table=torch.full(
                (bucket, width), 28, dtype=torch.int32, device="npu"
            ),
            pool_page_table=torch.zeros(
                (bucket, (width + 3) // 4), dtype=torch.int32, device="npu"
            ),
            pool_query_ends=torch.zeros(bucket, dtype=torch.int64, device="npu"),
            pool_key_lens=torch.zeros(bucket, dtype=torch.int64, device="npu"),
            pool_tail_lens=torch.zeros(bucket, dtype=torch.int64, device="npu"),
        )

    stock = [metadata() for _ in range(3)]
    fused = tuple(destination_buffers(metadata()) for _ in range(3))
    addresses = [[tensor.data_ptr() for tensor in step] for step in fused]
    replays = ((prefix, bucket), (max(1, prefix // 2), 0), (prefix - 1, bucket))
    for bound, active in replays:
        lengths_cpu = (bound - torch.arange(bucket, dtype=torch.int32) % 3).clamp_min(1)
        lengths = lengths_cpu.npu()
        slots = slots.roll(1)
        for step, reference in enumerate(stock):
            backend = object.__new__(AscendDSAAttnBackend)
            backend.page_size = page_size
            backend.dsa_index_kpool = 4
            backend.speculative_step_id = step
            backend.req_to_token_pool = SimpleNamespace(req_to_token=table)
            backend.forward_metadata = reference
            view = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                actual_forward_mode=ForwardMode.DECODE if active else ForwardMode.IDLE,
                batch_size=bucket,
                seq_lens=lengths,
                seq_lens_cpu=lengths_cpu,
                req_pool_indices=slots,
                spec_info=object(),
            )
            reference.seq_lens.copy_(lengths + step + 1)
            pages = (bound + step + 1 + page_size - 1) // page_size
            reference.block_tables[:, :pages].copy_(
                table[slots, : pages * page_size : page_size] // page_size
            )
            reference.block_tables[:, pages:].zero_()
            backend._replay_dsa_metadata(view)

        refresh_draft_metadata(fused, slots, lengths, table, bound, active)
        for i, (test, reference) in enumerate(zip(fused, stock, strict=True)):
            assert [t.data_ptr() for t in test] == addresses[i]
            for actual, expected in zip(
                test, destination_buffers(reference), strict=True
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
