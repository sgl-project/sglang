"""Compare fused draft replay writes with the stock DSA metadata path."""

from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=12, suite="extra-a-test-npu")


@pytest.mark.parametrize("draft_width", [5, 6], ids=["D5", "D6"])
@pytest.mark.parametrize("page_size,pool_ratio", [(64, 2), (128, 4), (256, 8)])
@pytest.mark.parametrize(
    "bucket,prefix",
    [(1, 127), (8, 4096), (16, 16384), (32, 16384), (128, 65536)],
)
def test_draft_metadata_matches_stock_across_replays(
    draft_width, page_size, pool_ratio, bucket, prefix
):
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

    width = (prefix + page_size) // page_size + 2
    num_forwards = draft_width - 2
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
                (bucket, (width + pool_ratio - 1) // pool_ratio),
                dtype=torch.int32,
                device="npu",
            ),
            pool_query_ends=torch.zeros(bucket, dtype=torch.int64, device="npu"),
            pool_key_lens=torch.zeros(bucket, dtype=torch.int64, device="npu"),
            pool_tail_lens=torch.zeros(bucket, dtype=torch.int64, device="npu"),
        )

    stock = []
    for step in range(num_forwards):
        backend = object.__new__(AscendDSAAttnBackend)
        backend.page_size = page_size
        backend.dsa_index_kpool = pool_ratio
        backend.speculative_step_id = step
        backend.speculative_step_offset_npu = torch.tensor(step + 1, device="npu")
        backend.req_to_token = table
        backend.req_to_token_pool = SimpleNamespace(req_to_token=table)
        backend.needs_cpu_seq_lens = True
        backend.use_sliding_window_kv_pool = False
        backend.is_hybrid_swa = False
        backend.dense_mla_dcp_target = False
        backend.dsa_dcp_target = False
        backend.use_flash_mla = False
        backend.use_paged_mtp = False
        backend.use_quant_flash_attn = False
        backend.graph_metadata = {bucket: metadata()}
        stock.append(backend)

    fused = tuple(destination_buffers(metadata()) for _ in range(num_forwards))
    addresses = tuple(tuple(t.data_ptr() for t in step) for step in fused)
    boundary = (prefix + page_size - 1) // page_size * page_size
    # Grow, shrink, then cross a page boundary only in the final draft forward.
    # The shrink checks that unwritten real-page columns retain their old values.
    replays = (
        (prefix, False),
        (max(1, prefix // 2), True),
        (boundary - num_forwards + 1, False),
    )
    for replay, (bound, idle) in enumerate(replays):
        lengths_cpu = (bound - torch.arange(bucket, dtype=torch.int32) % 3).clamp_min(1)
        indices = (slots + replay) % (bucket + 1)
        if bucket > 1:
            lengths_cpu[-1] = 1  # padded row in the captured bucket
            indices[-1] = 0
        # Under overlap the host page bound can lead the device lengths.
        device_delta = 1 if replay == len(replays) - 1 else 0
        lengths = (lengths_cpu - device_delta).clamp_min(1).npu()
        view = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            actual_forward_mode=ForwardMode.IDLE if idle else ForwardMode.DECODE,
            batch_size=bucket,
            seq_lens=lengths,
            seq_lens_cpu=lengths_cpu,
            req_pool_indices=indices,
            out_cache_loc=None,
            spec_info=object(),
        )
        for backend in stock:
            backend.init_forward_metadata_out_graph(view)

        refresh_draft_metadata(
            fused,
            indices,
            lengths,
            table,
            bound,
            0 if idle else bucket,
            page_size=page_size,
            pool_ratio=pool_ratio,
        )
        for step, (outputs, backend) in enumerate(zip(fused, stock, strict=True)):
            assert tuple(t.data_ptr() for t in outputs) == addresses[step]
            reference = destination_buffers(backend.forward_metadata)
            for actual, expected in zip(outputs, reference, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
