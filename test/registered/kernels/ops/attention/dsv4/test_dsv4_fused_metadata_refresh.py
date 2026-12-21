"""Numerical parity tests for DeepSeek-V4 fused metadata refresh kernels."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("out_dtype", "raw_dtype", "short_pad"),
    [
        (torch.int64, torch.int32, False),
        (torch.int64, torch.int64, False),
        (torch.int32, torch.int32, True),
    ],
)
def test_refresh_dspark_draft_block_metadata_inplace_matches_rebuild(
    out_dtype: torch.dtype, raw_dtype: torch.dtype, short_pad: bool
):
    from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
        BuildPageTablePositions,
        ExpandPrefillCausally,
        refresh_dspark_draft_block_metadata_inplace,
    )

    gen = torch.Generator(device="cpu").manual_seed(7)
    dev = "cuda"
    slots, page_size, block = 16, 256, 5
    req_to_token = torch.randint(
        0, 65536, (slots, 2048), generator=gen, dtype=torch.int32
    ).to(dev)
    for bs in (1, 3, 8):
        n_q = bs * block
        seq_lens = torch.tensor(
            [3, 130, 1500, 64, 2000, 128, 129, 1][:bs], dtype=torch.int32, device=dev
        )
        req_pool = torch.randperm(slots, generator=gen)[:bs].to(
            device=dev, dtype=torch.int32
        )
        out_len = max(1, n_q - 2) if short_pad else n_q
        out_loc = torch.randint(0, 4096, (out_len,), generator=gen, dtype=out_dtype).to(
            dev
        )
        out_padded = (
            torch.nn.functional.pad(out_loc, (0, n_q - out_len), value=0)
            if out_len < n_q
            else out_loc
        )
        exp = ExpandPrefillCausally.execute(
            req_pool_indices=req_pool,
            seq_lens=seq_lens + block,
            extend_seq_lens=torch.full((bs,), block, dtype=torch.int32, device=dev),
            extend_start_loc=torch.arange(0, n_q, block, dtype=torch.int32, device=dev),
            seq_lens_cpu=None,
            extend_seq_lens_cpu=None,
            num_tokens=n_q,
            padded_num_tokens=n_q,
        )
        prep = BuildPageTablePositions.execute(
            req_to_token=req_to_token,
            req_pool_indices_repeated=exp.req_pool_indices_repeated,
            seq_lens_casual=exp.seq_lens_casual,
            max_seq_len=page_size,
            page_size=page_size,
            swa_window=128,
        )
        got = {
            "raw_out_loc": torch.full((n_q,), -99, dtype=raw_dtype, device=dev),
            "seq_lens_casual": torch.full((n_q,), -99, dtype=torch.int32, device=dev),
            "positions_casual": torch.full((n_q,), -99, dtype=torch.int32, device=dev),
            "page_table": torch.full((n_q, 1), -99, dtype=torch.int32, device=dev),
        }
        refresh_dspark_draft_block_metadata_inplace(
            req_to_token=req_to_token,
            req_pool_indices=req_pool,
            seq_lens=seq_lens,
            out_cache_loc=out_loc,
            block_size=block,
            page_size=page_size,
            **got,
        )
        assert torch.equal(got["raw_out_loc"], out_padded.to(raw_dtype))
        assert torch.equal(got["seq_lens_casual"], prep.seq_lens_casual)
        assert torch.equal(got["positions_casual"], prep.positions_casual)
        assert torch.equal(got["page_table"], prep.page_table)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
