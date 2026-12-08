"""SGLANG_OPT_DSV41_TARGET_METADATA_EARLY: verify inputs and their metadata glue
graph staged on a side stream beside the draft graph (waiting only for the head), and
the runner gating that keeps every other configuration and variant on the main path."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.graph_variants import (
    DSV41_CANDIDATE_UNFILTERED,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
)
from sglang.srt.model_executor.runner.early_verify_metadata import (
    STAGED_SLOTS,
    EarlyVerifyMetadata,
    VerifyInputSources,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

KEY = (2, "TARGET_VERIFY", "TARGET_VERIFY", DSV41_CANDIDATE_UNFILTERED)
HEAD = object()  # the head's event the side stream waits for


def _registry(device) -> CudaGraphBufferRegistry:
    registry = CudaGraphBufferRegistry(
        device=torch.device(device), max_bs=4, max_num_tokens=12
    )
    for name in sorted(STAGED_SLOTS):
        tokens = name in ("positions", "out_cache_loc")
        registry.register_slot(
            GraphSlot(
                name,
                (lambda bs, mt: (mt,)) if tokens else (lambda bs, mt: (bs,)),
                torch.int64,
                axis="tokens" if tokens else "bs",
            )
        )
    return registry


def _sources(step: int, device="cpu") -> dict:
    return {
        "positions": torch.arange(6, device=device) + step,
        "out_cache_loc": torch.arange(6, device=device) + 100 + step,
        "req_pool_indices": torch.tensor([3, 1], device=device),
        "seq_lens": torch.tensor([10, 11], device=device) + step,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_side_stream_work_is_visible_after_take():
    """Real streams: what the side stream wrote is what the main stream reads after
    ``take``, step after step, while the main stream is busy past the head event; a
    batch whose tensors are not the staged ones (even with equal values) or another
    key is refused, so the replay refills."""
    device = torch.device("cuda")
    registry = _registry(device)
    out = torch.zeros(2, dtype=torch.int64, device=device)
    seq_lens_buf = registry.get_slot("seq_lens").buffer

    class Glue:
        def replay(self, key):
            torch.mul(seq_lens_buf[:2], 2, out=out)

    early = EarlyVerifyMetadata(device=device, log_every=1000)
    busy = torch.randn(2048, 2048, device=device)
    head = torch.cuda.Event()
    for step in range(5):
        sources = _sources(step, device=device)
        head.record()
        for _ in range(4):
            busy = busy @ busy.T / 2048  # the "draft", after the head
        early.stage(
            glue=Glue(),
            key=KEY,
            registry=registry,
            sources=VerifyInputSources(**sources),
            after=head,
        )
        other = dict(sources, positions=sources["positions"].clone())
        if step == 1:
            assert not early.take(key=KEY, forward_batch=SimpleNamespace(**other))
            continue
        if step == 2:
            key = (4, *KEY[1:])
            assert not early.take(key=key, forward_batch=SimpleNamespace(**sources))
            continue
        assert early.take(key=KEY, forward_batch=SimpleNamespace(**sources))
        assert (out + 0).tolist() == [2 * (10 + step), 2 * (11 + step)]
        positions = registry.get_slot("positions").buffer[:6]
        assert positions.tolist() == list(range(step, step + 6))


# The DSv4 backend side: the captured early metadata is written in place.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("bs", "qo_len", "c1_bpp", "c2_bpp", "index_topk"),
    [(1, 6, 2, 1, 512), (4, 6, 2, 1, 512), (16, 4, 4, 2, 1024)],
)
def test_refresh_early_verify_metadata_inplace_bit_exact(
    bs: int, qo_len: int, c1_bpp: int, c2_bpp: int, index_topk: int
):
    from sglang.kernels.ops.attention.dsv4.attn_glue_hip import expand_index_page_table
    from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
        build_causal_swa_page_indices_triton,
        build_page_table_positions_small,
        refresh_early_verify_metadata_inplace,
    )
    from sglang.kernels.ops.attention.dsv4.metadata_kernel import (
        build_low_ratio_metadata,
    )

    device = torch.device("cuda")
    page_size, swa_window, max_seq_len = 256, 128, 300 * 256
    rows = bs * qo_len
    torch.manual_seed(0)
    req_to_token = torch.randint(
        0, 16384, (32, max_seq_len + 16), dtype=torch.int32, device=device
    )
    full_to_swa = torch.randint(0, 8192, (16384,), dtype=torch.int32, device=device)
    req_pool = torch.randperm(32, dtype=torch.int32, device=device)[:bs].contiguous()
    edge = (0, 1, 2, 63, 127, 128, 255, 256, 511, 1024, 4095, 8192)
    seq_lens = torch.tensor(
        [edge[(i * 5 + bs) % len(edge)] for i in range(bs)],
        dtype=torch.int32,
        device=device,
    )
    out_cache_loc = torch.randint(0, 16384, (rows,), dtype=torch.int64, device=device)

    seq_in = (
        (seq_lens + qo_len)[:, None]
        + torch.arange(-qo_len + 1, 1, dtype=torch.int32, device=device)
    ).flatten()
    req_rep = req_pool.repeat_interleave(qo_len)

    prep = build_page_table_positions_small(
        req_to_token=req_to_token,
        req_pool_indices_repeated=req_rep,
        seq_lens_casual=seq_in,
        max_seq_len=max_seq_len,
        page_size=page_size,
        swa_window=swa_window,
    )
    swa_page_ref = build_causal_swa_page_indices_triton(
        req_to_token=req_to_token,
        full_to_swa_mapping=full_to_swa,
        req_pool_indices_repeated=req_rep,
        seq_lens_casual=prep.seq_lens_casual,
        swa_window=swa_window,
        page_index_aligned_size=64,
    )
    low_ref = build_low_ratio_metadata(prep.seq_lens_casual, out_cache_loc, index_topk)

    refs: dict[str, torch.Tensor] = {
        "raw_out_loc": out_cache_loc,
        "seq_lens_casual": prep.seq_lens_casual,
        "positions_casual": prep.positions_casual,
        "page_table": prep.page_table,
        "swa_page_indices": swa_page_ref,
        "swa_topk_lengths": prep.swa_topk_lengths,
        "swa_out_cache_loc": full_to_swa[out_cache_loc].to(torch.int32),
        "c1_out_loc": low_ref.c1_out_loc,
        "c1_topk_lengths_clamp1": low_ref.c1_seq_lens,
        "c1_sparse_topk_lengths": low_ref.c1_sparse_lens,
        "c1_sparse_page_indices": low_ref.c1_page_indices,
        "c2_out_loc": low_ref.c2_out_loc,
        "c2_topk_lengths_clamp1": low_ref.c2_seq_lens,
        "c2_sparse_topk_lengths": low_ref.c2_sparse_lens,
        "c2_sparse_page_indices": low_ref.c2_page_indices,
        "c1_index_page_table": expand_index_page_table(prep.page_table, c1_bpp),
        "c2_index_page_table": expand_index_page_table(prep.page_table, c2_bpp),
    }
    dg_kwargs: dict[str, torch.Tensor | None] = {
        "c1_deep_gemm_metadata": None,
        "c2_deep_gemm_metadata": None,
    }
    try:
        import deep_gemm

        if torch.cuda.get_device_capability()[0] >= 10:
            num_sms = deep_gemm.get_num_sms()
            refs["c1_deep_gemm_metadata"] = deep_gemm.get_paged_mqa_logits_metadata(
                low_ref.c1_seq_lens.view(-1, qo_len), page_size // c1_bpp, num_sms
            )
            refs["c2_deep_gemm_metadata"] = deep_gemm.get_paged_mqa_logits_metadata(
                low_ref.c2_seq_lens.view(-1, qo_len),
                (page_size // 2) // c2_bpp,
                num_sms,
            )
    except Exception:
        pass

    got = {k: torch.full_like(v, 777) for k, v in refs.items()}
    if c1_bpp == 1:
        got["c1_index_page_table"] = got["page_table"]
    if c2_bpp == 1:
        got["c2_index_page_table"] = got["page_table"]

    refresh_early_verify_metadata_inplace(
        req_to_token=req_to_token,
        full_to_swa_mapping=full_to_swa,
        req_pool_indices=req_pool,
        seq_lens=seq_lens,
        out_cache_loc=out_cache_loc,
        qo_len=qo_len,
        page_size=page_size,
        swa_window=swa_window,
        index_topk=index_topk,
        c1_bpp=c1_bpp,
        c2_bpp=c2_bpp,
        **{**dg_kwargs, **got},
    )
    for name, ref in refs.items():
        assert torch.equal(got[name], ref), name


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
