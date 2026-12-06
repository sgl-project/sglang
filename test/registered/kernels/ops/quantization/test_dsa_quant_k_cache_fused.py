"""Bit-exactness tests for the fused MLA quantize-and-scatter kernel."""

import pytest
import torch

from sglang.kernels.ops.kvcache.mla_buffer import (
    set_mla_kv_buffer_naive,
    set_mla_kv_buffer_triton,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    fp8_ds_mla_row_width,
    quantize_and_set_mla_kv_buffer,
    quantize_k_cache_separate,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = "cuda"


def _make_buffers_and_inputs(num_tokens, dim_nope, dim_rope, num_slots, layout="flat"):
    latent = torch.randn(
        (num_tokens, dim_nope + dim_rope), dtype=torch.bfloat16, device=DEVICE
    )
    k_nope = latent[:, :dim_nope]
    k_rope = latent[:, dim_nope:] if dim_rope else None
    row_bytes = fp8_ds_mla_row_width(dim_nope, dim_rope)
    if layout == "unpacked_paged":
        page_size = 4
        pages = num_slots // page_size
        base_ref = torch.zeros(
            (pages, page_size + 1, 1, row_bytes), dtype=torch.uint8, device=DEVICE
        )
        base_fused = base_ref.clone()
        kv_ref = base_ref[:, :page_size]
        kv_fused = base_fused[:, :page_size]
    elif layout == "packed_paged":
        page_size = 4
        pages = num_slots // page_size
        kv_ref = torch.zeros(
            (pages, page_size, 1, row_bytes), dtype=torch.uint8, device=DEVICE
        )
        kv_fused = kv_ref.clone()
    else:
        kv_ref = torch.zeros(
            (num_slots, 1, row_bytes), dtype=torch.uint8, device=DEVICE
        )
        kv_fused = kv_ref.clone()
    loc = torch.randperm(num_slots - 1, device=DEVICE)[:num_tokens].to(torch.int64) + 1
    return kv_ref, kv_fused, loc, k_nope, k_rope


def _reference(
    kv_buffer,
    loc,
    k_nope,
    k_rope,
    scale_ue8m0,
    dcp_world_size=1,
    dcp_rank=0,
    layout="flat",
):
    nope_u8, rope_u8 = quantize_k_cache_separate(
        k_nope, k_rope, scale_ue8m0=scale_ue8m0
    )
    target = (
        kv_buffer.view(-1, 1, kv_buffer.shape[-1])
        if layout == "packed_paged"
        else kv_buffer
    )
    if dcp_world_size == 1:
        set_mla_kv_buffer_triton(target, loc, nope_u8, rope_u8)
    else:
        set_mla_kv_buffer_naive(
            target,
            loc,
            nope_u8,
            rope_u8,
            reserved_skip_index=0,
            dcp_world_size=dcp_world_size,
            dcp_rank=dcp_rank,
        )


@pytest.mark.parametrize("dim_nope", [512, 256])
@pytest.mark.parametrize("dim_rope", [64, 0])
@pytest.mark.parametrize("scale_ue8m0", [False, True])
@pytest.mark.parametrize("layout", ["flat", "packed_paged", "unpacked_paged"])
def test_fused_parity(dim_nope, dim_rope, scale_ue8m0, layout):
    kv_ref, kv_fused, loc, k_nope, k_rope = _make_buffers_and_inputs(
        33, dim_nope, dim_rope, 1024, layout
    )
    _reference(kv_ref, loc, k_nope, k_rope, scale_ue8m0, layout=layout)
    torch.cuda.set_sync_debug_mode("error")
    try:
        quantize_and_set_mla_kv_buffer(
            kv_fused, loc, k_nope, k_rope, scale_ue8m0=scale_ue8m0
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(kv_fused, kv_ref)


def test_no_redundant_rope_clone():
    class CountingTensor(torch.Tensor):
        contiguous_calls = 0

        @staticmethod
        def __new__(cls, data, *args, **kwargs):
            return torch.Tensor._make_subclass(cls, data, data.requires_grad)

        def contiguous(self, *args, **kwargs):
            type(self).contiguous_calls += 1
            return super().contiguous(*args, **kwargs)

    latent = torch.randn((64, 576), dtype=torch.bfloat16, device=DEVICE)
    k_nope = latent[:, :512]
    k_rope = latent[:, 512:].as_subclass(CountingTensor)
    kv_buffer = torch.zeros(
        (1024, 1, fp8_ds_mla_row_width(512, 64)), dtype=torch.uint8, device=DEVICE
    )
    loc = torch.arange(64, device=DEVICE, dtype=torch.int64) + 1
    quantize_and_set_mla_kv_buffer(kv_buffer, loc, k_nope, k_rope)
    assert CountingTensor.contiguous_calls == 0
    CountingTensor.contiguous_calls = 0
    quantize_k_cache_separate(k_nope, k_rope)
    assert CountingTensor.contiguous_calls == 0


def test_padded_rows_are_skipped():
    num_real, padded = 8, 64
    kv_buffer, _, _, k_nope, k_rope = _make_buffers_and_inputs(padded, 512, 64, 1024)
    loc = torch.zeros(padded, dtype=torch.int64, device=DEVICE)
    loc[:num_real] = torch.arange(1, num_real + 1, device=DEVICE)
    k_nope[num_real:] = float("nan")
    k_rope[num_real:] = float("nan")
    quantize_and_set_mla_kv_buffer(kv_buffer, loc, k_nope, k_rope)
    assert torch.equal(kv_buffer[0], torch.zeros_like(kv_buffer[0]))


@pytest.mark.parametrize("dcp_rank", [0, 1, 2, 3])
def test_fused_dcp(dcp_rank):
    kv_ref, kv_fused, loc, k_nope, k_rope = _make_buffers_and_inputs(64, 512, 64, 1024)
    _reference(kv_ref, loc, k_nope, k_rope, False, dcp_world_size=4, dcp_rank=dcp_rank)
    quantize_and_set_mla_kv_buffer(
        kv_fused, loc, k_nope, k_rope, dcp_world_size=4, dcp_rank=dcp_rank
    )
    assert torch.equal(kv_fused, kv_ref)


def test_empty_batch():
    kv_buffer, _, loc, k_nope, k_rope = _make_buffers_and_inputs(0, 512, 64, 128)
    quantize_and_set_mla_kv_buffer(kv_buffer, loc, k_nope, k_rope)
    assert loc.numel() == 0


def test_strided_3d_buffer_and_int32_loc():
    row_bytes = fp8_ds_mla_row_width(512, 64)
    backing_ref = torch.zeros((128, 2, row_bytes), dtype=torch.uint8, device=DEVICE)
    backing_fused = backing_ref.clone()
    kv_ref = backing_ref[:, :1]
    kv_fused = backing_fused[:, :1]
    latent = torch.randn((33, 576), dtype=torch.bfloat16, device=DEVICE)
    k_nope, k_rope = latent[:, :512], latent[:, 512:]
    loc = torch.randperm(127, device=DEVICE)[:33].to(torch.int32) + 1
    _reference(kv_ref, loc, k_nope, k_rope, scale_ue8m0=True)
    quantize_and_set_mla_kv_buffer(kv_fused, loc, k_nope, k_rope, scale_ue8m0=True)
    assert torch.equal(backing_fused, backing_ref)
