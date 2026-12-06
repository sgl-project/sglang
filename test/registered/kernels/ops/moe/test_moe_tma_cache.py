# SPDX-License-Identifier: Apache-2.0
import gc
import os
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    _B_DESC_CACHE,
    _get_b_tma_desc_cached,
    clear_b_tma_desc_cache,
)
from sglang.srt.layers.offloader import OffloaderV1, OffloaderV2
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


class _DummyMoeLayer(torch.nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(
            torch.empty(2, 64, 64, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.w2_weight = torch.nn.Parameter(
            torch.empty(2, 64, 64, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.staged_refs: list[weakref.ReferenceType[torch.Tensor]] = []

    def forward(self):
        self.staged_refs = [
            weakref.ref(self.w13_weight),
            weakref.ref(self.w2_weight),
        ]
        d13 = _get_b_tma_desc_cached(self.w13_weight, 32, 32)
        d2 = _get_b_tma_desc_cached(self.w2_weight, 32, 32)
        return d13.base.data_ptr(), d2.base.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_descriptor_does_not_follow_a_rebound_parameter():
    storage = torch.empty(2, 64, 64, dtype=torch.bfloat16, device="cuda")
    first = torch.nn.Parameter(storage)
    second = torch.nn.Parameter(storage)
    clear_b_tma_desc_cache()
    try:
        old = _get_b_tma_desc_cached(first, 32, 32)
        assert _get_b_tma_desc_cached(first, 32, 32) is old
        # offload rebinds the first parameter; another layer can reuse its address
        first.data = torch.empty(0, dtype=storage.dtype, device=storage.device)
        current = _get_b_tma_desc_cached(second, 32, 32)
        assert current.base.data_ptr() == second.data_ptr()
        assert tuple(current.base.shape) == tuple(second.shape)
        assert _get_b_tma_desc_cached(second, 32, 32) is current
    finally:
        clear_b_tma_desc_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_offloader_v1_skips_tma_desc_cache_and_releases_staged_weights():
    """OffloaderV1 staged weights must not stay in the TMA descriptor cache;
    they are freed after the forward, while resident weights are still cached."""
    device = torch.device("cuda")
    offloaded_layer = _DummyMoeLayer(device)
    resident_layer = _DummyMoeLayer(device)
    offloader = OffloaderV1(cpu_offload_max_bytes=1024**3)
    offloaded_layer = offloader.maybe_offload_to_cpu(offloaded_layer)
    assert offloaded_layer.w13_weight.device.type == "cpu"
    assert offloaded_layer.w2_weight.device.type == "cpu"

    clear_b_tma_desc_cache()
    try:
        offloaded_layer()
        assert len(_B_DESC_CACHE) == 0
        gc.collect()
        assert all(ref() is None for ref in offloaded_layer.staged_refs)

        # Resident layers still cache their descriptors.
        resident_layer()
        assert len(_B_DESC_CACHE) == 2
    finally:
        clear_b_tma_desc_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_offloader_v2_skips_tma_desc_cache_and_releases_staged_weights():
    """OffloaderV2 onloaded weights must not stay in the TMA descriptor cache;
    they are freed once the layer is offloaded again."""
    device = torch.device("cuda")
    layers = [_DummyMoeLayer(device), _DummyMoeLayer(device)]
    alt_stream = torch.cuda.Stream(device=device)
    clear_b_tma_desc_cache()
    try:
        with (
            patch(
                "sglang.srt.layers.offloader.get_parallel",
                return_value=SimpleNamespace(dp_rank=0, num_dp_ranks=1),
            ),
            patch("sglang.srt.layers.offloader.get_stream", return_value=alt_stream),
            patch.dict(os.environ, {"SGLANG_RUN_ID": "test-moe-tma-cache"}),
        ):
            offloader = OffloaderV2(
                group_size=1, num_in_group=1, prefetch_step=1, mode="cpu"
            )
            layers = offloader.wrap_modules(
                iter(layers),
                submodule_accessor=lambda module: module,
                whitelist_param_names_creator=lambda module: [
                    "w13_weight",
                    "w2_weight",
                ],
            )
            offloader.post_init()

        layers[0]()
        assert len(_B_DESC_CACHE) == 0
        gc.collect()
        assert all(ref() is None for ref in layers[0].staged_refs)
    finally:
        clear_b_tma_desc_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_layerwise_offloaded_weight_skips_tma_desc_cache():
    """A weight marked _sglang_layerwise_offloaded never enters the descriptor cache,
    so dropping the last reference frees it."""
    clear_b_tma_desc_cache()
    try:
        weight = torch.empty(2, 64, 64, dtype=torch.bfloat16, device="cuda")
        setattr(weight, "_sglang_layerwise_offloaded", True)
        weight_ref = weakref.ref(weight)

        desc = _get_b_tma_desc_cached(weight, 32, 32)
        assert desc.base is weight
        assert len(_B_DESC_CACHE) == 0

        del desc, weight
        gc.collect()
        assert weight_ref() is None
    finally:
        clear_b_tma_desc_cache()


if __name__ == "__main__":
    args = ["-x" if arg == "-f" else arg for arg in sys.argv[1:]]
    sys.exit(pytest.main([__file__, *args]))
