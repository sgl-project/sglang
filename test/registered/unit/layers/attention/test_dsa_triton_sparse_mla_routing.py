# SPDX-License-Identifier: Apache-2.0
"""Check packed FP8 dispatch without requiring a particular GPU."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.arg_groups import overrides
from sglang.srt.layers.attention import dsa_backend as dsa
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "sm,cuda,union,packed",
    [
        (9, True, 0, False),
        (10, True, 0, False),
        (12, False, 0, False),
        (12, True, 0, True),
        (12, True, 2, False),
        (13, True, 0, False),
    ],
)
def test_scaled_fp8_ragged_prefill(sm, cuda, union, packed):
    indices = torch.tensor([[1, -1, 0]], dtype=torch.int32)
    pool = torch.empty(16, 1, 656, dtype=torch.uint8)
    slots = torch.tensor([7, 8])
    with patch.object(dsa, "_is_cuda", cuda):
        table = dsa._triton_packed_slot_table(sm, pool, 512, union, indices, slots)
    if packed:
        torch.testing.assert_close(table, torch.tensor([[8, -1, 7]], dtype=torch.int32))
    else:
        assert table is None
    assert indices.tolist() == [[1, -1, 0]]


@pytest.mark.parametrize("sm,cuda", [(9, True), (10, True), (12, False), (13, True)])
def test_direct_packed_kv_rejected_off_sm12x(sm, cuda):
    backend = SimpleNamespace(device_sm_major=sm, dsa_triton_union=0)
    with (
        patch.object(dsa, "_is_cuda", cuda),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        for rows in (4, 64):
            with pytest.raises(ValueError, match="SM12x"):
                dsa.DeepseekSparseAttnBackend._forward_triton_sparse_mla(
                    backend,
                    torch.empty(rows, 16, 576, dtype=torch.bfloat16),
                    torch.empty(32, 1, 656, dtype=torch.uint8),
                    512,
                    torch.zeros(rows, 8, dtype=torch.int32),
                    0.0625,
                )


def test_triton_sparse_mla_validation():
    validate = dsa._validate_triton_sparse_mla_backend
    kwargs = dict(num_q_heads=8, union=2, index_kpool=1)
    validate(device_sm_major=12, **kwargs)
    with pytest.raises(ValueError, match="learnable attention sinks"):
        validate(device_sm_major=12, has_attention_sinks=True, **kwargs)
    with pytest.raises(ValueError, match="raw .* FP8 KV cache"):
        validate(device_sm_major=10, is_raw_fp8_kv=True, **kwargs)
    with pytest.raises(ValueError, match="requires SM90"):
        validate(device_sm_major=8, **kwargs)


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 0), (12, 1)])
def test_hy4_fp8_sink_opt_in(capability):
    hf = SimpleNamespace(
        architectures=["HYV4FlashForConditionalGeneration"],
        index_topk=2048,
        learnable_sink=True,
    )
    view = SimpleNamespace(
        kv_cache_dtype="fp8_e4m3",
        dsa_prefill_backend="triton_sparse_mla",
        dsa_decode_backend=None,
        dsa_triton_union=0,
        speculative_algorithm=None,
        dcp_size=1,
        enable_prefill_cp=False,
        enable_hisparse=False,
    )
    platform = SimpleNamespace(
        is_cuda=True, is_mlu=False, is_npu=False, is_xpu=False, is_hip=False
    )
    with (
        patch.object(
            overrides, "model_config_of", return_value=SimpleNamespace(hf_config=hf)
        ),
        patch.object(overrides, "get_platform", return_value=platform),
        patch.object(torch.cuda, "get_device_capability", return_value=capability),
    ):
        assert overrides._dsa_kv_cache_dtype_default(view) == {}
        if capability[0] != 12:
            with pytest.raises(ValueError, match="SM100|trtllm"):
                overrides._dsa_split_backend_resolution(view)
            return
        assert overrides._dsa_split_backend_resolution(view) == {
            "dsa_decode_backend": "triton_sparse_mla"
        }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
