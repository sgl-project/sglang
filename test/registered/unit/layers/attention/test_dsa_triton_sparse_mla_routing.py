# SPDX-License-Identifier: Apache-2.0
"""Check packed FP8 dispatch without requiring a particular GPU."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.arg_groups import overrides
from sglang.srt.layers.attention import dsa_backend as dsa
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_DSA_KERNELS = "sglang.kernels.ops.attention.dsa"


def _backend(sm, union=0):
    backend = dsa.DeepseekSparseAttnBackend.__new__(dsa.DeepseekSparseAttnBackend)
    backend.device_sm_major = sm
    backend.dsa_prefill_impl = "triton_sparse_mla"
    backend.dsa_triton_union = union
    backend.dsa_kv_cache_store_fp8 = True
    backend.dsa_index_kpool = 1
    backend.dsa_shards_index_k = False
    backend._triton_sparse_mla_workspaces = {}
    backend._triton_sparse_mla_prefill_entry = (
        backend._forward_triton_sparse_mla,
        None,
    )
    return backend


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize(
    "sm,union,packed",
    [(9, 0, False), (10, 0, False), (12, 0, True), (12, 2, False), (13, 0, False)],
)
def test_scaled_fp8_ragged_prefill(sm, union, packed, prefix):
    # Enough work to select the FP8 Q kernel if the architecture check regresses.
    rows, heads = 64, 16
    q = torch.zeros(rows, heads, 576, dtype=torch.bfloat16)
    k = torch.zeros(rows, 1, 576, dtype=torch.bfloat16)
    pool = torch.empty(256, 1, 656, dtype=torch.float8_e4m3fn)
    indices = torch.tensor([[1, -1, 0]], dtype=torch.int32).repeat(rows, 1)
    slots = torch.arange(rows + int(prefix), dtype=torch.int32) + 7
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_prefix_lens_cpu=[int(prefix)],
        out_cache_loc=slots[int(prefix) :],
    )
    layer = SimpleNamespace(
        layer_id=0,
        is_cross_attention=False,
        tp_q_head_num=heads,
        v_head_dim=512,
        head_dim=576,
        scaling=0.0625,
    )
    backend = _backend(sm, union)
    backend.use_mha = False
    backend.use_fused_topk = True
    backend.dsa_topk_backend = Mock()
    backend.hisparse_coordinator = None
    backend.token_to_kv_pool = SimpleNamespace(layer_router=Mock())
    backend.kv_layers.read.return_value.key.return_value = pool
    backend.forward_metadata = SimpleNamespace(
        dcp_gathered_prefill=False,
        page_table_1_flattened=slots if prefix else None,
        dsa_cache_seqlens_int32=None,
    )
    tc = Mock()
    with (
        patch.object(dsa, "_is_cuda", True),
        patch.object(dsa.KVWriteLoc, "for_layer"),
        patch.object(dsa, "_cat", torch.cat),
        patch.object(dsa, "concat_mla_absorb_q_general", return_value=q),
        patch.object(dsa, "dequantize_k_cache_paged_dsa", return_value=k) as gather,
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.dict(
            sys.modules,
            {
                f"{_DSA_KERNELS}.fp8_tc_sparse_mla": SimpleNamespace(
                    fp8_tc_sparse_mla_forward=tc
                )
            },
        ),
        patch(
            f"{_DSA_KERNELS}.triton_sparse_mla_prefill.sparse_mla_prefill",
            autospec=True,
        ) as bf16,
    ):
        backend.forward_extend(
            q, k[..., :512], k, layer, batch, k_rope=k[..., 512:], topk_indices=indices
        )
    if packed:
        bf16.assert_not_called()
        gather.assert_not_called()
        tc.assert_called_once()
        args = tc.call_args.kwargs
        assert args["kv_cache"] is pool
        torch.testing.assert_close(
            args["page_table_1"],
            torch.tensor([[8, -1, 7]], dtype=torch.int32).repeat(rows, 1),
        )
    else:
        tc.assert_not_called()
        bf16.assert_called_once()
        assert gather.call_count == int(prefix)
        query, cache, table = bf16.call_args.args[:3]
        assert query.dtype == cache.dtype == torch.bfloat16
        torch.testing.assert_close(table, indices)
        assert bf16.call_args.kwargs["union"] == union


@pytest.mark.parametrize("sm,cuda", [(9, True), (10, True), (12, False), (13, True)])
def test_direct_packed_kv_rejected_off_sm12x(sm, cuda):
    backend = _backend(sm)
    backend.kv_cache_dtype = torch.float8_e4m3fn
    backend._triton_num_q_heads = 16
    backend._triton_has_attention_sinks = False
    with (
        patch.object(dsa, "_is_cuda", cuda),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        with pytest.raises(ValueError, match="SM12x"):
            backend._validate_triton_phase("decode")
        for rows in (4, 64):
            with pytest.raises(ValueError, match="SM12x"):
                backend._forward_triton_sparse_mla(
                    torch.empty(rows, 16, 576, dtype=torch.bfloat16),
                    torch.empty(32, 1, 656, dtype=torch.uint8),
                    512,
                    torch.zeros(rows, 8, dtype=torch.int32),
                    0.0625,
                )


def test_sm12x_fp8_splitk_with_sink_and_decode_union_override():
    backend = _backend(12, union=2)
    q = torch.zeros(4, 16, 576, dtype=torch.bfloat16)
    pool = torch.empty(32, 1, 656, dtype=torch.uint8)
    idx = torch.zeros(4, 8, dtype=torch.int32)
    sink = torch.linspace(-4, 4, 16)
    out = torch.ones(1, 4, 16, 512, dtype=torch.bfloat16)
    lse = torch.zeros(4, 16)
    with (
        patch.object(dsa, "_is_cuda", True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)
        ),
        patch(
            f"{_DSA_KERNELS}.triton_sparse_mla_decode.triton_sparse_mla_decode_splitk",
            return_value=(out, lse),
        ) as splitk,
    ):
        with pytest.raises(ValueError, match="--dsa-triton-union"):
            backend._forward_triton_sparse_mla(q, pool, 512, idx, 0.0625)
        result = backend._forward_triton_sparse_mla(
            q, pool, 512, idx, 0.0625, attn_sink=sink, union=0
        )
    splitk.assert_called_once()
    assert splitk.call_args.kwargs["natural_lse"]
    assert splitk.call_args.kwargs["return_lse"]
    torch.testing.assert_close(
        result, torch.sigmoid(-sink).bfloat16()[None, :, None].expand_as(out[0])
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
    )
    platform = SimpleNamespace(is_cuda=True, is_npu=False, is_xpu=False, is_hip=False)
    with (
        patch.object(
            overrides, "model_config_of", return_value=SimpleNamespace(hf_config=hf)
        ),
        patch.object(overrides, "get_platform", return_value=platform),
        patch.object(torch.cuda, "get_device_capability", return_value=capability),
    ):
        if capability[0] != 12:
            with pytest.raises(ValueError, match="bfloat16"):
                overrides._dsa_kv_cache_dtype_default(view)
            return
        assert overrides._dsa_kv_cache_dtype_default(view) == {}
        assert overrides._dsa_split_backend_resolution(view) == {
            "dsa_decode_backend": "triton_sparse_mla"
        }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
