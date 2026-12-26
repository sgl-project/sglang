# SPDX-License-Identifier: Apache-2.0
"""Unit tests for attention-sink Triton DSA backend overrides, DFly checks,
and the H20 Hy4-Flash small-head sink route."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.arg_groups.model_override_base import ResolvedView
from sglang.srt.arg_groups.overrides import _learnable_sink_dsa_backends
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.h20_sink_route import (
    h20_sink_decode_kv_splits,
    h20_sink_prefill_union,
    h20_sink_route_enabled,
    use_h20_sink_decode,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.speculative.dfly_utils import check_dfly_attention_backends
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

HY4F = "HYV4FlashForConditionalGeneration"
HY4F_TEXT = "HYV4FlashForCausalLM"


class _DispatchProbeBackend(DeepseekSparseAttnBackend):
    def __init__(self, *, route: bool):
        self._h20_sink_route = route
        self._h20_num_sms = 78
        self.dsa_index_topk = 2048
        self.sparse_prefill_small_heads = False
        self.flashmla_sparse_head_padding = 64
        self._sink_pad_cache = {}
        self.calls = []

    def _call_flash_mla_sparse_fwd(self, *, q, d_v, **_):
        self.calls.append("flashmla")
        return q.new_zeros(*q.shape[:2], d_v), None, None


@pytest.mark.parametrize(
    "archs,name,sm,deterministic,expected",
    [
        ([HY4F], "NVIDIA H20-3e", 9, False, True),
        ([HY4F], "NVIDIA H20", 9, False, True),
        ([HY4F_TEXT], "NVIDIA H20", 9, False, True),
        ([HY4F], "NVIDIA H20-3e", 9, True, False),
        ([HY4F], "NVIDIA H200", 9, False, False),
        ([HY4F], "NVIDIA H100 80GB HBM3", 9, False, False),
        ([HY4F], "NVIDIA B200", 10, False, False),
        (["HYV4ForCausalLM"], "NVIDIA H20-3e", 9, False, False),
        (["Ernie5_5_MoeForCausalLM"], "NVIDIA H20-3e", 9, False, False),
        ([], "NVIDIA H20-3e", 9, False, False),
    ],
)
def test_gate_admits_only_hy4_flash_on_h20_skus(
    archs, name, sm, deterministic, expected
):
    cfg = SimpleNamespace(architectures=archs)
    assert (
        h20_sink_route_enabled(
            hf_config=cfg,
            device_name=name,
            device_sm_major=sm,
            deterministic=deterministic,
        )
        is expected
    )


def test_env_switch_disables_the_route():
    cfg = SimpleNamespace(architectures=[HY4F])
    with envs.SGLANG_DSA_H20_SINK_TRITON.override(False):
        assert not h20_sink_route_enabled(
            hf_config=cfg,
            device_name="NVIDIA H20-3e",
            device_sm_major=9,
            deterministic=False,
        )


def test_h20_union_and_split_heuristics():
    assert h20_sink_prefill_union(4, 2048) == 4
    assert h20_sink_prefill_union(8, 2048) == 2
    assert h20_sink_prefill_union(8, 512) == 4
    assert h20_sink_prefill_union(16, 512) == 4
    assert h20_sink_prefill_union(8, 2176) == 0
    assert h20_sink_prefill_union(4, 2112) == 0
    assert h20_sink_decode_kv_splits(6, 2048, 78, 64) == 16
    assert h20_sink_decode_kv_splits(48, 512, 78, 64) == 1


def test_h20_split_k_decode_boundaries():
    # Extend and verify: split-K decode up to 256 rows and 512 Ki rows x width.
    assert use_h20_sink_decode(256, 512)
    assert not use_h20_sink_decode(257, 512)
    assert use_h20_sink_decode(240, 2176)
    assert not use_h20_sink_decode(241, 2176)
    # Plain decode takes split-K decode at any batch size under the route; the
    # stock dispatch keeps its 64 Ki rows x width cap.
    route = _DispatchProbeBackend(route=True)
    stock = _DispatchProbeBackend(route=False)
    kv = torch.zeros(16, 1, 576, dtype=torch.bfloat16)
    sink = torch.zeros(8)
    with patch("sglang.srt.layers.attention.dsa_backend._is_cuda", True):
        for rows, width, stock_decodes in (
            (6, 2048, True),
            (257, 512, False),
            (1024, 2048, False),
        ):
            q = torch.zeros(rows, 8, 512, dtype=torch.bfloat16)
            table = torch.zeros(rows, width, dtype=torch.int32)
            assert route._use_triton_sink_decode(q, kv, table, sink)
            assert stock._use_triton_sink_decode(q, kv, table, sink) is stock_decodes


@pytest.mark.parametrize(
    "heads,width,kv_dtype,sink,expected",
    [
        # TP=4 and TP=8 Hy4-Flash small-head shapes (<= 16 local heads).
        (4, 2048, torch.bfloat16, True, "triton"),
        (4, 2112, torch.bfloat16, True, "triton"),
        (8, 2048, torch.bfloat16, True, "triton"),
        (8, 2176, torch.bfloat16, True, "triton"),
        (8, 512, torch.bfloat16, True, "triton"),
        (16, 512, torch.bfloat16, True, "triton"),
        (16, 2048, torch.bfloat16, True, "triton"),
        # >16 heads, FP8 KV pools, and sink-free calls keep FlashMLA.
        (32, 512, torch.bfloat16, True, "flashmla"),
        (8, 2048, torch.float8_e4m3fn, True, "flashmla"),
        (8, 2048, torch.bfloat16, False, "flashmla"),
    ],
)
def test_flashmla_sparse_dispatch(heads, width, kv_dtype, sink, expected):
    backend = _DispatchProbeBackend(route=True)

    def fake_h20_route(_backend, *, q_all, v_head_dim, **_):
        backend.calls.append("triton")
        return q_all.new_zeros(*q_all.shape[:2], v_head_dim)

    with patch(
        "sglang.srt.layers.attention.dsa.dsa_backend_fused_qpad."
        "forward_h20_sink_small_heads",
        side_effect=fake_h20_route,
    ):
        q = torch.zeros(4, heads, 576, dtype=torch.bfloat16)
        kv = torch.zeros(16, 1, 576, dtype=kv_dtype)
        out = backend._forward_flashmla_sparse(
            q_all=q,
            kv_cache=kv,
            v_head_dim=512,
            page_table_1=torch.zeros(4, width, dtype=torch.int32),
            sm_scale=1.0,
            topk_length=torch.full((4,), width, dtype=torch.int32),
            attn_sink=torch.zeros(heads) if sink else None,
        )
    assert tuple(out.shape) == (4, heads, 512)
    assert backend.calls == [expected]


def test_learnable_sink_cli_backends_and_dfly_guard():
    def resolve(
        prefill=None, decode=None, dcp_size=1, kv="bfloat16", cap=(9, 0), hip=False
    ):
        view = ResolvedView(
            SimpleNamespace(
                dsa_prefill_backend=prefill,
                dsa_decode_backend=decode,
                dcp_size=dcp_size,
                enable_prefill_cp=False,
            )
        )
        with patch("sglang.srt.arg_groups.overrides.get_platform") as mock_plat:
            mock_plat.return_value.is_hip = hip
            return _learnable_sink_dsa_backends(
                view, model_arch=HY4F, kv_cache_dtype=kv, capability=cap
            )

    # Defaults stay on flashmla_sparse.
    assert resolve() == {
        "dsa_prefill_backend": "flashmla_sparse",
        "dsa_decode_backend": "flashmla_sparse",
    }
    # Explicit Triton prefill and decode backends are admitted on SM90+.
    assert resolve(prefill="triton_sparse_mla", decode="triton") == {}
    # SM80 rejects triton_sparse_mla; DCP > 1 rejects non-trtllm backends.
    with pytest.raises(ValueError, match="SM90"):
        resolve(prefill="triton_sparse_mla", cap=(8, 0))
    with pytest.raises(ValueError, match="dcp-size"):
        resolve(decode="triton", dcp_size=2, cap=(10, 0))

    # FlashMLA has no SM12x kernels: SM120/SM121 default to the Triton backends
    # and refuse flashmla_sparse. ROCm devices reporting major 12 are unaffected.
    triton_defaults = {
        "dsa_prefill_backend": "triton",
        "dsa_decode_backend": "triton",
    }
    assert resolve(cap=(12, 0)) == triton_defaults
    assert resolve(cap=(12, 1)) == triton_defaults
    assert resolve(prefill="triton_sparse_mla", cap=(12, 1)) == {
        "dsa_decode_backend": "triton"
    }
    with pytest.raises(ValueError, match="SM121, where only Triton backends run"):
        resolve(prefill="flashmla_sparse", cap=(12, 1))
    with pytest.raises(ValueError, match="SM120, where only Triton backends run"):
        resolve(decode="flashmla_sparse", cap=(12, 0))
    assert resolve(cap=(12, 0), hip=True) == {
        "dsa_prefill_backend": "flashmla_sparse",
        "dsa_decode_backend": "flashmla_sparse",
    }

    # DFly admits both flashmla_sparse and triton decode backends.
    methods = {
        "target prefill": TopkTransformMethod.PAGED,
        "target verify": TopkTransformMethod.PAGED,
        "draft block": TopkTransformMethod.PAGED,
    }
    for impl in ("flashmla_sparse", "triton"):
        assert (
            check_dfly_attention_backends(
                draft_decode_impl=impl,
                draft_fused_topk=True,
                target_fused_topk=True,
                transform_methods=methods,
                index_kpool=1,
                has_hisparse=False,
                translates_ids=False,
            )
            is True
        )
