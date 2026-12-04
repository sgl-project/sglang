import sys

import pytest
import torch

from sglang.kernels.ops.attention.flash_attention_v3 import (
    _flash_attn_varlen_func_musa_fp32,
)
from sglang.test.ci.ci_register import register_musa_ci

register_musa_ci(est_time=1, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _varlen_sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    outputs = []
    q_offsets = cu_seqlens_q.tolist()
    k_offsets = cu_seqlens_k.tolist()
    for q_start, q_end, k_start, k_end in zip(
        q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]
    ):
        q_i = q[q_start:q_end].transpose(0, 1)
        k_i = k[k_start:k_end].transpose(0, 1)
        v_i = v[k_start:k_end].transpose(0, 1)
        scores = q_i @ k_i.transpose(-1, -2) * softmax_scale
        outputs.append(torch.softmax(scores, dim=-1) @ v_i)
    return torch.cat(outputs, dim=1).transpose(0, 1)


def test_musa_fp32_varlen_attention_matches_reference():
    torch.manual_seed(0)
    q = torch.randn(5, 2, 4, dtype=torch.float32)
    k = torch.randn(8, 2, 4, dtype=torch.float32)
    v = torch.randn(8, 2, 4, dtype=torch.float32)
    cu_seqlens_q = torch.tensor([0, 2, 5], dtype=torch.int32)
    cu_seqlens_k = torch.tensor([0, 5, 8], dtype=torch.int32)

    actual = _flash_attn_varlen_func_musa_fp32(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=0.5,
        causal=False,
        qv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        pack_gqa=False,
        only_qv=False,
        return_softmax_lse=False,
        sinks=None,
        out=None,
    )

    expected = _varlen_sdpa_reference(
        q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale=0.5
    )
    torch.testing.assert_close(actual, expected)


def test_musa_fp32_batched_attention_matches_reference():
    torch.manual_seed(1)
    q = torch.randn(2, 3, 2, 4, dtype=torch.float32)
    k = torch.randn(2, 5, 2, 4, dtype=torch.float32)
    v = torch.randn(2, 5, 2, 4, dtype=torch.float32)

    actual = _flash_attn_varlen_func_musa_fp32(
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=0.5,
        causal=False,
        qv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        pack_gqa=False,
        only_qv=False,
        return_softmax_lse=False,
        sinks=None,
        out=None,
    )

    scores = (q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) * 0.5
    expected = (torch.softmax(scores, dim=-1) @ v.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(actual, expected)


def test_musa_fp32_varlen_attention_rejects_paged_attention():
    q = torch.randn(2, 2, 4, dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="paged"):
        _flash_attn_varlen_func_musa_fp32(
            q,
            q,
            q,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=None,
            page_table=torch.zeros(1, dtype=torch.int32),
            softmax_scale=None,
            causal=False,
            qv=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            window_size=(-1, -1),
            attention_chunk=None,
            softcap=None,
            pack_gqa=False,
            only_qv=False,
            return_softmax_lse=False,
            sinks=None,
            out=None,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
