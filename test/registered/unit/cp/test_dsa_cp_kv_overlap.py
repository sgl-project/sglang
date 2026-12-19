import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.cp import interleave as cp_interleave
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("with_rope", [False, True])
def test_cp_kv_overlap_switch_preserves_serial_and_rope_paths(enabled, with_rope):
    """Disabling overlap runs the indexer immediately, including with RoPE."""
    topk = torch.zeros((4, 8), dtype=torch.int32)
    kv = torch.ones((4, 4))
    indexer = Mock(return_value=topk, topk_output_width=8)
    attention = SimpleNamespace(
        indexer=indexer,
        rotary_emb=object() if with_rope else None,
        kv_lora_rank=2,
        qk_rope_head_dim=2,
        _fuse_rope_for_trtllm_mla=lambda _: False,
    )
    batch = object()
    overlap = cp_interleave.DSAInterleaveCPIndexerOverlap(attention, batch)
    k = torch.ones((4, 1, 2))
    args = dict(
        x=torch.zeros((4, 2)),
        q_lora=torch.zeros((4, 2)),
        positions=torch.arange(4),
        forward_batch=batch,
        layer_id=0,
    )
    with (
        envs.SGLANG_ENABLE_DSA_CP_KV_OVERLAP.override(enabled),
        patch("sglang.srt.utils.is_cuda", return_value=True),
        patch.object(cp_interleave, "is_interleave_extend", return_value=True),
        patch.object(
            cp_interleave, "indexer_with_cp_kv", return_value=(topk, kv)
        ) as gather,
        patch.object(
            dsa_backend,
            "prepare_kv_for_attention",
            return_value=(k, k),
        ) as serial,
    ):
        selected = overlap.run_indexer(k_nope=k, latent_cache=kv, **args)
        if enabled and with_rope:
            assert selected is None
            gather.assert_not_called()
        else:
            assert selected is topk
        result = overlap.prepare_qkv(k, k, k, k, selected, defer_materialization=False)
        assert result[-1] is topk
        if enabled:
            indexer.assert_not_called()
            gather.assert_called_once()
            serial.assert_not_called()
        else:
            indexer.assert_called_once_with(**args)
            gather.assert_not_called()
            serial.assert_called_once()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
