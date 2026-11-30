from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.vision import (
    prepare_flashinfer_cudnn_vision_attention_metadata,
)
from sglang.srt.models import kimi_k3_vl
from sglang.srt.models.kimi_k3_vl import (
    KimiK3VisionTower,
    sdpa_varlen_attention,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def test_kimi_k3_sdpa_reuses_prepared_segment_bounds():
    class SeqlensThatMustNotSync:
        def tolist(self):
            raise AssertionError("prepared segment bounds must avoid tensor.tolist()")

    q = torch.randn(4, 1, 8)
    k = torch.randn(4, 1, 8)
    v = torch.randn(4, 1, 8)
    bounds = ((0, 2), (2, 4))
    expected = sdpa_varlen_attention(q, k, v, torch.tensor([0, 2, 4]))
    actual = sdpa_varlen_attention(
        q,
        k,
        v,
        SeqlensThatMustNotSync(),
        segment_bounds=bounds,
    )

    assert torch.equal(actual, expected)


def test_kimi_k3_vision_tower_reuses_prepared_forward_metadata(monkeypatch):
    config = SimpleNamespace(
        patch_size=2,
        init_pos_emb_height=2,
        init_pos_emb_width=2,
        init_pos_emb_time=1,
        pos_emb_type="divided_fixed",
        pos_emb_interpolation_mode="bilinear",
        patch_embed_proj_bias=False,
        merge_kernel_size=(1, 1),
        merge_type="sd2_tpool",
        vt_hidden_size=8,
        vt_num_attention_heads=1,
        vt_num_hidden_layers=0,
        num_hidden_layers=0,
        vt_intermediate_size=16,
        qkv_hidden_size=8,
        norm_type="rmsnorm",
        activation_func="gelu_pytorch_tanh",
        attn_bias=False,
        linear_bias=False,
    )
    tower = KimiK3VisionTower(config).eval()
    pixel_values = torch.randn(4, 3, 2, 2)
    grid_thws = torch.tensor([[1, 2, 2]])
    grid_thw_list = ((1, 2, 2),)
    reference = tower(pixel_values, grid_thws)
    metadata = tower.prepare_forward_metadata(
        grid_thws,
        grid_thw_list=grid_thw_list,
        total_tokens=pixel_values.shape[0],
        dtype=pixel_values.dtype,
    )
    assert metadata.position_embeddings is not None

    def fail_reprepare(**_):
        raise AssertionError("forward metadata must be reused")

    def fail_position_recompute(*_args, **_kwargs):
        raise AssertionError("prepared position embeddings must be reused")

    monkeypatch.setattr(tower.encoder, "prepare_forward_metadata", fail_reprepare)
    monkeypatch.setattr(
        tower.patch_embed.pos_emb,
        "position_embeddings",
        fail_position_recompute,
    )
    actual = tower(
        pixel_values,
        grid_thws,
        grid_thw_list=grid_thw_list,
        forward_metadata=metadata,
    )

    assert len(actual) == len(reference) == 1
    torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0, equal_nan=True)


def test_kimi_k3_temporal_position_follows_spatial_weight_device():
    # Selective parameter placement can leave the non-persistent time buffer
    # on CPU. A temporal grid must still follow the spatial weight device.
    position = kimi_k3_vl.Learnable2DInterpPosEmbDividedFixed(2, 2, 2, 8)
    position.weight = torch.nn.Parameter(torch.empty(2, 2, 8, device="meta"))
    assert position.time_weight.device.type == "cpu"

    result = position.position_embeddings(
        torch.tensor([[2, 2, 2]]), grid_thw_list=((2, 2, 2),)
    )

    assert result.device.type == "meta"
    assert result.shape == (8, 8)
    assert position.time_weight.device.type == "cpu"


def test_flashinfer_cudnn_metadata_uses_bucketed_element_indptrs():
    metadata = prepare_flashinfer_cudnn_vision_attention_metadata(
        torch.tensor([0, 480, 1200], dtype=torch.int32),
        device=torch.device("cpu"),
        elem_per_token=1536,
    )

    expected_indptr = torch.tensor(
        [0, 480 * 1536, 1200 * 1536] + [1200 * 1536] * 6,
        dtype=torch.int32,
    )
    assert torch.equal(metadata.packed_indptrs, expected_indptr.repeat(3))
    assert metadata.sequence_lengths.flatten().tolist() == [480, 720] + [0] * 6
    assert metadata.flashinfer_max_seqlen == 4096


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
