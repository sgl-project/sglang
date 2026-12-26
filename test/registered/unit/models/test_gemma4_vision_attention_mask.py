import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Gemma4VisionConfig

from sglang.srt.layers.attention.vision import (
    QKV_BACKEND_IMPL,
    VisionAttentionMetadata,
    VisionSdpaAttention,
)
from sglang.srt.models.gemma_common import gemma4_vision
from sglang.srt.models.gemma_common.gemma4_vision import (
    Gemma4VisionAttention,
    Gemma4VisionEncoder,
    _build_varlen_attention_metadata,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _VarlenReferenceBackend(nn.Module):
    """CPU reference for varlen-only backends (fa3, fa4, triton_attn).

    Ignores dense ``attention_mask`` just like the real GPU varlen backends and
    runs exact bidirectional attention within each ``cu_seqlens`` segment.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.calls: list[dict] = []

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        bsz: int,
        seq_len: int,
        softmax_scale: float | None = None,
        forward_metadata: VisionAttentionMetadata | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "cu_seqlens": cu_seqlens,
                "forward_metadata": forward_metadata,
                "attention_mask": attention_mask,
                "bsz": bsz,
                "seq_len": seq_len,
                "softmax_scale": softmax_scale,
            }
        )
        if forward_metadata is not None:
            cu = forward_metadata.cu_seqlens.tolist()
            expected_max = max(end - start for start, end in zip(cu[:-1], cu[1:]))
            assert forward_metadata.max_seqlen == expected_max
            assert forward_metadata.seq_lens.tolist() == [
                end - start for start, end in zip(cu[:-1], cu[1:])
            ]
        elif cu_seqlens is not None:
            cu = cu_seqlens.tolist()
        else:
            cu = [i * seq_len for i in range(bsz + 1)]

        scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
        out = torch.empty_like(q)
        for start, end in zip(cu[:-1], cu[1:]):
            assert end > start, (
                f"Expected strictly positive segment, got [{start}, {end})"
            )
            qi = q[start:end].transpose(0, 1).unsqueeze(0)
            ki = k[start:end].transpose(0, 1).unsqueeze(0)
            vi = v[start:end].transpose(0, 1).unsqueeze(0)
            oi = F.scaled_dot_product_attention(
                qi, ki, vi, dropout_p=0.0, is_causal=False, scale=scale
            )
            out[start:end] = oi.squeeze(0).transpose(0, 1)
        return out


def _init_weights(module: nn.Module) -> None:
    """Initialize uninitialized ParallelLinear parameters deterministically."""
    for name, param in module.named_parameters():
        if param.ndim >= 2:
            nn.init.normal_(param, mean=0.0, std=0.1)
        elif name.endswith("bias"):
            nn.init.zeros_(param)
        else:
            nn.init.ones_(param)


def _make_config(num_hidden_layers: int = 2) -> Gemma4VisionConfig:
    return Gemma4VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        patch_size=1,
        position_embedding_size=8,
        pooling_kernel_size=2,
        standardize=True,
    )


def _make_patch_positions(valid_lens: list[int], seq_len: int) -> torch.Tensor:
    """Build valid 2-D patch coordinates followed by (-1, -1) suffix padding."""
    rows = []
    for valid_len in valid_lens:
        coords = []
        for idx in range(valid_len):
            coords.append([idx % 4, idx // 4])
        for _ in range(seq_len - valid_len):
            coords.append([-1, -1])
        rows.append(coords)
    return torch.tensor(rows, dtype=torch.long)


class TestGemma4VisionAttentionMask(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                tp_group=None,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=None,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
            )
        )

    def test_build_varlen_metadata_single_padded(self):
        mask = torch.tensor([[True, True, True, False, False]])
        meta = _build_varlen_attention_metadata(mask, device=torch.device("cpu"))
        self.assertIsNotNone(meta)
        self.assertEqual(meta.cu_seqlens.dtype, torch.int32)
        self.assertEqual(meta.cu_seqlens.tolist(), [0, 3, 5])
        self.assertEqual(meta.seq_lens.tolist(), [3, 2])
        self.assertEqual(meta.max_seqlen, 3)

    def test_build_varlen_metadata_unpadded_and_all_padded_no_empty_segments(self):
        unpadded = torch.tensor([[True, True, True, True]])
        meta_full = _build_varlen_attention_metadata(
            unpadded, device=torch.device("cpu")
        )
        self.assertIsNotNone(meta_full)
        self.assertEqual(meta_full.cu_seqlens.tolist(), [0, 4])
        self.assertEqual(meta_full.seq_lens.tolist(), [4])
        self.assertEqual(meta_full.max_seqlen, 4)

        all_pad = torch.tensor([[False, False, False, False]])
        meta_pad = _build_varlen_attention_metadata(all_pad, device=torch.device("cpu"))
        self.assertIsNotNone(meta_pad)
        self.assertEqual(meta_pad.cu_seqlens.tolist(), [0, 4])
        self.assertEqual(meta_pad.seq_lens.tolist(), [4])
        self.assertEqual(meta_pad.max_seqlen, 4)

    def test_build_varlen_metadata_mixed_batch_and_int_mask(self):
        mask = torch.tensor(
            [
                [1, 1, 0, 0],
                [1, 1, 1, 1],
                [1, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=torch.int64,
        )
        meta = _build_varlen_attention_metadata(mask, device=torch.device("cpu"))
        self.assertIsNotNone(meta)
        self.assertEqual(meta.cu_seqlens.tolist(), [0, 2, 4, 8, 9, 12, 16])
        self.assertEqual(meta.seq_lens.tolist(), [2, 2, 4, 1, 3, 4])
        self.assertEqual(meta.max_seqlen, 4)

    def test_build_varlen_metadata_seq_len_one(self):
        mask = torch.tensor([[True], [False]])
        meta = _build_varlen_attention_metadata(mask, device=torch.device("cpu"))
        self.assertIsNotNone(meta)
        self.assertEqual(meta.cu_seqlens.tolist(), [0, 1, 2])
        self.assertEqual(meta.seq_lens.tolist(), [1, 1])
        self.assertEqual(meta.max_seqlen, 1)

    def test_build_varlen_metadata_rejects_non_prefix_and_empty(self):
        for mask in [
            torch.tensor([[True, False, True, False]]),
            torch.tensor([[False, True, True, True]]),
            torch.empty(0, 4, dtype=torch.bool),
            torch.empty(2, 0, dtype=torch.bool),
        ]:
            self.assertIsNone(
                _build_varlen_attention_metadata(mask, device=torch.device("cpu"))
            )

    @torch.no_grad()
    def test_varlen_backends_match_sdpa_and_isolate_padding(self):
        torch.manual_seed(0)
        config = _make_config(num_hidden_layers=2)
        seq_len = 16
        valid_lens = [4, 16, 8]
        positions = _make_patch_positions(valid_lens, seq_len)

        pixels_a = torch.rand(len(valid_lens), seq_len, 3)
        pixels_b = pixels_a.clone()
        # Perturb only padding patches heavily to expose any padding leakage.
        pad_mask = (positions == -1).all(dim=-1)
        pixels_b[pad_mask] = 50.0

        with patch.object(
            Gemma4VisionAttention, "_select_backend", return_value="sdpa"
        ):
            sdpa_encoder = Gemma4VisionEncoder(config)
        _init_weights(sdpa_encoder)
        sdpa_encoder.eval()
        sdpa_out_a, sdpa_valid = sdpa_encoder(pixels_a, positions)
        sdpa_out_b, _ = sdpa_encoder(pixels_b, positions)
        torch.testing.assert_close(sdpa_out_a[sdpa_valid], sdpa_out_b[sdpa_valid])

        for backend_name in ("fa3", "fa4", "triton_attn"):
            with (
                patch.object(
                    Gemma4VisionAttention,
                    "_select_backend",
                    return_value=backend_name,
                ),
                patch.dict(
                    QKV_BACKEND_IMPL,
                    {backend_name: _VarlenReferenceBackend},
                ),
            ):
                varlen_encoder = Gemma4VisionEncoder(config)
                varlen_encoder.load_state_dict(sdpa_encoder.state_dict())
                varlen_encoder.eval()

                out_a, valid_a = varlen_encoder(pixels_a, positions)
                out_b, valid_b = varlen_encoder(pixels_b, positions)

            self.assertEqual(valid_a.tolist(), sdpa_valid.tolist())
            self.assertEqual(valid_b.tolist(), sdpa_valid.tolist())
            torch.testing.assert_close(
                out_a[valid_a], sdpa_out_a[sdpa_valid], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(out_a[valid_a], out_b[valid_b], atol=0, rtol=0)

            layer0_call = varlen_encoder.encoder.layers[0].self_attn.qkv_backend.calls[
                0
            ]
            layer1_call = varlen_encoder.encoder.layers[1].self_attn.qkv_backend.calls[
                0
            ]
            self.assertIsNone(layer0_call["attention_mask"])
            self.assertIsNone(layer1_call["attention_mask"])
            self.assertIsNotNone(layer0_call["forward_metadata"])
            self.assertIs(
                layer0_call["forward_metadata"], layer1_call["forward_metadata"]
            )
            self.assertEqual(layer0_call["cu_seqlens"].tolist(), [0, 4, 16, 32, 40, 48])

    @torch.no_grad()
    def test_direct_attention_call_and_non_prefix_fallback(self):
        torch.manual_seed(1)
        config = _make_config(num_hidden_layers=1)

        with patch.object(
            Gemma4VisionAttention, "_select_backend", return_value="sdpa"
        ):
            sdpa_attn = Gemma4VisionAttention(config)
        _init_weights(sdpa_attn)

        bsz, seq_len = 2, 4
        x = torch.randn(bsz, seq_len, config.hidden_size)
        cos = torch.ones(bsz, seq_len, config.head_dim)
        sin = torch.zeros(bsz, seq_len, config.head_dim)

        with (
            patch.object(
                Gemma4VisionAttention, "_select_backend", return_value="triton_attn"
            ),
            patch.dict(QKV_BACKEND_IMPL, {"triton_attn": _VarlenReferenceBackend}),
        ):
            varlen_attn = Gemma4VisionAttention(config)
            varlen_attn.load_state_dict(sdpa_attn.state_dict())

            # Direct call with prefix mask builds metadata on the fly.
            prefix_mask = torch.tensor(
                [[True, True, False, False], [True, True, True, False]]
            )
            sdpa_prefix = sdpa_attn(x, cos, sin, attention_mask=prefix_mask)
            varlen_prefix = varlen_attn(x, cos, sin, attention_mask=prefix_mask)
            torch.testing.assert_close(
                varlen_prefix[prefix_mask],
                sdpa_prefix[prefix_mask],
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertEqual(len(varlen_attn.qkv_backend.calls), 1)
            self.assertEqual(
                varlen_attn.qkv_backend.calls[0]["cu_seqlens"].tolist(), [0, 2, 4, 7, 8]
            )

            # Direct call with non-prefix mask falls back to exact dense SDPA instead
            # of passing invalid cu_seqlens to the varlen backend.
            non_prefix_mask = torch.tensor(
                [[True, False, True, False], [False, True, True, False]]
            )
            sdpa_non_prefix = sdpa_attn(x, cos, sin, attention_mask=non_prefix_mask)
            varlen_non_prefix = varlen_attn(x, cos, sin, attention_mask=non_prefix_mask)
            torch.testing.assert_close(
                varlen_non_prefix[non_prefix_mask],
                sdpa_non_prefix[non_prefix_mask],
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertEqual(len(varlen_attn.qkv_backend.calls), 1)

            # Direct call without mask leaves cu_seqlens=None for the backend.
            sdpa_unmasked = sdpa_attn(x, cos, sin, attention_mask=None)
            varlen_unmasked = varlen_attn(x, cos, sin, attention_mask=None)
            torch.testing.assert_close(
                varlen_unmasked, sdpa_unmasked, atol=1e-5, rtol=1e-5
            )
            self.assertEqual(len(varlen_attn.qkv_backend.calls), 2)
            self.assertIsNone(varlen_attn.qkv_backend.calls[1]["cu_seqlens"])

    @torch.no_grad()
    def test_non_prefix_mask_computes_metadata_once_across_layers(self):
        torch.manual_seed(2)
        config = _make_config(num_hidden_layers=3)
        bsz, seq_len = 2, 4
        x = torch.randn(bsz, seq_len, config.hidden_size)
        positions = _make_patch_positions([2, 2], seq_len)
        non_prefix_mask = torch.tensor(
            [[True, False, True, False], [False, True, True, False]]
        )

        with patch.object(
            Gemma4VisionAttention, "_select_backend", return_value="sdpa"
        ):
            sdpa_encoder = Gemma4VisionEncoder(config)
        _init_weights(sdpa_encoder)
        sdpa_encoder.eval()
        expected = sdpa_encoder.encoder(x, non_prefix_mask, positions)

        with (
            patch.object(
                Gemma4VisionAttention, "_select_backend", return_value="triton_attn"
            ),
            patch.dict(QKV_BACKEND_IMPL, {"triton_attn": _VarlenReferenceBackend}),
            patch.object(
                gemma4_vision,
                "_build_varlen_attention_metadata",
                wraps=_build_varlen_attention_metadata,
            ) as spy_build,
        ):
            varlen_encoder = Gemma4VisionEncoder(config)
            varlen_encoder.load_state_dict(sdpa_encoder.state_dict())
            varlen_encoder.eval()

            actual = varlen_encoder.encoder(x, non_prefix_mask, positions)
            self.assertEqual(spy_build.call_count, 1)
            for layer in varlen_encoder.encoder.layers:
                self.assertEqual(len(layer.self_attn.qkv_backend.calls), 0)

        torch.testing.assert_close(
            actual[non_prefix_mask], expected[non_prefix_mask], atol=1e-5, rtol=1e-5
        )

    @torch.no_grad()
    def test_runtime_backend_swap_to_sdpa_matches_embedding_gemma2(self):
        """Replacing qkv_backend with VisionSdpaAttention post-init must work."""
        torch.manual_seed(3)
        config = _make_config(num_hidden_layers=2)
        seq_len = 16
        positions = _make_patch_positions([4, 16, 8], seq_len)
        pixels = torch.rand(3, seq_len, 3)

        with patch.object(
            Gemma4VisionAttention, "_select_backend", return_value="sdpa"
        ):
            ref_encoder = Gemma4VisionEncoder(config)
        _init_weights(ref_encoder)
        ref_encoder.eval()
        ref_out, ref_valid = ref_encoder(pixels, positions)

        # Initialize on a real varlen backend (VisionTritonAttention), then swap
        # qkv_backend to VisionSdpaAttention exactly as EmbeddingGemma2 does.
        with patch.object(
            Gemma4VisionAttention, "_select_backend", return_value="triton_attn"
        ):
            swapped_encoder = Gemma4VisionEncoder(config)
        swapped_encoder.load_state_dict(ref_encoder.state_dict())
        swapped_encoder.eval()

        for layer in swapped_encoder.encoder.layers:
            self.assertTrue(layer.self_attn.uses_varlen_mask)
            layer.self_attn.qkv_backend = VisionSdpaAttention(
                head_dim=config.head_dim,
                num_heads=layer.self_attn.num_heads_per_partition,
                num_kv_heads=layer.self_attn.num_kv_heads_per_partition,
                dropout=0.0,
                flatten_batch=False,
                softmax_in_single_precision=False,
                softmax_scale=1.0,
            )
            self.assertFalse(layer.self_attn.uses_varlen_mask)

        with patch.object(
            gemma4_vision,
            "_build_varlen_attention_metadata",
            wraps=_build_varlen_attention_metadata,
        ) as spy_build:
            out, valid = swapped_encoder(pixels, positions)
            self.assertEqual(spy_build.call_count, 0)

        self.assertEqual(valid.tolist(), ref_valid.tolist())
        torch.testing.assert_close(out[valid], ref_out[ref_valid], atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_dense_mask_backends_keep_4d_mask_path(self):
        config = _make_config(num_hidden_layers=1)
        bsz, seq_len = 2, 4
        x = torch.randn(bsz, seq_len, config.hidden_size)
        cos = torch.ones(bsz, seq_len, config.head_dim)
        sin = torch.zeros(bsz, seq_len, config.head_dim)
        int_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.int64)
        bool_mask = int_mask.to(torch.bool)
        expected_4d = (bool_mask.unsqueeze(-1) & bool_mask.unsqueeze(1)).unsqueeze(1)

        for backend_name in ("sdpa", "ascend_attn"):
            captured = []

            class _RecordingDenseBackend(nn.Module):
                def __init__(self, **kwargs):
                    super().__init__()

                def forward(self, q, k, v, **kwargs):
                    captured.append(kwargs)
                    return torch.zeros_like(q)

            with (
                patch.object(
                    Gemma4VisionAttention,
                    "_select_backend",
                    return_value=backend_name,
                ),
                patch.dict(
                    QKV_BACKEND_IMPL,
                    {backend_name: _RecordingDenseBackend},
                ),
            ):
                attn = Gemma4VisionAttention(config)
                _init_weights(attn)
                self.assertFalse(attn.uses_varlen_mask)

                attn(x, cos, sin, attention_mask=int_mask)
            self.assertEqual(len(captured), 1)
            self.assertIsNone(captured[0]["cu_seqlens"])
            self.assertNotIn("forward_metadata", captured[0])
            self.assertEqual(captured[0]["attention_mask"].dtype, torch.bool)
            self.assertTrue(torch.equal(captured[0]["attention_mask"], expected_4d))


if __name__ == "__main__":
    unittest.main()
