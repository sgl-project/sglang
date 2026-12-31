"""Unit tests for DeepSeek-V4 layer-level RoPE selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import sglang.srt.models.deepseek_v4 as deepseek_v4
from sglang.kernels.ops.attention.dsv4.rope import (
    precompute_cos_sin_table,
    precompute_freqs_cis,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
from sglang.srt.runtime_context import get_spec, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _ModuleStub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class _RMSNormStub(_ModuleStub):
    def __init__(self, hidden_size, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))


class _RoPEConsumerStub(_ModuleStub):
    def __init__(self, *args, freqs_cis, rotary_emb=None, **kwargs):
        super().__init__()
        self.freqs_cis = freqs_cis
        self.rotary_emb = rotary_emb


class _RotaryEmbeddingStub(_ModuleStub):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.rope_scaling = kwargs["rope_scaling"]


class TestDeepseekV4RoPEPolicy(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        # page_size is resolved by the model overrides before the model is
        # built; DeepSeek-V4 serves with 64-token pages.
        publish(ServerArgs(model_path="dummy", device="cpu", page_size=64), role="test")

    @staticmethod
    def _config(compress_ratio):
        return SimpleNamespace(
            hidden_size=16,
            qk_rope_head_dim=64,
            qk_nope_head_dim=64,
            head_dim=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            o_groups=2,
            q_lora_rank=8,
            o_lora_rank=8,
            rms_norm_eps=1e-6,
            compress_ratios=[compress_ratio],
            q_head_norm=True,
            rope_theta=10_000,
            compress_rope_theta=160_000,
            max_position_embeddings=128,
            rope_scaling={
                "original_max_position_embeddings": 65_536,
                "factor": 16.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "type": "yarn",
            },
        )

    def _make_layer(self, compress_ratio):
        parallel = SimpleNamespace(attn_tp_rank=0, attn_tp_size=1, tp_size=1)
        device = SimpleNamespace(device=torch.device("cpu"))
        with (
            envs.SGLANG_OPT_FUSE_WQA_WKV.override(False),
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False),
            patch.object(deepseek_v4, "_FP8_WO_A_GEMM", False),
            patch.object(deepseek_v4, "_is_hip", False),
            patch.object(deepseek_v4, "_is_npu", False),
            patch.object(deepseek_v4, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(deepseek_v4, "get_parallel", return_value=parallel),
            patch.object(deepseek_v4, "get_device", return_value=device),
            patch.object(deepseek_v4, "ReplicatedLinear", _ModuleStub),
            patch.object(deepseek_v4, "ColumnParallelLinear", _ModuleStub),
            patch.object(deepseek_v4, "RowParallelLinear", _ModuleStub),
            patch.object(deepseek_v4, "RMSNorm", _RMSNormStub),
            patch.object(
                deepseek_v4,
                "get_rope_wrapper",
                side_effect=lambda *args, **kwargs: _RotaryEmbeddingStub(
                    *args, **kwargs
                ),
            ),
            patch.object(deepseek_v4, "Compressor", _RoPEConsumerStub),
            patch.object(deepseek_v4, "C4Indexer", _RoPEConsumerStub),
            patch.object(deepseek_v4, "RadixAttention", _ModuleStub),
        ):
            return deepseek_v4.MQALayer(
                config=self._config(compress_ratio),
                layer_id=0,
            )

    def test_pure_swa_layer_uses_unscaled_main_rope(self):
        layer = self._make_layer(0)
        expected = precompute_freqs_cis(
            dim=64,
            seqlen=128,
            original_seq_len=0,
            base=10_000,
            factor=16.0,
            beta_fast=32,
            beta_slow=1,
        )

        torch.testing.assert_close(layer.freqs_cis[:128], expected)
        self.assertIsNone(layer.rotary_emb.rope_scaling)
        self.assertIsNone(layer.compressor)
        self.assertIsNone(layer.indexer)

    def test_c4_and_c128_layers_share_yarn_compress_rope(self):
        for compress_ratio in (4, 128):
            with self.subTest(compress_ratio=compress_ratio):
                layer = self._make_layer(compress_ratio)
                expected_compressed = precompute_freqs_cis(
                    dim=64,
                    seqlen=128,
                    original_seq_len=65_536,
                    base=160_000,
                    factor=16.0,
                    beta_fast=32,
                    beta_slow=1,
                )

                torch.testing.assert_close(layer.freqs_cis[:128], expected_compressed)
                self.assertIs(layer.compressor.freqs_cis, layer.freqs_cis)
                self.assertIs(layer.compressor.rotary_emb, layer.rotary_emb)
                self.assertEqual(
                    layer.rotary_emb.rope_scaling["rope_type"], "deepseek_yarn"
                )
                if compress_ratio == 4:
                    self.assertIs(layer.indexer.freqs_cis, layer.compressor.freqs_cis)
                    self.assertIs(layer.indexer.rotary_emb, layer.compressor.rotary_emb)

    def test_rope_table_covers_decode_ahead_past_max_positions(self):
        """Decode (and speculative verify) addresses positions past
        max_position_embeddings; the table must be as long as the req_to_token
        row, and the extra rows must not change the rows below it."""
        cases = {
            "no_spec": {},
            "spec": dict(
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
            ),
        }
        for name, spec in cases.items():
            with self.subTest(name), get_spec().override(**spec):
                expected_rows = get_req_to_token_row_width(128)
                self.assertGreater(expected_rows, 128)
                for compress_ratio in (0, 4):
                    layer = self._make_layer(compress_ratio)
                    self.assertEqual(layer.freqs_cis.shape[0], expected_rows)
                    self.assertEqual(layer.rope_kwargs["seqlen"], expected_rows)
                    exact = precompute_freqs_cis(**{**layer.rope_kwargs, "seqlen": 128})
                    torch.testing.assert_close(layer.freqs_cis[:128], exact)
            if spec:
                with get_spec().override(**spec):
                    # 2 x num_draft_tokens decode-ahead for a speculative step
                    self.assertGreaterEqual(get_req_to_token_row_width(128), 128 + 8)

    def test_meta_construction_does_not_cache_meta_rope_tables(self):
        # The presharded loader builds the model under torch.device("meta") for
        # its structural signature, before building the real one.
        precompute_freqs_cis.cache_clear()
        precompute_cos_sin_table.cache_clear()
        kwargs = dict(
            dim=64,
            seqlen=128,
            original_seq_len=0,
            base=10_000,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        )
        with torch.device("meta"):
            self.assertTrue(self._make_layer(0).freqs_cis.is_meta)
            self.assertTrue(precompute_cos_sin_table(**kwargs).is_meta)

        self.assertFalse(self._make_layer(0).freqs_cis.is_meta)
        cos_sin = precompute_cos_sin_table(**kwargs)
        self.assertFalse(cos_sin.is_meta)
        self.assertIs(precompute_cos_sin_table(**kwargs), cos_sin)

        with patch.object(
            torch, "get_default_device", return_value=torch.device("cuda")
        ):
            with patch.object(torch.cuda, "current_device", return_value=0):
                first = precompute_cos_sin_table(**kwargs)
                self.assertIsNot(first, cos_sin)
                self.assertIs(first, precompute_cos_sin_table(**kwargs))
            with patch.object(torch.cuda, "current_device", return_value=1):
                self.assertIsNot(first, precompute_cos_sin_table(**kwargs))


class TestDeepseekV41IndexSourceLayerMove(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")

    def test_moving_a_v41_index_source_layer_does_not_raise(self):
        """A V4.1 ratio-1/2 index-source layer owns an indexer without a nested
        compressor; converting or moving the layer must not look for one."""
        config = SimpleNamespace(
            index_n_heads=2,
            index_head_dim=8,
            qk_rope_head_dim=4,
            index_topk=4,
            kv_source_layer_ids=[0],
            candidate_source_layer_id=-1,
            candidate_topk_blocks=0,
            candidate_block_size=0,
            q_lora_rank=8,
            hidden_size=16,
            rms_norm_eps=1e-6,
        )
        layer = deepseek_v4.MQALayer.__new__(deepseek_v4.MQALayer)
        nn.Module.__init__(layer)
        layer.compressor = None
        layer.indexer = DeepseekV41Indexer(
            config, layer_id=1, head_dim=16, quant_config=None, prefix="indexer"
        )

        layer.to(torch.float32)

        self.assertEqual(layer.indexer.wq_b.weight.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
