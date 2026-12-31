"""Unit tests for packed NVFP4 PLE ngram_embedding in Qwen4-Exp (#62712)."""

import errno
import gc
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp8Config,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4EmbeddingMethod,
)
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPinnedHostEmbedding,
    _ple_table_is_fp8,
    _ple_table_is_nvfp4,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_REFERENCE_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _reference_nvfp4_dequant(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: float,
    group_size: int = 16,
) -> torch.Tensor:
    rows, half = packed.shape
    hidden = half * 2
    out = torch.zeros(rows, hidden, dtype=torch.float32)
    for r in range(rows):
        for c in range(hidden):
            byte = int(packed[r, c // 2])
            code = (byte & 0x0F) if c % 2 == 0 else (byte >> 4)
            mag = _REFERENCE_E2M1[code & 0x7]
            val = -mag if (code & 0x8) else mag
            out[r, c] = val * float(block_scale[r, c // group_size]) * global_scale
    return out


def _make_mixed_precision_config(
    quantized_layers: dict,
) -> ModelOptMixedPrecisionConfig:
    fp4 = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16)
    fp8 = ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
    return ModelOptMixedPrecisionConfig(
        kv_cache_quant_algo=None,
        exclude_modules=[],
        packed_modules_mapping={},
        quantized_layers=quantized_layers,
        fp8_config=fp8,
        nvfp4_config=fp4,
        nvfp4a16_config=fp4,
        mxfp8_config=fp8,
        fp8_block_config=fp8,
    )


def _make_ple_text_config(
    *,
    ple_embedding_dtype=None,
    ple_offload_embedding: bool = False,
    split_ngram_parts: int = 4,
) -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        vocab_size=256,
        eos_token_id=0,
        hidden_size=64,
        num_hidden_layers=2,
        ple_embed_dim=256,  # 2 heads * 128 head_dim_per_ngram
        ngram_size=2,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=64,
        ple_embedding_dtype=ple_embedding_dtype,
        ple_offload_embedding=ple_offload_embedding,
        split_ngram_parts=split_ngram_parts,
    )


class _DummyQwen4Model(nn.Module):
    """Minimal harness exposing Qwen4ExpForConditionalGeneration.load_weights."""

    _load_qwen4_exp_ple_buffer = (
        Qwen4ExpForConditionalGeneration._load_qwen4_exp_ple_buffer
    )
    load_weights = Qwen4ExpForConditionalGeneration.load_weights

    def __init__(self, text_config, ple_embedding: Qwen4ExpNGramEmbedding):
        super().__init__()
        self.config = SimpleNamespace(
            text_config=text_config,
            tie_word_embeddings=False,
            num_experts=None,
            split_ngram_parts=text_config.split_ngram_parts,
        )
        self.num_fused_shared_experts = 0
        self.visual = None
        self.pooler = None
        self._is_joint_head_arch = False
        self.start_layer = 0
        self.end_layer = 2
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        layer = nn.Module()
        ple = nn.Module()
        ple.ple_embedding = ple_embedding
        layer.ple = ple
        layers = nn.ModuleList([nn.Module(), layer])
        model = nn.Module()
        model.layers = layers
        self.model = model

    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        return False


class TestQwen4ExpNvFp4PleEmbedding(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )

    def test_detection_for_mixed_precision_and_config_override(self):
        prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
        cfg = _make_ple_text_config()
        qcfg_nvfp4 = _make_mixed_precision_config(
            {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
            }
        )
        self.assertTrue(_ple_table_is_nvfp4(cfg, qcfg_nvfp4, prefix))
        self.assertFalse(_ple_table_is_fp8(cfg, qcfg_nvfp4, prefix))

        qcfg_fp8 = _make_mixed_precision_config(
            {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                    "quant_algo": "FP8",
                }
            }
        )
        self.assertFalse(_ple_table_is_nvfp4(cfg, qcfg_fp8, prefix))
        self.assertTrue(_ple_table_is_fp8(cfg, qcfg_fp8, prefix))

        cfg_explicit = _make_ple_text_config(ple_embedding_dtype="nvfp4")
        self.assertTrue(_ple_table_is_nvfp4(cfg_explicit, None, prefix))
        self.assertFalse(_ple_table_is_fp8(cfg_explicit, None, prefix))

    def _make_sharded_weights(self, num_rows: int, head_dim: int, num_shards: int):
        gen = torch.Generator().manual_seed(123)
        full_w = torch.randint(
            0, 256, (num_rows, head_dim // 2), dtype=torch.uint8, generator=gen
        )
        full_s = torch.randint(
            1, 8, (num_rows, head_dim // 16), dtype=torch.int32, generator=gen
        ).to(torch.float8_e4m3fn)
        scale_2 = torch.tensor([0.25], dtype=torch.float32)

        shard_size = (num_rows + num_shards - 1) // num_shards
        base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        weights = [(f"{base}.weight_scale_2", scale_2)]
        for i in range(num_shards):
            start = i * shard_size
            end = min(start + shard_size, num_rows)
            if start >= end:
                break
            weights.append((f"{base}.shard_{i}.weight", full_w[start:end]))
            weights.append((f"{base}.shard_{i}.weight_scale", full_s[start:end]))
        return full_w, full_s, scale_2, weights

    def test_load_weights_and_lookup_tp1(self):
        cfg = _make_ple_text_config(split_ngram_parts=4)
        qcfg = _make_mixed_precision_config(
            {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
            }
        )
        ple_mod = Qwen4ExpNGramEmbedding(
            cfg,
            embedding_dim=cfg.ple_embed_dim,
            ple_layer_index=0,
            quant_config=qcfg,
            prefix="model.layers.1.ple.ple_embedding",
        )
        self.assertTrue(ple_mod.is_nvfp4_ngram)
        self.assertIsInstance(
            ple_mod.ngram_embedding.quant_method, ModelOptNvFp4EmbeddingMethod
        )
        num_rows = ple_mod.ngram_embedding.org_vocab_size
        head_dim = ple_mod.head_dim_per_ngram
        self.assertEqual(
            tuple(ple_mod.ngram_embedding.weight.shape), (num_rows, head_dim // 2)
        )
        self.assertEqual(
            tuple(ple_mod.ngram_embedding.weight_scale.shape),
            (num_rows, head_dim // 16),
        )
        self.assertEqual(ple_mod.ngram_embedding.weight.dtype, torch.uint8)
        self.assertEqual(
            ple_mod.ngram_embedding.weight_scale.dtype, torch.float8_e4m3fn
        )

        full_w, full_s, scale_2, ckpt_weights = self._make_sharded_weights(
            num_rows, head_dim, num_shards=4
        )
        wrapper = _DummyQwen4Model(cfg, ple_mod)
        loaded = wrapper.load_weights(ckpt_weights)
        self.assertIn("model.layers.1.ple.ple_embedding.ngram_embedding.weight", loaded)
        self.assertIn(
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", loaded
        )
        self.assertIn(
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2", loaded
        )

        ids = torch.tensor([[0, 17], [num_rows - 1, 63]], dtype=torch.long)
        got = ple_mod.ngram_embedding(ids)
        expected = _reference_nvfp4_dequant(
            full_w[ids.reshape(-1)],
            full_s[ids.reshape(-1)].float(),
            float(scale_2),
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            got.reshape(-1, head_dim).float(), expected.float(), rtol=0, atol=0
        )

        if torch.cuda.is_available():
            ple_mod_gpu = ple_mod.cuda()
            got_gpu = ple_mod_gpu.ngram_embedding(ids.cuda())
            torch.testing.assert_close(
                got_gpu.cpu().reshape(-1, head_dim).float(),
                expected.float(),
                rtol=0,
                atol=0,
            )

    def test_load_weights_tp2_shard_slicing(self):
        cfg = _make_ple_text_config(split_ngram_parts=5)
        qcfg = _make_mixed_precision_config(
            {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
            }
        )
        rank_outputs = []
        ids = torch.tensor([[0, 15], [100, 180]], dtype=torch.long)
        full_w = full_s = scale_2 = None
        for rank in (0, 1):
            reset_context()
            publish(
                ServerArgs(model_path="dummy", device="cpu", tp_size=2),
                role="test",
            )
            get_parallel().override_permanently(
                tp_rank=rank,
                tp_size=2,
                attn_tp_rank=rank,
                attn_tp_size=2,
                pp_group=SimpleNamespace(
                    is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
                ),
            )
            ple_mod = Qwen4ExpNGramEmbedding(
                cfg,
                embedding_dim=cfg.ple_embed_dim,
                ple_layer_index=0,
                quant_config=qcfg,
                prefix="model.layers.1.ple.ple_embedding",
            )
            num_rows = ple_mod.ngram_embedding.org_vocab_size
            head_dim = ple_mod.head_dim_per_ngram
            full_w, full_s, scale_2, ckpt_weights = self._make_sharded_weights(
                num_rows, head_dim, num_shards=5
            )
            wrapper = _DummyQwen4Model(cfg, ple_mod)
            wrapper.load_weights(ckpt_weights)
            # Call _embed_local_shard directly to verify TP shard sum without collective
            rank_outputs.append(ple_mod.ngram_embedding._embed_local_shard(ids))

        combined = rank_outputs[0] + rank_outputs[1]
        expected = _reference_nvfp4_dequant(
            full_w[ids.reshape(-1)],
            full_s[ids.reshape(-1)].float(),
            float(scale_2),
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            combined.reshape(-1, head_dim).float(), expected.float(), rtol=0, atol=0
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_pinned_host_offload_nvfp4_ple(self):
        cfg = _make_ple_text_config(
            ple_embedding_dtype="nvfp4",
            ple_offload_embedding=True,
            split_ngram_parts=4,
        )
        ple_mod = Qwen4ExpNGramEmbedding(
            cfg,
            embedding_dim=cfg.ple_embed_dim,
            ple_layer_index=0,
            quant_config=None,
            prefix="model.layers.1.ple.ple_embedding",
        )
        self.assertIsInstance(ple_mod.ngram_embedding, Qwen4ExpPinnedHostEmbedding)
        self.assertTrue(ple_mod.ngram_embedding.is_nvfp4)
        self.assertTrue(ple_mod.ngram_embedding.weight.is_pinned())
        self.assertTrue(ple_mod.ngram_embedding.weight_scale.is_pinned())

        num_rows = ple_mod.ngram_embedding.org_vocab_size
        head_dim = ple_mod.head_dim_per_ngram
        full_w, full_s, scale_2, ckpt_weights = self._make_sharded_weights(
            num_rows, head_dim, num_shards=4
        )
        wrapper = _DummyQwen4Model(cfg, ple_mod)
        wrapper.load_weights(ckpt_weights)
        # Move tiny global scale to CUDA as model runner does for device params
        ple_mod.ngram_embedding.weight_scale_2.data = (
            ple_mod.ngram_embedding.weight_scale_2.data.cuda()
        )

        ids = torch.tensor(
            [[0, 11], [num_rows - 1, 77]], dtype=torch.long, device="cuda"
        )
        got = ple_mod.ngram_embedding(ids)
        expected = _reference_nvfp4_dequant(
            full_w[ids.cpu().reshape(-1)],
            full_s[ids.cpu().reshape(-1)].float(),
            float(scale_2),
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            got.cpu().reshape(-1, head_dim).float(), expected.float(), rtol=0, atol=0
        )

    def test_rejects_sharded_weight_scale_for_non_nvfp4_ple(self):
        cfg = _make_ple_text_config(split_ngram_parts=2)
        ple_mod = Qwen4ExpNGramEmbedding(
            cfg,
            embedding_dim=cfg.ple_embed_dim,
            ple_layer_index=0,
            quant_config=None,
            prefix="model.layers.1.ple.ple_embedding",
        )
        wrapper = _DummyQwen4Model(cfg, ple_mod)
        bad_scale = torch.ones((16, 8), dtype=torch.float8_e4m3fn)
        with self.assertRaises(ValueError):
            wrapper.load_weights(
                [
                    (
                        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale",
                        bad_scale,
                    )
                ]
            )

    def _make_base_nvfp4_embedding(self):
        cfg = _make_ple_text_config(
            ple_embedding_dtype="nvfp4",
            ple_offload_embedding=False,
            split_ngram_parts=2,
        )
        ple_mod = Qwen4ExpNGramEmbedding(
            cfg,
            embedding_dim=cfg.ple_embed_dim,
            ple_layer_index=0,
            quant_config=None,
            prefix="model.layers.1.ple.ple_embedding",
        )
        return ple_mod.ngram_embedding

    def _make_file_backed_nvfp4_embedding(self, tmpdir):
        base_emb = self._make_base_nvfp4_embedding()
        with (
            mock.patch(
                "sglang.srt.models.qwen4_exp.device_faults_pageable_pages",
                return_value=True,
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
        ):
            return Qwen4ExpPinnedHostEmbedding(
                base_emb, backend="file", table_dir=tmpdir
            )

    def test_pinned_nvfp4_closes_fds_on_release_and_explicit_close(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            emb = self._make_file_backed_nvfp4_embedding(tmpdir)
            table_fd = emb._table_fd
            scale_fd = emb._scale_table_fd
            self.assertIsNotNone(table_fd)
            self.assertIsNotNone(scale_fd)
            os.fstat(table_fd)
            os.fstat(scale_fd)

            # Dropping the module closes both separate file descriptors.
            del emb
            gc.collect()
            for fd in (table_fd, scale_fd):
                with self.assertRaises(OSError) as ctx:
                    os.fstat(fd)
                self.assertEqual(ctx.exception.errno, errno.EBADF)

        with tempfile.TemporaryDirectory() as tmpdir:
            emb = self._make_file_backed_nvfp4_embedding(tmpdir)
            table_fd = emb._table_fd
            scale_fd = emb._scale_table_fd
            self.assertIsNotNone(table_fd)
            self.assertIsNotNone(scale_fd)
            emb.close()
            emb.close()
            self.assertIsNone(emb._table_fd)
            self.assertIsNone(emb._scale_table_fd)
            for fd in (table_fd, scale_fd):
                with self.assertRaises(OSError) as ctx:
                    os.fstat(fd)
                self.assertEqual(ctx.exception.errno, errno.EBADF)

    def test_pinned_nvfp4_closes_fds_on_partial_init_failure(self):
        opened_fds = []
        real_open = os.open

        def tracking_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if flags == os.O_RDONLY:
                opened_fds.append((str(path), fd))
            return fd

        call_count = {"n": 0}
        from sglang.srt.models import qwen4_exp as qwen4_mod

        real_make_prefetcher = qwen4_mod.make_ple_file_prefetcher

        def failing_prefetcher(table):
            call_count["n"] += 1
            if call_count["n"] == 2:
                # Fail after both _table_fd and _scale_table_fd are opened.
                raise RuntimeError("injected scale prefetcher failure")
            return real_make_prefetcher(table)

        base_emb = self._make_base_nvfp4_embedding()
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch(
                    "sglang.srt.models.qwen4_exp.os.open", side_effect=tracking_open
                ),
                mock.patch(
                    "sglang.srt.models.qwen4_exp.make_ple_file_prefetcher",
                    side_effect=failing_prefetcher,
                ),
                mock.patch(
                    "sglang.srt.models.qwen4_exp.device_faults_pageable_pages",
                    return_value=True,
                ),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "injected scale prefetcher failure"
                ):
                    Qwen4ExpPinnedHostEmbedding(
                        base_emb, backend="file", table_dir=tmpdir
                    )

            # _table_fd is the first O_RDONLY open; _scale_table_fd is the
            # O_RDONLY open on the .scale backing file. Both must be closed
            # synchronously before __init__ returns, without waiting for GC.
            scale_fds = [fd for path, fd in opened_fds if ".scale" in path]
            self.assertEqual(len(scale_fds), 1)
            table_fd = opened_fds[0][1]
            scale_fd = scale_fds[0]
            for fd in (table_fd, scale_fd):
                with self.assertRaises(OSError) as ctx:
                    os.fstat(fd)
                self.assertEqual(ctx.exception.errno, errno.EBADF)


if __name__ == "__main__":
    unittest.main(verbosity=2)
