"""CPU unit tests for packed NVFP4 PLE ngram_embedding in Qwen4-Exp (#62712)."""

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
from sglang.srt.models import qwen4_exp as qwen4_exp_module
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
from sglang.test.quant_ref_utils import (
    reference_dequant_nvfp4_embedding as reference_dequant,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_NGRAM_PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding"
_CKPT_NGRAM_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def _make_mixed_precision_config(
    quant_algo: str = "NVFP4",
    *,
    group_size: int | None = None,
    exclude_modules: list[str] | None = None,
    nvfp4_group_size: int = 16,
    nvfp4a16_group_size: int = 16,
) -> ModelOptMixedPrecisionConfig:
    entry = {"quant_algo": quant_algo}
    if group_size is not None:
        entry["group_size"] = group_size
    fp4 = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True, group_size=nvfp4_group_size
    )
    fp4a16 = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True, group_size=nvfp4a16_group_size
    )
    fp8 = ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
    return ModelOptMixedPrecisionConfig(
        kv_cache_quant_algo=None,
        exclude_modules=list(exclude_modules or ()),
        packed_modules_mapping={},
        quantized_layers={_CKPT_NGRAM_PREFIX: entry},
        fp8_config=fp8,
        nvfp4_config=fp4,
        nvfp4a16_config=fp4a16,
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
    is_unused_checkpoint_weight = staticmethod(lambda _name: False)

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
        model = nn.Module()
        model.layers = nn.ModuleList([nn.Module(), layer])
        self.model = model


class TestQwen4ExpNvFp4Ple(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        get_parallel().override_permanently(
            tp_rank=0,
            tp_size=1,
            attn_tp_rank=0,
            attn_tp_size=1,
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            ),
        )

    def _make_ple_module(self, cfg, quant_config=None) -> Qwen4ExpNGramEmbedding:
        return Qwen4ExpNGramEmbedding(
            cfg,
            embedding_dim=cfg.ple_embed_dim,
            ple_layer_index=0,
            quant_config=quant_config,
            prefix="model.layers.1.ple.ple_embedding",
        )

    def _make_sharded_weights(
        self,
        num_rows: int,
        head_dim: int,
        num_shards: int,
        *,
        group_size: int = 16,
        include_empty_tail: bool = False,
    ):
        gen = torch.Generator().manual_seed(123)
        full_w = torch.randint(
            0, 256, (num_rows, head_dim // 2), dtype=torch.uint8, generator=gen
        )
        full_s = torch.randint(
            1, 8, (num_rows, head_dim // group_size), dtype=torch.int32, generator=gen
        ).to(torch.float8_e4m3fn)
        scale_2 = torch.tensor([0.25], dtype=torch.float32)

        shard_size = (num_rows + num_shards - 1) // num_shards
        weights = [(f"{_CKPT_NGRAM_PREFIX}.weight_scale_2", scale_2)]
        for i in range(num_shards):
            start = i * shard_size
            end = min(start + shard_size, num_rows)
            if start >= num_rows and not include_empty_tail:
                break
            w_slice = (
                full_w[start:end]
                if start < num_rows
                else torch.empty((0, head_dim // 2), dtype=torch.uint8)
            )
            s_slice = (
                full_s[start:end]
                if start < num_rows
                else torch.empty((0, head_dim // group_size), dtype=torch.float8_e4m3fn)
            )
            weights.append((f"{_CKPT_NGRAM_PREFIX}.shard_{i}.weight", w_slice))
            weights.append((f"{_CKPT_NGRAM_PREFIX}.shard_{i}.weight_scale", s_slice))
        return full_w, full_s, scale_2, weights

    def test_ple_table_is_nvfp4_detection_exclusion_and_w4a16(self):
        cfg = _make_ple_text_config()

        qcfg_nvfp4 = _make_mixed_precision_config("NVFP4", group_size=16)
        self.assertTrue(_ple_table_is_nvfp4(cfg, qcfg_nvfp4, _NGRAM_PREFIX))
        self.assertFalse(_ple_table_is_fp8(cfg, qcfg_nvfp4, _NGRAM_PREFIX))

        qcfg_fp8 = _make_mixed_precision_config("FP8")
        self.assertFalse(_ple_table_is_nvfp4(cfg, qcfg_fp8, _NGRAM_PREFIX))
        self.assertTrue(_ple_table_is_fp8(cfg, qcfg_fp8, _NGRAM_PREFIX))

        cfg_explicit = _make_ple_text_config(ple_embedding_dtype="nvfp4")
        self.assertTrue(_ple_table_is_nvfp4(cfg_explicit, None, _NGRAM_PREFIX))
        self.assertFalse(_ple_table_is_fp8(cfg_explicit, None, _NGRAM_PREFIX))

        # Excluded prefix must stay unquantized and keep is_nvfp4_ngram in sync.
        qcfg_excluded = _make_mixed_precision_config(
            "NVFP4", exclude_modules=["*ngram_embedding*"]
        )
        self.assertFalse(_ple_table_is_nvfp4(cfg, qcfg_excluded, _NGRAM_PREFIX))
        ple_excluded = self._make_ple_module(cfg, quant_config=qcfg_excluded)
        self.assertFalse(ple_excluded.is_nvfp4_ngram)
        self.assertNotIsInstance(
            ple_excluded.ngram_embedding.quant_method, ModelOptNvFp4EmbeddingMethod
        )
        self.assertEqual(ple_excluded.ngram_embedding.weight.dtype, torch.bfloat16)

        # W4A16_NVFP4 uses nvfp4a16_config.group_size, not nvfp4_config.group_size.
        qcfg_w4a16 = _make_mixed_precision_config(
            "W4A16_NVFP4", nvfp4_group_size=16, nvfp4a16_group_size=32
        )
        ple_w4a16 = self._make_ple_module(cfg, quant_config=qcfg_w4a16)
        self.assertTrue(ple_w4a16.is_nvfp4_ngram)
        self.assertIsInstance(
            ple_w4a16.ngram_embedding.quant_method, ModelOptNvFp4EmbeddingMethod
        )
        self.assertEqual(
            ple_w4a16.ngram_embedding.quant_method.quant_config.group_size, 32
        )
        self.assertEqual(
            ple_w4a16.ngram_embedding.weight_scale.shape[1],
            ple_w4a16.head_dim_per_ngram // 32,
        )

    def test_load_weights_and_lookup_tp1(self):
        cfg = _make_ple_text_config(split_ngram_parts=4)
        qcfg = _make_mixed_precision_config("NVFP4", group_size=16)
        ple_mod = self._make_ple_module(cfg, quant_config=qcfg)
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

        full_w, full_s, scale_2, ckpt_weights = self._make_sharded_weights(
            num_rows, head_dim, num_shards=4
        )
        loaded = _DummyQwen4Model(cfg, ple_mod).load_weights(ckpt_weights)
        for suffix in ("weight", "weight_scale", "weight_scale_2"):
            self.assertIn(f"{_NGRAM_PREFIX}.{suffix}", loaded)

        ids = torch.tensor([[0, 17], [num_rows - 1, 63]], dtype=torch.long)
        got = ple_mod.ngram_embedding(ids)
        expected = reference_dequant(
            full_w[ids.reshape(-1)],
            full_s[ids.reshape(-1)].float(),
            float(scale_2),
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            got.reshape(-1, head_dim).float(), expected.float(), rtol=0, atol=0
        )

    def test_load_weights_unsharded_nvfp4_ple(self):
        cfg = _make_ple_text_config(split_ngram_parts=4)
        qcfg = _make_mixed_precision_config("NVFP4", group_size=16)
        ple_mod = self._make_ple_module(cfg, quant_config=qcfg)
        num_rows = ple_mod.ngram_embedding.org_vocab_size
        head_dim = ple_mod.head_dim_per_ngram

        full_w, full_s, scale_2, _ = self._make_sharded_weights(
            num_rows, head_dim, num_shards=1
        )
        unsharded = [
            (f"{_CKPT_NGRAM_PREFIX}.weight", full_w),
            (f"{_CKPT_NGRAM_PREFIX}.weight_scale", full_s),
            (f"{_CKPT_NGRAM_PREFIX}.weight_scale_2", scale_2),
        ]
        loaded = _DummyQwen4Model(cfg, ple_mod).load_weights(unsharded)
        for suffix in ("weight", "weight_scale", "weight_scale_2"):
            self.assertIn(f"{_NGRAM_PREFIX}.{suffix}", loaded)

        ids = torch.tensor([[0, 17], [num_rows - 1, 63]], dtype=torch.long)
        got = ple_mod.ngram_embedding(ids)
        expected = reference_dequant(
            full_w[ids.reshape(-1)],
            full_s[ids.reshape(-1)].float(),
            float(scale_2),
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            got.reshape(-1, head_dim).float(), expected.float(), rtol=0, atol=0
        )

        # Missing weight_scale in an unsharded checkpoint still raises ValueError.
        with self.assertRaisesRegex(ValueError, "scale"):
            _DummyQwen4Model(
                cfg, self._make_ple_module(cfg, quant_config=qcfg)
            ).load_weights([unsharded[0], unsharded[2]])

    def test_load_weights_tp2_shard_slicing(self):
        cfg = _make_ple_text_config(split_ngram_parts=5)
        qcfg = _make_mixed_precision_config("NVFP4", group_size=16)
        rank_outputs = []
        ids = torch.tensor([[0, 15], [100, 180]], dtype=torch.long)
        full_w = full_s = scale_2 = None
        for rank in (0, 1):
            reset_context()
            publish(
                ServerArgs(model_path="dummy", device="cpu", tp_size=2), role="test"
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
            ple_mod = self._make_ple_module(cfg, quant_config=qcfg)
            num_rows = ple_mod.ngram_embedding.org_vocab_size
            head_dim = ple_mod.head_dim_per_ngram
            full_w, full_s, scale_2, ckpt_weights = self._make_sharded_weights(
                num_rows, head_dim, num_shards=5
            )
            _DummyQwen4Model(cfg, ple_mod).load_weights(ckpt_weights)
            rank_outputs.append(ple_mod.ngram_embedding._embed_local_shard(ids))

        combined = rank_outputs[0] + rank_outputs[1]
        expected = reference_dequant(
            full_w[ids.reshape(-1)],
            full_s[ids.reshape(-1)].float(),
            float(scale_2),
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            combined.reshape(-1, head_dim).float(), expected.float(), rtol=0, atol=0
        )

    def test_load_weights_shard_validation_and_completeness(self):
        # 1. Rejects sharded weight_scale for non-NVFP4 PLE.
        cfg_bf16 = _make_ple_text_config(split_ngram_parts=2)
        ple_bf16 = self._make_ple_module(cfg_bf16, quant_config=None)
        num_rows = ple_bf16.ngram_embedding.org_vocab_size
        with self.assertRaises(ValueError):
            _DummyQwen4Model(cfg_bf16, ple_bf16).load_weights(
                [
                    (
                        f"{_CKPT_NGRAM_PREFIX}.shard_0.weight_scale",
                        torch.ones((num_rows // 2, 8), dtype=torch.float8_e4m3fn),
                    )
                ]
            )

        cfg = _make_ple_text_config(ple_embedding_dtype="nvfp4", split_ngram_parts=4)
        ple_mod = self._make_ple_module(cfg)
        head_dim = ple_mod.head_dim_per_ngram
        _, _, _, valid_weights = self._make_sharded_weights(
            num_rows, head_dim, num_shards=4
        )

        # 2. Missing weight shard -> ValueError.
        missing_w = [
            item for item in valid_weights if not item[0].endswith("shard_3.weight")
        ]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _DummyQwen4Model(cfg, self._make_ple_module(cfg)).load_weights(missing_w)

        # 3. Missing weight_scale shard -> ValueError.
        missing_s = [
            item
            for item in valid_weights
            if not item[0].endswith("shard_2.weight_scale")
        ]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _DummyQwen4Model(cfg, self._make_ple_module(cfg)).load_weights(missing_s)

        # 4. Missing weight_scale_2 -> ValueError.
        missing_s2 = [
            item for item in valid_weights if not item[0].endswith("weight_scale_2")
        ]
        with self.assertRaisesRegex(ValueError, "weight_scale_2"):
            _DummyQwen4Model(cfg, self._make_ple_module(cfg)).load_weights(missing_s2)

        # 5. Out-of-range shard index -> ValueError.
        bad_idx = list(valid_weights) + [
            (
                f"{_CKPT_NGRAM_PREFIX}.shard_4.weight",
                torch.zeros((1, head_dim // 2), dtype=torch.uint8),
            )
        ]
        with self.assertRaisesRegex(ValueError, "out of range"):
            _DummyQwen4Model(cfg, self._make_ple_module(cfg)).load_weights(bad_idx)

        # 6. Duplicate shard -> ValueError.
        dup_shard = list(valid_weights) + [valid_weights[1]]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _DummyQwen4Model(cfg, self._make_ple_module(cfg)).load_weights(dup_shard)

        # 7. Non-divisible split_ngram_parts with an empty tail shard works
        # whether the 0-row tail shard is omitted or explicitly present.
        # org_vocab_size=192, split_ngram_parts=11 -> shard_size=18, 10*18+12=192 -> shard_10 has 12;
        # split_ngram_parts=13 -> shard_size=15, 12*15+12=192;
        # split_ngram_parts=15 -> shard_size=13, 14*13+10=192;
        # split_ngram_parts=16 -> exact; split_ngram_parts=25 -> shard_size=8, 24*8=192, shard_24 has 0 rows!
        cfg_tail = _make_ple_text_config(
            ple_embedding_dtype="nvfp4", split_ngram_parts=25
        )
        for include_empty_tail in (False, True):
            ple_tail = self._make_ple_module(cfg_tail)
            _, _, _, tail_weights = self._make_sharded_weights(
                ple_tail.ngram_embedding.org_vocab_size,
                ple_tail.head_dim_per_ngram,
                num_shards=25,
                include_empty_tail=include_empty_tail,
            )
            loaded = _DummyQwen4Model(cfg_tail, ple_tail).load_weights(tail_weights)
            self.assertIn(f"{_NGRAM_PREFIX}.weight", loaded)
            self.assertIn(f"{_NGRAM_PREFIX}.weight_scale", loaded)

    def _make_base_nvfp4_embedding(self):
        cfg = _make_ple_text_config(
            ple_embedding_dtype="nvfp4",
            ple_offload_embedding=False,
            split_ngram_parts=2,
        )
        return self._make_ple_module(cfg).ngram_embedding

    def _assert_fd_closed(self, fd: int) -> None:
        with self.assertRaises(OSError) as ctx:
            os.fstat(fd)
        self.assertEqual(ctx.exception.errno, errno.EBADF)

    def test_pinned_nvfp4_closes_resources_on_release_and_explicit_close(self):
        fake_trimmer = mock.Mock()
        fake_scale_trimmer = mock.Mock()

        def make_file_emb(tmpdir, trimmers):
            with (
                mock.patch(
                    "sglang.srt.models.qwen4_exp.device_faults_pageable_pages",
                    return_value=True,
                ),
                mock.patch(
                    "sglang.srt.models.qwen4_exp.make_ple_file_rss_trimmer",
                    side_effect=trimmers,
                ),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
            ):
                return Qwen4ExpPinnedHostEmbedding(
                    self._make_base_nvfp4_embedding(), backend="file", table_dir=tmpdir
                )

        # Dropping the module closes both separate file descriptors via finalizers.
        with tempfile.TemporaryDirectory() as tmpdir:
            emb = make_file_emb(tmpdir, [None, None])
            table_fd, scale_fd = emb._table_fd, emb._scale_table_fd
            self.assertIsNotNone(table_fd)
            self.assertIsNotNone(scale_fd)
            os.fstat(table_fd)
            os.fstat(scale_fd)
            # Close prefetchers before dropping so we don't leak their thread pools in test.
            emb._file_prefetcher.close()
            emb._scale_file_prefetcher.close()
            del emb
            gc.collect()
            self._assert_fd_closed(table_fd)
            self._assert_fd_closed(scale_fd)

        # Explicit close() is idempotent and closes fds, prefetchers, and rss trimmers.
        with tempfile.TemporaryDirectory() as tmpdir:
            emb = make_file_emb(tmpdir, [fake_trimmer, fake_scale_trimmer])
            fds = (
                emb._table_fd,
                emb._scale_table_fd,
                emb._file_prefetcher._fd,
                emb._scale_file_prefetcher._fd,
            )
            emb.close()
            emb.close()
            self.assertIsNone(emb._table_fd)
            self.assertIsNone(emb._scale_table_fd)
            self.assertIsNone(emb._file_prefetcher)
            self.assertIsNone(emb._scale_file_prefetcher)
            self.assertIsNone(emb._file_rss_trimmer)
            self.assertIsNone(emb._scale_file_rss_trimmer)
            fake_trimmer.close.assert_called_once()
            fake_scale_trimmer.close.assert_called_once()
            for fd in fds:
                self._assert_fd_closed(fd)

    def test_pinned_nvfp4_closes_resources_on_partial_init_failure(self):
        opened_fds = []
        real_open = os.open

        def tracking_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if flags == os.O_RDONLY:
                opened_fds.append((str(path), fd))
            return fd

        real_make_prefetcher = qwen4_exp_module.make_ple_file_prefetcher
        created_prefetchers = []

        def fail_on_scale_prefetcher(table):
            if created_prefetchers:
                raise RuntimeError("injected scale prefetcher failure")
            prefetcher = real_make_prefetcher(table)
            created_prefetchers.append(prefetcher)
            return prefetcher

        fake_trimmer = mock.Mock()
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch(
                    "sglang.srt.models.qwen4_exp.os.open", side_effect=tracking_open
                ),
                mock.patch(
                    "sglang.srt.models.qwen4_exp.make_ple_file_prefetcher",
                    side_effect=fail_on_scale_prefetcher,
                ),
                mock.patch(
                    "sglang.srt.models.qwen4_exp.make_ple_file_rss_trimmer",
                    return_value=fake_trimmer,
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
                        self._make_base_nvfp4_embedding(),
                        backend="file",
                        table_dir=tmpdir,
                    )

            # Both table fds, the weight prefetcher's fd, and the rss trimmer
            # must be closed synchronously before __init__ returns.
            self.assertEqual(len(created_prefetchers), 1)
            fake_trimmer.close.assert_called_once()
            self.assertTrue(any(".scale" in p for p, _ in opened_fds))
            for _, fd in opened_fds:
                self._assert_fd_closed(fd)


if __name__ == "__main__":
    unittest.main(verbosity=2)
