"""CPU-only tests for the NPU DSA+DCP implementation.

The index arithmetic, buffer geometry, and metadata contracts run on CPU. NPU
extension modules and operators are stubbed because their numerical kernels are
covered by the operator-library tests.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")

# Avoid importing the real extensions on CPU.  ``layers.dcp`` performs optional
# kernel discovery during import, so temporarily force the platform probe to
# report CPU while loading the modules under test.
maybe_stub_modules("torch_npu", "sgl_kernel_npu")
import sglang.srt.utils as _utils  # noqa: E402
from sglang.srt.utils import device as _device_utils  # noqa: E402

_real_is_npu = _device_utils.is_npu
_real_utils_is_npu = _utils.is_npu
_device_utils.is_npu = lambda: False
_utils.is_npu = _device_utils.is_npu
try:
    from sglang.srt import runtime_context as rc
    from sglang.srt.hardware_backend.npu.attention import dcp as _dcp
    from sglang.srt.hardware_backend.npu.attention import dsa_dcp as _dsa_dcp
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
    )
    from sglang.srt.hardware_backend.npu.attention.dsa_dcp import (
        forward_dcp_sparse_attention,
    )
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
    from sglang.srt.hardware_backend.npu.modules import (
        deepseek_v2_attention_mla_npu as mla_npu,
    )
    from sglang.srt.layers.dcp.comm import cp_lse_ag_out_rs_mla_npu
    from sglang.srt.layers.dcp.layout import (
        filter_dcp_local_chunk_kv_indices,
        get_dcp_chain_spec_lens,
        get_dcp_lens,
        localize_dcp_indices,
        plan_dcp_packed_read,
        remap_dcp_sparse_indices,
    )
    from sglang.srt.layers.dcp.metadata import DecodeContextParallelMetadata
    from sglang.srt.model_executor import model_runner as mr
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode
finally:
    _device_utils.is_npu = _real_is_npu
    _utils.is_npu = _real_utils_is_npu


class TestNpuDcpExtendMetadata(CustomTestCase):
    def test_crop_free_uses_model_config(self):
        backend = SimpleNamespace(page_size=128, is_draft_worker=False)
        parallel = SimpleNamespace(attn_dcp_size=2, attn_tp_size=2)
        with (
            patch.object(
                mla_npu.runtime_context, "get_parallel", return_value=parallel
            ),
            forward_context(ForwardContext(attn_backend=backend)),
            patch.object(
                mla_npu,
                "prepare_decode_context_parallel_metadata",
                return_value=DecodeContextParallelMetadata(),
            ),
        ):
            for architecture in ("DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"):
                model = SimpleNamespace(
                    use_dsa=True,
                    config=SimpleNamespace(
                        architectures=[architecture],
                        index_topk=64,
                        num_attention_heads=64,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                    ),
                )
                for prefix_len, expected in ((62, False), (63, True)):
                    with self.subTest(architecture=architecture, prefix_len=prefix_len):
                        prefix_lens = [prefix_len, 128]
                        metadata = mla_npu.prepare_dcp_extend_metadata_npu(
                            model,
                            kv_cache_dtype=torch.bfloat16,
                            seq_lens_sum=sum(prefix_lens) + 8,
                            extend_prefix_lens_cpu=prefix_lens,
                        )
                        self.assertEqual(metadata.extend_crop_free, expected)

    def test_draft_worker_skips_dcp_metadata(self):
        backend = SimpleNamespace(is_draft_worker=True)
        # NextN models carry config and have no model-level use_dsa attribute.
        model = SimpleNamespace(config=SimpleNamespace())
        with forward_context(ForwardContext(attn_backend=backend)):
            metadata = mla_npu.prepare_dcp_extend_metadata_npu(
                model,
                kv_cache_dtype=torch.bfloat16,
                seq_lens_sum=4,
                extend_prefix_lens_cpu=[0],
            )
        self.assertIsNone(metadata)

    def test_packed_fp8_store_skips_split_kv_gather(self):
        backend = SimpleNamespace(
            is_draft_worker=False,
            token_to_kv_pool=SimpleNamespace(dsa_kv_cache_store_fp8=True),
        )
        with forward_context(ForwardContext(attn_backend=backend)):
            metadata = mla_npu.prepare_dcp_extend_metadata_npu(
                SimpleNamespace(use_dsa=True),
                kv_cache_dtype=torch.bfloat16,
                seq_lens_sum=4,
                extend_prefix_lens_cpu=[0],
            )
        self.assertIsNone(metadata)

    def test_rope_free_cache_skips_split_kv_gather(self):
        backend = SimpleNamespace(is_draft_worker=False)
        model = SimpleNamespace(
            use_dsa=True, config=SimpleNamespace(qk_rope_head_dim=0)
        )
        with forward_context(ForwardContext(attn_backend=backend)):
            metadata = mla_npu.prepare_dcp_extend_metadata_npu(
                model,
                kv_cache_dtype=torch.bfloat16,
                seq_lens_sum=4,
                extend_prefix_lens_cpu=[0],
            )
        self.assertIsNone(metadata)


class TestNpuDcpPackedForward(CustomTestCase):
    def test_partial_page_run_pads_the_actual_rank_lengths(self):
        plan = plan_dcp_packed_read(257, 1, 2, interleave_size=128)
        for rank, actual in enumerate((129, 128)):
            with self.subTest(rank=rank):
                local = torch.arange(1, actual + 1)
                padded = mla_npu._pad_dcp_packed_send(local, plan, rank)
                self.assertEqual(padded.shape, (129,))
                self.assertTrue(torch.equal(padded[:actual], local))
                self.assertEqual(padded[actual:].tolist(), [0] * (129 - actual))

    def test_packed_attention_receives_rows_and_index_sharing_keeps_positions(self):
        backend = SimpleNamespace(is_draft_worker=False)
        model = SimpleNamespace(
            layer_id=0,
            next_skip_topk=True,
            num_local_heads=1,
            kv_lora_rank=2,
            v_head_dim=2,
            w_vc=torch.empty(1),
            o_proj=lambda x: (x, None),
        )
        plan = plan_dcp_packed_read(32, 1, 2, interleave_size=2)._replace(chunks=1)
        metadata = mla_npu.NPUDecodeContextParallelMetadata(extend_gather_plan=plan)
        batch = SimpleNamespace(attn_dcp_metadata=metadata)
        positions = torch.tensor([[2, 4, 32, -1]], dtype=torch.int32)
        kv = torch.zeros(1, 1, 2)
        with (
            forward_context(ForwardContext(attn_backend=backend)),
            patch.object(mla_npu, "get_dsa_token_shard_plan", return_value=None),
            patch.object(mla_npu, "_dcp_gather_prefetcher_get"),
            patch.object(mla_npu, "forward_mla_attention_npu", return_value=kv) as attn,
            patch.object(mla_npu, "batch_matmul_transpose", return_value=kv),
        ):
            for _ in range(2):
                _, shared = mla_npu.forward_dsa_core_npu(
                    model, kv, kv, kv, kv, positions, batch, None, None, False
                )
                self.assertIs(shared, positions)
        first, second = [call.kwargs["topk_indices"] for call in attn.call_args_list]
        self.assertEqual(first.tolist(), [[16, 2, 32, -1]])
        self.assertIs(first, second)

    def test_blocking_hccl_wait_disables_prefetch(self):
        npu = SimpleNamespace(Stream=MagicMock())
        for environment, expected in (
            ({}, True),
            ({"TORCH_HCCL_BLOCKING_WAIT": "1"}, False),
            ({"TORCH_HCCL_BLOCKING_WAIT": "YES"}, False),
            ({"HCCL_BLOCKING_WAIT": "t"}, False),
            ({"TORCH_HCCL_BLOCKING_WAIT": "0", "HCCL_BLOCKING_WAIT": "1"}, True),
        ):
            with (
                self.subTest(environment=environment),
                patch.dict(os.environ, environment, clear=True),
                patch.object(torch, "npu", npu, create=True),
                patch.object(mla_npu, "is_tbo_enabled", return_value=False),
            ):
                self.assertEqual(mla_npu._DcpGatherPrefetcher().prefetch, expected)


class _Mode:
    def __init__(self, target_verify: bool):
        self._target_verify = target_verify

    def is_target_verify(self):
        return self._target_verify


class _FakeGroup:
    """Deterministic all-to-all transport around the real NPU LSE operator."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.calls = []

    def all_to_all_single(self, output, input_tensor):
        self.calls.append((output.shape, input_tensor.shape))
        # Exchange rank 0/1 chunks. The real npu_attention_update below then
        # merges the exchanged partials.
        if self.world_size == 2:
            output.copy_(input_tensor.flip(0))
        else:
            output.copy_(input_tensor)


class TestNpuDcpReplicatedQ(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.quantization.modelslim.schemes import ModelSlimW8A8Int8

        super().setUp()

        def all_gather(x, dim):
            # torch.cat would hide a non-contiguous input to the collective.
            self.assertTrue(x.is_contiguous())
            shards = [x + 32, x] if self.group.rank_in_group else [x, x + 32]
            return torch.cat(shards, dim)

        self.group = MagicMock(world_size=2, rank_in_group=0)
        self.group.all_gather.side_effect = all_gather
        self.proj = SimpleNamespace(
            scheme=ModelSlimW8A8Int8(
                {"q.weight": "W8A8_DYNAMIC", "q.weight_scale": "W8A8_DYNAMIC"}, "q"
            ),
            quant_method=object(),
            input_size=4,
            output_size_per_partition=6,
            weight=torch.arange(24, dtype=torch.int8).view(4, 6),
            weight_scale=torch.arange(6, dtype=torch.bfloat16) + 1,
        )
        self.layer = SimpleNamespace(
            supports_dcp_replicated_q_proj=True,
            has_q_b_proj=True,
            q_b_proj=self.proj,
            w_kc=torch.arange(12, dtype=torch.bfloat16).view(2, 3, 2).transpose(1, 2),
            w_scale=1.0,
            w_kc_qrep=None,
        )
        self.hf_config = SimpleNamespace(architectures=["DeepseekV3ForCausalLM"])
        self.model = SimpleNamespace(modules=MagicMock(return_value=[self.layer]))

    def _prepare(self, draft=False, mlapo=False):
        runner = SimpleNamespace(
            model=self.model,
            model_config=SimpleNamespace(hf_config=self.hf_config),
            is_draft_worker=draft,
        )
        parallel = SimpleNamespace(dcp_group=self.group)
        with (
            patch.object(mr, "_is_npu", True),
            patch.object(mr, "get_parallel", return_value=parallel),
            patch(
                "sglang.srt.hardware_backend.npu.attention.mla_preprocess.is_mla_preprocess_enabled",
                return_value=mlapo,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.npu_format_cast",
                side_effect=lambda x, *args: x,
            ),
        ):
            mr.ModelRunner._prepare_replicated_q_proj(runner)

    def test_modelslim_q_and_absorb_weights(self):
        self.group.rank_in_group = 1
        weight = self.proj.weight.clone()
        scale = self.proj.weight_scale.clone()
        kc = self.layer.w_kc.detach()
        self._prepare()
        replica = self.layer.q_b_proj_qrep
        self.assertEqual(replica.input_size, self.proj.input_size)
        self.assertIs(replica.quant_method, self.proj.quant_method)
        self.assertIs(replica.scheme, self.proj.scheme)
        torch.testing.assert_close(replica.weight, torch.cat([weight + 32, weight], 1))
        self.assertNotEqual(
            self.proj.weight.untyped_storage().data_ptr(),
            replica.weight.untyped_storage().data_ptr(),
        )
        torch.testing.assert_close(replica.weight_scale, torch.cat([scale + 32, scale]))
        self.assertEqual(
            self.proj.weight_scale.data_ptr(),
            replica.weight_scale.chunk(2)[1].data_ptr(),
        )
        self.assertEqual(self.layer.w_kc.data_ptr(), kc.data_ptr())
        torch.testing.assert_close(self.layer.w_kc_qrep, torch.cat([kc + 32, kc]))

    def test_modelslim_mxfp8_preserves_weight_and_paired_scale_layout(self):
        from sglang.srt.layers.quantization.modelslim.schemes import (
            ModelSlimMXFP8Scheme,
        )

        self.hf_config = SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"], index_topk=2048
        )
        weight = torch.arange(6 * 128).to(torch.uint8).view(6, 128)
        scale = torch.arange(24, dtype=torch.uint8).view(6, 4)
        self.proj.input_size = 128
        self.proj.scheme = ModelSlimMXFP8Scheme()
        self.proj.weight = weight.view(torch.float8_e4m3fn)
        self.proj.weight_scale = scale
        self.proj.scheme.process_weights_after_loading(self.proj)

        for mlapo in (False, True):
            with self.subTest(mlapo=mlapo):
                self.layer.q_b_proj_qrep = None
                self._prepare(mlapo=mlapo)
                replica = self.layer.q_b_proj_qrep
                self.assertEqual(replica.weight.dtype, torch.float8_e4m3fn)
                torch.testing.assert_close(
                    replica.weight.view(torch.uint8),
                    torch.cat([weight, weight + 32]).T,
                    check_stride=True,
                )
                torch.testing.assert_close(
                    replica.weight_scale_inv,
                    torch.cat([scale, scale + 32]).view(12, 2, 2).transpose(0, 1),
                    check_stride=True,
                )

    def test_mla_preprocess_skips_only_mismatched_int8_layer(self):
        self.hf_config.index_topk = 2048
        skipped = SimpleNamespace(**vars(self.layer))
        skipped.fused_qkv_a_proj_with_mqa = SimpleNamespace(scheme=None)
        self.layer.fused_qkv_a_proj_with_mqa = SimpleNamespace(scheme=self.proj.scheme)
        self.model.modules.return_value = [skipped, self.layer]

        self._prepare(mlapo=True)
        self.assertIsNone(skipped.w_kc_qrep)
        self.assertEqual(self.group.all_gather.call_count, 3)  # Q, scale, and KC
        self.assertIsNotNone(self.layer.q_b_proj_qrep)
        self.assertIsNotNone(self.layer.w_kc_qrep)

    def test_unquantized_projection_storage(self):
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        for rank, name, dtype, mlapo, prolog in (
            (0, "q_b_proj", torch.bfloat16, False, False),
            (1, "q_proj", torch.float16, False, False),
            (0, "q_b_proj", torch.bfloat16, True, False),
            (1, "q_b_proj", torch.float16, True, False),
            (1, "q_b_proj", torch.bfloat16, True, True),
        ):
            with self.subTest(rank=rank, name=name, mlapo=mlapo, prolog=prolog):
                self.group.rank_in_group = rank
                self.layer.has_q_b_proj = name == "q_b_proj"
                self.hf_config.index_topk = 2048 if mlapo else None
                self.layer.rotary_emb = object()
                self.layer.quant_config = None
                self.layer.fused_qkv_a_proj_with_mqa = torch.nn.Linear(
                    4, 8, dtype=dtype
                )
                proj = torch.nn.Linear(4, 6, bias=False, dtype=dtype)
                proj.quant_method = UnquantizedLinearMethod()
                setattr(self.layer, name, proj)
                local = proj.weight.detach()
                self.layer.q_b_proj_qrep_weight = None
                with patch(
                    "sglang.srt.hardware_backend.npu.attention.mla_preprocess.is_npu_arch35",
                    return_value=prolog,
                ):
                    self._prepare(mlapo=mlapo)
                shards = self.layer.q_b_proj_qrep_weight.chunk(2)
                torch.testing.assert_close(shards[rank], local)
                torch.testing.assert_close(shards[1 - rank], local + 32)
                expected = local if prolog else shards[rank]
                self.assertEqual(proj.weight.data_ptr(), expected.data_ptr())

    def test_unsupported_layers_skip_replication(self):
        self._prepare(draft=True)
        self._prepare(mlapo=True)
        self.model.modules.assert_not_called()
        for obj, field, value in (
            (self.proj, "scheme", None),
            (self.proj.scheme, "is_dynamic", False),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self._prepare()
                self.assertIsNone(self.layer.w_kc_qrep)
        self.group.all_gather.assert_not_called()


class TestNpuDcpLengths(CustomTestCase):
    PAGE_SIZE = 4

    def test_verify_uses_committed_prefix_not_reserved_slots(self):
        backend = SimpleNamespace(
            page_size=4,
            max_kv_len=16,
            req_to_token=torch.arange(32).view(2, 16),
            speculative_num_draft_tokens=3,
        )
        with rc.get_parallel().override(attn_dcp_size=2, attn_dcp_rank=1):
            for bound in (torch.tensor([16, 16]), None):
                lens, tables = AscendAttnBackend._get_kv_lens_and_block_tables(
                    backend, bound, torch.arange(2), verify_prefix=torch.tensor([7, 10])
                )
                self.assertEqual(lens.tolist(), [4, 4, 5, 5, 6, 6])
                self.assertEqual(tables.tolist(), [[0, 1]] * 3 + [[2, 3]] * 3)

    def test_owner_counts_cover_every_position(self):
        for size in (1, 2, 3, 4, 8):
            for length in range(0, 65):
                lens = [
                    int(
                        get_dcp_lens(
                            torch.tensor([length]),
                            size,
                            rank,
                            interleave_size=self.PAGE_SIZE,
                        )[0]
                    )
                    for rank in range(size)
                ]
                self.assertEqual(sum(lens), length)

    def test_owner_counts_follow_absolute_start(self):
        for size in (2, 3, 4, 8):
            for start in (0, 1, 2, 7, 31):
                for length in (0, 1, 2, 5, 17, 64):
                    got = [
                        int(
                            get_dcp_lens(
                                torch.tensor([length]),
                                size,
                                rank,
                                start=torch.tensor([start]),
                                interleave_size=self.PAGE_SIZE,
                            )[0]
                        )
                        for rank in range(size)
                    ]
                    expected = [
                        sum(
                            pos // self.PAGE_SIZE % size == rank
                            for pos in range(start, start + length)
                        )
                        for rank in range(size)
                    ]
                    self.assertEqual(got, expected)

    def test_chain_lengths_are_request_major(self):
        total = torch.tensor([8, 11], dtype=torch.int32)
        got = get_dcp_chain_spec_lens(
            total,
            3,
            dcp_size=4,
            dcp_rank=1,
            interleave_size=self.PAGE_SIZE,
        )
        # Global frontiers are [6, 7, 8] and [9, 10, 11]. Rank 1 owns the
        # complete page at positions [4, 8), hence [2, 3, 4] and [4, 4, 4].
        self.assertEqual(got.tolist(), [2, 3, 4, 4, 4, 4])

    def test_chain_lengths_zero_short_requests(self):
        total = torch.tensor([0, 1, 2], dtype=torch.int64)
        for rank in range(4):
            got = get_dcp_chain_spec_lens(
                total, 3, 4, rank, interleave_size=self.PAGE_SIZE
            )
            self.assertEqual(got.tolist(), [0] * 9)

    def test_chain_lengths_reject_non_positive_speculation(self):
        with self.assertRaisesRegex(ValueError, "tokens_per_req"):
            get_dcp_chain_spec_lens(torch.tensor([4]), 0, 2, 0)

    def test_chunk_filter_uses_start_phase(self):
        starts = torch.tensor([1, 7, 12])
        lengths = torch.tensor([5, 4, 6])
        values = torch.arange(15)
        with rc.get_parallel().override(dcp_enabled=True, dcp_size=4, dcp_rank=2):
            got = filter_dcp_local_chunk_kv_indices(values, starts, lengths)
        # The first owned offset is (rank-start) mod size for each chunk.
        expected = torch.tensor([1, 8, 11])
        self.assertTrue(torch.equal(got, expected))


class TestNpuDcpSparseIndexRemap(CustomTestCase):
    PAGE_SIZE = 4

    def test_rank_zero_compacts_valid_entries_stably(self):
        topk = torch.tensor([[7, 4, 2, -1, 8, 0], [3, 1, -1, 6, 5, -1]])
        got = remap_dcp_sparse_indices(
            topk,
            dcp_size=2,
            dcp_rank=0,
            interleave_size=self.PAGE_SIZE,
        )
        expected = torch.tensor([[2, 4, 0, -1, -1, -1], [3, 1, -1, -1, -1, -1]])
        self.assertTrue(torch.equal(got, expected))

    def test_rank_one_preserves_score_order_before_padding(self):
        topk = torch.tensor([[7, 4, 2, -1, 8, 0]])
        got = remap_dcp_sparse_indices(
            topk,
            dcp_size=2,
            dcp_rank=1,
            interleave_size=self.PAGE_SIZE,
        )
        self.assertEqual(got.tolist(), [[3, 0, -1, -1, -1, -1]])

    def test_negative_padding_never_becomes_a_valid_index(self):
        topk = torch.tensor([[-1, -3, 2, 6, -1]], dtype=torch.int64)
        for rank in range(3):
            got = remap_dcp_sparse_indices(
                topk, 3, rank, interleave_size=self.PAGE_SIZE
            )
            self.assertTrue(torch.all((got == -1) | (got >= 0)))
            expected_count = int(
                ((topk >= 0) & (topk // self.PAGE_SIZE % 3 == rank)).sum()
            )
            self.assertEqual(int((got >= 0).sum()), expected_count)

    def test_single_rank_is_identity_object(self):
        topk = torch.tensor([[0, 3, -1]])
        got = remap_dcp_sparse_indices(topk, 1, 0)
        self.assertTrue(torch.equal(got, topk))

    def test_wide_integer_values_use_float32_owner_arithmetic(self):
        # Values around 2**24 expose accidental float16 arithmetic.  The
        # implementation deliberately promotes to float32 before remainder.
        topk = torch.tensor(
            [[16_777_216, 16_777_220, 16_777_218, -1]], dtype=torch.int64
        )
        got = remap_dcp_sparse_indices(topk, 4, 0, interleave_size=self.PAGE_SIZE)
        self.assertEqual(got.tolist(), [[4_194_304, 4_194_306, -1, -1]])

    def test_shape_and_dtype_are_preserved(self):
        topk = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
        got = remap_dcp_sparse_indices(topk, 4, 0, interleave_size=self.PAGE_SIZE)
        self.assertEqual(got.shape, topk.shape)
        self.assertEqual(got.dtype, topk.dtype)

    def test_global_indices_map_one_page_at_a_time(self):
        indices = torch.arange(0, 24)
        got = localize_dcp_indices(
            indices, dcp_size=3, dcp_rank=1, interleave_size=self.PAGE_SIZE
        )
        self.assertEqual(
            got.tolist(),
            [-1] * 4 + [0, 1, 2, 3] + [-1] * 8 + [4, 5, 6, 7] + [-1] * 4,
        )


class TestNpuDcpSparseAttentionContract(CustomTestCase):
    def setUp(self):
        self.calls = []

        def fake_sparse_attention(**kwargs):
            self.calls.append(kwargs)
            rows, heads, dim = kwargs["query"].shape
            self.partial = torch.arange(rows * heads * dim, dtype=torch.float32).view(
                rows, heads, dim
            )
            # A distinct maximum for each (row, head) exposes a wrong LSE slice.
            softmax_max = self.partial[:, :, :1].transpose(0, 1)
            softmax_sum = torch.full((heads, rows, 1), 2.0)
            return self.partial, softmax_max, softmax_sum

        self.fake_op = fake_sparse_attention

    def _metadata(self, rows=2):
        return SimpleNamespace(
            dcp_block_tables=torch.tensor([[10, 11]] * rows, dtype=torch.int32),
            dcp_seq_lens=torch.arange(5, 5 + rows, dtype=torch.int32),
            dcp_spec_block_tables=torch.arange(rows * 2).view(rows, 2),
            dcp_spec_seq_lens=torch.arange(3, 3 + rows, dtype=torch.int32),
        )

    def _inputs(self, rows=2, heads=2):
        q_nope = torch.ones(rows, heads, 4, dtype=torch.float16)
        q_rope = torch.zeros_like(q_nope)
        k_nope = torch.ones(rows, 2, 4, dtype=torch.float16)
        k_rope = torch.zeros_like(k_nope)
        topk = torch.tensor([[0, 2, -1], [1, -1, -1]] * rows)[:rows]
        return q_nope, q_rope, k_nope, k_rope, topk

    def test_decode_passes_rank_local_metadata_to_operator(self):
        q, rope, k_nope, k_rope, topk = self._inputs(heads=96)
        rope.fill_(2)
        batch = SimpleNamespace(forward_mode=_Mode(False))
        metadata = self._metadata()
        with patch.object(_dsa_dcp, "sparse_flash_attention", self.fake_op):
            out, lse = forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=k_nope,
                k_rope=k_rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([1, 2], dtype=torch.int64),
                forward_metadata=metadata,
                forward_batch=batch,
                speculative_num_draft_tokens=None,
                scaling=0.25,
            )
        call = self.calls[0]
        self.assertEqual(call["actual_seq_lengths_query"].dtype, torch.int32)
        self.assertEqual(call["actual_seq_lengths_query"].tolist(), [1, 2])
        self.assertIs(call["block_table"], metadata.dcp_block_tables)
        self.assertEqual(call["sparse_mode"], 0)
        self.assertEqual(call["attention_mode"], 2)
        self.assertEqual(call["layout_kv"], "PA_BSND")
        for padded, original in ((call["query"], q), (call["query_rope"], rope)):
            self.assertEqual(padded.shape, (2, 128, 4))
            torch.testing.assert_close(padded[:, :96], original)
            self.assertFalse(padded[:, 96:].any())
        torch.testing.assert_close(out, self.partial[:, : q.shape[1]])
        torch.testing.assert_close(lse, out[:, :, 0] + torch.tensor(2.0).log())

    def test_verify_replaces_query_lengths_and_uses_spec_metadata(self):
        rows = 4
        q, rope, k_nope, k_rope, topk = self._inputs(rows)
        batch = SimpleNamespace(forward_mode=_Mode(True))
        metadata = self._metadata(rows=rows)
        with patch.object(_dsa_dcp, "sparse_flash_attention", self.fake_op):
            forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=k_nope,
                k_rope=k_rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([99]),
                forward_metadata=metadata,
                forward_batch=batch,
                speculative_num_draft_tokens=2,
                scaling=1.0,
            )
        call = self.calls[0]
        self.assertEqual(call["actual_seq_lengths_query"].tolist(), [1, 2, 3, 4])
        self.assertTrue(
            torch.equal(call["block_table"], metadata.dcp_spec_block_tables)
        )
        self.assertTrue(
            torch.equal(call["actual_seq_lengths_kv"], metadata.dcp_spec_seq_lens)
        )

    def test_missing_rank_local_metadata_fails_loudly(self):
        q, rope, _, _, topk = self._inputs()
        bad = SimpleNamespace(dcp_block_tables=None, dcp_seq_lens=None)
        with self.assertRaisesRegex(AssertionError, "rank-local paged-KV"):
            forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=q,
                k_rope=rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([1, 2]),
                forward_metadata=bad,
                forward_batch=SimpleNamespace(forward_mode=_Mode(False)),
                speculative_num_draft_tokens=None,
                scaling=1.0,
            )

    def test_packed_fp8_uses_native_kernel_for_prefill_decode_and_verify(self):
        q = torch.ones(2, 2, 512, dtype=torch.bfloat16)
        rope = torch.zeros(2, 2, 64, dtype=torch.bfloat16)
        packed = torch.zeros(3, 128, 1, 656, dtype=torch.float8_e4m3fn)
        topk = torch.tensor([[[2, -1]], [[-1, -1]]], dtype=torch.int32)
        # The packed kernel leaves zero output and max/sum for the empty row.
        attention_out = q.clone()
        attention_out[1].zero_()
        mock_op = MagicMock(
            return_value=(
                attention_out,
                torch.tensor([[[1.0, 1.0], [0.0, 0.0]]]),
                torch.tensor([[[2.0, 2.0], [0.0, 0.0]]]),
            )
        )
        for mode in ("prefill", "decode", "verify"):
            with self.subTest(mode=mode):
                mock_op.reset_mock()
                metadata = SimpleNamespace(
                    dcp_block_tables=torch.tensor([[1], [2]], dtype=torch.int32),
                    dcp_seq_lens=torch.tensor([5, 6], dtype=torch.int32),
                    dcp_spec_block_tables=torch.tensor([[1], [1]], dtype=torch.int32),
                    dcp_spec_seq_lens=torch.tensor([7, 8], dtype=torch.int32),
                )
                verify = mode == "verify"
                # Verify starts with one cumulative endpoint for two draft tokens.
                query_lens = torch.tensor([1, 2] if mode == "decode" else [2])
                expected_query_lens = torch.tensor(
                    [2] if mode == "prefill" else [1, 2], dtype=torch.int32
                )
                if mode == "prefill":
                    # Two query rows, one request, and one real KV length.
                    metadata.dcp_block_tables = metadata.dcp_block_tables[:1]
                    metadata.dcp_seq_lens = torch.tensor([128], dtype=torch.int32)
                out, lse = forward_dcp_sparse_attention(
                    q_nope=q,
                    q_rope=rope,
                    k_nope=packed,
                    k_rope=packed[..., :0],
                    topk_indices=topk,
                    actual_seq_lengths_query=query_lens,
                    forward_metadata=metadata,
                    forward_batch=SimpleNamespace(forward_mode=_Mode(verify)),
                    speculative_num_draft_tokens=2 if verify else None,
                    scaling=0.25,
                    fp8_attention=mock_op,
                )
                mock_op.assert_called_once()
                call = mock_op.call_args.kwargs
                self.assertIs(call["query"], q)
                self.assertIs(call["query_rope"], rope)
                self.assertEqual(call["packed_kv"].data_ptr(), packed.data_ptr())
                self.assertEqual(call["packed_kv"].dtype, torch.uint8)
                self.assertEqual(call["packed_kv"].shape, packed.shape)
                self.assertIs(call["sparse_indices"], topk)
                self.assertEqual(call["scale_value"], 0.25)
                torch.testing.assert_close(
                    call["actual_seq_lengths_query"], expected_query_lens
                )
                self.assertIs(
                    call["block_table"],
                    metadata.dcp_spec_block_tables
                    if verify
                    else metadata.dcp_block_tables,
                )
                self.assertIs(
                    call["actual_seq_lengths_kv"],
                    metadata.dcp_spec_seq_lens if verify else metadata.dcp_seq_lens,
                )
                self.assertTrue(torch.equal(out[0], q[0]))
                self.assertTrue(torch.equal(out[1], torch.zeros_like(q[1])))
                self.assertTrue(
                    torch.allclose(lse[0], 1 + torch.log(torch.full((2,), 2.0)))
                )
                self.assertTrue(torch.isneginf(lse[1]).all())

    def test_verify_row_mismatch_fails_before_operator(self):
        q, rope, _, _, topk = self._inputs(2)
        metadata = self._metadata(rows=3)
        with self.assertRaisesRegex(AssertionError, "block-table rows"):
            forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=q,
                k_rope=rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([1]),
                forward_metadata=metadata,
                forward_batch=SimpleNamespace(forward_mode=_Mode(True)),
                speculative_num_draft_tokens=2,
                scaling=1.0,
            )
        self.assertEqual(self.calls, [])


class TestNpuDcpBufferAndLseHelpers(CustomTestCase):
    def test_retraction_indices_map_target_kv_to_rank_local_slots(self):
        pool = SimpleNamespace(dcp_size=4, dcp_rank=2, page_size=2)
        indices = torch.tensor([0, 1, 2, 4, 5, 6, 7, 10, 12, 13, 14], dtype=torch.int64)
        got = NPUMLATokenToKVPool._copy_indices_for_buffer(
            pool, indices, uses_global_slots=False
        )
        self.assertEqual(got.tolist(), [0, 1, 2, 3])

    def test_retraction_indices_keep_indexer_slots_global(self):
        pool = SimpleNamespace(dcp_size=4, dcp_rank=2, page_size=2)
        indices = torch.tensor([0, 1, 2, 7], dtype=torch.int64)
        got = NPUMLATokenToKVPool._copy_indices_for_buffer(
            pool, indices, uses_global_slots=True
        )
        self.assertTrue(torch.equal(got, indices))

    def test_retraction_indices_are_identity_without_dcp(self):
        pool = SimpleNamespace(dcp_size=1, dcp_rank=0, page_size=2)
        indices = torch.tensor([0, 3, 8], dtype=torch.int64)
        got = NPUMLATokenToKVPool._copy_indices_for_buffer(
            pool, indices, uses_global_slots=False
        )
        self.assertTrue(torch.equal(got, indices))

    def test_pd_exports_attention_kv_and_replicated_indexer_state(self):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool.use_combined_kv_buffer = False
        # Match the pool's stacked [layer, page, token, head, dim] tensors.
        pool.k_buffer = torch.empty(2, 4, 8, 1, 2, dtype=torch.float32)
        pool.v_buffer = torch.empty(2, 4, 8, 1, 1, dtype=torch.float32)
        pool.dcp_size = 4
        pool.dsa_kv_cache_store_c8 = False
        pool.index_head_dim = 2
        pool.page_size = 8
        pool.index_page_size = 8
        pool.index_k_buffer = torch.empty(2, 4, 8, 1, 2, dtype=torch.float32)
        pool.index_k_scale_buffer = torch.empty(2, 4, 8, 1, dtype=torch.float32)
        pool.start_layer = 0
        pool.layer_num = 2
        pool.indexer_layer_ids = (0, 1)

        buffers = list(pool.k_buffer) + list(pool.v_buffer)
        state_buffers = list(pool.index_k_buffer) + list(pool.index_k_scale_buffer)
        for is_draft in (False, True):
            with self.subTest(is_draft=is_draft):
                pool.is_draft_worker = is_draft
                ptrs, lens, item_lens = pool.get_contiguous_buf_infos()
                self.assertEqual(ptrs, [buffer.data_ptr() for buffer in buffers])
                self.assertEqual(lens, [buffer.nbytes for buffer in buffers])
                # Eight float32 tokens per page: latent=64 B, RoPE=32 B.
                self.assertEqual(
                    item_lens, [256, 256, 128, 128] if is_draft else [64, 64, 32, 32]
                )
                state_ptrs, _, state_item_lens = pool.get_state_buf_infos()
                self.assertEqual(
                    state_ptrs, [buffer.data_ptr() for buffer in state_buffers]
                )
                self.assertEqual(state_item_lens, [64, 64, 32, 32])
                self.assertTrue(set(ptrs).isdisjoint(state_ptrs))

    def test_dsa_gathers_v_weights_once_before_dcp_merge(self):
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
            DeepseekMLAForwardMixin,
        )

        out = torch.arange(512 * 2 * 4, dtype=torch.bfloat16).view(512, 2, 4)
        weights = torch.arange(16, dtype=torch.bfloat16).view(2, 4, 2)
        group = _FakeGroup(2)
        group.all_gather = MagicMock(return_value=weights)
        module = DeepseekMLAForwardMixin()
        module.dcp_v_preproject = True
        module.num_local_heads = 1
        module.kv_lora_rank = 4
        module.v_head_dim = 2
        module.w_vc = weights[:1]
        module.attn_mqa_for_dcp_decode = lambda q, *a, **kw: (q, q[..., 0])
        backend = SimpleNamespace(
            use_dsa=True, dcp_size=2, uses_dcp_partial_attention=lambda _: True
        )
        matmul = SimpleNamespace(
            batch_matmul_transpose=lambda x, w, **kw: torch.einsum("thd,hdv->thv", x, w)
        )
        projected = torch.bmm(out.transpose(0, 1), weights).transpose(0, 1)
        with (
            patch.dict("sys.modules", {"sgl_kernel_npu.operators.matmul": matmul}),
            patch.object(_dcp, "cp_lse_ag_out_rs_mla_npu", lambda x, *_: x[:, 1:]),
            patch.object(_dcp, "is_device_stream_capturing") as capturing,
            rc.get_parallel().override(dcp_group=group),
        ):

            def check(mode, rows, expected, *, capture=False):
                capturing.return_value = capture
                batch = SimpleNamespace(forward_mode=mode)
                q = out[:rows]
                result = _dcp.forward_mla_attention_npu(
                    module, backend, batch, q, q, q, q
                )
                torch.testing.assert_close(result, expected[:rows, 1:])

            check(ForwardMode.DECODE, 511, out)
            check(ForwardMode.EXTEND, 512, out)
            check(ForwardMode.DECODE, 512, out, capture=True)
            with patch.object(module, "w_vc", module.w_vc.half()):
                check(ForwardMode.DECODE, 512, out)
            group.all_gather.assert_not_called()
            check(ForwardMode.DECODE, 512, projected)
            check(ForwardMode.TARGET_VERIFY, 512, projected, capture=True)
            check(ForwardMode.DECODE, 512, projected)
        group.all_gather.assert_called_once_with(module.w_vc, dim=0)

    def test_lse_merge_world_size_one_is_identity(self):
        group = _FakeGroup(world_size=1)
        out = torch.randn(2, 3, 4)
        lse = torch.randn(2, 3)
        got = cp_lse_ag_out_rs_mla_npu(out, lse, group)
        self.assertIs(got, out)
        self.assertEqual(group.calls, [])

    def test_lse_merge_calls_npu_update_for_multi_rank(self):
        group = _FakeGroup(world_size=2)
        out = torch.arange(2 * 4 * 3, dtype=torch.float16).view(2, 4, 3)
        lse = torch.zeros(2, 4)
        updates = []

        def fake_update(lses, outputs, _zero):
            updates.append((len(lses), len(outputs)))
            return outputs[0], lses[0]

        with patch(
            "sglang.srt.layers.dcp.comm.attention_update", fake_update, create=True
        ):
            got = cp_lse_ag_out_rs_mla_npu(out, lse, group)
        self.assertEqual(updates, [(2, 2)])
        self.assertEqual(group.calls[0][0], group.calls[0][1])
        self.assertEqual(got.shape, (2, 2, 3))
        self.assertEqual(got.dtype, out.dtype)

    def test_lse_merge_bitpack_preserves_exact_fp32_lse_and_halves_wire(self):
        from sglang.srt.environ import envs

        class _ChunkRotateGroup:
            """Simulates real all_to_all_single splitting dim 0 into world_size equal chunks."""

            def __init__(self, world_size: int):
                self.world_size = world_size
                self.calls = []

            def all_to_all_single(self, output, input_tensor):
                self.calls.append(
                    (output.shape, input_tensor.shape, input_tensor.dtype)
                )
                chunks = torch.chunk(input_tensor, self.world_size, dim=0)
                output.copy_(torch.cat(chunks[1:] + chunks[:1], dim=0))

        for world_size in (2, 4):
            batch_size, local_heads, head_dim = 64, 4, 16
            total_heads = world_size * local_heads
            torch.manual_seed(world_size)
            out = torch.randn(batch_size, total_heads, head_dim, dtype=torch.bfloat16)
            lse = torch.randn(batch_size, total_heads, dtype=torch.float32) * 10.0 - 3.5

            captured = {}

            def make_capture(tag):
                def _fake_update(lses, outputs, _zero):
                    captured[tag] = (
                        torch.stack(list(lses), dim=0),
                        torch.stack(list(outputs), dim=0),
                    )
                    return outputs[0], lses[0]

                return _fake_update

            g_ref = _ChunkRotateGroup(world_size=world_size)
            with (
                envs.SGLANG_NPU_BITPACK_LSE.override(False),
                patch(
                    "sglang.srt.layers.dcp.comm.attention_update",
                    make_capture("ref"),
                    create=True,
                ),
            ):
                ref_got = cp_lse_ag_out_rs_mla_npu(out, lse, g_ref)

            g_bp = _ChunkRotateGroup(world_size=world_size)
            with (
                envs.SGLANG_NPU_BITPACK_LSE.override(True),
                envs.SGLANG_NPU_BITPACK_LSE_MIN_BS.override(64),
                patch(
                    "sglang.srt.layers.dcp.comm.attention_update",
                    make_capture("bp"),
                    create=True,
                ),
            ):
                bp_got = cp_lse_ag_out_rs_mla_npu(out, lse, g_bp)

            # Wire payload must be BF16 with width head_dim + 2 (~50% wire volume)
            _, bp_shape, bp_dtype = g_bp.calls[0]
            self.assertEqual(
                bp_shape, (world_size, batch_size, local_heads, head_dim + 2)
            )
            self.assertEqual(bp_dtype, torch.bfloat16)
            self.assertEqual(captured["bp"][1].dtype, torch.bfloat16)
            self.assertEqual(captured["bp"][0].dtype, torch.float32)
            # 0-bit exact LSE preservation & exact BF16 output equivalence
            self.assertTrue(torch.equal(captured["bp"][0], captured["ref"][0]))
            self.assertTrue(
                torch.equal(captured["bp"][1], captured["ref"][1].to(torch.bfloat16))
            )
            self.assertTrue(torch.equal(bp_got, ref_got))

    def test_lse_merge_bitpack_falls_back_below_min_bs_or_non_bf16(self):
        from sglang.srt.environ import envs

        group = _FakeGroup(world_size=2)
        out = torch.randn(4, 4, 8, dtype=torch.bfloat16)
        lse = torch.zeros(4, 4, dtype=torch.float32)
        with (
            envs.SGLANG_NPU_BITPACK_LSE.override(True),
            envs.SGLANG_NPU_BITPACK_LSE_MIN_BS.override(64),
            patch(
                "sglang.srt.layers.dcp.comm.attention_update",
                lambda lses, outs, _: (outs[0], lses[0]),
                create=True,
            ),
        ):
            got = cp_lse_ag_out_rs_mla_npu(out, lse, group)
        # Fell back to upstream permute(1, 2, 0) shape (total_heads, head_dim + 1, batch_size)
        self.assertEqual(group.calls[0][1], (4, 9, 4))
        self.assertEqual(got.shape, (4, 2, 8))


if __name__ == "__main__":
    unittest.main()
