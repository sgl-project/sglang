import dataclasses
import unittest
from itertools import product
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

_parallel_override = get_parallel().override(attn_tp_size=1)
_parallel_override.__enter__()

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer, rotate_activation
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
    BaseIndexerMetadata,
    DSAIndexerMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
    _topk_transform_v2_packed,
)
from sglang.srt.layers.attention.dsa.utils import (
    _fp8_mqa_logits_torch,
    _fp8_paged_mqa_logits_torch,
)
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DSAMetadata,
)
from sglang.srt.layers.attention.dsv4.indexer import C4IndexerBackendMixin
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.linear import LinearBase
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=24, stage="base-b", runner_config="1-gpu-large")

# Global configuration for all indexer tests
DEFAULT_CONFIG = {
    "device": "cuda",
    "dtype": torch.bfloat16,
    "kv_cache_dtype": torch.float8_e4m3fn,
    "context_len": 2048,
    "max_bs": 64,
    "hidden_size": 5120,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "rope_head_dim": 64,
    "index_topk": 64,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 128,
    "max_position_embeddings": 163840,
    "rope_theta": 10000.0,
    "layer_id": 0,
    "page_size": 64,
}


class MockIndexerMetadata(BaseIndexerMetadata):
    """Mock implementation of BaseIndexerMetadata for testing."""

    def __init__(self, batch_size, seq_lens, page_table=None):
        self.batch_size = batch_size
        self.seq_lens = seq_lens
        self.page_table = page_table
        self.device = "cuda"

    def get_seqlens_int32(self) -> torch.Tensor:
        """Return: (batch_size,) int32 tensor"""
        return torch.tensor(self.seq_lens, dtype=torch.int32, device=self.device)

    def get_page_table_64(self) -> torch.Tensor:
        """Return: (batch_size, num_blocks) int32, page table with page size 64."""
        if self.page_table is not None:
            return self.page_table
        # Create a simple page table for testing
        max_seq_len = max(self.seq_lens)
        num_blocks = (max_seq_len + 63) // 64  # Round up to page size 64
        page_table = torch.zeros(
            (self.batch_size, num_blocks), dtype=torch.int32, device=self.device
        )
        for i in range(self.batch_size):
            # Simple linear mapping: block i maps to page i
            num_blocks_needed = (self.seq_lens[i] + 63) // 64
            page_table[i, :num_blocks_needed] = torch.arange(
                num_blocks_needed, device=self.device
            )
        return page_table

    def get_page_table_1(self) -> torch.Tensor:
        """Return: (batch_size, num_blocks) int32, page table with page size 1."""
        # Create a simple page table for testing with page size 1
        max_seq_len = max(self.seq_lens)
        num_blocks = max_seq_len  # Page size 1 means num_blocks == max_seq_len
        page_table = torch.zeros(
            (self.batch_size, num_blocks), dtype=torch.int32, device=self.device
        )
        for i in range(self.batch_size):
            # Simple linear mapping: block i maps to page i
            num_blocks_needed = self.seq_lens[i]
            page_table[i, :num_blocks_needed] = torch.arange(
                num_blocks_needed, device=self.device
            )
        return page_table

    def get_seqlens_expanded(self) -> torch.Tensor:
        """Return: (sum_extend_seq_len,) int32 tensor"""
        # For extend mode, each new token attends to progressively more tokens
        # For a sequence being extended from position 0 to seq_len, token i attends to i+1 tokens
        result = []
        for seq_len in self.seq_lens:
            result.extend(range(1, seq_len + 1))
        return torch.tensor(result, dtype=torch.int32, device=self.device)

    def get_indexer_kvcache_range(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return: (tokens, ), (tokens, ) int32, k_start and k_end in kv cache for each token.
        For extend mode, token i attends to tokens [0, i].
        """
        ks_list = []
        ke_list = []
        k_offset = 0
        for seq_len in self.seq_lens:
            # For a sequence being extended from position 0 to seq_len
            # Token i attends to [k_offset, k_offset + i + 1)
            ks = torch.full((seq_len,), k_offset, dtype=torch.int32, device=self.device)
            ke = torch.arange(
                k_offset + 1,
                k_offset + seq_len + 1,
                dtype=torch.int32,
                device=self.device,
            )
            ks_list.append(ks)
            ke_list.append(ke)
            k_offset += seq_len
        return torch.cat(ks_list, dim=0), torch.cat(ke_list, dim=0)

    def get_indexer_seq_len_cpu(self) -> torch.Tensor:
        """Return: seq lens for each batch."""
        return torch.tensor(self.seq_lens, dtype=torch.int32, device="cpu")

    def get_indexer_seq_len(self) -> torch.Tensor:
        """Return: seq lens for each batch."""
        return torch.tensor(self.seq_lens, dtype=torch.int32, device=self.device)

    def get_dsa_extend_len_cpu(self) -> List[int]:
        """
        Return: extend seq lens for each batch.
        """
        return list(self.seq_lens)

    def get_token_to_batch_idx(self) -> torch.Tensor:
        """Return: batch idx for each token."""
        result = []
        for batch_idx, seq_len in enumerate(self.seq_lens):
            result.extend([batch_idx] * seq_len)
        return torch.tensor(result, dtype=torch.int32, device=self.device)

    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        ke_offset: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[torch.Tensor] = None,
        topk_indices_offset_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Perform topk selection on the logits.
        For testing, just return the topk indices.
        """
        return torch.topk(logits, k=topk, dim=-1).indices


class MockModelRunner:
    def __init__(self, config=None):
        self.device = "cuda"
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.dtype = self.config["dtype"]
        self.kv_cache_dtype = self.config["kv_cache_dtype"]
        self.is_draft_worker = False
        self.is_hybrid_swa = False

        # Model configuration
        attention_arch = AttentionArch.MLA
        max_context_len = self.config["context_len"]
        max_batch_size = self.config["max_bs"]

        # Create mock hf_config for DSA - instantiate it as an object, not a type
        hf_config = type(
            "HfConfig",
            (),
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "index_topk": self.config["index_topk"],
                "index_head_dim": self.config["index_head_dim"],
                "index_n_heads": self.config["index_n_heads"],
            },
        )()

        self.model_config = type(
            "ModelConfig",
            (),
            {
                "context_len": max_context_len,
                "is_multimodal": False,
                "attention_arch": attention_arch,
                "num_attention_heads": 128,
                "kv_lora_rank": self.config["kv_lora_rank"],
                "qk_rope_head_dim": self.config["qk_rope_head_dim"],
                "qk_nope_head_dim": self.config["qk_nope_head_dim"],
                "hf_config": hf_config,
            },
        )()

        self.sliding_window_size = None
        self.page_size = self.config["page_size"]
        self.max_running_requests = max_batch_size

        # Create req_to_token_pool
        self.req_to_token_pool = type(
            "TokenPool",
            (),
            {
                "size": max_batch_size,
                "req_to_token": torch.zeros(
                    max_batch_size,
                    max_context_len,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "row_width": max_context_len,
            },
        )()

        # Create DSATokenToKVPool
        max_total_num_tokens = max_batch_size * max_context_len
        self.token_to_kv_pool = DSATokenToKVPool(
            size=max_total_num_tokens,
            page_size=self.config["page_size"],
            dtype=self.config["kv_cache_dtype"],
            kv_lora_rank=self.config["kv_lora_rank"],
            qk_rope_head_dim=self.config["qk_rope_head_dim"],
            layer_num=1,
            device=self.device,
            index_head_dim=self.config["index_head_dim"],
            enable_memory_saver=False,
            kv_cache_dim=self.config["kv_lora_rank"] + self.config["qk_rope_head_dim"],
            use_fp4_indexer=self.config.get("use_fp4_indexer", False),
        )

        # Required by backend with DSA-specific attributes
        self.server_args = type(
            "ServerArgs",
            (),
            {
                "kv_cache_dtype": "auto",
                "speculative_eagle_topk": None,
                "speculative_num_draft_tokens": 0,
                "enable_deterministic_inference": False,
                "dsa_prefill_backend": "flashmla_sparse",
                "dsa_decode_backend": "fa3",
                "dsa_topk_backend": "sgl-kernel",
                "dsa_paged_mqa_logits_backend": "auto",
                "disaggregation_mode": "null",
                "enable_two_batch_overlap": False,
            },
        )()
        self.hisparse_coordinator = None
        # A static pool: page tables hold the ids req_to_token holds.
        self.runner_ids = None


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestDSAIndexer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        """Set up global server args for testing."""
        server_args = ServerArgs(model_path="dummy")
        server_args.dsa_prefill_backend = "flashmla_sparse"
        server_args.dsa_decode_backend = "flashmla_sparse"
        set_global_server_args_for_scheduler(server_args)

        # Check GPU capability for FP8
        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability()
            cls.supports_fp8 = compute_capability[0] >= 9  # Hopper or newer

    @classmethod
    def tearDownClass(cls):
        """Clean up after all tests."""
        pass

    def setUp(self):
        # Test parameters
        self.batch_size = 2
        self.seq_len = 128
        self.config = DEFAULT_CONFIG.copy()
        self.device = "cuda"
        self.dtype = torch.bfloat16

    def _init_model_runner(self, config_override=None):
        """Initialize model runner with optional config override."""
        config = self.config.copy()
        if config_override:
            config.update(config_override)
        self.model_runner = MockModelRunner(config)
        self.backend = DeepseekSparseAttnBackend(self.model_runner)

    def _create_indexer(self, **kwargs):
        """Create an Indexer instance with default parameters."""
        params = {
            "hidden_size": self.config["hidden_size"],
            "index_n_heads": self.config["index_n_heads"],
            "index_head_dim": self.config["index_head_dim"],
            "rope_head_dim": self.config["rope_head_dim"],
            "index_topk": self.config["index_topk"],
            "q_lora_rank": self.config["q_lora_rank"],
            "max_position_embeddings": self.config["max_position_embeddings"],
            "rope_theta": self.config["rope_theta"],
            "layer_id": self.config["layer_id"],
            "scale_fmt": "ue8m0",
            "block_size": 128,
            "quant_config": None,  # No quantization for testing
        }
        params.update(kwargs)

        torch.set_default_dtype(self.dtype)
        with torch.device(self.device):
            indexer = Indexer(**params)
        indexer = indexer.to(device=self.device)

        # Convert linear layer weights to bfloat16 (but preserve LayerNorm's float32
        # and weights_proj's float32 - it uses params_dtype=torch.float32 in production)
        # Need to recursively convert LinearBase submodules (like ReplicatedLinear)
        for name, module in indexer.named_modules():
            # Check for LinearBase (parent of ReplicatedLinear) but exclude LayerNorm
            # Also exclude weights_proj which uses float32 params in production
            if isinstance(module, LinearBase) and not isinstance(module, LayerNorm):
                if "weights_proj" not in name:
                    module.to(dtype=self.dtype)

        return indexer

    def _create_forward_batch(
        self, mode, batch_size=None, seq_len=None, extend_len=None
    ):
        """Create a forward batch for testing."""
        batch_size = batch_size or self.batch_size
        seq_len = seq_len or self.seq_len

        if mode == ForwardMode.EXTEND:
            q_len = extend_len or seq_len
            total_len = seq_len

            forward_batch = ForwardBatch(
                batch_size=batch_size,
                input_ids=torch.randint(
                    0, 100, (batch_size, q_len), device=self.device
                ),
                out_cache_loc=torch.arange(
                    batch_size * (total_len - q_len),
                    batch_size * total_len,
                    device=self.device,
                ),
                seq_lens_sum=batch_size * total_len,
                forward_mode=mode,
                req_pool_indices=torch.arange(batch_size, device=self.device),
                seq_lens=torch.tensor([total_len] * batch_size, device=self.device),
                seq_lens_cpu=torch.tensor([total_len] * batch_size, device="cpu"),
                extend_prefix_lens=torch.tensor(
                    [total_len - q_len] * batch_size, device=self.device
                ),
                extend_prefix_lens_cpu=[total_len - q_len] * batch_size,
                extend_seq_lens=torch.tensor([q_len] * batch_size, device=self.device),
                extend_seq_lens_cpu=[q_len] * batch_size,
            )
        else:  # ForwardMode.DECODE
            decode_len = 1
            total_len = seq_len + decode_len

            forward_batch = ForwardBatch(
                batch_size=batch_size,
                input_ids=torch.randint(
                    0, 100, (batch_size, decode_len), device=self.device
                ),
                out_cache_loc=torch.arange(
                    batch_size * seq_len, batch_size * total_len, device=self.device
                ),
                seq_lens_sum=batch_size * total_len,
                forward_mode=mode,
                req_pool_indices=torch.arange(batch_size, device=self.device),
                seq_lens=torch.tensor([total_len] * batch_size, device=self.device),
                seq_lens_cpu=torch.tensor([total_len] * batch_size, device="cpu"),
            )

        # Pool refs + attn_backend are now resolved via the ForwardContext;
        # publish ``self.backend`` for the duration of this fixture call so
        # ``get_attn_backend()`` / ``get_token_to_kv_pool()`` resolve correctly.
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            set_forward_context,
        )

        set_forward_context(ForwardContext(attn_backend=self.backend))

        # Mock write to req_to_token_pool
        page_size = self.model_runner.page_size
        for i in range(batch_size):
            seq_length = total_len
            for j in range(seq_length):
                self.model_runner.req_to_token_pool.req_to_token[i, j] = (
                    i * seq_length + j + page_size
                )

        return forward_batch

    def _verify_topk_output(self, topk_indices, batch_size, q_len, topk):
        """Verify the topk indices output shape and basic properties."""
        self.assertIsNotNone(topk_indices)
        self.assertEqual(topk_indices.device.type, "cuda")

        # Check shape - should be (total_q_len, topk_padded)
        # where topk_padded is aligned to 2048
        self.assertEqual(len(topk_indices.shape), 2)
        self.assertEqual(topk_indices.shape[0], batch_size * q_len)

        # Check that topk is padded to at least topk
        self.assertGreaterEqual(topk_indices.shape[1], topk)

        # Check for padding values (-1)
        has_padding = (topk_indices == -1).any()
        self.assertTrue(
            has_padding or topk_indices.shape[1] == topk,
            "Output should have padding or exact topk size",
        )

    def _make_tie_free_logits(
        self, batch_size: int, max_score_len: int
    ) -> torch.Tensor:
        perm = torch.argsort(
            torch.randn(
                batch_size, max_score_len, dtype=torch.float32, device=self.device
            ),
            dim=-1,
        )
        return torch.gather(
            torch.arange(max_score_len, device=self.device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(batch_size, -1),
            dim=1,
            index=perm,
        )

    def _assert_dsv4_compact_topk_result(
        self,
        scores: torch.Tensor,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        out_page_indices: torch.Tensor,
        out_raw_indices: Optional[torch.Tensor],
        page_size: int,
    ) -> None:
        topk = out_page_indices.shape[1]
        for row in range(scores.shape[0]):
            seq_len = int(seq_lens[row].item())
            expected_count = min(seq_len, topk)
            if seq_len <= topk:
                expected_raw = torch.arange(
                    seq_len, dtype=torch.int32, device=scores.device
                )
            else:
                expected_raw = torch.topk(
                    scores[row, :seq_len], topk, sorted=False
                ).indices.to(torch.int32)
            expected_page_indices = (
                page_table[row, expected_raw.long() // page_size] * page_size
                + expected_raw % page_size
            )

            actual_page_indices = out_page_indices[row]
            actual_page_prefix = actual_page_indices[:expected_count]
            self.assertTrue(
                torch.equal(
                    torch.sort(actual_page_prefix).values,
                    torch.sort(expected_page_indices).values,
                )
            )
            self.assertTrue(torch.all(actual_page_indices[expected_count:] == -1))

            if out_raw_indices is not None:
                actual_raw = out_raw_indices[row]
                actual_raw_prefix = actual_raw[:expected_count]
                self.assertTrue(
                    torch.equal(
                        torch.sort(actual_raw_prefix).values,
                        torch.sort(expected_raw).values,
                    )
                )
                self.assertTrue(torch.all(actual_raw[expected_count:] == -1))
                translated_raw = (
                    page_table[row, actual_raw_prefix.long() // page_size] * page_size
                    + actual_raw_prefix % page_size
                )
                self.assertTrue(torch.equal(actual_page_prefix, translated_raw))

    def test_dsv4_flashinfer_compact_topk_cuda_graph(self):
        num_rows, max_len, page_size = 4, 2048, 64
        score_storage = torch.empty(
            (num_rows, max_len + 16), dtype=torch.float32, device=self.device
        )
        scores = score_storage[:, 1 : max_len + 1]
        self.assertFalse(scores.is_contiguous())

        page_table = 17 + torch.arange(
            num_rows * (max_len // page_size),
            dtype=torch.int32,
            device=self.device,
        ).reshape(num_rows, max_len // page_size)

        for fuse_topk, topk, with_raw_output in product(
            (False, True), (512, 1024), (False, True)
        ):
            with self.subTest(
                fuse_topk=fuse_topk,
                topk=topk,
                with_raw_output=with_raw_output,
            ):
                scores.copy_(
                    torch.arange(max_len, dtype=torch.float32, device=self.device)
                    .unsqueeze(0)
                    .expand(num_rows, -1)
                )
                seq_lens = torch.full(
                    (num_rows,), max_len, dtype=torch.int32, device=self.device
                )
                out_page_indices = torch.empty(
                    (num_rows, topk), dtype=torch.int32, device=self.device
                )
                out_raw_indices = (
                    torch.empty_like(out_page_indices) if with_raw_output else None
                )

                # Capture with every output slot valid so shrinking lengths on
                # replay leaves meaningful stale values in any unwritten suffix.
                with (
                    envs.SGLANG_DSA_FUSE_TOPK.override(fuse_topk),
                    envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.override(True),
                    envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override("small"),
                ):
                    backend = C4IndexerBackendMixin()
                    backend.flashinfer_topk_transform(
                        scores,
                        seq_lens,
                        page_table,
                        out_page_indices,
                        page_size,
                        out_raw_indices,
                    )
                    torch.cuda.synchronize()

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        backend.flashinfer_topk_transform(
                            scores,
                            seq_lens,
                            page_table,
                            out_page_indices,
                            page_size,
                            out_raw_indices,
                        )

                    scores.copy_(
                        torch.arange(
                            max_len, 0, -1, dtype=torch.float32, device=self.device
                        )
                        .unsqueeze(0)
                        .expand(num_rows, -1)
                    )
                    page_table.add_(100)
                    seq_lens.copy_(
                        torch.tensor(
                            [0, topk - 1, topk + 73, max_len],
                            dtype=torch.int32,
                            device=self.device,
                        )
                    )
                    graph.replay()
                    torch.cuda.synchronize()

                self._assert_dsv4_compact_topk_result(
                    scores,
                    seq_lens,
                    page_table,
                    out_page_indices,
                    out_raw_indices,
                    page_size,
                )

    def _run_unfused_topk_backend_validity_test(
        self,
        batch_size: int,
        max_score_len: int,
        topk: int,
        topk_backend: DSATopKBackend,
        with_row_starts: bool,
    ):
        logits = self._make_tie_free_logits(batch_size, max_score_len)

        if with_row_starts:
            row_starts = torch.randint(
                0,
                max_score_len - 1,
                (batch_size,),
                dtype=torch.int32,
                device=self.device,
            )
            max_lengths = max_score_len - row_starts
            random_lengths = torch.randint(
                0,
                max_score_len - 1,
                (batch_size,),
                dtype=torch.int32,
                device=self.device,
            )
            seq_lens_expanded = torch.minimum(max_lengths, random_lengths)
        else:
            row_starts = None
            seq_lens_expanded = torch.randint(
                0,
                max_score_len - 1,
                (batch_size,),
                dtype=torch.int32,
                device=self.device,
            )

        seq_lens_expanded = seq_lens_expanded.to(dtype=torch.int32, device=self.device)
        max_seq_len_k = int(seq_lens_expanded.max().item())
        cu_seqlens_q = torch.arange(
            batch_size + 1, dtype=torch.int32, device=self.device
        )
        dsa_cu_seqlens_k = torch.zeros(
            batch_size + 1, dtype=torch.int32, device=self.device
        )
        dsa_cu_seqlens_k[1:] = torch.cumsum(seq_lens_expanded, dim=0)
        page_table_1 = (
            torch.arange(max_seq_len_k, dtype=torch.int32, device=self.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .contiguous()
        )
        metadata = DSAIndexerMetadata(
            attn_metadata=DSAMetadata(
                page_size=1,
                cache_seqlens_int32=seq_lens_expanded.clone(),
                max_seq_len_q=1,
                max_seq_len_k=max_seq_len_k,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_q.clone(),
                page_table_1=page_table_1,
                real_page_table=page_table_1,
                dsa_cache_seqlens_int32=seq_lens_expanded.clone(),
                dsa_cu_seqlens_q=cu_seqlens_q.clone(),
                dsa_cu_seqlens_k=dsa_cu_seqlens_k,
                dsa_extend_seq_lens_list=seq_lens_expanded.cpu().tolist(),
                dsa_seqlens_expanded=seq_lens_expanded,
            ),
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=topk_backend,
        )

        with envs.SGLANG_DSA_FUSE_TOPK.override(False):
            topk_test = metadata.topk_transform(logits, topk, ks=row_starts)
        self.assertEqual(topk_test.shape, (batch_size, topk))
        self.assertEqual(topk_test.dtype, torch.int32)
        expected_valid = torch.minimum(
            seq_lens_expanded,
            torch.full_like(seq_lens_expanded, topk),
        )
        actual_valid = (topk_test >= 0).sum(dim=-1).to(torch.int32)
        self.assertTrue(torch.equal(actual_valid, expected_valid))

        starts = (
            row_starts.to(torch.int32)
            if row_starts is not None
            else torch.zeros(
                (topk_test.shape[0],), dtype=torch.int32, device=topk_test.device
            )
        )
        for row in range(topk_test.shape[0]):
            test_row = topk_test[row]
            valid_test = test_row[test_row >= 0]
            expected_k = int(expected_valid[row].item())
            self.assertEqual(valid_test.numel(), expected_k)
            if expected_k == 0:
                continue
            start = int(starts[row].item())
            row_len = int(seq_lens_expanded[row].item())
            self.assertTrue(torch.all((valid_test >= 0) & (valid_test < row_len)))
            self.assertEqual(torch.unique(valid_test).numel(), valid_test.numel())

            row_scores = logits[row, start : start + row_len]
            ref_topk = torch.topk(row_scores, expected_k, dim=-1, sorted=False).indices
            self.assertTrue(
                torch.equal(
                    torch.sort(valid_test.to(torch.int32)).values,
                    torch.sort(ref_topk.to(torch.int32)).values,
                )
            )

    def _run_fused_topk_backend_equivalence_test(
        self,
        batch_size: int,
        max_score_len: int,
        topk: int,
        topk_transform_method: TopkTransformMethod,
        with_row_starts: bool,
        query_lens: Optional[List[int]] = None,
    ):
        num_rows = sum(query_lens) if query_lens is not None else batch_size
        if query_lens is None:
            row_to_batch = torch.arange(
                batch_size, dtype=torch.int32, device=self.device
            )
        else:
            row_to_batch = torch.repeat_interleave(
                torch.arange(batch_size, dtype=torch.int32, device=self.device),
                torch.tensor(query_lens, dtype=torch.int32, device=self.device),
                output_size=num_rows,
            )
        # Shifted PAGED rows use global score offsets and request-local page tables.
        # Give each packed row more than topk entries to exercise actual selection.
        if with_row_starts and topk_transform_method == TopkTransformMethod.PAGED:
            max_score_len = max(max_score_len, batch_size * (topk + 1))
        logits = self._make_tie_free_logits(num_rows, max_score_len)

        if with_row_starts:
            if topk_transform_method == TopkTransformMethod.PAGED:
                packed_row_size = max_score_len // batch_size
                self.assertGreaterEqual(packed_row_size, topk)
                cu_seqlens_k = (
                    torch.arange(batch_size + 1, dtype=torch.int32, device=self.device)
                    * packed_row_size
                )
                row_starts = cu_seqlens_k[:-1][row_to_batch]
                seq_lens_expanded = torch.randint(
                    topk + 1,
                    packed_row_size + 1,
                    (num_rows,),
                    dtype=torch.int32,
                    device=self.device,
                )
            else:
                row_starts = torch.randint(
                    0,
                    max_score_len - 1,
                    (num_rows,),
                    dtype=torch.int32,
                    device=self.device,
                )
                max_lengths = max_score_len - row_starts
                random_lengths = torch.randint(
                    1,
                    max_score_len,
                    (num_rows,),
                    dtype=torch.int32,
                    device=self.device,
                )
                seq_lens_expanded = torch.minimum(max_lengths, random_lengths)
        else:
            row_starts = None
            seq_lens_expanded = torch.randint(
                1,
                max_score_len,
                (num_rows,),
                dtype=torch.int32,
                device=self.device,
            )

        topk_indices_offset = (
            torch.arange(num_rows, dtype=torch.int32, device=self.device)
            * max_score_len
        )
        if query_lens is None:
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=self.device
            )
            q_lens = None
            batch_idx_list = None
        else:
            q_lens = torch.tensor(query_lens, dtype=torch.int32, device=self.device)
            cu_seqlens_q = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=self.device
            )
            cu_seqlens_q[1:] = torch.cumsum(q_lens, dim=0)
            batch_idx_list = list(range(batch_size))
        if not (with_row_starts and topk_transform_method == TopkTransformMethod.PAGED):
            cu_seqlens_k = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=self.device
            )
        dsa_cu_seqlens_k = torch.zeros(
            num_rows + 1, dtype=torch.int32, device=self.device
        )
        dsa_cu_seqlens_k[1:] = torch.cumsum(seq_lens_expanded, dim=0)

        page_table_1 = (
            (
                torch.arange(max_score_len, dtype=torch.int32, device=self.device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
            + (
                torch.arange(
                    batch_size, dtype=torch.int32, device=self.device
                ).unsqueeze(1)
                * max_score_len
            )
        ).contiguous()

        # The fused v2 PAGED dispatch requires the per-forward plan to be
        # preprocessed alongside the metadata (it asserts rather than silently
        # recomputing it) -- mirror what init_forward_metadata /
        # _build_forward_metadata_cuda_graph do.
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        attn_metadata = DSAMetadata(
            page_size=1,
            cache_seqlens_int32=seq_lens_expanded.clone(),
            max_seq_len_q=1,
            max_seq_len_k=max_score_len,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            page_table_1=page_table_1,
            real_page_table=page_table_1,
            dsa_cache_seqlens_int32=seq_lens_expanded.clone(),
            dsa_cu_seqlens_q=cu_seqlens_q.clone(),
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            dsa_extend_seq_lens_list=seq_lens_expanded.cpu().tolist(),
            dsa_seqlens_expanded=seq_lens_expanded,
            topk_v2_plan=plan_topk_v2(seq_lens_expanded),
            topk_indices_offset=(
                topk_indices_offset
                if topk_transform_method == TopkTransformMethod.RAGGED
                else None
            ),
        )

        # The SGL backend gets the metadata the DSA backend builds: a token -> request
        # map, and one page-table row per score row for decode-shaped (verify) rows.
        sgl_attn_metadata = dataclasses.replace(
            attn_metadata,
            token_to_batch_idx=row_to_batch,
            real_page_table=(
                page_table_1[row_to_batch]
                if row_starts is None and query_lens is not None
                else page_table_1
            ),
        )
        metadata_sgl = DSAIndexerMetadata(
            attn_metadata=sgl_attn_metadata,
            topk_transform_method=topk_transform_method,
            topk_backend=DSATopKBackend.SGL_KERNEL,
        )
        metadata_flashinfer = DSAIndexerMetadata(
            attn_metadata=attn_metadata,
            topk_transform_method=topk_transform_method,
            topk_backend=DSATopKBackend.FLASHINFER,
        )

        import flashinfer

        repeat_interleave = torch.repeat_interleave
        top_k_page_table_transform = flashinfer.top_k_page_table_transform
        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            patch(
                "sglang.srt.layers.attention.dsa_backend.torch.repeat_interleave",
                wraps=repeat_interleave,
            ) as mock_repeat_interleave,
            patch.object(
                flashinfer,
                "top_k_page_table_transform",
                wraps=top_k_page_table_transform,
            ) as mock_top_k_page_table_transform,
        ):
            out_sgl = metadata_sgl.topk_transform(
                logits, topk, ks=row_starts, cu_seqlens_q=q_lens
            )
            out_flashinfer = metadata_flashinfer.topk_transform(
                logits,
                topk,
                ks=row_starts,
                cu_seqlens_q=q_lens,
                batch_idx_list=batch_idx_list,
            )

        if topk_transform_method == TopkTransformMethod.PAGED:
            mock_top_k_page_table_transform.assert_called_once()
            call_kwargs = mock_top_k_page_table_transform.call_args.kwargs
            if row_starts is None:
                self.assertIsNone(call_kwargs["row_starts"])
                self.assertIsNone(call_kwargs["page_table_row_starts"])
            else:
                self.assertTrue(torch.equal(call_kwargs["row_starts"], row_starts))
                self.assertIsNotNone(call_kwargs["row_to_batch"])
                expected_page_table_row_starts = (
                    row_starts - cu_seqlens_k[:-1][call_kwargs["row_to_batch"]]
                )
                self.assertTrue(
                    torch.equal(
                        call_kwargs["page_table_row_starts"],
                        expected_page_table_row_starts,
                    )
                )

        if query_lens is not None:
            self.assertTrue(mock_repeat_interleave.call_args_list)
            self.assertTrue(
                all(
                    call.kwargs.get("output_size") == num_rows
                    for call in mock_repeat_interleave.call_args_list
                )
            )

        self.assertEqual(out_sgl.shape, out_flashinfer.shape)
        self.assertEqual(out_sgl.dtype, out_flashinfer.dtype)
        self.assertEqual(out_sgl.dtype, torch.int32)

        self.assertTrue(
            torch.equal(
                torch.sort(out_sgl, dim=-1).values,
                torch.sort(out_flashinfer, dim=-1).values,
            )
        )

    @patch("sglang.srt.layers.attention.dsa.dsa_indexer.resolve_num_sms")
    def test_indexer_basic_creation(self, mock_resolve_num_sms):
        """Test basic indexer creation and initialization."""
        mock_resolve_num_sms.return_value = 132

        indexer = self._create_indexer()

        self.assertEqual(indexer.hidden_size, self.config["hidden_size"])
        self.assertEqual(indexer.n_heads, self.config["index_n_heads"])
        self.assertEqual(indexer.head_dim, self.config["index_head_dim"])
        self.assertEqual(indexer.rope_head_dim, self.config["rope_head_dim"])
        self.assertEqual(indexer.index_topk, self.config["index_topk"])
        self.assertEqual(indexer.layer_id, self.config["layer_id"])

    @patch("sglang.srt.layers.attention.dsa.dsa_indexer.resolve_num_sms")
    @patch(
        "sglang.srt.layers.attention.dsa.dsa_indexer.resolve_fp8_paged_mqa_logits_fn"
    )
    @patch("sglang.srt.layers.attention.dsa.dsa_indexer.resolve_fp8_mqa_logits_fn")
    @patch(
        "sglang.srt.layers.attention.dsa.dsa_indexer.resolve_paged_mqa_logits_metadata_fn"
    )
    @patch("sglang.kernels.ops.quantization.act_quant_triton.act_quant")
    def test_forward_extend_mode(
        self,
        mock_act_quant,
        mock_resolve_metadata,
        mock_resolve_mqa_logits,
        mock_resolve_paged_mqa_logits,
        mock_resolve_num_sms,
    ):
        """Test indexer forward pass in extend mode."""
        if not self.supports_fp8:
            self.skipTest("FP8 requires Hopper GPU or newer")

        # Setup mocks
        mock_resolve_num_sms.return_value = 132
        mock_resolve_metadata.return_value = MagicMock(return_value=MagicMock())

        def mock_quant(x, *args, **kwargs):
            # Return FP8 tensor and scale
            return x.to(torch.float8_e4m3fn), torch.ones(
                x.shape[0], dtype=torch.float32, device=x.device
            )

        mock_act_quant.side_effect = mock_quant

        # Mock deep_gemm.fp8_mqa_logits to return logits (ragged path)
        def mock_mqa_logits(q, kv, weights, ks, ke, *args, **kwargs):
            # q shape: (sum_extend_seq_len, ...), return logits for each query token
            num_queries = q.shape[0]
            # kv is a tuple (k_fp8, k_scale), get total number of keys from k_fp8
            k_fp8, k_scale = kv
            max_kv_len = k_fp8.shape[0]  # Total keys across all batches (k_offset)
            return torch.randn(
                num_queries, max_kv_len, dtype=torch.float32, device="cuda"
            )

        mock_resolve_mqa_logits.return_value = mock_mqa_logits

        # Also mock the paged version for completeness
        def mock_paged_mqa_logits(q, kv, weights, *args, **kwargs):
            batch_size = q.shape[0]
            seq_len = 128
            return torch.randn(batch_size, seq_len, dtype=torch.float32, device="cuda")

        mock_resolve_paged_mqa_logits.return_value = mock_paged_mqa_logits

        self._init_model_runner()

        indexer = self._create_indexer()
        forward_batch = self._create_forward_batch(ForwardMode.EXTEND)

        # Create input tensors
        total_tokens = self.batch_size * self.seq_len
        hidden_states = torch.randn(
            total_tokens,
            self.config["hidden_size"],
            dtype=self.dtype,
            device=self.device,
        )
        q_lora = torch.randn(
            total_tokens,
            self.config["q_lora_rank"],
            dtype=self.dtype,
            device=self.device,
        )
        positions = torch.arange(total_tokens, device=self.device)

        # Run forward pass
        with patch.object(
            self.backend,
            "get_indexer_metadata",
            return_value=MockIndexerMetadata(
                self.batch_size, [self.seq_len] * self.batch_size
            ),
        ):
            topk_indices = indexer(
                x=hidden_states,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=self.config["layer_id"],
            )

        # Verify output
        self._verify_topk_output(
            topk_indices, self.batch_size, self.seq_len, self.config["index_topk"]
        )

    @patch("sglang.srt.layers.attention.dsa.dsa_indexer.resolve_num_sms")
    @patch(
        "sglang.srt.layers.attention.dsa.dsa_indexer.resolve_fp8_paged_mqa_logits_fn"
    )
    @patch(
        "sglang.srt.layers.attention.dsa.dsa_indexer.resolve_paged_mqa_logits_metadata_fn"
    )
    @patch("sglang.kernels.ops.quantization.act_quant_triton.act_quant")
    def test_forward_decode_mode(
        self,
        mock_act_quant,
        mock_resolve_metadata,
        mock_resolve_paged_mqa_logits,
        mock_resolve_num_sms,
    ):
        """Test indexer forward pass in decode mode."""
        if not self.supports_fp8:
            self.skipTest("FP8 requires Hopper GPU or newer")

        # Setup mocks
        mock_resolve_num_sms.return_value = 132
        mock_resolve_metadata.return_value = MagicMock(return_value=MagicMock())

        def mock_quant(x, *args, **kwargs):
            return x.to(torch.float8_e4m3fn), torch.ones(
                x.shape[0], dtype=torch.float32, device=x.device
            )

        mock_act_quant.side_effect = mock_quant

        def mock_paged_mqa_logits(q, kv, weights, *args, **kwargs):
            # In decode mode: q is (batch_size, 1) or (batch_size,)
            # Return logits with shape (batch_size, seq_len) for scoring against cached keys
            batch_size = q.shape[0] if len(q.shape) > 1 else q.shape[0]
            seq_len = 128  # Context length from self.seq_len
            logits = torch.randn(
                batch_size, seq_len, dtype=torch.float32, device="cuda"
            )
            return logits

        mock_resolve_paged_mqa_logits.return_value = mock_paged_mqa_logits

        self._init_model_runner()

        indexer = self._create_indexer()
        forward_batch = self._create_forward_batch(ForwardMode.DECODE)

        # Create input tensors for decode (batch_size tokens only)
        hidden_states = torch.randn(
            self.batch_size,
            self.config["hidden_size"],
            dtype=self.dtype,
            device=self.device,
        )
        q_lora = torch.randn(
            self.batch_size,
            self.config["q_lora_rank"],
            dtype=self.dtype,
            device=self.device,
        )
        positions = torch.arange(self.batch_size, device=self.device)

        # Run forward pass
        with patch.object(
            self.backend,
            "get_indexer_metadata",
            return_value=MockIndexerMetadata(
                self.batch_size, [self.seq_len + 1] * self.batch_size
            ),
        ):
            topk_indices = indexer(
                x=hidden_states,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=self.config["layer_id"],
            )

        # Verify output - decode mode has q_len=1
        self._verify_topk_output(
            topk_indices, self.batch_size, 1, self.config["index_topk"]
        )

    def test_fp8_mqa_logits_torch_matches_reference(self):
        """Test pure-torch prefill MQA logits fallback against a direct reference."""
        if not self.supports_fp8:
            self.skipTest("FP8 requires Hopper GPU or newer")

        num_q, num_kv, num_heads, head_dim = 7, 11, 3, 16
        q_fp8 = torch.randn(
            num_q, num_heads, head_dim, dtype=torch.bfloat16, device=self.device
        ).to(torch.float8_e4m3fn)
        k_fp8 = torch.randn(
            num_kv, head_dim, dtype=torch.bfloat16, device=self.device
        ).to(torch.float8_e4m3fn)
        k_scale = torch.rand(num_kv, dtype=torch.float32, device=self.device) + 0.5
        weights = torch.rand(num_q, num_heads, dtype=torch.float32, device=self.device)
        ks = torch.tensor([0, 1, 2, 0, 4, 3, 5], dtype=torch.int32, device=self.device)
        ke = torch.tensor(
            [num_kv, 9, 7, 5, num_kv, 8, 10], dtype=torch.int32, device=self.device
        )

        actual = _fp8_mqa_logits_torch(q_fp8, (k_fp8, k_scale), weights, ks, ke)

        q = q_fp8.to(torch.bfloat16)
        k_t = k_fp8.to(torch.bfloat16).t()
        expected = torch.zeros(num_q, num_kv, dtype=torch.float32, device=self.device)
        for h in range(num_heads):
            expected.addcmul_(
                torch.relu(torch.mm(q[:, h], k_t)).float(), weights[:, h : h + 1]
            )
        expected *= k_scale.reshape(1, num_kv).float()
        positions = torch.arange(num_kv, device=self.device).unsqueeze(0)
        expected.masked_fill_(
            ~((positions >= ks.unsqueeze(1)) & (positions < ke.unsqueeze(1))), 0.0
        )

        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

        # topk_v2 needs a row stride that is a multiple of 4.
        self.assertEqual(actual.stride(1), 1)
        self.assertEqual(actual.stride(0) % 4, 0)

    def test_fp8_paged_mqa_logits_torch_matches_reference(self):
        """Test paged pure-torch MQA logits fallback against a direct reference."""
        if not self.supports_fp8:
            self.skipTest("FP8 requires Hopper GPU or newer")

        batch_size, num_heads, head_dim = 3, 2, 128
        block_size, num_blocks, max_pages = 64, 5, 3
        max_seq_len = 160
        q_fp8 = torch.randn(
            batch_size,
            1,
            num_heads,
            head_dim,
            dtype=torch.bfloat16,
            device=self.device,
        ).to(torch.float8_e4m3fn)
        kv_values_fp8 = torch.randn(
            num_blocks, block_size, head_dim, dtype=torch.bfloat16, device=self.device
        ).to(torch.float8_e4m3fn)
        kv_scales = (
            torch.rand(num_blocks, block_size, dtype=torch.float32, device=self.device)
            + 0.5
        )
        # Page-blocked layout (as written by SetKAndS and read by DeepGEMM): each
        # page holds all block_size * head_dim value bytes, then all block_size * 4
        # scale bytes -- not per-token [value, scale] pairs.
        kv_pages = torch.zeros(
            num_blocks,
            block_size * (head_dim + 4),
            dtype=torch.uint8,
            device=self.device,
        )
        kv_pages[:, : block_size * head_dim] = kv_values_fp8.view(torch.uint8).reshape(
            num_blocks, block_size * head_dim
        )
        kv_pages[:, block_size * head_dim :] = (
            kv_scales.contiguous().view(torch.uint8).reshape(num_blocks, block_size * 4)
        )
        kv_cache_fp8 = kv_pages.view(num_blocks, block_size, 1, head_dim + 4)

        weights = torch.rand(
            batch_size, num_heads, dtype=torch.float32, device=self.device
        )
        context_lens = torch.tensor(
            [70, 129, 150], dtype=torch.int32, device=self.device
        )
        block_table = torch.tensor(
            [[0, 1, 2], [2, 3, 4], [4, 1, 0]], dtype=torch.int32, device=self.device
        )

        actual = _fp8_paged_mqa_logits_torch(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_table,
            None,
            max_seq_len,
            clean_logits=False,
        )

        q = q_fp8[:, 0].to(torch.bfloat16)
        expected = torch.zeros(
            batch_size, max_seq_len, dtype=torch.float32, device=self.device
        )
        kv_values = kv_values_fp8.to(torch.bfloat16)
        for b in range(batch_size):
            pages = block_table[b]
            k = kv_values[pages].reshape(max_pages * block_size, head_dim)
            scale = kv_scales[pages].reshape(max_pages * block_size)
            scores = torch.zeros(
                max_pages * block_size, dtype=torch.float32, device=self.device
            )
            for h in range(num_heads):
                scores += torch.relu(torch.mv(k, q[b, h])).float() * weights[b, h]
            scores *= scale
            scores[int(context_lens[b].item()) :] = 0.0
            expected[b, :max_seq_len] = scores[:max_seq_len]

        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

    def test_rotate_activation(self):
        """Test the Hadamard transform (rotate_activation) function."""
        # Test with power-of-2 hidden size
        hidden_size = 128
        x = torch.randn(16, hidden_size, dtype=torch.bfloat16, device=self.device)

        try:
            output = rotate_activation(x)
            self.assertEqual(output.shape, x.shape)
            self.assertEqual(output.dtype, torch.bfloat16)
        except Exception:
            self.skipTest("hadamard JIT kernel not available")

    def test_indexer_metadata_interface(self):
        """Test the BaseIndexerMetadata interface implementation."""
        batch_size = 4
        seq_lens = [64, 128, 96, 112]

        metadata = MockIndexerMetadata(batch_size, seq_lens)

        # Test get_seqlens_int32
        seqlens = metadata.get_seqlens_int32()
        self.assertEqual(seqlens.shape, (batch_size,))
        self.assertEqual(seqlens.dtype, torch.int32)
        self.assertTrue(torch.all(seqlens == torch.tensor(seq_lens, device="cuda")))

        # Test get_page_table_64
        page_table = metadata.get_page_table_64()
        self.assertEqual(len(page_table.shape), 2)
        self.assertEqual(page_table.shape[0], batch_size)
        self.assertEqual(page_table.dtype, torch.int32)

        # Test topk_transform
        logits = torch.randn(batch_size, 128, device="cuda")
        topk = 64
        topk_indices = metadata.topk_transform(logits, topk)
        self.assertEqual(topk_indices.shape, (batch_size, topk))

    def test_topk_unfused_backends_valid_selection(self):
        batch_size = 8
        max_score_len = 16 * 1024
        topk = 2048
        for topk_backend in [
            DSATopKBackend.SGL_KERNEL,
            DSATopKBackend.TORCH,
            DSATopKBackend.FLASHINFER,
        ]:
            tie_break_values = (
                [None, "small", "large"]
                if topk_backend == DSATopKBackend.FLASHINFER
                else [None]
            )
            for tie_break in tie_break_values:
                for with_row_starts in [False, True]:
                    with self.subTest(
                        topk_backend=topk_backend.value,
                        tie_break=tie_break,
                        with_row_starts=with_row_starts,
                    ):
                        with envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override(
                            tie_break
                        ):
                            self._run_unfused_topk_backend_validity_test(
                                batch_size,
                                max_score_len,
                                topk,
                                topk_backend=topk_backend,
                                with_row_starts=with_row_starts,
                            )

    def test_topk_fused_backends_equivalence(self):
        batch_size = 8
        max_score_len = 16 * 1024
        topk = 2048
        for tie_break in [None, "small", "large"]:
            for topk_transform_method in [
                TopkTransformMethod.PAGED,
                TopkTransformMethod.RAGGED,
            ]:
                for with_row_starts in [False, True]:
                    with self.subTest(
                        tie_break=tie_break,
                        topk_transform_method=topk_transform_method.name,
                        with_row_starts=with_row_starts,
                    ):
                        with envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override(
                            tie_break
                        ):
                            self._run_fused_topk_backend_equivalence_test(
                                batch_size=batch_size,
                                max_score_len=max_score_len,
                                topk=topk,
                                topk_transform_method=topk_transform_method,
                                with_row_starts=with_row_starts,
                            )
            with self.subTest(
                tie_break=tie_break,
                topk_transform_method=TopkTransformMethod.PAGED.name,
                with_row_starts=False,
                query_lens="multi",
            ):
                with envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override(tie_break):
                    self._run_fused_topk_backend_equivalence_test(
                        batch_size=batch_size,
                        max_score_len=max_score_len,
                        topk=topk,
                        topk_transform_method=TopkTransformMethod.PAGED,
                        with_row_starts=False,
                        query_lens=[1, 2, 3, 1, 2, 1, 3, 2],
                    )
            with self.subTest(
                tie_break=tie_break,
                topk_transform_method=TopkTransformMethod.PAGED.name,
                with_row_starts=True,
                query_lens="multi",
            ):
                with envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override(tie_break):
                    self._run_fused_topk_backend_equivalence_test(
                        batch_size=batch_size,
                        max_score_len=max_score_len,
                        topk=topk,
                        topk_transform_method=TopkTransformMethod.PAGED,
                        with_row_starts=True,
                        query_lens=[1, 2, 3, 1, 2, 1, 3, 2],
                    )

    def _assert_paged_topk_exact(
        self,
        out: torch.Tensor,
        scores: torch.Tensor,
        row_starts: torch.Tensor,
        lengths: torch.Tensor,
        row_to_req: torch.Tensor,
        page_table_1: torch.Tensor,
        topk: int,
    ):
        for row in range(out.shape[0]):
            start, length = int(row_starts[row]), int(lengths[row])
            num_valid = min(topk, length)
            self.assertTrue(torch.all(out[row, num_valid:] == -1))
            # Each request's slot table is injective, so sorting it inverts it;
            # a slot outside the row's window has no preimage there.
            req_slots = page_table_1[int(row_to_req[row]), :length].to(torch.int64)
            sorted_slots, slot_positions = torch.sort(req_slots)
            slots = out[row, :num_valid].to(torch.int64)
            idx = torch.searchsorted(sorted_slots, slots).clamp(max=length - 1)
            self.assertTrue(torch.equal(sorted_slots[idx], slots))
            positions = slot_positions[idx]
            self.assertEqual(torch.unique(positions).numel(), num_valid)
            window = scores[row, start : start + length]
            self.assertTrue(
                torch.equal(
                    torch.sort(window[positions]).values,
                    torch.sort(torch.topk(window, num_valid).values).values,
                )
            )

    def test_packed_paged_extend_dispatch(self):
        """PAGED extend top-k with row starts runs the packed v2 kernel, exactly.

        That holds for a whole-forward call and for the indexer's row chunks,
        on a prefill-CP rank's token shard too; the legacy kernel never runs.
        """
        import sgl_kernel

        topk, page_size = 2048, 64
        # (key-axis base, keys, row windows) per request; base 3203 is unaligned and
        # the windows reach the trivial, Register2, Register4 and Streaming paths.
        requests = [
            (0, 3203, [1500, 3203]),
            (3203, 40960, [1500, 6000, 12000, 40960]),
        ]
        num_cols = sum(keys for _, keys, _ in requests)
        # DeepGEMM pads the logits row stride to 256 columns.
        row_stride = -(-num_cols // 256) * 256
        i32 = dict(dtype=torch.int32, device=self.device)
        row_starts = torch.tensor([b for b, _, ws in requests for _ in ws], **i32)
        lengths = torch.tensor([w for _, _, ws in requests for w in ws], **i32)
        token_to_batch_idx = torch.tensor(
            [q for q, (_, _, ws) in enumerate(requests) for _ in ws], **i32
        )
        keys = torch.tensor([n for _, n, _ in requests], **i32)
        num_rows = lengths.shape[0]

        # Requests own disjoint pages of a permuted pool, so a wrong page size
        # or page-table row maps a selection outside its request's slots.
        num_pages = [-(-n // page_size) for _, n, _ in requests]
        pool = torch.randperm(2 * sum(num_pages), device=self.device).to(torch.int32)
        real_page_table = torch.full((len(requests), max(num_pages)), -1, **i32)
        page_table_1 = torch.full((len(requests), int(keys.max())), -1, **i32)
        used = 0
        for q, (_, n, _) in enumerate(requests):
            real_page_table[q, : num_pages[q]] = pool[used : used + num_pages[q]]
            used += num_pages[q]
            pos = torch.arange(n, **i32)
            page_table_1[q, :n] = (
                real_page_table[q, pos // page_size] * page_size + pos % page_size
            )

        def cumsum(x):
            return torch.nn.functional.pad(
                torch.cumsum(x, 0, dtype=torch.int32), (1, 0)
            )

        def make_metadata(rows, prefill_cp_sharded=False):
            row_lengths = lengths[rows]
            row_batch = token_to_batch_idx[rows]
            q_lens = torch.bincount(row_batch, minlength=len(requests)).to(torch.int32)
            clipped = torch.clamp(row_lengths, max=topk)
            return DSAIndexerMetadata(
                attn_metadata=DSAMetadata(
                    page_size=page_size,
                    cache_seqlens_int32=keys,
                    max_seq_len_q=int(q_lens.max()),
                    max_seq_len_k=int(keys.max()),
                    cu_seqlens_q=cumsum(q_lens),
                    cu_seqlens_k=cumsum(keys),
                    page_table_1=page_table_1,
                    real_page_table=real_page_table,
                    dsa_cache_seqlens_int32=clipped,
                    dsa_cu_seqlens_q=torch.arange(row_lengths.shape[0] + 1, **i32),
                    dsa_cu_seqlens_k=cumsum(clipped),
                    dsa_extend_seq_lens_list=q_lens.tolist(),
                    dsa_seqlens_expanded=row_lengths,
                    token_to_batch_idx=row_batch,
                    prefill_cp_sharded=prefill_cp_sharded,
                ),
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.SGL_KERNEL,
            )

        def chunk_kwargs(rows):
            return dict(
                cu_seqlens_q=torch.ones(lengths[rows].shape[0], **i32),
                ke_offset=lengths[rows],
                batch_idx_list=token_to_batch_idx[rows],
            )

        whole = make_metadata(slice(None))
        # Interleaved prefill CP, rank 1 of 2: every second token of the batch.
        # Both requests keep tokens here, so their indices and key bases hold.
        cp_rows = torch.arange(1, num_rows, 2, device=self.device)
        cp_shard = make_metadata(cp_rows, prefill_cp_sharded=True)
        chunk = slice(1, 5)  # crosses the request boundary
        cp_chunk = cp_rows[:2]  # crosses it on the CP rank
        # (call, metadata, rows of the unsharded batch, kwargs, (packed, legacy) calls)
        cases = [
            ("whole forward", whole, slice(None), {}, (1, 0)),
            ("indexer row chunk", whole, chunk, chunk_kwargs(chunk), (1, 0)),
            ("prefill-CP whole forward", cp_shard, cp_rows, {}, (1, 0)),
            (
                "prefill-CP row chunk",
                cp_shard,
                cp_chunk,
                chunk_kwargs(cp_chunk),
                (1, 0),
            ),
        ]
        scores = self._make_tie_free_logits(num_rows, row_stride)
        for name, metadata, rows, kwargs, want_calls in cases:
            with self.subTest(call=name):
                # Row-gather first, then cut the columns: the logits keep
                # DeepGEMM's padded row stride, as the packed path requires.
                with (
                    envs.SGLANG_DSA_FUSE_TOPK.override(True),
                    envs.SGLANG_OPT_USE_TOPK_V2.override(True),
                    patch(
                        "sglang.srt.layers.attention.dsa.dsa_topk_backend."
                        "_topk_transform_v2_packed",
                        wraps=_topk_transform_v2_packed,
                    ) as packed,
                    patch(
                        "sgl_kernel.fast_topk_transform_fused",
                        wraps=sgl_kernel.fast_topk_transform_fused,
                    ) as legacy,
                ):
                    out = metadata.topk_transform(
                        scores[rows].clone()[:, :num_cols],
                        topk,
                        ks=row_starts[rows],
                        **kwargs,
                    )
                self.assertEqual(
                    (packed.call_count, legacy.call_count),
                    want_calls,
                    "(packed, legacy) calls",
                )
                self._assert_paged_topk_exact(
                    out,
                    scores[rows],
                    row_starts[rows],
                    lengths[rows],
                    token_to_batch_idx[rows],
                    page_table_1,
                    topk,
                )

    def test_topk_v2_respects_topk_backend(self):
        seq_lens = torch.tensor([2048, 4096], dtype=torch.int32, device=self.device)
        expected_plan = torch.empty(3, dtype=torch.int32, device=self.device)

        for topk_backend, should_use_topk_v2, should_drop_wide in [
            (DSATopKBackend.SGL_KERNEL, True, True),
            (DSATopKBackend.FLASHINFER, False, True),
            (DSATopKBackend.TORCH, False, False),
        ]:
            with self.subTest(topk_backend=topk_backend.value):
                backend = object.__new__(DeepseekSparseAttnBackend)
                backend.device = self.device
                backend.physical_page_size = 64
                backend.real_page_span = 64
                backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
                backend.dsa_shards_index_k = False
                backend.hisparse_coordinator = None
                backend.speculative_num_draft_tokens = 0
                backend.use_fused_topk = True
                backend.dsa_topk_backend = topk_backend
                backend.dsa_index_topk = 2048
                backend.dsa_index_kpool = 1
                backend.dsa_decode_impl = "fa3"
                backend._flashmla_kv_pad_q_in_place = False
                backend._trtllm_fused_q = False
                backend._memory_saver_adapter = TorchMemorySaverAdapter.create(
                    enable=False
                )
                backend.req_to_token = torch.empty(
                    2, 4096, dtype=torch.int32, device=self.device
                )
                backend.max_kv_len = 4096

                with (
                    envs.SGLANG_OPT_USE_TOPK_V2.override(True),
                    patch(
                        "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
                        return_value=expected_plan,
                    ) as mock_plan_topk_v2,
                ):
                    self.assertEqual(
                        topk_backend.should_use_topk_v2(), should_use_topk_v2
                    )
                    actual_plan = backend._build_topk_v2_plan(seq_lens)
                    backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)

                if should_use_topk_v2:
                    self.assertIs(actual_plan, expected_plan)
                    mock_plan_topk_v2.assert_called_once_with(seq_lens)
                else:
                    self.assertIsNone(actual_plan)
                    mock_plan_topk_v2.assert_not_called()
                self.assertEqual(
                    backend.dsa_drop_wide_page_table,
                    should_drop_wide,
                )
                self.assertEqual(
                    backend.decode_cuda_graph_metadata["page_table"] is None,
                    should_drop_wide,
                )

    def test_flashinfer_compact_paged_and_compressed_row_starts(self):
        """Fused FlashInfer PAGED uses compact real_page_table, handles compressed
        zero-based row_starts (e.g. Blackwell MX logits), and guards DP-attn shapes."""
        import flashinfer

        page_size = 64
        topk = 2048
        batch_size = 3
        req_lens = [3200, 4096, 2500]
        max_len = 4096
        num_pages = max_len // page_size

        # Non-trivial injective physical page mapping per request.
        real_page_table = torch.empty(
            (batch_size, num_pages), dtype=torch.int32, device=self.device
        )
        for b in range(batch_size):
            perm = torch.randperm(num_pages, device=self.device, dtype=torch.int32)
            real_page_table[b] = b * num_pages + perm + 10
        page_table_1 = real_page_table.repeat_interleave(
            page_size, dim=1
        ) * page_size + torch.arange(
            page_size, dtype=torch.int32, device=self.device
        ).repeat(num_pages)

        # 1) Decode with page_table_1=None, strided logits (zero-copy), tie-break,
        # deterministic=True, and CUDA graph capture/replay.
        cu_seqlens_q_dec = torch.arange(
            batch_size + 1, dtype=torch.int32, device=self.device
        )
        cu_seqlens_k = torch.tensor(
            [0, 3200, 7296, 9796], dtype=torch.int32, device=self.device
        )
        seqlens_dec = torch.tensor(req_lens, dtype=torch.int32, device=self.device)
        decode_attn_meta = DSAMetadata(
            page_size=page_size,
            cache_seqlens_int32=seqlens_dec,
            max_seq_len_q=1,
            max_seq_len_k=max_len,
            cu_seqlens_q=cu_seqlens_q_dec,
            cu_seqlens_k=cu_seqlens_k,
            page_table_1=None,
            real_page_table=real_page_table,
            dsa_cache_seqlens_int32=seqlens_dec.clamp(max=topk),
            dsa_cu_seqlens_q=cu_seqlens_q_dec,
            dsa_cu_seqlens_k=torch.zeros(
                batch_size + 1, dtype=torch.int32, device=self.device
            ),
            dsa_extend_seq_lens_list=[1] * batch_size,
            dsa_seqlens_expanded=seqlens_dec,
        )
        decode_meta = DSAIndexerMetadata(
            attn_metadata=decode_attn_meta,
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=DSATopKBackend.FLASHINFER,
        )

        for dtype in (torch.float32, torch.bfloat16):
            # Padded row stride mimics DeepGEMM's aligned score buffer.
            backing = torch.full(
                (batch_size, max_len + 128), -5.0, dtype=dtype, device=self.device
            )
            # 1024 high scores + 2048 tied boundary scores to verify small vs large tie-break.
            backing[:, :1024] = 10.0
            backing[:, 1024:3072] = 1.0
            backing[2, :2500] = 1.0
            strided_logits = backing[:, :max_len]
            self.assertFalse(strided_logits.is_contiguous())

            outputs = {}
            orig_transform = flashinfer.top_k_page_table_transform
            for tie_break in ("small", "large"):
                with (
                    envs.SGLANG_DSA_FUSE_TOPK.override(True),
                    envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.override(True),
                    envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override(tie_break),
                    patch.object(
                        flashinfer,
                        "top_k_page_table_transform",
                        wraps=orig_transform,
                    ) as mock_fi,
                ):
                    out = decode_meta.topk_transform(strided_logits, topk)
                    out_repeat = decode_meta.topk_transform(strided_logits, topk)
                self.assertEqual(mock_fi.call_count, 2)
                first_call = mock_fi.call_args_list[0]
                self.assertEqual(
                    first_call.args[0].data_ptr(), strided_logits.data_ptr()
                )
                self.assertEqual(first_call.kwargs["page_size"], page_size)
                # Deterministic mode must return identical ordering across calls.
                self.assertTrue(torch.equal(out, out_repeat))
                outputs[tie_break] = out

            # Row 0 & 1: 1024 scores at 10.0 ([0..1023]) + 1024 tied at 1.0 from [1024..3071].
            for row in (0, 1):
                expected_small = torch.cat(
                    [page_table_1[row, :1024], page_table_1[row, 1024:2048]]
                )
                expected_large = torch.cat(
                    [page_table_1[row, :1024], page_table_1[row, 2048:3072]]
                )
                self.assertTrue(
                    torch.equal(
                        torch.sort(outputs["small"][row]).values,
                        torch.sort(expected_small).values,
                    )
                )
                self.assertTrue(
                    torch.equal(
                        torch.sort(outputs["large"][row]).values,
                        torch.sort(expected_large).values,
                    )
                )

        # CUDA graph capture and replay with compact page_size=64 and page_table_1=None.
        graph_scores = torch.randn(
            (batch_size, max_len), dtype=torch.float32, device=self.device
        )
        graph_lens = seqlens_dec.clone()
        graph_meta = DSAIndexerMetadata(
            attn_metadata=dataclasses.replace(
                decode_attn_meta, dsa_seqlens_expanded=graph_lens
            ),
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=DSATopKBackend.FLASHINFER,
        )
        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.override(True),
            envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override("small"),
        ):
            _ = graph_meta.topk_transform(graph_scores, topk)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                graph_out = graph_meta.topk_transform(graph_scores, topk)
            graph_scores.copy_(
                torch.randn(
                    (batch_size, max_len), dtype=torch.float32, device=self.device
                )
            )
            graph_lens.copy_(
                torch.tensor([1500, 3500, 2200], dtype=torch.int32, device=self.device)
            )
            g.replay()
            torch.cuda.synchronize()
            eager_ref = graph_meta.topk_transform(graph_scores, topk)
            self.assertTrue(torch.equal(graph_out, eager_ref))

        # 2) Multi-request PAGED extend with compressed zero-based row_starts
        # (Blackwell MX indexer logits: row_starts == 0 while cu_seqlens_k[b] > 0),
        # both whole-forward and chunked.
        q_lens_ext = [2, 3, 2]
        num_ext_rows = sum(q_lens_ext)
        cu_seqlens_q_ext = torch.tensor(
            [0, 2, 5, 7], dtype=torch.int32, device=self.device
        )
        row_to_req = torch.tensor(
            [0, 0, 1, 1, 1, 2, 2], dtype=torch.int32, device=self.device
        )
        ext_lengths = torch.tensor(
            [1800, 3200, 2048, 3000, 4096, 1200, 2500],
            dtype=torch.int32,
            device=self.device,
        )
        mx_scores = self._make_tie_free_logits(num_ext_rows, max_len)
        zero_row_starts = torch.zeros(
            num_ext_rows, dtype=torch.int32, device=self.device
        )
        ext_attn_meta = dataclasses.replace(
            decode_attn_meta,
            cu_seqlens_q=cu_seqlens_q_ext,
            dsa_extend_seq_lens_list=q_lens_ext,
            dsa_seqlens_expanded=ext_lengths,
            token_to_batch_idx=row_to_req,
        )
        ext_meta = DSAIndexerMetadata(
            attn_metadata=ext_attn_meta,
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=DSATopKBackend.FLASHINFER,
        )
        orig_transform = flashinfer.top_k_page_table_transform
        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.override(True),
            envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override("small"),
            patch.object(
                flashinfer,
                "top_k_page_table_transform",
                wraps=orig_transform,
            ) as mock_fi,
        ):
            whole_out = ext_meta.topk_transform(mx_scores, topk, ks=zero_row_starts)
            self.assertTrue(
                torch.equal(
                    mock_fi.call_args.kwargs["page_table_row_starts"], zero_row_starts
                )
            )
            self.assertEqual(mock_fi.call_args.kwargs["page_size"], page_size)

            # Chunked extend (matches _get_topk_ragged's PAGED chunk loop).
            chunk_outs = []
            ones = torch.ones(num_ext_rows, dtype=torch.int32, device=self.device)
            for start, end in ((0, 3), (3, num_ext_rows)):
                chunk_outs.append(
                    ext_meta.topk_transform(
                        mx_scores[start:end],
                        topk,
                        ks=zero_row_starts[start:end],
                        cu_seqlens_q=ones[start:end],
                        ke_offset=ext_lengths[start:end],
                        batch_idx_list=row_to_req[start:end],
                    )
                )
            chunked_out = torch.cat(chunk_outs, dim=0)

        self._assert_paged_topk_exact(
            whole_out,
            mx_scores,
            zero_row_starts,
            ext_lengths,
            row_to_req,
            page_table_1,
            topk,
        )
        self.assertTrue(torch.equal(whole_out, chunked_out))

        # 3) DP-attention edge shapes: empty rows/cols, negative/zero lengths,
        # and oversized page table when row_to_batch is None.
        with envs.SGLANG_DSA_FUSE_TOPK.override(True):
            empty_rows = decode_meta.topk_transform(
                torch.empty((0, max_len), dtype=torch.float32, device=self.device),
                topk,
                ke_offset=torch.empty((0,), dtype=torch.int32, device=self.device),
            )
            self.assertEqual(empty_rows.shape, (0, topk))

            empty_cols = decode_meta.topk_transform(
                torch.empty((batch_size, 0), dtype=torch.float32, device=self.device),
                topk,
            )
            self.assertEqual(empty_cols.shape, (batch_size, topk))
            self.assertTrue(torch.all(empty_cols == -1))

            neg_lens = torch.tensor([-4, 0, 128], dtype=torch.int32, device=self.device)
            neg_out = decode_meta.topk_transform(graph_scores, topk, ke_offset=neg_lens)
            self.assertTrue(torch.all(neg_out[0] == -1))
            self.assertTrue(torch.all(neg_out[1] == -1))
            self.assertTrue(torch.all(neg_out[2, :128] >= 0))
            self.assertTrue(torch.all(neg_out[2, 128:] == -1))

            # Oversized real_page_table (3 rows) with 2 score rows and identity mapping.
            sub_meta = DSAIndexerMetadata(
                attn_metadata=dataclasses.replace(
                    decode_attn_meta,
                    cu_seqlens_q=torch.arange(3, dtype=torch.int32, device=self.device),
                    dsa_seqlens_expanded=seqlens_dec[:2],
                ),
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.FLASHINFER,
            )
            sub_out = sub_meta.topk_transform(graph_scores[:2], topk)
            self.assertEqual(sub_out.shape, (2, topk))

    def test_sampled_prefill_topk_respects_flashinfer_backend(self):
        """SGLANG_OPT_USE_PREFILL_LITE_TOPK=1 must not bypass FlashInfer top-k."""
        from sglang.srt.layers.attention.dsa.dsa_indexer import SampledPrefillTopk

        indexer = object.__new__(Indexer)
        torch.nn.Module.__init__(indexer)
        indexer.index_topk = 64
        indexer.n_heads = 32
        indexer.head_dim = 128
        indexer.num_init_tokens = 0
        indexer.num_local_tokens = 0
        indexer.fp4_index_k = False
        indexer.linear_gate = None
        indexer.sm_count = 132
        indexer.sampled_prefill_topk = SampledPrefillTopk.LITE_TOPK
        indexer.dsa_enable_prefill_cp = False
        indexer.tp_split_min_rows = None
        indexer.logits_with_pp_recv = False
        indexer._mqa_logits_budget_bytes = {}

        seq_len = 128
        page_size = 64
        real_pt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=self.device)
        ks = torch.tensor([0, 0, 128, 128], dtype=torch.int32, device=self.device)
        ke = torch.tensor([64, 128, 192, 256], dtype=torch.int32, device=self.device)
        seqlens = ke - ks
        token_to_batch = torch.tensor(
            [0, 0, 1, 1], dtype=torch.int32, device=self.device
        )
        attn_meta = DSAMetadata(
            page_size=page_size,
            cache_seqlens_int32=torch.tensor(
                [seq_len, seq_len], dtype=torch.int32, device=self.device
            ),
            max_seq_len_q=2,
            max_seq_len_k=seq_len,
            cu_seqlens_q=torch.tensor([0, 2, 4], dtype=torch.int32, device=self.device),
            cu_seqlens_k=torch.tensor(
                [0, seq_len, 2 * seq_len], dtype=torch.int32, device=self.device
            ),
            page_table_1=None,
            real_page_table=real_pt,
            dsa_cache_seqlens_int32=seqlens.clamp(max=64),
            dsa_cu_seqlens_q=torch.arange(5, dtype=torch.int32, device=self.device),
            dsa_cu_seqlens_k=torch.zeros(5, dtype=torch.int32, device=self.device),
            dsa_extend_seq_lens_list=[2, 2],
            dsa_seqlens_expanded=seqlens,
            indexer_k_start_end=(ks, ke),
            indexer_seq_lens=torch.tensor(
                [seq_len, seq_len], dtype=torch.int32, device=self.device
            ),
            indexer_seq_lens_cpu=torch.tensor([seq_len, seq_len], dtype=torch.int32),
            token_to_batch_idx=token_to_batch,
        )
        metadata = DSAIndexerMetadata(
            attn_metadata=attn_meta,
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=DSATopKBackend.FLASHINFER,
        )
        fb = ForwardBatch.__new__(ForwardBatch)
        fb.forward_mode = ForwardMode.EXTEND
        fb.seq_lens_cpu = torch.tensor([seq_len, seq_len], dtype=torch.int32)
        fb.extend_seq_lens_cpu = [2, 2]

        q_fp8 = torch.zeros((4, 32, 128), dtype=torch.float8_e4m3fn, device=self.device)
        weights = torch.ones((4, 32, 1), dtype=torch.float32, device=self.device)
        k_fp8 = torch.zeros((2 * seq_len, 128), dtype=torch.uint8, device=self.device)
        k_scale = torch.ones((2 * seq_len, 4), dtype=torch.uint8, device=self.device)
        fake_pool = MagicMock()
        fake_pool.index_page_size = page_size
        fake_pool.get_index_k_scale_buffer.return_value = (k_fp8, k_scale)
        fake_logits = torch.randn(
            (4, 2 * seq_len), dtype=torch.float32, device=self.device
        )

        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            patch(
                "sglang.srt.layers.attention.dsa.dsa_indexer.get_token_to_kv_pool",
                return_value=fake_pool,
            ),
            patch.object(
                indexer,
                "_sampled_prefill_topk_pays_off",
                return_value=True,
            ),
            patch.object(indexer, "_run_sampled_prefill_topk") as mock_sampled,
            patch.object(indexer, "_mqa_logits", return_value=fake_logits),
        ):
            out = indexer._get_topk_ragged(fb, 0, q_fp8, weights, metadata)

        mock_sampled.assert_not_called()
        self.assertEqual(out.shape, (4, 64))

    # TODO: enable this test after indexer accuracy aligned
    # @patch("sglang.srt.layers.attention.dsa.dsa_indexer.deep_gemm")
    # def test_indexer_with_different_topk(self, mock_deep_gemm):
    #     """Test indexer with different topk values."""
    #     mock_deep_gemm.get_num_sms.return_value = 132

    #     for topk in [32, 64, 128]:
    #         with self.subTest(topk=topk):
    #             indexer = self._create_indexer(index_topk=topk)
    #             self.assertEqual(indexer.index_topk, topk)

    @patch("sglang.srt.layers.attention.dsa.dsa_indexer.resolve_num_sms")
    def test_indexer_with_fused_wk(self, mock_resolve_num_sms):
        """Test indexer creation with fused wk and weights projection."""
        mock_resolve_num_sms.return_value = 132

        # Note: fuse_wk_and_weights_proj feature is not currently implemented
        # This test verifies basic indexer creation still works
        indexer = self._create_indexer()
        self.assertIsNotNone(indexer)

    @patch("sglang.srt.layers.attention.dsa.dsa_indexer.resolve_num_sms")
    def test_indexer_with_alt_stream(self, mock_resolve_num_sms):
        """Test indexer creation with alternative CUDA stream."""
        mock_resolve_num_sms.return_value = 132

        alt_stream = torch.cuda.Stream()
        indexer = self._create_indexer(alt_stream=alt_stream)
        self.assertEqual(indexer.alt_stream, alt_stream)

    def test_shape_sanity_checks(self):
        """Test various shape combinations for consistency."""
        test_configs = [
            {"batch_size": 1, "seq_len": 64},
            {"batch_size": 4, "seq_len": 128},
            {"batch_size": 8, "seq_len": 256},
        ]

        for config in test_configs:
            with self.subTest(**config):
                batch_size = config["batch_size"]
                seq_len = config["seq_len"]

                # Test metadata shapes
                metadata = MockIndexerMetadata(batch_size, [seq_len] * batch_size)

                seqlens = metadata.get_seqlens_int32()
                self.assertEqual(seqlens.shape, (batch_size,))

                page_table = metadata.get_page_table_64()
                expected_blocks = (seq_len + 63) // 64
                self.assertEqual(page_table.shape[0], batch_size)
                self.assertGreaterEqual(page_table.shape[1], expected_blocks)


if __name__ == "__main__":
    unittest.main()
