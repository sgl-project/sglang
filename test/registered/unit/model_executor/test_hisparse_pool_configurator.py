import json
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseHiCacheBuffer
from sglang.srt.mem_cache.kv_cache_configurator import DefaultPoolConfigurator
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestHiSparsePoolConfigurator(CustomTestCase):
    def _make_configurator(
        self, *, num_layers=2, context_len=131072, req_limit=128, expansion_ratio=None
    ) -> DefaultPoolConfigurator:
        hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
            index_head_dim=128,
        )
        hf_config.get_text_config = lambda: hf_config

        config = {}
        if expansion_ratio is not None:
            config["expansion_ratio"] = expansion_ratio
        override = get_context().override_server_args(
            enable_hisparse=False,
            hisparse_config=json.dumps(config),
            hisparse_backend="hicache",
            hicache_ratio=2,
            page_size=64,
            enable_hierarchical_cache=False,
            disaggregation_mode="null",
            dsa_prefill_backend="flashmla_sparse",
            dsa_decode_backend="flashmla_sparse",
        )
        server_args = override.install()
        self.addCleanup(override.restore)

        kvc = SimpleNamespace(
            use_mla_backend=True,
            is_hybrid_swa=False,
            mambaish_config=None,
            modelslim_cache_layout=None,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_dtype_str="fp8_e4m3",
            kv_shard_size=1,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            is_draft_worker=False,
            draft_runners=(),
            model_config=SimpleNamespace(
                context_len=context_len,
                linear_attn_registry_result=None,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                hf_config=hf_config,
                hf_text_config=hf_config,
            ),
            layer_info=SimpleNamespace(
                start_layer=0, end_layer=num_layers, num_effective_layers=num_layers
            ),
            sparse_kv_budget_plan=None,
            resolve_max_num_reqs=lambda tokens, *, log_adjustment: min(
                req_limit, tokens // 2
            ),
            _req_pool_rows=lambda requests: requests,
            _req_pool_pre_alloc_size=lambda: 0,
            server_args=server_args,
        )

        with get_parallel().override(attn_tp_size=1):
            return DefaultPoolConfigurator(kvc)

    def test_hicache_accounts_for_base_and_expanded_index_regions(self):
        for ratio, expected in ((None, 2104), (0.5, 1708), (0.3, 1656)):
            with self.subTest(expansion_ratio=ratio):
                configurator = self._make_configurator(expansion_ratio=ratio)
                self.assertEqual(configurator._cell_size, expected)

    def test_hicache_request_rows_reduce_capacity_under_fixed_byte_budget(self):
        budget = 8 << 30
        page_size = 64
        context, layers, top_k, hot_slots = 131072, 60, 2048, 2048
        capacities = []
        for req_limit in (128, 1024):
            with self.subTest(req_limit=req_limit):
                configurator = self._make_configurator(
                    num_layers=layers, context_len=context, req_limit=req_limit
                )
                config = configurator.calculate_pool_sizes(budget, page_size)
                tokens = config.max_total_num_tokens
                self.assertGreater(tokens, 2 * req_limit)
                workspace = HiSparseHiCacheBuffer.workspace_bytes(
                    rows=req_limit + 1,
                    context=get_req_to_token_row_width(context),
                    layers=layers,
                    top_k=top_k,
                    buffer_tokens=hot_slots,
                )
                self.assertLessEqual(
                    tokens * configurator._cell_size + workspace, budget
                )
                self.assertGreater(
                    (tokens + page_size) * configurator._cell_size + workspace, budget
                )
                capacities.append(tokens)
        self.assertGreater(capacities[0], capacities[1])

    def test_hicache_workspace_charge_matches_resident_tensors(self):
        rows, context, layers, top_k, hot_slots = 5, 640, 3, 64, 128
        reqs = SimpleNamespace(
            req_to_token=torch.empty((rows, context), dtype=torch.int32, device="meta")
        )
        pool = SimpleNamespace(
            page_size=64,
            layer_num=layers,
            size=256,
            index_k_with_scale_buffer=[torch.empty((8, 1), device="meta")] * layers,
        )
        cache = HiSparseHiCacheBuffer(
            req_to_token_pool=reqs,
            token_to_kv_pool=pool,
            top_k=top_k,
            buffer_tokens=hot_slots,
            block_size=256,
            device="meta",
        )
        allocated = sum(
            tensor.numel() * tensor.element_size()
            for name, tensor in vars(cache).items()
            if isinstance(tensor, torch.Tensor) and name != "req_to_token"
        )
        self.assertEqual(
            HiSparseHiCacheBuffer.workspace_bytes(
                rows=rows,
                context=context,
                layers=layers,
                top_k=top_k,
                buffer_tokens=hot_slots,
            ),
            allocated,
        )


if __name__ == "__main__":
    unittest.main()
