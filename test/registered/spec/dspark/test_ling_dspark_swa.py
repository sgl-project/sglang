import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.flashinfer_mla_backend import FlashInferMLAAttnBackend
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestLingDsparkSWA(CustomTestCase):
    def test_anchor_relative_csr(self):
        prefixes = [2047, 2048, 2049]
        n, width, window = len(prefixes), 5, 2048
        spec = make_draft_block_spec_info(
            draft_token_num=width,
            device=torch.device("cuda"),
            draft_context_window_size=window,
        )
        table = torch.arange(n * 2112, device="cuda", dtype=torch.int32).view(n, -1)
        buf = torch.empty_like(table).flatten()
        parallel = SimpleNamespace(dcp_enabled=False)
        with (
            patch(
                "sglang.srt.mem_cache.kv.alloc.runner_ids.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.mem_cache.kv.alloc.runner_ids.is_cp_sharded_padded",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.attention.flashinfer_mla_backend.get_parallel",
                return_value=parallel,
            ),
        ):
            ids = RunnerIds(
                req_to_token=table,
                token_to_kv_pool_allocator=None,
                token_to_kv_pool=SimpleNamespace(id_spaces=dict),
                page_size=1,
                device="cuda",
                is_draft_worker=True,
            )
            plan = FlashInferMLAAttnBackend._build_fast_verify_plan_kwargs(
                SimpleNamespace(cuda_graph_kv_indices=buf),
                bs=n,
                spec_info=spec,
                ragged_verify_layout=None,
                seq_lens_cpu=torch.tensor(prefixes) + width,
                in_capture=False,
            )
        indices, ptr, qptr, mask = spec.generate_attn_arg_prefill(
            req_pool_indices=torch.arange(n - 1, -1, -1, device="cuda"),
            paged_kernel_lens=torch.tensor(prefixes, device="cuda", dtype=torch.int32),
            paged_kernel_lens_sum=sum(prefixes),
            runner_ids=ids,
            plan=None,
            kv_indices_buf=buf,
        )
        self.assertIsNone(mask)
        self.assertEqual(qptr.tolist(), [i * width for i in range(n + 1)])
        offsets = ptr.tolist()
        self.assertEqual(offsets, plan["kv_indptr_cpu"].tolist())
        self.assertEqual(plan["kv_len_arr_cpu"].tolist(), [2052, 2053, 2053])
        for i, anchor in enumerate(prefixes):
            start = max(0, anchor - window)
            expected = table[n - 1 - i, start : anchor + width]
            torch.testing.assert_close(indices[offsets[i] : offsets[i + 1]], expected)


if __name__ == "__main__":
    unittest.main()
