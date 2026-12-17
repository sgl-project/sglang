"""Equivalence tests for the sync-free `fast_prefill_plan`.

`fast_prefill_plan` replaces FlashInfer's `BatchPrefillWithPagedKVCacheWrapper.plan`
in the EAGLE draft-extend CUDA graph: upstream plan() does blocking `.to("cpu")`
copies to build host scheduling metadata, while fast_prefill_plan takes that
metadata as host-known args and reaches `_cached_module.plan` with no readback.

Correctness is proven end-to-end: the same draft-extend attention, planned two
independent ways (upstream plan() vs fast_prefill_plan), must yield the SAME
`run()` output on identical q/kv. A mutation check reverses the kv_indices handed
to fast_prefill_plan and asserts the output DIVERGES, so we know the output is
sensitive to the metadata under test and the equivalence is not vacuous.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import flashinfer_backend as fb
from sglang.srt.layers.attention.flashinfer_backend import fast_prefill_plan
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

try:
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    _HAS_FLASHINFER = True
except ImportError:
    _HAS_FLASHINFER = False

register_cuda_ci(est_time=13, stage="extra-a", runner_config="1-gpu-small")

# Draft-extend layout: constant qo (num_tokens_per_req per req), page_size 1.
# Non-uniform seq_lens make cumsum non-trivial, so a wrong per-row kv split is
# caught instead of hidden by equal lengths.
NUM_TOKENS_PER_REQ = 8
SEQ_LENS = [37, 12, 89]
NUM_QO_HEADS = 8
NUM_KV_HEADS = 8
HEAD_DIM = 128
DTYPE = torch.float16


@unittest.skipUnless(_HAS_FLASHINFER, "requires flashinfer")
class TestFastPrefillPlan(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = "cuda"
        bs = len(SEQ_LENS)
        self.bs = bs
        seq_lens = torch.tensor(SEQ_LENS, dtype=torch.int32, device=self.device)

        # Device inputs in the exact layout draft-extend feeds plan().
        self.qo_indptr = torch.arange(
            0,
            (bs + 1) * NUM_TOKENS_PER_REQ,
            step=NUM_TOKENS_PER_REQ,
            dtype=torch.int32,
            device=self.device,
        )
        self.kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=self.device)
        self.kv_indptr[1:] = torch.cumsum(seq_lens, dim=0)
        self.total_kv = int(self.kv_indptr[-1].item())
        self.total_q = int(self.qo_indptr[-1].item())
        self.kv_indices = torch.arange(
            self.total_kv, dtype=torch.int32, device=self.device
        )
        self.last_page_len = torch.ones(bs, dtype=torch.int32, device=self.device)

        # Host metadata the fast path is handed (page_size==1 -> token-level).
        seq_lens_cpu = seq_lens.cpu()
        self.qo_indptr_host = self.qo_indptr.cpu()
        self.kv_indptr_host = self.kv_indptr.cpu()
        self.kv_lens_host = seq_lens_cpu
        self.max_q_len = NUM_TOKENS_PER_REQ
        self.max_kv_len = int(seq_lens_cpu.max())

        self.workspace = torch.empty(
            384 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )

        # Shared random q/kv so both code paths attend over identical data.
        self.q = torch.randn(
            self.total_q, NUM_QO_HEADS, HEAD_DIM, dtype=DTYPE, device=self.device
        )
        # page_size == 1 -> [num_pages, 1, num_kv_heads, head_dim] (NHD).
        self.k_cache = torch.randn(
            self.total_kv, 1, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE, device=self.device
        )
        self.v_cache = torch.randn(
            self.total_kv, 1, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE, device=self.device
        )

    def _new_wrapper(self):
        bs = self.bs
        return BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            "NHD",
            use_cuda_graph=True,
            backend="fa2",
            qo_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32, device=self.device),
            paged_kv_indptr_buf=torch.zeros(
                bs + 1, dtype=torch.int32, device=self.device
            ),
            paged_kv_indices_buf=torch.zeros(
                self.total_kv, dtype=torch.int32, device=self.device
            ),
            paged_kv_last_page_len_buf=torch.ones(
                bs, dtype=torch.int32, device=self.device
            ),
        )

    def _real_plan(self, w):
        w.plan(
            self.qo_indptr,
            self.kv_indptr,
            self.kv_indices,
            self.last_page_len,
            NUM_QO_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            1,  # page_size
            causal=True,
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
        )

    def _forward(self, w):
        return w.run(self.q, (self.k_cache, self.v_cache))

    def _out_upstream(self):
        """Ground truth: a wrapper planned only by upstream plan()."""
        w = self._new_wrapper()
        self._real_plan(w)
        return self._forward(w)

    def _out_fast(self, *, kv_indices=None):
        """Same attention, planned via the host-known fast path. One real plan()
        first populates `_cached_module` (mirrors capture), then fast_prefill_plan
        re-plans from host metadata."""
        if kv_indices is None:
            kv_indices = self.kv_indices
        w = self._new_wrapper()
        self._real_plan(w)
        fast_prefill_plan(
            w,
            self.qo_indptr,
            self.kv_indptr,
            kv_indices,
            self.last_page_len,
            NUM_QO_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            1,
            causal=True,
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            qo_indptr_host=self.qo_indptr_host,
            kv_indptr_host=self.kv_indptr_host,
            kv_lens_host=self.kv_lens_host,
            max_q_len=self.max_q_len,
            max_kv_len=self.max_kv_len,
        )
        return self._forward(w)

    def test_fast_plan_matches_upstream(self):
        # Two genuinely independent plan paths over identical q/kv must produce
        # the same attention output.
        out_upstream = self._out_upstream()
        out_fast = self._out_fast()
        torch.testing.assert_close(out_fast, out_upstream, rtol=0, atol=0)

    def test_dflash_window_and_full_plans(self):
        """Plan both wrappers with changing prefix lengths and the same cached modules."""
        width, window = 4, 12
        wrappers = [self._new_wrapper(), self._new_wrapper()]

        # Only the token IDs are synthetic. Use the real DFlash CSR builder,
        # window dispatch and FA2 planners for both calls.
        def pack_read_stream(plan, *, out, **kwargs):
            out.copy_(self.kv_indices[: out.numel()])

        backend = SimpleNamespace(
            dispatch_reason=fb.WrapperDispatch.SLIDING_WINDOW,
            runner_ids=SimpleNamespace(
                reads_are_translated=False, pack_read_stream=pack_read_stream
            ),
            prefill_cuda_graph_metadata={},
            _swa_kv_pool=None,
            _swa_space=None,
            prefill_wrappers_ragged=[None, None],
            qo_indptr=[None, None],
            kv_indptr=[None, None],
            kv_last_page_len=self.last_page_len,
            flashinfer_kv_cache_dtype=DTYPE,
        )
        runner = SimpleNamespace(
            sliding_window_size=window,
            dtype=DTYPE,
            model_config=SimpleNamespace(
                head_dim=HEAD_DIM,
                get_max_num_attention_heads=lambda: NUM_QO_HEADS,
                get_num_kv_heads=lambda tp, dcp: NUM_KV_HEADS,
            ),
        )
        parallel = SimpleNamespace(attn_tp_size=1, attn_dcp_size=1)
        with patch.object(fb, "get_parallel", return_value=parallel):
            updater = fb.FlashInferIndicesUpdaterPrefill(runner, backend)
        spec = DFlashVerifyInput(
            draft_token=None, positions=None, draft_token_num=width
        )
        rows = torch.arange(self.bs, device=self.device)
        q = self.q[: self.bs * width]

        def run(prefix, exact):
            spec.exact_kv_lens_cpu = exact
            updater.update(
                req_pool_indices=rows,
                seq_lens=prefix.cuda(),
                seq_lens_cpu=prefix + width,
                seq_lens_sum=int(prefix.sum()) + self.bs * width,
                prefix_lens=None,
                prefill_wrappers=wrappers,
                use_ragged=False,
                encoder_lens=None,
                spec_info=spec,
                plan=None,
            )
            return [
                (w._plan_info, w.run(q, (self.k_cache, self.v_cache))) for w in wrappers
            ]

        with patch.object(fb, "fast_prefill_plan", wraps=fast_prefill_plan) as fast:
            prefix = torch.tensor([11, 12, 13])
            run(prefix, None)  # capture
            for prefix in (torch.tensor([1, 39, 5]), prefix):
                fast.reset_mock()
                expected = run(prefix, None)  # upper bound only
                run(prefix, prefix[:-1] + width)  # padded graph
                fast.assert_not_called()
                actual = run(prefix, prefix + width)
                self.assertEqual(fast.call_count, 2)
                for i, lengths in enumerate((prefix.clamp(max=window), prefix)):
                    kwargs = fast.call_args_list[i].kwargs
                    host_lens = kwargs["kv_lens_host"]
                    self.assertEqual(host_lens.tolist(), (lengths + width).tolist())
                    self.assertEqual(
                        kwargs.get("window_left", -1), window if i == 0 else -1
                    )
                    self.assertEqual(actual[i][0], expected[i][0])
                    torch.testing.assert_close(
                        actual[i][1], expected[i][1], rtol=0, atol=0
                    )

    def test_mutation_changes_output(self):
        """Guards against a vacuous test: the kv_indices fast_prefill_plan installs
        select which physical KV slots the kernel gathers, so reversing them must
        change the attention output. If it did not, the equivalence assertion
        would not be exercising the metadata fast_prefill_plan is responsible for."""
        out_upstream = self._out_upstream()
        reversed_kv = torch.flip(self.kv_indices, dims=[0]).contiguous()
        out_wrong = self._out_fast(kv_indices=reversed_kv)
        self.assertFalse(
            torch.allclose(out_wrong, out_upstream, rtol=1e-3, atol=1e-3),
            "output unchanged under reversed kv_indices; test lacks discriminating power",
        )


if __name__ == "__main__":
    unittest.main()
