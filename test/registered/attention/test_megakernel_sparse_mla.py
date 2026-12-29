"""A covered megakernel step's sparse MLA kernel inside the TRT-LLM DSA decode.

The slot in these cases runs FlashInfer's kernel on the arguments the backend hands it and
negates the output. So a covered decode equals the negated stock decode only if those
arguments describe the same attention, and a step the slot must not take equals the stock
decode itself. SM100 only, where the kernel exists.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_forward, get_parallel
from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="4-gpu-b200")

_HEADS = 16
_KV_LORA_RANK, _ROPE_DIM = 512, 64
_HEAD_DIM = _KV_LORA_RANK + _ROPE_DIM
_PAGE_SIZE = 64
_CONTEXT_LEN = 256
_TOP_K = 64
# Two requests, one shorter than the top-k, in a batch DP attention pads to four rows.
_SEQ_LENS = [40, 200]
_LIVE_ROWS, _ROWS = len(_SEQ_LENS), 4


def _model_runner(kv_dtype):
    max_requests = 4
    return SimpleNamespace(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_dtype,
        is_draft_worker=False,
        is_hybrid_swa=False,
        page_size=_PAGE_SIZE,
        max_running_requests=max_requests,
        model=torch.nn.Module(),
        hisparse_coordinator=None,
        runner_ids=None,
        model_config=SimpleNamespace(
            context_len=_CONTEXT_LEN,
            attention_arch=AttentionArch.MLA,
            num_attention_heads=_HEADS,
            kv_lora_rank=_KV_LORA_RANK,
            qk_rope_head_dim=_ROPE_DIM,
            qk_nope_head_dim=128,
            hf_config=SimpleNamespace(
                architectures=["DeepseekV32ForCausalLM"],
                index_topk=_TOP_K,
                index_head_dim=128,
                index_n_heads=32,
            ),
        ),
        req_to_token_pool=SimpleNamespace(
            size=max_requests,
            row_width=_CONTEXT_LEN,
            req_to_token=torch.arange(
                _PAGE_SIZE,
                _PAGE_SIZE + max_requests * _CONTEXT_LEN,
                dtype=torch.int32,
                device="cuda",
            ).view(max_requests, _CONTEXT_LEN),
        ),
        token_to_kv_pool=DSATokenToKVPool(
            size=(max_requests + 1) * _CONTEXT_LEN,
            page_size=_PAGE_SIZE,
            dtype=kv_dtype,
            kv_lora_rank=_KV_LORA_RANK,
            qk_rope_head_dim=_ROPE_DIM,
            layer_num=1,
            device="cuda",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=_HEAD_DIM,
        ),
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
@unittest.skipUnless(is_sm100_supported(), "the sparse MLA kernel requires SM100")
class TestMegakernelSparseMla(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = get_context().override_server_args(
            dsa_prefill_backend="trtllm", dsa_decode_backend="trtllm"
        )
        config.install()
        self.addCleanup(config.restore)
        topology = get_parallel().override(
            attn_tp_size=1, attn_dcp_size=1, attn_dcp_rank=0
        )
        topology.__enter__()
        self.addCleanup(topology.__exit__, None, None, None)
        torch.manual_seed(0)

    def _start(self, kv_dtype):
        """A backend with random KV, planned on the two live requests."""
        runner = _model_runner(kv_dtype)
        kv = runner.token_to_kv_pool.get_key_buffer(0)
        kv.copy_(torch.randn(kv.shape, device="cuda").to(kv_dtype))
        self.backend = DeepseekSparseAttnBackend(runner)
        self.layer = RadixAttention(
            num_heads=_HEADS,
            head_dim=_HEAD_DIM,
            scaling=_HEAD_DIM**-0.5,
            num_kv_heads=1,
            layer_id=0,
            v_head_dim=_KV_LORA_RANK,
        )
        seq_lens = torch.tensor(_SEQ_LENS, device="cuda")
        self.batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=_LIVE_ROWS,
            input_ids=torch.zeros(_LIVE_ROWS, dtype=torch.long, device="cuda"),
            req_pool_indices=torch.arange(_LIVE_ROWS, device="cuda"),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.cpu(),
            seq_lens_sum=sum(_SEQ_LENS),
            out_cache_loc=torch.zeros(_LIVE_ROWS, dtype=torch.long, device="cuda"),
        )
        self.backend.init_forward_metadata(self.batch)
        # The KV slots of each request's selected tokens, as the fused top-k returns them.
        self.topk = torch.full(
            (_LIVE_ROWS, _TOP_K), -1, dtype=torch.int32, device="cuda"
        )
        for row, seq_len in enumerate(_SEQ_LENS):
            slots = runner.req_to_token_pool.req_to_token[row, :seq_len]
            picked = slots[torch.randperm(seq_len, device="cuda")[:_TOP_K]]
            self.topk[row, : picked.numel()] = picked

    def _decode(self, slot, q, *, k=None, **kwargs):
        with get_forward().scoped(
            megakernel_slots=MegakernelSlots(sparse_mla_decode=slot)
        ):
            return self.backend.forward_decode(
                q=q,
                k=k,
                v=None,
                layer=self.layer,
                forward_batch=self.batch,
                save_kv_cache=False,
                topk_indices=self.topk,
                **kwargs,
            )

    def _negated_flashinfer(
        self,
        *,
        layer,
        q,
        kv_cache,
        page_table,
        seq_lens,
        sparse_mla_top_k,
        bmm1_scale,
        max_seq_len,
    ):
        import flashinfer.decode

        return -flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=q.unsqueeze(1),
            kv_cache=kv_cache,
            workspace_buffer=self.backend.workspace_buffer,
            qk_nope_head_dim=self.backend.qk_nope_head_dim,
            kv_lora_rank=_KV_LORA_RANK,
            qk_rope_head_dim=_ROPE_DIM,
            block_tables=page_table.unsqueeze(1),
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            sparse_mla_top_k=sparse_mla_top_k,
            bmm1_scale=bmm1_scale,
            backend="trtllm-gen",
        )

    def _assert_covered(self, covered, stock):
        self.assertEqual(covered.shape, (_ROWS, 1, _HEADS, _KV_LORA_RANK))
        self.assertTrue(torch.all(stock[:_LIVE_ROWS].abs().amax(-1) > 0))
        self.assertTrue(torch.equal(covered[:_LIVE_ROWS], -stock[:_LIVE_ROWS]))
        self.assertTrue(torch.all(covered[_LIVE_ROWS:] == 0))

    def test_the_slot_computes_the_stock_attention_on_the_live_rows(self):
        self._start(torch.bfloat16)
        q = torch.randn(_ROWS, _HEADS, _HEAD_DIM, device="cuda").to(torch.bfloat16)
        self._assert_covered(
            self._decode(self._negated_flashinfer, q), self._decode(None, q)
        )

    def test_a_merged_fp8_query_with_its_kv_already_written(self):
        """A megakernel's fused query kernel writes the layer's KV rows itself, so the
        backend gets the merged FP8 query with BF16 k it must not store. The decode is
        that of the split BF16 query."""
        self._start(torch.float8_e4m3fn)
        q, q_rope = (
            torch.randn(_ROWS, _HEADS, dim, device="cuda").to(torch.bfloat16)
            for dim in (_KV_LORA_RANK, _ROPE_DIM)
        )
        k = dict(
            k=torch.zeros(_ROWS, 1, _KV_LORA_RANK, dtype=q.dtype, device="cuda"),
            k_rope=torch.zeros(_ROWS, 1, _ROPE_DIM, dtype=q.dtype, device="cuda"),
        )
        stock = self._decode(None, q, q_rope=q_rope, **k)
        merged = torch.cat([q, q_rope], dim=-1).to(torch.float8_e4m3fn)
        self.assertTrue(torch.equal(self._decode(None, merged, **k), stock))
        self._assert_covered(self._decode(self._negated_flashinfer, merged, **k), stock)

    def test_the_stock_kernel_runs_where_the_slot_does_not_apply(self):
        """A slot may decline a step, and it returns no LSE, which an attention sink
        folds in with. FlashInfer refuses a skip-softmax threshold for sparse MLA; the
        slot must not hide that."""
        self._start(torch.bfloat16)
        q = torch.randn(_ROWS, _HEADS, _HEAD_DIM, device="cuda").to(torch.bfloat16)
        sink = torch.linspace(-2, 2, _HEADS, device="cuda")
        for name, slot, kwargs in (
            ("declines", lambda **_: None, {}),
            ("attention sink", self._negated_flashinfer, dict(attn_sink=sink)),
        ):
            with self.subTest(name):
                stock = self._decode(None, q, **kwargs)
                self.assertTrue(torch.all(stock[:_LIVE_ROWS].abs().amax(-1) > 0))
                self.assertTrue(torch.equal(self._decode(slot, q, **kwargs), stock))

        threshold = envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR
        with (
            threshold.override(0.5),
            self.assertRaisesRegex(ValueError, "skip_softmax"),
        ):
            self._decode(self._negated_flashinfer, q)


if __name__ == "__main__":
    unittest.main()
