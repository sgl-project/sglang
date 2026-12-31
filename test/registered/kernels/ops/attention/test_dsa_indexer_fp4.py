import unittest
from unittest.mock import patch

import test_dsa_indexer as base
import torch

from sglang.kernels.ops.attention.dsa.flashindexer_select_heads import (
    flashindexer_select_heads_fused,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="nightly", runner_config="4-gpu-b200")


class TestDSAIndexerFp4(CustomTestCase):
    setUpClass = classmethod(base.TestDSAIndexer.setUpClass.__func__)
    setUp = base.TestDSAIndexer.setUp
    _init_model_runner = base.TestDSAIndexer._init_model_runner
    _create_indexer = base.TestDSAIndexer._create_indexer
    _create_forward_batch = base.TestDSAIndexer._create_forward_batch
    _verify_topk_output = base.TestDSAIndexer._verify_topk_output

    def test_forward_extend_then_decode_fp4(self):
        self._run_extend_then_decode()

    def test_forward_extend_then_decode_with_flashindexer(self):
        for fp4 in (False, True):
            with (
                self.subTest(fp4=fp4),
                patch.object(
                    dsa_indexer,
                    "flashindexer_select_heads_fused",
                    wraps=flashindexer_select_heads_fused,
                ) as select,
            ):
                self._run_extend_then_decode(fp4=fp4, gate=True)
                self.assertEqual(select.call_count, 1)
                q = select.call_args.args[0]
                self.assertEqual(
                    q.dtype, torch.bfloat16 if fp4 else torch.float8_e4m3fn
                )

    def test_flashindexer_fused_select_matches_torch(self):
        # bf16 q is Fp4Indexer's; fp8 q changes only the row width, and the test above runs it.
        tokens, heads, hidden_size = 33, 64, 256  # 33: a partial BLOCK_M tile
        topk = dsa_indexer.FLASHINDEXER_TOPK_HEADS
        q = torch.randn(tokens, heads, 128, device="cuda").bfloat16()
        weights = torch.rand(tokens, heads, device="cuda")
        # Positive hidden and distinct per-head gate rows keep the ranking tie-free.
        hidden = torch.rand(tokens, hidden_size, device="cuda").add_(0.1).bfloat16()
        rank = torch.randperm(heads, device="cuda").float().add_(1)
        gate_weight = (rank[:, None] / hidden_size).expand(heads, hidden_size)
        gate_weight = gate_weight.bfloat16().contiguous()
        bias = torch.randperm(heads, device="cuda").float().mul_(100)

        fused_q, fused_w = flashindexer_select_heads_fused(
            q, weights, gate_weight, bias, hidden, topk
        )

        gates = (hidden @ gate_weight.t()).float()
        topk_idx = (gates + bias).topk(topk, dim=-1).indices
        ref_q = q.gather(1, topk_idx[..., None].expand(-1, -1, q.shape[-1]))
        ref_w = weights.gather(1, topk_idx) * gates.gather(1, topk_idx)
        torch.testing.assert_close(
            fused_q.view(torch.uint8), ref_q.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(fused_w, ref_w, rtol=1e-2, atol=1e-2)

    def _run_extend_then_decode(self, fp4=True, gate=False):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("DeepGEMM FP4 MQA requires SM100")

        self.enterContext(get_context().override_server_args(dsa_topk_backend="torch"))
        indexer_cls = Fp4Indexer if fp4 else dsa_indexer.Indexer
        self.enterContext(patch.object(base, "Indexer", indexer_cls))
        self.enterContext(envs.SGLANG_DSA_FUSE_TOPK.override(False))
        self.batch_size = 1
        self._init_model_runner({"use_fp4_indexer": True} if fp4 else None)
        indexer = self._create_indexer(enable_flashindexer=gate)
        for parameter in indexer.parameters():
            torch.nn.init.normal_(parameter, std=0.02)

        for forward_mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            forward_batch = self._create_forward_batch(forward_mode)
            forward_batch.out_cache_loc += self.config["page_size"]
            self.backend.init_forward_metadata(forward_batch)
            q_len = self.seq_len if forward_mode == ForwardMode.EXTEND else 1
            hidden_states = torch.randn(
                q_len,
                self.config["hidden_size"],
                dtype=self.dtype,
                device=self.device,
            )
            q_lora = torch.randn(
                q_len,
                self.config["q_lora_rank"],
                dtype=self.dtype,
                device=self.device,
            )
            seq_len = forward_batch.seq_lens_cpu[0].item()
            positions = torch.arange(seq_len - q_len, seq_len, device=self.device)

            topk_indices = indexer(
                x=hidden_states,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=self.config["layer_id"],
            )

            self._verify_topk_output(
                topk_indices, self.batch_size, q_len, self.config["index_topk"]
            )
            self.assertEqual(topk_indices.dtype, torch.int32)
            if fp4 and forward_mode == ForwardMode.EXTEND:
                from sglang.srt.layers.attention import mqa_logits_utils as mu

                meta = self.backend.get_indexer_metadata(
                    self.config["layer_id"], forward_batch
                )
                k_raw, k_scale = (
                    self.model_runner.token_to_kv_pool.get_index_k_scale_buffer(
                        self.config["layer_id"],
                        meta.get_indexer_seq_len(),
                        meta.get_logical_page_table(),
                        q_len,
                        q_len,
                    )
                )
                kv = (k_raw, k_scale.view(torch.float32).squeeze(-1))
                nh, hd = indexer.n_heads, indexer.head_dim
                q = torch.randn(4, nh, hd, device=self.device, dtype=self.dtype)
                w = torch.rand(4, nh, device=self.device, dtype=torch.float32)
                ks = torch.zeros(4, device=self.device, dtype=torch.int32)
                ref = indexer._mqa_logits(q, kv, w, ks, ks + q_len)
                ctx = mu.mqa_logits_scratch_pool_ctx(
                    0, alloc_bytes=1 << 20, cap_bytes=16 << 20, min_bytes=1
                )
                got = indexer._mqa_logits(q, kv, w, ks, ks + q_len, alloc_ctx=ctx)
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
                self.assertIn(0, mu._MQA_LOGITS_SCRATCH_POOLS)
            torch.testing.assert_close(
                (topk_indices >= 0).sum(dim=-1),
                (positions + 1).clamp(max=self.config["index_topk"]),
            )


if __name__ == "__main__":
    unittest.main()
