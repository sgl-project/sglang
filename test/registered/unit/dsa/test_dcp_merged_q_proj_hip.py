"""The gfx950 merged [q_b | wq_b] weight aliases its sources, is served only while they
are current, and never reaches prefill."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.dcp import merged_q_proj
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


class TestMergedQbWqbContracts(CustomTestCase):
    def _make_fake_attn(self, *, has_q_b_proj: bool = True):
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
        from sglang.srt.layers.attention.dsa.indexer_prologue_hip import (
            RocmNoPEPrologue,
        )
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm,
        )

        class _LinearMod(torch.nn.Module):
            def __init__(self, weight: torch.Tensor):
                super().__init__()
                self.weight = torch.nn.Parameter(weight, requires_grad=False)
                self.bias = None
                self.quant_method = UnquantizedLinearMethod()

        class _IndexerMod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.wq_b = _LinearMod(
                    torch.full((4096, 1536), 2.0, dtype=torch.bfloat16)
                )
                self.weights_proj = torch.nn.Module()
                self.rocm_nope_prologue = RocmNoPEPrologue(fp4_index_k=True)
                self.fp4_index_k = True
                self.use_gfx950_fused_indexer = False
                self.use_dsa_indexer_fusion = False
                self.seen_front_query = None
                self.fails = False
                self.skips_logits = False
                self._wk_gate_weight = None

            takes_front_query = Indexer.takes_front_query

            def _aiter_fused_fp8_active(self, _fb):
                return False

            def _should_skip_logits_computation(self, _fb):
                return self.skips_logits

            def forward(self, **_kwargs):
                self.seen_front_query = self.rocm_nope_prologue.front_query
                if self.fails:
                    raise RuntimeError("indexer failed")
                return "indexer_topk"

        class _FakeAttn(torch.nn.Module, forward_mla_rocm.DeepseekMLARocmForwardMixin):
            def __init__(self):
                super().__init__()
                self.has_q_b_proj = has_q_b_proj
                self._q_b_qrep_wq_b_merged = None
                self.w_kc_qrep = torch.zeros(96, 128, 512, dtype=torch.bfloat16)
                self.w_vc_qrep = None
                self.q_b_proj_qrep_weight = torch.ones(
                    18432, 1536, dtype=torch.bfloat16
                )
                if has_q_b_proj:
                    self.q_b_proj = _LinearMod(torch.empty(0))
                    self.q_b_proj.weight.data = self.q_b_proj_qrep_weight[:2304]
                self.indexer = _IndexerMod()

        return _FakeAttn()

    @contextlib.contextmanager
    def _runtime_patches(self, tuned_m, in_graph):
        with (
            mock.patch.object(merged_q_proj, "_use_aiter_gfx95", True),
            mock.patch.object(
                merged_q_proj,
                "get_parallel",
                return_value=SimpleNamespace(attn_dcp_rank=0),
            ),
            mock.patch(
                "sglang.srt.layers.quantization.unquant_hip.a16w16_is_tuned",
                side_effect=lambda m, n, k, bias: (
                    m in tuned_m and (n, k, bias) == (22528, 1536, False)
                ),
            ),
            mock.patch(
                "sglang.srt.layers.attention.dsa.dsa_indexer._is_in_piecewise_or_breakable_cuda_graph",
                side_effect=lambda: in_graph[0],
            ),
        ):
            yield

    @staticmethod
    def _merged_weight(attn, forward_batch, *, rows=16):
        x = torch.empty(rows, 1536, dtype=torch.bfloat16)
        return merged_q_proj.merged_q_proj_weight(
            attn=attn, q_lora=x, x=x, forward_batch=forward_batch
        )

    def test_front_query_handoff_bypasses_wq_b_and_clears(self):
        from sglang.srt.layers.attention.dsa.indexer_prologue_hip import (
            RocmNoPEPrologue,
        )

        prologue = RocmNoPEPrologue(fp4_index_k=True)
        merged = torch.randn(8, 22528, dtype=torch.bfloat16)
        prologue.front_query = merged[:, 18432:]
        wq_b_called = []

        class _FakeIndexer:
            n_heads = 32
            head_dim = 128
            fp4_index_k = True
            # keeps main's fused FP4 front off, so the query pack below serves the call
            skip_rope = False
            softmax_scale = 128**-0.5

            def wk(self, x):
                return (torch.randn(x.shape[0], 128, dtype=torch.bfloat16),)

            def weights_proj(self, x):
                return (torch.randn(x.shape[0], 32, dtype=torch.bfloat16),)

            def wq_b(self, _):
                wq_b_called.append(True)
                raise AssertionError("wq_b should be bypassed when front_query is set")

            def _store_index_k_cache(self, *args, **kwargs):
                pass

            def k_norm(self, k):
                return k

        captured = {}

        def _fake_q_fp4(q_3d, gate, scale):
            captured["shape"] = tuple(q_3d.shape)
            captured["stride"] = tuple(q_3d.stride())
            return ("q_fp4", "weights")

        fb = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode_or_idle=lambda: True,
                is_target_verify=lambda: False,
                is_draft_extend_v2=lambda: False,
            )
        )
        with mock.patch(
            "sglang.srt.layers.attention.dsa.indexer_prologue_hip.indexer_q_fp4_head_gate",
            side_effect=_fake_q_fp4,
        ):
            out = prologue.forward(
                _FakeIndexer(),
                torch.empty(8, 128, dtype=torch.bfloat16),
                torch.empty(8, 1536, dtype=torch.bfloat16),
                fb,
                layer_id=0,
                act_quant=None,
            )
        self.assertEqual(out, ("q_fp4", "weights"))
        self.assertEqual(wq_b_called, [])
        self.assertIsNone(prologue.front_query)
        self.assertEqual(captured["shape"], (8, 32, 128))
        self.assertEqual(captured["stride"], (22528, 128, 1))

    def test_prepare_aliases_views_and_preserves_state_dict(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        attn = self._make_fake_attn()
        params_before = list(dict(attn.named_parameters()).keys())
        state_before = list(attn.state_dict().keys())
        fb_decode = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, attn_cp_metadata=None
        )
        with (
            self._runtime_patches({16}, [False]),
            mock.patch(
                "sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA", type(attn)
            ),
        ):
            merged_q_proj.prepare_merged_q_proj(model=torch.nn.Sequential(attn))
            merged = attn._q_b_qrep_wq_b_merged
            self.assertIsNotNone(merged)
            self.assertEqual(attn.q_b_proj_qrep_weight.data_ptr(), merged.data_ptr())
            self.assertEqual(attn.q_b_proj.weight.data_ptr(), merged.data_ptr())
            self.assertEqual(
                attn.indexer.wq_b.weight.data_ptr(), merged[18432:].data_ptr()
            )
            self.assertEqual(list(dict(attn.named_parameters()).keys()), params_before)
            self.assertEqual(list(attn.state_dict().keys()), state_before)
            self.assertIs(self._merged_weight(attn, fb_decode, rows=16), merged)

    def test_per_m_tuning_and_dispatcher_guards(self):
        from sglang.srt.lora.layers import BaseLayerWithLoRA
        from sglang.srt.model_executor.forward_mode import ForwardMode

        attn = self._make_fake_attn()
        fb_decode = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, attn_cp_metadata=None
        )
        fb_verify = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY, attn_cp_metadata=None
        )
        fb_extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, attn_cp_metadata=None
        )
        in_graph = [False]
        with self._runtime_patches({96}, in_graph):
            # Only the largest batch is tuned: preparation must probe up to it.
            merged_q_proj.merge_layer_q_proj(attn=attn)
            self.assertIsNotNone(attn._q_b_qrep_wq_b_merged)
            self.assertIsNone(self._merged_weight(attn, fb_decode, rows=8))
            self.assertIs(
                self._merged_weight(attn, fb_decode, rows=96),
                attn._q_b_qrep_wq_b_merged,
            )
            # Prefill (EXTEND) and breakable-graph TARGET_VERIFY are declined.
            self.assertIsNone(self._merged_weight(attn, fb_extend, rows=96))
            in_graph[0] = True
            self.assertIsNone(self._merged_weight(attn, fb_verify, rows=96))
            in_graph[0] = False

            # No-Q-LoRA and LoRA-wrapped wq_b are declined safely.
            attn_no_qlora = self._make_fake_attn(has_q_b_proj=False)
            merged_q_proj.merge_layer_q_proj(attn=attn_no_qlora)
            self.assertIsNone(attn_no_qlora._q_b_qrep_wq_b_merged)

            class _FakeLoRA(BaseLayerWithLoRA):
                def __init__(self):
                    torch.nn.Module.__init__(self)

            attn.indexer.wq_b = _FakeLoRA()
            self.assertIsNone(self._merged_weight(attn, fb_decode, rows=96))

    def test_batches_the_indexer_returns_early_from_are_not_merged(self):
        """The indexer leaves before its prologue for these, so wq_b's columns
        would be computed for nothing."""
        from sglang.srt.model_executor.forward_mode import ForwardMode

        decode, idle = (
            SimpleNamespace(forward_mode=mode, attn_cp_metadata=None)
            for mode in (ForwardMode.DECODE, ForwardMode.IDLE)
        )
        with (
            self._runtime_patches({16}, [False]),
            mock.patch("sglang.srt.layers.attention.dsa.dsa_indexer._is_hip", True),
        ):
            attn = self._make_fake_attn()
            merged_q_proj.merge_layer_q_proj(attn=attn)
            self.assertIsNotNone(self._merged_weight(attn, decode))
            self.assertIsNone(self._merged_weight(attn, idle))
            attn.indexer.skips_logits = True
            self.assertIsNone(self._merged_weight(attn, decode))
            attn.indexer.skips_logits = False
            attn.indexer._wk_gate_weight = torch.empty(0)
            self.assertIsNone(self._merged_weight(attn, decode))

    def _run_prepare(self, attn, *, run_indexer):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm,
        )

        gemm_weights, split_q = [], []

        def _fake_a16w16_linear(x, w):
            gemm_weights.append(w)
            return torch.nn.functional.linear(x.float(), w.float()).to(x.dtype)

        def _split_q_nope_pe(q, latent):
            split_q.append(q)
            return q[..., :128], q[..., 128:], latent[..., 512:].unsqueeze(1)

        attn.q_lora_rank = 1536
        attn.kv_lora_rank = 512
        attn.qk_rope_head_dim = 64
        attn.qk_nope_head_dim = 128
        attn.qk_head_dim = 192
        attn.num_local_heads = 12
        attn.dcp_size = 8
        attn.use_dsa = True
        attn.use_deep_gemm_bmm = False
        attn.alt_stream = None
        attn.rotary_emb = None
        attn.current_attention_backend = "dsa"
        attn.fused_qkv_a_proj_with_mqa = lambda x: (self._q_lora(), None)
        attn.q_a_layernorm = lambda x: x
        attn.kv_a_layernorm = lambda x: x
        attn.is_dcp_q_replicate_phase = lambda _fb: True
        attn.is_dcp_mla_decode_phase = lambda _fb: True
        attn.should_run_indexer = lambda _prev: run_indexer
        attn._dcp_asm_mla_eligible = lambda _q: False
        attn._split_q_nope_pe = _split_q_nope_pe
        attn._applies_rope_in_prepare = lambda _fb: False
        attn.attn_mqa = SimpleNamespace(layer_id=0)
        attn.layer_id = 0
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, attn_cp_metadata=None, spec_info=None
        )
        with (
            mock.patch.object(
                forward_mla_rocm, "a16w16_linear", side_effect=_fake_a16w16_linear
            ),
            mock.patch.object(
                forward_mla_rocm, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            mock.patch.object(
                forward_mla_rocm,
                "maybe_capture_indexer_topk",
                side_effect=lambda _lid, idx: idx,
            ),
            mock.patch.object(forward_mla_rocm, "_use_aiter", False),
            mock.patch.object(
                forward_mla_rocm, "_is_block_scale_fp8", return_value=False
            ),
            mock.patch.object(
                forward_mla_rocm,
                "get_attn_tp_context",
                return_value=SimpleNamespace(fetch_qkv_latent=self._q_lora),
            ),
        ):
            result = attn.forward_absorb_rocm_prepare(
                torch.zeros(16, dtype=torch.int64),
                torch.zeros(16, 7168, dtype=torch.bfloat16),
                forward_batch,
                zero_allocator=None,
                prev_topk_indices="carried_topk",
            )
        return result, split_q[0], gemm_weights

    @staticmethod
    def _q_lora():
        gen = torch.Generator().manual_seed(0)
        return torch.randn(16, 1536 + 576, generator=gen).to(torch.bfloat16)

    def test_skipped_indexer_uses_unmerged_q_b_in_prepare(self):
        attn = self._make_fake_attn()
        with self._runtime_patches({16}, [False]):
            merged_q_proj.merge_layer_q_proj(attn=attn)
            result, _, gemm_weights = self._run_prepare(attn, run_indexer=False)
        self.assertEqual(len(gemm_weights), 1)
        self.assertIs(gemm_weights[0], attn.q_b_proj_qrep_weight)
        self.assertIsNone(attn.indexer.rocm_nope_prologue.front_query)
        self.assertEqual(result[7], "carried_topk")

    def test_merged_gemm_gives_q_b_and_wq_b_their_own_columns(self):
        """One GEMM must hand q_b and the indexer what two separate ones would,
        and leave no query behind for a later forward, even if the indexer raises."""
        attn = self._make_fake_attn()
        gen = torch.Generator().manual_seed(1)
        attn.q_b_proj_qrep_weight.copy_(torch.randn(18432, 1536, generator=gen))
        attn.indexer.wq_b.weight.data.copy_(torch.randn(4096, 1536, generator=gen))
        q_lora = self._q_lora()[:, :1536].float()
        want_q, want_query = (
            torch.nn.functional.linear(q_lora, w.float()).to(torch.bfloat16)
            for w in (attn.q_b_proj_qrep_weight, attn.indexer.wq_b.weight)
        )
        with self._runtime_patches({16}, [False]):
            merged_q_proj.merge_layer_q_proj(attn=attn)
            result, q, gemm_weights = self._run_prepare(attn, run_indexer=True)
            self.assertEqual(len(gemm_weights), 1)
            self.assertIs(gemm_weights[0], attn._q_b_qrep_wq_b_merged)
            torch.testing.assert_close(q, want_q.view(16, 96, 192))
            torch.testing.assert_close(attn.indexer.seen_front_query, want_query)
            self.assertIsNone(attn.indexer.rocm_nope_prologue.front_query)
            self.assertEqual(result[7], "indexer_topk")

            attn.indexer.fails = True
            with self.assertRaisesRegex(RuntimeError, "indexer failed"):
                self._run_prepare(attn, run_indexer=True)
            self.assertIsNone(attn.indexer.rocm_nope_prologue.front_query)

    def test_merged_weight_is_dropped_once_a_source_is_rebound(self):
        """Rebinding .data keeps the Parameter object, and a restrided view even keeps
        its address, but neither still reads the merged rows."""
        from sglang.srt.model_executor.forward_mode import ForwardMode

        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, attn_cp_metadata=None)
        with self._runtime_patches({16}, [False]):
            attn = self._make_fake_attn()
            merged_q_proj.merge_layer_q_proj(attn=attn)
            self.assertIsNotNone(self._merged_weight(attn, fb))
            wq_b, rows = attn.indexer.wq_b.weight, attn.indexer.wq_b.weight.data
            for rebound in (rows.clone(), rows.view(1536, 4096).t()):
                wq_b.data = rebound
                self.assertIsNone(self._merged_weight(attn, fb))
            wq_b.data = rows
            self.assertIsNotNone(self._merged_weight(attn, fb))

    def test_local_q_b_that_is_not_a_view_of_the_replica_is_left_alone(self):
        attn = self._make_fake_attn()
        attn.q_b_proj.weight.data = attn.q_b_proj.weight.data.clone()
        local = attn.q_b_proj.weight.data_ptr()
        with self._runtime_patches({16}, [False]):
            merged_q_proj.merge_layer_q_proj(attn=attn)
        self.assertIsNone(attn._q_b_qrep_wq_b_merged)
        self.assertEqual(attn.q_b_proj.weight.data_ptr(), local)

    def test_kpool_indexer_is_left_alone(self):
        """IndexerKPool is not an Indexer and has no prologue to hand a query to."""
        from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool

        class _KPool(IndexerKPool):
            def __init__(self):
                torch.nn.Module.__init__(self)

        attn = self._make_fake_attn()
        attn.indexer = _KPool()
        with self._runtime_patches({16}, [False]):
            merged_q_proj.merge_layer_q_proj(attn=attn)
        self.assertIsNone(attn._q_b_qrep_wq_b_merged)

    def test_model_runner_merges_right_after_replicating(self):
        """Skipped or run first, the merged weight would silently never exist."""
        from sglang.srt.model_executor import model_runner

        steps = []
        runner = mock.MagicMock(canary_manager=None)
        runner._prepare_replicated_q_proj = lambda: steps.append("replicate")
        parallel = SimpleNamespace(dcp_enabled=True, dcp_replicate_q_proj=True)
        with (
            mock.patch.multiple(
                model_runner,
                configure_aux_hidden_state_capture=mock.DEFAULT,
                resolve_attention_backend_strs=mock.DEFAULT,
                build_attention_backends=mock.DEFAULT,
                check_verify_scratch_writers=mock.DEFAULT,
                init_dcp_prefill_crossover=mock.DEFAULT,
                prepare_merged_q_proj=lambda *, model: steps.append(("merge", model)),
            ),
            mock.patch.object(model_runner, "get_parallel", return_value=parallel),
        ):
            model_runner.ModelRunner.init_attention_backends(runner)
        self.assertEqual(steps, ["replicate", ("merge", runner.model)])


if __name__ == "__main__":
    unittest.main()
