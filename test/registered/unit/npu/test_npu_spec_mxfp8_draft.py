"""Unit tests for Ascend 950 (arch35) online MXFP8 draft & LM-head acceleration."""

import gc
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import init_npu_backend, is_npu_arch35
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-a-test-npu")

if is_npu():
    init_npu_backend()


class TestNpuMxfp8LmHeadModeParsing(unittest.TestCase):
    def test_mxfp8_lm_head_mode_parsing(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_mxfp8_lm_head_enabled,
        )

        cases = [
            ("draft", True, False),
            ("DRAFT", True, False),
            ("all", True, True),
            ("1", True, False),
            ("true", True, False),
            ("0", False, False),
            ("off", False, False),
            ("", False, False),
        ]
        for mode, exp_draft, exp_target in cases:
            with envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.override(mode):
                self.assertEqual(
                    npu_arch35_mxfp8_lm_head_enabled(is_draft=True),
                    exp_draft,
                    f"mode={mode!r} is_draft=True",
                )
                self.assertEqual(
                    npu_arch35_mxfp8_lm_head_enabled(is_draft=False),
                    exp_target,
                    f"mode={mode!r} is_draft=False",
                )

    def test_post_load_hooks_run_inside_weights_memory_saver_region(self):
        from contextlib import contextmanager

        from sglang.srt.model_executor.model_runner_components import (
            load_model_utils as lmu,
        )

        events = []

        class _FakeAdapter:
            @contextmanager
            def region(self, tag, *, enable_cpu_backup=False):
                events.append(("enter", tag, enable_cpu_backup))
                try:
                    yield
                finally:
                    events.append(("exit", tag))

        fake_model = nn.Linear(4, 4)
        fake_loader = mock.MagicMock()
        fake_loader.load_model.return_value = fake_model
        fake_platform = mock.MagicMock()
        fake_platform.post_load_model.side_effect = lambda m: events.append(
            ("post_load_model", m)
        )
        fake_platform.post_load_draft_model.side_effect = lambda m: events.append(
            ("post_load_draft_model", m)
        )
        fake_exec = SimpleNamespace(
            features=SimpleNamespace(
                enable_weights_cpu_backup=False,
                enable_draft_weights_cpu_backup=True,
            ),
            offload=SimpleNamespace(ple_offload_embedding=False),
        )
        fake_model_ctx = SimpleNamespace(
            weight_cache_mode="off",
            is_startup_weight_load_overlap=False,
        )

        with (
            mock.patch.object(lmu, "monkey_patch_vllm_parallel_state"),
            mock.patch.object(lmu, "get_exec", return_value=fake_exec),
            mock.patch.object(lmu, "get_model", return_value=fake_model_ctx),
            mock.patch.object(lmu, "get_model_loader", return_value=fake_loader),
            mock.patch.object(lmu, "current_platform", fake_platform),
            mock.patch.object(lmu, "_is_npu", False),
        ):
            lmu.load_model_with_memory_saver(
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[]),
                    hf_text_config=SimpleNamespace(),
                ),
                load_config=SimpleNamespace(),
                device="cpu",
                gpu_id=0,
                memory_saver_adapter=_FakeAdapter(),
                is_draft_worker=True,
            )

        self.assertEqual(
            events,
            [
                ("enter", lmu.GPU_MEMORY_TYPE_WEIGHTS, True),
                ("post_load_model", fake_model),
                ("post_load_draft_model", fake_model),
                ("exit", lmu.GPU_MEMORY_TYPE_WEIGHTS),
            ],
        )

    def test_verify_step_adjust_promotes_native_logits_to_fp32(self):
        from sglang.srt.sampling.sampling_pipeline import VerifyStep

        seen_dtypes = []

        def fake_run_stages(self_step, logits, **kwargs):
            seen_dtypes.append(logits.dtype)
            return logits, self_step.batch.sampling_info

        for dt in (torch.bfloat16, torch.float16):
            native_logits = torch.randn(4, 16, dtype=dt)
            logits_output = SimpleNamespace(
                next_token_logits=native_logits,
                gather_vocab_shard=lambda t=native_logits: t,
            )
            batch_edit = SimpleNamespace(
                sampling_info=SimpleNamespace(
                    facts=SimpleNamespace(
                        grammar=False,
                        custom_logit_processor=False,
                        edits_logits=True,
                    )
                ),
                forward_mode=SimpleNamespace(is_idle=lambda: False),
            )
            step = VerifyStep(batch=batch_edit, rows=SimpleNamespace(), watermark=None)
            with mock.patch.object(VerifyStep, "_run_stages", fake_run_stages):
                out_logits, _ = step.adjust(logits_output, host_tree=None, barrier=None)
            self.assertEqual(out_logits.dtype, torch.float32)

        self.assertEqual(seen_dtypes, [torch.float32, torch.float32])

        # When no stage edits logits, native BF16 logits pass through unchanged.
        bf16_logits = torch.randn(4, 16, dtype=torch.bfloat16)
        logits_output_noop = SimpleNamespace(
            next_token_logits=bf16_logits,
            gather_vocab_shard=lambda: bf16_logits,
        )
        batch_noop = SimpleNamespace(
            sampling_info=SimpleNamespace(
                facts=SimpleNamespace(
                    grammar=False,
                    custom_logit_processor=False,
                    edits_logits=False,
                )
            ),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        step_noop = VerifyStep(batch=batch_noop, rows=SimpleNamespace(), watermark=None)
        out_noop, _ = step_noop.adjust(logits_output_noop, host_tree=None, barrier=None)
        self.assertIs(out_noop, bf16_logits)

    def test_resolve_e8m0_scale_dtype_compatibility(self):
        from sglang.srt.hardware_backend.npu.quantization import (
            dtype_utils,
            linear_method_npu as lm_mod,
        )

        with mock.patch.object(
            dtype_utils, "_require_e8m0_dtype", return_value=293, create=True
        ):
            self.assertEqual(lm_mod._resolve_e8m0_scale_dtype(), 293)

        with (
            mock.patch.object(
                dtype_utils, "_require_e8m0_dtype", None, create=True
            ),
            mock.patch.object(
                lm_mod, "_get_float8_e8m0fnu_dtype", return_value="fallback_e8m0"
            ),
        ):
            self.assertEqual(lm_mod._resolve_e8m0_scale_dtype(), "fallback_e8m0")

    def test_online_mxfp8_restore_weights_and_divisibility_guards(self):
        from sglang.srt.hardware_backend.npu.quantization import (
            linear_method_npu as lm_mod,
        )
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.models import dflash as dflash_mod

        sentinel_loader = lambda param, loaded, shard_id=None: None

        class _DummyLinear(LinearBase):
            def __init__(self):
                nn.Module.__init__(self)
                self.quant_method = UnquantizedLinearMethod()
                self.weight = nn.Parameter(
                    torch.randn(128, 64, dtype=torch.bfloat16), requires_grad=False
                )
                self.weight.weight_loader = sentinel_loader
                self.bias = None

        layer = _DummyLinear()

        def fake_process(self_qm, mod):
            mod.weight = nn.Parameter(
                torch.zeros(64, 128, dtype=torch.float8_e4m3fn), requires_grad=False
            )
            mod.weight_scale_inv = nn.Parameter(
                torch.zeros(1, 128, 2, dtype=torch.uint8), requires_grad=False
            )

        with mock.patch.object(
            lm_mod.NPUMXFP8LinearMethod, "process_weights_after_loading", fake_process
        ):
            self.assertTrue(lm_mod._try_convert_linear_base_to_mxfp8(layer))

        self.assertEqual(tuple(layer.weight.shape), (64, 128))
        self.assertTrue(hasattr(layer, "weight_scale_inv"))

        layer.quant_method.restore_weights_before_loading(layer)
        self.assertEqual(tuple(layer.weight.shape), (128, 64))
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertIs(layer.weight.weight_loader, sentinel_loader)
        self.assertFalse(hasattr(layer, "weight_scale_inv"))

        # DFlash fusion guards must reject shapes not divisible by MXFP8 block alignment.
        with mock.patch.object(dflash_mod, "_is_npu", True):
            fake_mlp = SimpleNamespace(_enable_npu_swiglu_mx_quant=True)
            self.assertTrue(
                dflash_mod.DFlashMLP._can_run_npu_swiglu_mx_quant(
                    fake_mlp, torch.randn(4, 256, dtype=torch.bfloat16)
                )
            )
            self.assertFalse(
                dflash_mod.DFlashMLP._can_run_npu_swiglu_mx_quant(
                    fake_mlp, torch.randn(4, 192, dtype=torch.bfloat16)
                )
            )
            fake_dec = SimpleNamespace(
                _fuse_attn_norm_mxfp8=True,
                _fuse_ffn_norm_mxfp8=True,
                self_attn=SimpleNamespace(qkv_proj=None),
                mlp=SimpleNamespace(gate_up_proj=None),
            )
            self.assertTrue(
                dflash_mod.DFlashDecoderLayer._fuse_norm_ok(
                    fake_dec, "ffn", torch.randn(4, 128, dtype=torch.bfloat16)
                )
            )
            self.assertFalse(
                dflash_mod.DFlashDecoderLayer._fuse_norm_ok(
                    fake_dec, "ffn", torch.randn(4, 96, dtype=torch.bfloat16)
                )
            )


@unittest.skipUnless(
    is_npu() and hasattr(torch, "npu") and torch.npu.is_available() and is_npu_arch35(),
    "Requires Ascend 950 (arch35) NPU",
)
class TestNpuSpecMxfp8Draft950(unittest.TestCase):
    def test_npu_mxfp8_linear_idempotency_and_fused_tuple_inputs(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUMXFP8LinearMethod,
        )

        torch.manual_seed(11)
        M, K, N = 32, 512, 256
        layer = nn.Module()
        w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device="npu") * 0.1
        layer.weight = nn.Parameter(w_bf16.clone(), requires_grad=False)
        layer.bias = None

        qm = NPUMXFP8LinearMethod()
        qm.process_weights_after_loading(layer)
        w_ptr = layer.weight.data_ptr()
        s_ptr = layer.weight_scale_inv.data_ptr()
        # Second call must be a clean idempotent no-op.
        qm.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data_ptr(), w_ptr)
        self.assertEqual(layer.weight_scale_inv.data_ptr(), s_ptr)

        # 1. Plain BF16 activation
        x = torch.randn(M, K, dtype=torch.bfloat16, device="npu") * 0.5
        y_ref = F.linear(x, w_bf16)
        y_mx = qm.apply(layer, x)
        self.assertGreater(
            F.cosine_similarity(
                y_mx.float().flatten(), y_ref.float().flatten(), dim=0
            ).item(),
            0.998,
        )

        # 2. Pre-quantized tuple from npu_swiglu_mx_quant
        gate_up = torch.randn(M, 2 * K, dtype=torch.bfloat16, device="npu") * 0.5
        sw_ref = F.silu(gate_up[:, :K].float()) * gate_up[:, K:].float()
        y_sw_ref = F.linear(sw_ref.to(torch.bfloat16), w_bf16)
        qx, xs = torch.ops.npu.npu_swiglu_mx_quant(
            gate_up, activate_dim=-1, activate_left=True, dst_type=torch.float8_e4m3fn
        )
        y_sw_mx = qm.apply(layer, (qx, xs))
        self.assertGreater(
            F.cosine_similarity(
                y_sw_mx.float().flatten(), y_sw_ref.float().flatten(), dim=0
            ).item(),
            0.998,
        )

        # 3. Pre-quantized tuple from npu_rms_norm_dynamic_mx_quant
        norm_w = torch.randn(K, dtype=torch.bfloat16, device="npu") * 0.2 + 1.0
        eps = 1e-6
        x32 = x.float()
        norm_ref = (
            x32
            * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
            * norm_w.float()
        ).to(torch.bfloat16)
        y_norm_ref = F.linear(norm_ref, w_bf16)
        qx_n, xs_n, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
            x, norm_w, epsilon=eps, dst_type=torch.float8_e4m3fn
        )
        y_norm_mx = qm.apply(layer, (qx_n, xs_n))
        self.assertGreater(
            F.cosine_similarity(
                y_norm_mx.float().flatten(), y_norm_ref.float().flatten(), dim=0
            ).item(),
            0.998,
        )

        # 4. Pre-quantized tuple from npu_add_rms_norm_dynamic_mx_quant
        residual = torch.randn(M, K, dtype=torch.bfloat16, device="npu") * 0.5
        sum_ref = (residual.float() + x.float()).to(torch.bfloat16)
        s32 = sum_ref.float()
        add_norm_ref = (
            s32
            * torch.rsqrt(s32.pow(2).mean(dim=-1, keepdim=True) + eps)
            * norm_w.float()
        ).to(torch.bfloat16)
        y_add_ref = F.linear(add_norm_ref, w_bf16)
        qx_a, res_out, xs_a, _ = torch.ops.npu.npu_add_rms_norm_dynamic_mx_quant(
            residual, x, norm_w, epsilon=eps, dst_type=torch.float8_e4m3fn
        )
        y_add_mx = qm.apply(layer, (qx_a, xs_a))
        self.assertLess((res_out.float() - sum_ref.float()).abs().max().item(), 1e-2)
        self.assertGreater(
            F.cosine_similarity(
                y_add_mx.float().flatten(), y_add_ref.float().flatten(), dim=0
            ).item(),
            0.998,
        )

    def test_online_mxfp8_matmul_cache_sharing_and_invalidation(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            _NPU_ARCH35_MXFP8_WEIGHT_CACHE,
            _has_online_mxfp8_cache,
            npu_arch35_online_mxfp8_matmul,
            npu_arch35_prepare_online_mxfp8_cache,
        )

        torch.manual_seed(22)
        holder = nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16, device="npu")
        holder.weight.requires_grad_(False)
        self.assertTrue(npu_arch35_prepare_online_mxfp8_cache(holder))
        self.assertTrue(_has_online_mxfp8_cache(holder.weight))
        self.assertFalse(hasattr(holder, "_npu_arch35_mxfp8_cache"))
        orig_ptr = holder.weight.data_ptr()
        entry1 = _NPU_ARCH35_MXFP8_WEIGHT_CACHE[orig_ptr]

        # A second holder sharing the same weight tensor (e.g., draft lm_head sharing
        # target lm_head.weight) must reuse the exact same cached quantized tensors.
        shared_holder = SimpleNamespace(weight=holder.weight)
        x = torch.randn(16, 512, dtype=torch.bfloat16, device="npu") * 0.5
        y_ref = F.linear(x, holder.weight)
        y_mx = npu_arch35_online_mxfp8_matmul(x, shared_holder)
        self.assertIs(_NPU_ARCH35_MXFP8_WEIGHT_CACHE[orig_ptr], entry1)
        self.assertGreater(
            F.cosine_similarity(
                y_mx.float().flatten(), y_ref.float().flatten(), dim=0
            ).item(),
            0.998,
        )

        # A view alias sharing storage must reuse the exact same cached entry and
        # also observe in-place invalidation when the base parameter mutates.
        shared_view = SimpleNamespace(weight=holder.weight.detach())
        y_mx_view = npu_arch35_online_mxfp8_matmul(x, shared_view)
        self.assertIs(_NPU_ARCH35_MXFP8_WEIGHT_CACHE[orig_ptr], entry1)
        self.assertGreater(
            F.cosine_similarity(
                y_mx_view.float().flatten(), y_ref.float().flatten(), dim=0
            ).item(),
            0.998,
        )

        # In-place parameter mutation (weight.copy_) must invalidate & rebuild cache
        # for both the original parameter and any detached view alias.
        new_w_inplace = torch.randn(1024, 512, dtype=torch.bfloat16, device="npu") * 0.1
        with torch.no_grad():
            holder.weight.copy_(new_w_inplace)
        y_ref_ip = F.linear(x, holder.weight)
        y_mx_ip = npu_arch35_online_mxfp8_matmul(x, holder)
        entry_ip = _NPU_ARCH35_MXFP8_WEIGHT_CACHE[holder.weight.data_ptr()]
        self.assertIsNot(entry_ip, entry1)
        self.assertGreater(
            F.cosine_similarity(
                y_mx_ip.float().flatten(), y_ref_ip.float().flatten(), dim=0
            ).item(),
            0.998,
        )

        # Replacing weight + dropping other references must evict old cache entry (no HBM leak).
        del shared_holder, shared_view, entry1, entry_ip
        new_w = torch.randn(1024, 512, dtype=torch.bfloat16, device="npu") * 0.1
        holder.weight = nn.Parameter(new_w, requires_grad=False)
        gc.collect()
        if orig_ptr != holder.weight.data_ptr():
            self.assertNotIn(orig_ptr, _NPU_ARCH35_MXFP8_WEIGHT_CACHE)
        y_ref2 = F.linear(x, holder.weight)
        y_mx2 = npu_arch35_online_mxfp8_matmul(x, holder)
        self.assertTrue(_has_online_mxfp8_cache(holder.weight))
        self.assertGreater(
            F.cosine_similarity(
                y_mx2.float().flatten(), y_ref2.float().flatten(), dim=0
            ).item(),
            0.998,
        )

    def test_quantize_dspark_draft_model_preserves_qkv_bf16(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUMXFP8LinearMethod,
            _has_online_mxfp8_cache,
            npu_arch35_quantize_dspark_draft_model,
        )
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        class _DummyLinear(LinearBase):
            def __init__(self, in_f, out_f):
                nn.Module.__init__(self)
                self.quant_method = UnquantizedLinearMethod()
                self.weight = nn.Parameter(
                    torch.randn(out_f, in_f, dtype=torch.bfloat16, device="npu") * 0.1,
                    requires_grad=False,
                )
                self.bias = None

        layer = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_up_proj=_DummyLinear(512, 1024),
                down_proj=_DummyLinear(512, 512),
            ),
            self_attn=SimpleNamespace(
                qkv_proj=_DummyLinear(512, 768),
                o_proj=_DummyLinear(512, 512),
            ),
        )
        markov_w2 = nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16, device="npu")
        model = SimpleNamespace(
            layers=[layer],
            fc=nn.Linear(1024, 512, bias=False, dtype=torch.bfloat16, device="npu"),
            markov_head=SimpleNamespace(markov_w2=markov_w2),
        )
        converted = npu_arch35_quantize_dspark_draft_model(model)
        self.assertEqual(converted, 5)
        self.assertIsInstance(layer.mlp.gate_up_proj.quant_method, NPUMXFP8LinearMethod)
        self.assertIsInstance(layer.mlp.down_proj.quant_method, NPUMXFP8LinearMethod)
        self.assertIsInstance(layer.self_attn.o_proj.quant_method, NPUMXFP8LinearMethod)
        # qkv_proj must stay BF16 UnquantizedLinearMethod to preserve draft KV precision.
        self.assertIs(
            type(layer.self_attn.qkv_proj.quant_method), UnquantizedLinearMethod
        )
        self.assertEqual(layer.self_attn.qkv_proj.weight.dtype, torch.bfloat16)
        self.assertTrue(_has_online_mxfp8_cache(model.fc.weight))
        self.assertTrue(_has_online_mxfp8_cache(markov_w2.weight))
        self.assertEqual(npu_arch35_quantize_dspark_draft_model(model), 0)

        # MiniMax-style nested layer.decoder_layer.mlp layout
        mm_layer = SimpleNamespace(
            decoder_layer=SimpleNamespace(
                mlp=SimpleNamespace(
                    gate_up_proj=_DummyLinear(512, 1024),
                    down_proj=_DummyLinear(512, 512),
                )
            ),
            self_attn=SimpleNamespace(
                qkv_proj=_DummyLinear(512, 768),
                o_proj=_DummyLinear(512, 512),
            ),
        )
        mm_model = SimpleNamespace(layers=[mm_layer])
        self.assertEqual(npu_arch35_quantize_dspark_draft_model(mm_model), 3)
        self.assertIsInstance(
            mm_layer.decoder_layer.mlp.gate_up_proj.quant_method, NPUMXFP8LinearMethod
        )
        self.assertIs(
            type(mm_layer.self_attn.qkv_proj.quant_method), UnquantizedLinearMethod
        )

        # MTP/EAGLE nested model.layers + layer.o_proj + LinearBase fc + _ffn_npu_mxfp8 flag
        mtp_layer = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_up_proj=_DummyLinear(512, 1024),
                down_proj=_DummyLinear(512, 512),
            ),
            o_proj=_DummyLinear(512, 512),
            _ffn_npu_mxfp8=False,
        )
        mtp_model = SimpleNamespace(
            model=SimpleNamespace(layers=[mtp_layer]),
            fc=_DummyLinear(1024, 512),
        )
        self.assertEqual(npu_arch35_quantize_dspark_draft_model(mtp_model), 4)
        self.assertIsInstance(mtp_layer.o_proj.quant_method, NPUMXFP8LinearMethod)
        self.assertIsInstance(mtp_model.fc.quant_method, NPUMXFP8LinearMethod)
        fusion_env = getattr(envs, "SGLANG_NPU_ENABLE_MXFP8_FUSION", None)
        if True if fusion_env is None else bool(fusion_env.get()):
            self.assertTrue(mtp_layer._ffn_npu_mxfp8)

    def test_platform_hooks_and_dflash_candidate_logits(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUMXFP8LinearMethod,
            _has_online_mxfp8_cache,
        )
        from sglang.srt.models.dflash import (
            DFlashDecoderLayer,
            DFlashMLP,
            _is_npu_mxfp8_linear,
        )
        from sglang.srt.platforms import current_platform
        from sglang.srt.speculative.dflash_candidate_topk import (
            _project_candidate_logits,
        )

        torch.manual_seed(55)
        lm_head = nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16, device="npu")
        lm_head.quant_method = None
        draft = SimpleNamespace(logits_processor=SimpleNamespace(), lm_head=lm_head)

        with envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.override("draft"):
            current_platform.post_load_draft_model(draft)
            self.assertTrue(draft.logits_processor._is_draft_lm_head)
            self.assertTrue(_has_online_mxfp8_cache(lm_head.weight))

            # DFlash _project_candidate_logits with padded vocab tail (num_org=1000 < 1024)
            h = torch.randn(8, 512, dtype=torch.bfloat16, device="npu") * 0.5
            logits = _project_candidate_logits(
                h, lm_head, num_org=1000, use_quant_head=False
            )
            self.assertEqual(tuple(logits.shape), (8, 1024))
            self.assertTrue(torch.isneginf(logits[:, 1000:]).all())
            ref = F.linear(h, lm_head.weight[:1000])
            self.assertGreater(
                F.cosine_similarity(
                    logits[:, :1000].float().flatten(), ref.float().flatten(), dim=0
                ).item(),
                0.998,
            )

        lm_head2 = nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16, device="npu")
        lm_head2.quant_method = None
        draft2 = SimpleNamespace(logits_processor=SimpleNamespace(), lm_head=lm_head2)
        with envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.override("off"):
            current_platform.post_load_draft_model(draft2)
            self.assertFalse(_has_online_mxfp8_cache(lm_head2.weight))
            self.assertIsNone(
                current_platform.maybe_project_mxfp8_lm_head(h, lm_head2, is_draft=True)
            )

        # DFlash MXFP8 fusion guards: accept NPUMXFP8LinearMethod + BF16, reject Fp8LinearMethod / FP16.
        self.assertTrue(
            _is_npu_mxfp8_linear(SimpleNamespace(quant_method=NPUMXFP8LinearMethod()))
        )

        class _FakeFp8LinearMethod:
            @staticmethod
            def w8a8_block_fp8_linear():
                pass

        _FakeFp8LinearMethod.w8a8_block_fp8_linear.__name__ = "npu_w8a8_mxfp8_linear"
        self.assertFalse(
            _is_npu_mxfp8_linear(SimpleNamespace(quant_method=_FakeFp8LinearMethod()))
        )

        fake_mlp = SimpleNamespace(_enable_npu_swiglu_mx_quant=True)
        bf16_x = torch.randn(4, 512, dtype=torch.bfloat16, device="npu")
        fp16_x = bf16_x.to(torch.float16)
        self.assertTrue(DFlashMLP._can_run_npu_swiglu_mx_quant(fake_mlp, bf16_x))
        self.assertFalse(DFlashMLP._can_run_npu_swiglu_mx_quant(fake_mlp, fp16_x))

        fake_dec = SimpleNamespace(
            _fuse_attn_norm_mxfp8=True,
            _fuse_ffn_norm_mxfp8=True,
            self_attn=SimpleNamespace(qkv_proj=None),
            mlp=SimpleNamespace(gate_up_proj=None),
        )
        self.assertTrue(DFlashDecoderLayer._fuse_norm_ok(fake_dec, "ffn", bf16_x))
        self.assertFalse(DFlashDecoderLayer._fuse_norm_ok(fake_dec, "ffn", fp16_x))

    def test_native_bf16_verify_logits_and_sampling_ops(self):
        from sglang.kernels.ops.sampling import (
            argmax as sampling_argmax,
            softmax as sampling_softmax,
        )
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
            MarkovGreedyStep,
        )
        from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        torch.manual_seed(77)
        # 1. sampling.argmax supports BF16 and FP16 on NPU (dispatches row_argmax)
        for dt in (torch.bfloat16, torch.float16):
            logits = torch.randn(8, 8192, dtype=dt, device="npu")
            self.assertTrue(logits.is_cuda)
            ref = torch.argmax(logits, dim=-1)
            from sgl_kernel_npu.operators import sample as npu_sample

            with mock.patch.object(
                npu_sample, "row_argmax", wraps=npu_sample.row_argmax
            ) as spy:
                got = sampling_argmax(logits)
            self.assertGreaterEqual(spy.call_count, 1)
            self.assertEqual(got.dtype, torch.int64)
            self.assertTrue(torch.equal(got, ref))

        # 2. sampling.softmax returns float32 even for BF16 logits
        bf16_logits = torch.randn(4, 4096, dtype=torch.bfloat16, device="npu")
        probs = sampling_softmax(bf16_logits)
        self.assertEqual(probs.dtype, torch.float32)

        # 3. MarkovGreedyStep uses MXFP8 bias + markov_greedy_add_argmax_triton on arch35
        base = torch.randn(4, 8192, dtype=torch.bfloat16, device="npu") * 0.2
        prev_e = torch.randn(4, 512, dtype=torch.bfloat16, device="npu") * 0.2
        w2 = torch.randn(8192, 512, dtype=torch.bfloat16, device="npu") * 0.1
        # Plant a clear winner per row so MXFP8 quantization preserves argmax.
        winners = torch.tensor([17, 1024, 4099, 8001], device="npu")
        base[torch.arange(4, device="npu"), winners] += 10.0
        with envs.SGLANG_NPU_ARCH35_MXFP8_DSPARK_DRAFT.override(True):
            got_tok = MarkovGreedyStep.execute(
                base_logits=base, prev_embeds=prev_e, w2_weight=w2
            )
        self.assertTrue(torch.equal(got_tok, winners))

        # 4. LogitsProcessor native BF16 verify/draft logits & buffer borrowing
        lp = SimpleNamespace(
            vocab_size=8192,
            final_logit_softcapping=0.0,
            use_fp32_lm_head=False,
            use_fp32_lm_head_output=False,
            _is_draft_lm_head=False,
        )
        lp._borrow_native_logits_buffer = (
            LogitsProcessor._borrow_native_logits_buffer.__get__(lp, LogitsProcessor)
        )
        lp._keep_native_logits = LogitsProcessor._keep_native_logits.__get__(
            lp, LogitsProcessor
        )
        lp._copy_logits_to_buffer = LogitsProcessor._copy_logits_to_buffer.__get__(
            lp, LogitsProcessor
        )

        backing = torch.empty((4, 8192), dtype=torch.float32, device="npu")
        meta_verify = LogitsMetadata(
            forward_mode=ForwardMode.TARGET_VERIFY,
            next_token_logits_buffer=backing,
            return_logprob=False,
        )
        self.assertTrue(lp._keep_native_logits(meta_verify))
        borrowed = lp._borrow_native_logits_buffer((4, 8192), torch.bfloat16, backing)
        self.assertIsNotNone(borrowed)
        self.assertEqual(borrowed.dtype, torch.bfloat16)
        self.assertEqual(borrowed.data_ptr(), backing.data_ptr())
        borrowed.fill_(1.5)
        out = lp._copy_logits_to_buffer(borrowed, meta_verify, keep_native=True)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.data_ptr(), backing.data_ptr())

        # return_logprob=True must disable keep_native and cast to FP32.
        meta_logprob = LogitsMetadata(
            forward_mode=ForwardMode.TARGET_VERIFY,
            next_token_logits_buffer=backing,
            return_logprob=True,
        )
        self.assertFalse(lp._keep_native_logits(meta_logprob))
        out_fp32 = lp._copy_logits_to_buffer(
            torch.randn(4, 8192, dtype=torch.bfloat16, device="npu"),
            meta_logprob,
            keep_native=False,
        )
        self.assertEqual(out_fp32.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
