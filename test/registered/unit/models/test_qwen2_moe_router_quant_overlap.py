"""CPU unit tests for Qwen2MoeSparseMoeBlock routed-input quant overlap."""

import dataclasses
import unittest
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.layers.moe.topk import BypassedTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.models import qwen2_moe
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_fake_moe(overlap_spec, seen_pre_quant, *, shared_expert=object()):
    alt_event = object()
    cur_event = object()
    waits = []
    alt_stream = SimpleNamespace(
        wait_stream=lambda s: waits.append(("alt_wait", s)),
        record_event=lambda: alt_event,
    )
    cur_stream = SimpleNamespace(
        wait_stream=lambda s: waits.append(("cur_wait", s)),
        record_event=lambda: cur_event,
    )

    class _ExpertsCallable:
        def __init__(self):
            self.w13_input_scale_quant = torch.tensor([1.0], dtype=torch.float32)

        def __call__(self, h, topk, pre_quant_input=None):
            seen_pre_quant.append(("normal", pre_quant_input))
            return torch.zeros(h.shape, dtype=h.dtype)

        def forward_deferred_finalize(self, h, topk, pre_quant_input=None):
            seen_pre_quant.append(("deferred", pre_quant_input))
            return SimpleNamespace(gemm2_out=torch.zeros(h.shape, dtype=h.dtype))

    moe = SimpleNamespace(
        alt_stream=alt_stream,
        shared_expert=shared_expert,
        shared_expert_gate=None,
        supports_deferred_finalize=True,
        enable_shared_expert_fusion=False,
        _tiny_router_max_tokens=0,
        _tiny_router_align=32,
        _router_quant_overlap_spec=overlap_spec,
        gate=lambda h: (torch.zeros(h.shape[0], 4), None),
        topk=lambda h, logits: BypassedTopKOutput(
            hidden_states=h,
            raw_router_logits=logits,
            topk_config=None,
        ),
        experts=_ExpertsCallable(),
        _forward_shared_experts=lambda h, apply_gate=True: torch.zeros(
            h.shape, dtype=h.dtype
        ),
        _gate_shared_output_out_of_place=lambda h, s: s,
    )
    moe._can_overlap_router_quant = partial(
        qwen2_moe.Qwen2MoeSparseMoeBlock._can_overlap_router_quant, moe
    )
    moe._pre_quant_routed_input = partial(
        qwen2_moe.Qwen2MoeSparseMoeBlock._pre_quant_routed_input, moe
    )
    moe._forward_router_experts = partial(
        qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts, moe
    )
    return moe, cur_stream, alt_stream, cur_event, alt_event, waits


def _cpu_context():
    return (
        get_context().override_server_args(model_path="dummy", device="cpu"),
        get_parallel().override(
            tp_size=1,
            tp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=1,
            moe_tp_rank=0,
        ),
    )


def _make_block(hidden_size=256, num_experts=8, top_k=2):
    """A real single-GPU Qwen MoE block on CPU (unquantized FusedMoE experts)."""
    config = SimpleNamespace(
        model_type="qwen2_moe",
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        hidden_act="silu",
    )
    server_args, parallel = _cpu_context()
    with server_args, parallel:
        return qwen2_moe.Qwen2MoeSparseMoeBlock(layer_id=0, config=config)


def _make_quant_methods():
    server_args, parallel = _cpu_context()
    with (
        server_args,
        parallel,
        patch.object(
            modelopt_quant,
            "get_platform",
            return_value=SimpleNamespace(is_blackwell=True),
        ),
    ):
        fp8 = Fp8MoEMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )
        nvfp4 = modelopt_quant.ModelOptNvFp4FusedMoEMethod(
            SimpleNamespace(use_per_token_activation=False, is_w4a16=False)
        )
    # The TRTLLM-Gen runner is what Blackwell resolves for these checkpoints.
    fp8.get_moe_runner_backend = lambda _: MoeRunnerBackend.FLASHINFER_TRTLLM
    nvfp4.get_moe_runner_backend = lambda _: MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED
    return fp8, nvfp4


def _make_experts(quant_method, hidden_size=256):
    server_args, parallel = _cpu_context()
    with server_args, parallel, patch.object(quant_method, "create_weights"):
        experts = FusedMoE(
            num_experts=8,
            top_k=2,
            hidden_size=hidden_size,
            intermediate_size=32,
            layer_id=0,
            quant_method=quant_method,
        )
    # What the TRTLLM-Gen NVFP4 weights would set.
    experts.trtllm_padded_hidden_size = None
    experts.w13_input_scale_quant = torch.tensor([1.0], dtype=torch.float32)
    return experts


def _make_spec_probe_moe(quant_method):
    moe = _make_block()
    moe.alt_stream = object()
    moe.experts = _make_experts(quant_method)
    return moe, moe.experts


class TestQwen4Router(CustomTestCase):
    def test_reference_router_scope(self):
        config = SimpleNamespace(
            model_type="qwen4_moe_text", hidden_size=2048, num_experts=256
        )
        mixed = SimpleNamespace(get_name=lambda: "modelopt_mixed")
        fp8 = SimpleNamespace(get_name=lambda: "fp8")
        use_reference = qwen2_moe._requires_reference_router
        with patch.object(qwen2_moe, "get_mm") as get_mm:
            get_mm.return_value.disable_multimodal = False
            self.assertTrue(use_reference(config, mixed))
            get_mm.return_value.disable_multimodal = True
            self.assertFalse(use_reference(config, mixed))
        self.assertFalse(use_reference(config, fp8))
        self.assertFalse(use_reference(config, None))
        config.hidden_size = 2560
        self.assertFalse(use_reference(config, mixed))
        config.hidden_size = 2048
        config.model_type = "qwen3_5_moe_text"
        self.assertFalse(use_reference(config, mixed))

        config.model_type = "clover_moe"
        config.moe_block_coreset_enabled = True
        self.assertTrue(use_reference(config, None))
        config.moe_block_coreset_enabled = False
        self.assertFalse(use_reference(config, None))


class TestQwen2MoeRouterQuantOverlap(CustomTestCase):
    def test_fp8_group_overlap_deferred_and_normal_streams(self):
        x = torch.ones(4, 128, dtype=torch.bfloat16)
        fake_fp8 = flashinfer_trtllm.Fp8GroupQuantInputPreQuant(
            torch.zeros(4, 128, dtype=torch.float8_e4m3fn),
            torch.ones(1, 4, dtype=torch.float32),
        )
        seen = []
        moe, cur_stream, alt_stream, cur_event, alt_event, waits = _make_fake_moe(
            ("fp8_group", 128), seen
        )

        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(
                qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(
                flashinfer_trtllm,
                "quantize_fp8_group_input",
                return_value=fake_fp8,
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=True
            )
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=False
            )

        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][0], "deferred")
        self.assertIsInstance(seen[0][1], flashinfer_trtllm.Fp8GroupQuantInputPreQuant)
        self.assertIs(seen[0][1].ready, alt_event)

        self.assertEqual(seen[1][0], "normal")
        self.assertIsInstance(seen[1][1], flashinfer_trtllm.Fp8GroupQuantInputPreQuant)
        self.assertIs(seen[1][1].ready, cur_event)
        self.assertEqual(
            waits,
            [
                ("alt_wait", cur_stream),
                ("cur_wait", alt_stream),
                ("alt_wait", cur_stream),
                ("cur_wait", alt_stream),
            ],
        )

    def test_nvfp4_static_and_per_token_and_piecewise_skip(self):
        x = torch.ones(2, 64, dtype=torch.bfloat16)
        fake_static = flashinfer_trtllm.Nvfp4InputPreQuant(
            torch.zeros(2, 32, dtype=torch.uint8),
            torch.zeros(2, 4, dtype=torch.uint8),
        )
        fake_pt = flashinfer_trtllm.Nvfp4PerTokenInputPreQuant(
            torch.zeros(2, 32, dtype=torch.uint8),
            torch.zeros(2, 4, dtype=torch.uint8),
            torch.ones(2, dtype=torch.float32),
        )
        seen = []
        moe, cur_stream, _, _, alt_event, _ = _make_fake_moe(
            ("nvfp4_static", None), seen
        )

        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(
                qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_static_input",
                return_value=fake_static,
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=True
            )

        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0][1], flashinfer_trtllm.Nvfp4InputPreQuant)
        self.assertIs(seen[0][1].ready, alt_event)

        seen.clear()
        moe._router_quant_overlap_spec = ("nvfp4_per_token", None)
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(
                qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_per_token_input",
                return_value=fake_pt,
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=True
            )
        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0][1], flashinfer_trtllm.Nvfp4PerTokenInputPreQuant)
        self.assertIs(seen[0][1].ready, alt_event)

        # Under TC piecewise CUDA graph, pre_quant must be skipped.
        seen.clear()
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_per_token_input",
                side_effect=AssertionError("should not pre-quant under TC piecewise"),
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=True
            )
        self.assertEqual(seen, [("deferred", None)])

    def test_resolve_spec_accepts_and_rejects_configurations(self):
        fp8_method, nvfp4_method = _make_quant_methods()
        moe, experts = _make_spec_probe_moe(fp8_method)

        with (
            patch.object(qwen2_moe, "_is_cuda", True),
            patch.object(qwen2_moe, "_is_hip", False),
            patch.object(
                qwen2_moe,
                "get_platform",
                return_value=SimpleNamespace(is_blackwell=True),
            ),
            patch.object(
                qwen2_moe,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(enable_paged_experts=False)
                ),
            ),
            patch.object(
                qwen2_moe,
                "get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
            ),
        ):
            resolve = (
                qwen2_moe.Qwen2MoeSparseMoeBlock._resolve_router_quant_overlap_spec
            )
            self.assertEqual(resolve(moe), ("fp8_group", 128))

            fp8_method.use_mxfp8 = True
            self.assertFalse(resolve(moe))
            fp8_method.use_mxfp8 = False

            experts.dispatcher.fp4_allgather = True
            self.assertFalse(resolve(moe))
            experts.dispatcher.fp4_allgather = False

            moe.experts = experts = _make_experts(nvfp4_method)
            self.assertEqual(resolve(moe), ("nvfp4_static", None))

            nvfp4_method.quant_config.use_per_token_activation = True
            self.assertEqual(resolve(moe), ("nvfp4_per_token", None))

            experts.trtllm_padded_hidden_size = 512
            self.assertFalse(resolve(moe))

    def test_consume_pre_quant_ready_waits_and_records_streams(self):
        events = []
        recorded = []

        class _TensorStub:
            def __init__(self, tag):
                self.tag = tag

            def record_stream(self, stream):
                recorded.append((self.tag, stream))

        cur_stream = SimpleNamespace(wait_event=lambda ev: events.append(ev))
        ready_ev = object()
        pre_quant = flashinfer_trtllm.Fp8GroupQuantInputPreQuant(
            _TensorStub("q"), _TensorStub("sf"), ready=ready_ev
        )
        with patch.object(torch.cuda, "current_stream", return_value=cur_stream):
            flashinfer_trtllm._consume_pre_quant_ready(
                pre_quant, pre_quant.x_q, pre_quant.x_sf_t
            )
            flashinfer_trtllm._consume_pre_quant_ready(
                pre_quant._replace(ready=None), pre_quant.x_q, pre_quant.x_sf_t
            )

        self.assertEqual(events, [ready_ev])
        self.assertEqual(recorded, [("q", cur_stream), ("sf", cur_stream)])

    def test_tiny_router_disables_pdl_only_when_pre_quant_active(self):
        """tiny_gemm_bf16 triggers PDL before its store epilogue, so it must
        disable PDL when pre_quant runs concurrently and keep PDL otherwise."""
        from sglang.kernels.ops.gemm import tiny_gemm as tiny_gemm_mod

        fake_x = SimpleNamespace(
            shape=(16, 128),
            dtype=torch.bfloat16,
            ndim=2,
            is_cuda=True,
            is_contiguous=lambda: True,
            data_ptr=lambda: 64,
            clone=lambda: fake_x,
        )
        fake_w = SimpleNamespace(
            dtype=torch.bfloat16,
            is_contiguous=lambda: True,
            data_ptr=lambda: 64,
        )
        fake_fp8 = flashinfer_trtllm.Fp8GroupQuantInputPreQuant(
            torch.zeros(16, 128, dtype=torch.float8_e4m3fn),
            torch.ones(1, 16, dtype=torch.float32),
        )
        trace = []
        seen = []
        moe, cur_stream, alt_stream, cur_event, alt_event, _ = _make_fake_moe(
            ("fp8_group", 128), seen
        )
        moe._tiny_router_max_tokens = 16
        moe.gate = SimpleNamespace(weight=fake_w)
        alt_stream.wait_stream = lambda s: trace.append(("alt_wait", s is cur_stream))

        def record_event(label, event):
            trace.append((label,))
            return event

        alt_stream.record_event = partial(record_event, "record_event", alt_event)
        cur_stream.record_event = partial(record_event, "cur_record_event", cur_event)
        cur_stream.wait_stream = lambda s: trace.append(("cur_wait", s is alt_stream))

        def _fake_quant(h, block_k):
            trace.append(("pre_quant", block_k))
            return fake_fp8

        def _fake_tiny_gemm(x, w, *, out_dtype=None, enable_pdl=None):
            trace.append(("tiny_gemm", enable_pdl))
            return torch.zeros(x.shape[0], 4, dtype=out_dtype)

        exec_cfg = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(
                qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            patch.object(
                qwen2_moe, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(qwen2_moe, "get_exec", return_value=exec_cfg),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(
                flashinfer_trtllm, "quantize_fp8_group_input", side_effect=_fake_quant
            ),
            patch.object(tiny_gemm_mod, "tiny_gemm_bf16", side_effect=_fake_tiny_gemm),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, fake_x, defer_finalize=True
            )
            self.assertEqual(
                trace,
                [
                    ("alt_wait", True),
                    ("pre_quant", 128),
                    ("record_event",),
                    ("tiny_gemm", False),
                    ("cur_wait", True),
                ],
            )
            self.assertEqual(len(seen), 1)
            self.assertIs(seen[0][1].ready, alt_event)

            trace.clear()
            seen.clear()
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, fake_x, defer_finalize=False
            )
            self.assertEqual(
                trace,
                [
                    ("alt_wait", True),
                    ("pre_quant", 128),
                    ("cur_record_event",),
                    ("tiny_gemm", False),
                    ("cur_wait", True),
                ],
            )
            self.assertEqual(len(seen), 1)
            self.assertIs(seen[0][1].ready, cur_event)

        # With overlap disabled, pre_quant is None and tiny_gemm keeps enable_pdl=True.
        trace.clear()
        seen.clear()
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(False),
            patch.object(
                qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            patch.object(
                qwen2_moe, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(qwen2_moe, "get_exec", return_value=exec_cfg),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(tiny_gemm_mod, "tiny_gemm_bf16", side_effect=_fake_tiny_gemm),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, fake_x, defer_finalize=True
            )

        self.assertEqual(
            trace,
            [
                ("alt_wait", True),
                ("tiny_gemm", True),
                ("cur_wait", True),
            ],
        )
        self.assertEqual(seen, [("deferred", None)])

    def test_tiny_gemm_use_pdl_respects_override(self):
        from sglang.kernels.ops.gemm import tiny_gemm as tiny_gemm_mod

        with patch.object(tiny_gemm_mod, "is_arch_support_pdl", return_value=True):
            self.assertTrue(tiny_gemm_mod._use_pdl(None))
            self.assertTrue(tiny_gemm_mod._use_pdl(True))
            self.assertFalse(tiny_gemm_mod._use_pdl(False))

        with patch.object(tiny_gemm_mod, "is_arch_support_pdl", return_value=False):
            self.assertFalse(tiny_gemm_mod._use_pdl(None))
            self.assertFalse(tiny_gemm_mod._use_pdl(True))
            self.assertFalse(tiny_gemm_mod._use_pdl(False))

    def test_forward_router_experts_omits_pre_quant_kwarg_when_none(self):
        calls = []

        class _TwoArgExperts:
            def __call__(self, hidden_states, topk_output):
                calls.append((hidden_states, topk_output))
                return hidden_states

        moe = _make_block()
        hs = torch.zeros(2, 256)
        with (
            patch.object(moe.topk, "forward", lambda x, logits: SimpleNamespace()),
            patch.object(moe.experts, "forward", _TwoArgExperts()),
        ):
            out = moe._forward_router_experts(hs, defer_finalize=False, pre_quant=None)
        self.assertIs(out, hs)
        self.assertEqual(len(calls), 1)

    def test_can_fuse_finalize_gate_guards_a2a_and_torch_compile(self):
        from sglang.srt.layers.moe.topk import TopKOutputFormat

        # The Qwen4-35B routed shape the fused finalize-gate kernel is built for.
        moe = _make_block(hidden_size=2048, num_experts=256, top_k=8)
        # What the Blackwell TRTLLM-Gen FP8 runner and its logits TopK set.
        moe.experts.supports_deferred_finalize = True
        moe.topk.topk_config = dataclasses.replace(
            moe.topk.topk_config, output_format=TopKOutputFormat.BYPASSED
        )
        hs = torch.zeros(2, 2048, dtype=torch.bfloat16)

        with (
            patch.object(qwen2_moe, "_is_cuda", True),
            patch.object(
                qwen2_moe,
                "get_flags",
                return_value=SimpleNamespace(
                    capture=SimpleNamespace(enable_torch_compile=False)
                ),
            ),
            patch.object(torch.compiler, "is_compiling", return_value=False),
        ):
            self.assertTrue(
                moe._can_fuse_finalize_gate(
                    hs, use_fused_gate=True, defer_finalize=False
                )
            )
            moe.moe_a2a_backend = MoeA2ABackend.DEEPEP
            self.assertFalse(
                moe._can_fuse_finalize_gate(
                    hs, use_fused_gate=True, defer_finalize=False
                )
            )
            moe.moe_a2a_backend = MoeA2ABackend.NONE

        with (
            patch.object(qwen2_moe, "_is_cuda", True),
            patch.object(
                qwen2_moe,
                "get_flags",
                return_value=SimpleNamespace(
                    capture=SimpleNamespace(enable_torch_compile=True)
                ),
            ),
            patch.object(torch.compiler, "is_compiling", return_value=False),
        ):
            self.assertFalse(
                moe._can_fuse_finalize_gate(
                    hs, use_fused_gate=True, defer_finalize=False
                )
            )

    def test_fp8_deferred_finalize_is_limited_to_qwen4_35b(self):
        for hidden, experts, top_k, expected in (
            (2048, 256, 8, True),
            (2560, 512, 10, False),
        ):
            config = SimpleNamespace(
                model_type="qwen4_exp_text",
                hidden_size=hidden,
                num_experts=experts,
                num_experts_per_tok=top_k,
            )
            self.assertEqual(
                qwen2_moe._supports_qwen4_fp8_deferred_finalize(config), expected
            )

    def test_init_maps_unsupported_finalize_gate_modes_to_off(self):
        from sglang.srt.environ import QwenMoeFinalizeGateMode

        for is_cuda, mode, expected in (
            (True, QwenMoeFinalizeGateMode.TRITON, QwenMoeFinalizeGateMode.TRITON),
            (True, QwenMoeFinalizeGateMode.CUDA, QwenMoeFinalizeGateMode.CUDA),
            (True, 3, QwenMoeFinalizeGateMode.OFF),
            (False, QwenMoeFinalizeGateMode.TRITON, QwenMoeFinalizeGateMode.OFF),
        ):
            with (
                patch.object(qwen2_moe, "_is_cuda", is_cuda),
                envs.SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE.override(mode),
            ):
                moe = _make_block()
            self.assertEqual(moe._finalize_gate_mode, expected)

    def test_forward_checks_finalize_gate_mode_before_eligibility(self):
        from sglang.srt.environ import QwenMoeFinalizeGateMode

        class _Stop(Exception):
            pass

        def stop(*args, **kwargs):
            raise _Stop

        eligibility = []
        moe = SimpleNamespace(
            _use_mega_moe=False,
            moe_a2a_backend=SimpleNamespace(
                **{
                    name: (lambda: False)
                    for name in (
                        "is_deepep",
                        "is_ascend_ops",
                        "is_deepep_v2",
                        "is_mori",
                        "is_ascend_fuseep",
                    )
                }
            ),
            shared_expert_gate=SimpleNamespace(),
            alt_stream=None,
            _can_fuse_finalize_gate=lambda *a, **k: eligibility.append(1) or False,
            _forward_shared_experts=stop,
        )
        hs = torch.zeros(2, 2048, dtype=torch.bfloat16)
        for mode, calls in (
            (QwenMoeFinalizeGateMode.OFF, 0),
            (QwenMoeFinalizeGateMode.TRITON, 1),
            (QwenMoeFinalizeGateMode.CUDA, 1),
        ):
            eligibility.clear()
            moe._finalize_gate_mode = mode
            with self.assertRaises(_Stop):
                qwen2_moe.Qwen2MoeSparseMoeBlock.forward(moe, hs)
            self.assertEqual(len(eligibility), calls)

        # Qwen3.8 can fuse independently of the Qwen4 mode.
        moe._finalize_gate_mode = QwenMoeFinalizeGateMode.OFF
        moe.topk = qwen2_moe.TopK(
            top_k=10,
            layer_id=0,
            is_draft=False,
            shared_experts=SharedExpertsConfig(),
            output_format=qwen2_moe.TopKOutputFormat.BYPASSED,
        )
        moe._forward_shared_experts = lambda *a, **k: None

        def check(
            *,
            expected,
            supports_deferred_finalize=True,
            a2a=False,
            capture_tokens=None,
            tokens=1,
            compile_enabled=False,
        ):
            hs = torch.zeros(tokens, 2560, dtype=torch.bfloat16)
            moe.supports_deferred_finalize = supports_deferred_finalize
            moe.topk.leave_torch_compile()
            if capture_tokens is not None:
                moe.topk.enter_torch_compile(num_tokens=capture_tokens)
            moe.moe_a2a_backend.is_none = lambda: not a2a
            observed = []

            def routed(hidden_states, *, defer_finalize):
                observed.append(defer_finalize)
                raise _Stop

            moe._forward_router_experts = routed
            with (
                patch.object(qwen2_moe, "_is_cuda", True),
                patch.object(
                    qwen2_moe,
                    "get_flags",
                    return_value=SimpleNamespace(
                        capture=SimpleNamespace(
                            enable_torch_compile=compile_enabled
                            or capture_tokens is not None
                        )
                    ),
                ),
                self.assertRaises(_Stop),
            ):
                qwen2_moe.Qwen2MoeSparseMoeBlock.forward(moe, hs)
            self.assertEqual(observed, [expected])

        check(expected=True)
        check(supports_deferred_finalize=False, expected=False)
        check(a2a=True, expected=False)
        check(capture_tokens=1, expected=False)
        check(tokens=2, capture_tokens=1, expected=False)
        check(tokens=8, compile_enabled=True, expected=True)
        check(tokens=8, capture_tokens=8, expected=True)
        check(compile_enabled=True, expected=True)

    def test_gated_shared_expert_skips_folding_for_memory_saver_or_lora(self):
        # BF16 weights, so only the memory saver or LoRA can stop the folding.
        moe = _make_block().to(torch.bfloat16)
        for saver, enabled, paths in (
            (True, False, None),
            (False, True, None),
            (False, False, ["adapter"]),
        ):
            with (
                self.subTest(saver=saver, enabled=enabled, paths=paths),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                patch.object(
                    qwen2_moe,
                    "get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_memory_saver=saver)
                    ),
                ),
                patch.object(
                    qwen2_moe,
                    "get_lora",
                    return_value=SimpleNamespace(enable_lora=enabled, lora_paths=paths),
                ),
            ):
                self.assertFalse(moe._gated_shared_expert_ready())
                self.assertIsNone(moe._gated_gate_up_weight)


if __name__ == "__main__":
    unittest.main()
