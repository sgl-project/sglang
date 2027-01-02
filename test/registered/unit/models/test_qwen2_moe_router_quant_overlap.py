"""CPU unit tests for Qwen2MoeSparseMoeBlock routed-input quant overlap."""

import unittest
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.layers.moe.topk import BypassedTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.models import qwen2_moe
from sglang.srt.runtime_context import get_context, get_parallel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_fake_moe(overlap_spec, seen_pre_quant):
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
        shared_expert=object(),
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


def _make_block(hidden_size=256):
    """A real single-GPU Qwen MoE block on CPU (unquantized FusedMoE experts)."""
    config = SimpleNamespace(
        model_type="qwen2_moe",
        hidden_size=hidden_size,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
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
            ) as piecewise,
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_static_input",
                return_value=fake_static,
            ),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_per_token_input",
                return_value=fake_pt,
            ) as per_token,
        ):
            forward = qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream
            forward(moe, x, defer_finalize=True)
            moe._router_quant_overlap_spec = ("nvfp4_per_token", None)
            forward(moe, x, defer_finalize=True)
            piecewise.return_value = True
            forward(moe, x, defer_finalize=True)

        per_token.assert_called_once_with(x)
        self.assertIsInstance(seen[0][1], flashinfer_trtllm.Nvfp4InputPreQuant)
        self.assertIsInstance(seen[1][1], flashinfer_trtllm.Nvfp4PerTokenInputPreQuant)
        self.assertEqual(
            seen,
            [
                ("deferred", fake_static._replace(ready=alt_event)),
                ("deferred", fake_pt._replace(ready=alt_event)),
                ("deferred", None),
            ],
        )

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
        q, sf = _TensorStub("q"), _TensorStub("sf")
        with patch.object(torch.cuda, "current_stream", return_value=cur_stream):
            flashinfer_trtllm._consume_pre_quant_ready(ready_ev, q, sf)
            flashinfer_trtllm._consume_pre_quant_ready(None, q, sf)

        self.assertEqual(events, [ready_ev])
        self.assertEqual(recorded, [("q", cur_stream), ("sf", cur_stream)])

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


if __name__ == "__main__":
    unittest.main()
