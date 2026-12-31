"""Test fixtures shared by the CUDA and PPU MegaMoE dispatch suites."""

import sys
from contextlib import ExitStack, contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend, mega_moe
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
)
from sglang.test.kernels.fp8_mega_moe import use_mega_moe_backend
from sglang.test.test_utils import CustomTestCase


class MegaMoEDispatchFixture(CustomTestCase):
    """Use small tensors and intercept vendor calls at the DeepGEMM boundary."""

    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(use_mega_moe_backend(None))
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        self.addCleanup(mega_moe._MEGA_MOE_SYMM_BUFFER.clear)
        self.deep_gemm = ModuleType("deep_gemm")
        self.deep_gemm.num_sms = 132
        self.deep_gemm.get_num_sms = MagicMock(
            side_effect=lambda: self.deep_gemm.num_sms
        )
        self.deep_gemm.set_num_sms = MagicMock(
            side_effect=lambda num_sms: setattr(self.deep_gemm, "num_sms", num_sms)
        )
        self.deep_gemm.destroy_localizer = MagicMock()

    @contextmanager
    def _buffer_collection(self):
        buffer = SimpleNamespace(buffer=SimpleNamespace(nbytes=16))
        events = []

        def allocate():
            events.append("allocate")
            return buffer

        model = SimpleNamespace(
            modules=lambda: [
                SimpleNamespace(experts=object(), mega_moe_buffer=allocate),
                SimpleNamespace(experts=object(), mega_moe_buffer=allocate),
                SimpleNamespace(),
            ]
        )
        forward = MagicMock()
        forward.wait_stream.side_effect = lambda stream: events.append("forward.wait")
        current = MagicMock()
        current.wait_stream.side_effect = lambda stream: events.append("current.wait")

        @contextmanager
        def stream_scope(stream):
            self.assertIs(stream, forward)
            events.append("enter")
            yield
            events.append("exit")

        with (
            patch.object(
                mega_moe,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: True),
            ),
            patch.object(mega_moe, "_use_amd_flydsl_mega_moe", return_value=False),
            patch.object(mega_moe, "is_mega_moe_experts_ready", return_value=True),
            patch.object(
                mega_moe, "_is_mega_moe_localization_enabled", return_value=False
            ),
            patch.object(mega_moe.logger, "info") as log,
            patch.object(
                torch.cuda, "current_stream", return_value=current
            ) as get_stream,
            patch.object(torch.cuda, "stream", side_effect=stream_scope),
        ):
            mega_moe.allocate_mega_moe_buffers(model, forward_stream=forward)
            yield events, log, get_stream, forward

    @staticmethod
    def _compressed_fp8_cases():
        from compressed_tensors.quantization import QuantizationStrategy

        for strategy in (
            QuantizationStrategy.CHANNEL,
            QuantizationStrategy.TENSOR,
            QuantizationStrategy.BLOCK,
        ):
            weight_quant = SimpleNamespace(
                strategy=strategy, block_structure=[128, 128], dynamic=False
            )
            input_quant = SimpleNamespace(
                strategy=(
                    QuantizationStrategy.TENSOR
                    if strategy == QuantizationStrategy.TENSOR
                    else QuantizationStrategy.TOKEN
                ),
                dynamic=True,
            )
            yield strategy, weight_quant, input_quant

    @contextmanager
    def _mxfp4_mega_moe_method(self, *, sail):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization import mxfp4

        with (
            patch.object(mxfp4, "_is_sail", sail),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
            patch.object(
                mxfp4,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(flashinfer_mxfp4_moe_precision="default")
                ),
            ),
        ):
            config = mxfp4.Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
            yield config.get_quant_method(
                MagicMock(spec=FusedMoE), "model.layers.0.experts"
            )

    @contextmanager
    def _reject_sail_imports(self):
        """CUDA-compatible device detection must not load the SAIL runtime."""
        import builtins

        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.startswith("sglang.srt.hardware_backend.sail"):
                raise AssertionError(f"CUDA path imported {name}")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            yield

    @staticmethod
    def _mega_gate_moe(hash_routing=False):
        with get_context().override_server_args():
            topk = TopK(
                top_k=2,
                layer_id=0,
                scoring_func="sqrtsoftplus",
                renormalize=True,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=False,
            )
        moe = SimpleNamespace(
            config=SimpleNamespace(
                model_type="deepseek_v41", hidden_size=256, num_experts_per_tok=2
            ),
            gate=SimpleNamespace(weight=torch.zeros((8, 256), dtype=torch.bfloat16)),
            topk=topk,
            is_hash=False,
            num_fused_shared_experts=0,
            layer_id=0,
            routed_scaling_factor=2.0,
            routed_scaling_factor_fused_in_topk=False,
        )
        moe.gate.e_score_correction_bias = torch.tensor(
            [4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        moe.gate.e_score_correction_bias_vl = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0]
        )
        moe.topk.topk_config.sqrtsoftplus_log1p = True
        moe.topk.enable_waterfill = False
        moe.mega_gate_supported = True
        if hash_routing:
            moe.is_hash = True
            moe.gate.e_score_correction_bias = None
            moe.topk = SimpleNamespace(
                enable_waterfill=False,
                topk=2,
                num_shared_topk_slots=0,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=False,
                score_func="sqrtsoftplus",
                tid2eid=torch.tensor([[6, 7]] * 100, dtype=torch.int32),
            )
        return moe

    @contextmanager
    def _mega_gate_env(self):
        with (
            get_context().override_server_args(
                model_path="dummy", enable_deterministic_inference=False
            ),
            get_parallel().override(moe_ep_rank=0),
        ):
            yield

    @staticmethod
    def _kimi_situ_dispatch(moe_cls, runtime, mma_type, num_tokens):
        """Run the actual Kimi method and expose its inputs and output for both backends."""
        buffer = SimpleNamespace(
            x=torch.ones(1, 4),
            x_sf=object(),
            topk_idx=torch.zeros(1, 2, dtype=torch.int32),
            topk_weights=torch.ones(1, 2),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            moe_runner_config=SimpleNamespace(
                gemm1_alpha=3.0,
                gemm1_clamp_limit=17.0,
            ),
            should_fuse_routed_scaling_factor_in_topk=True,
        )
        owner = SimpleNamespace(
            experts=experts,
            _mega_top_k=2,
            moe_hidden_size=4,
            _mega_intermediate_size=8,
        )
        topk_output = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1]], dtype=torch.int32),
            topk_weights=torch.tensor([[0.6, 0.4]]),
        )
        owner._mega_moe_buffer = moe_cls._mega_moe_buffer.__get__(owner)
        parallel_owner = sys.modules[moe_cls.__module__]
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.mega_moe_pre_dispatch = MagicMock()
        deep_gemm.fp4_fp4_mega_moe = MagicMock()
        deep_gemm.fp8_fp4_mega_moe = MagicMock()
        deep_gemm.bf16_fp4_mega_moe = MagicMock()
        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(
                runtime, "_mega_moe_mma_type", return_value=mma_type
            ) as select_type,
            patch.object(
                runtime, "_get_mega_moe_symm_buffer", return_value=buffer
            ) as get_buffer,
            patch.object(
                runtime,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            patch.object(
                parallel_owner,
                "get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_group=SimpleNamespace(device_group=object())
                ),
            ),
            patch(
                "sglang.kernels.ops.moe.dsv4.mega_moe_pre_dispatch"
            ) as triton_dispatch,
        ):
            result = moe_cls._forward_mega_experts(
                owner,
                torch.zeros((num_tokens, 4), dtype=torch.bfloat16),
                topk_output,
            )
        return (
            result,
            experts,
            buffer,
            deep_gemm,
            select_type,
            get_buffer,
            triton_dispatch,
        )
