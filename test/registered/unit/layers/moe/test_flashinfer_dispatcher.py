import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
    FlashinferCombineInput,
    FlashinferDispatcher,
    _WorkspaceNamespace,
)
from sglang.srt.layers.moe.topk import (
    BypassedTopKOutput,
    StandardTopKOutput,
    TopKConfig,
)
from sglang.srt.layers.moe.utils import FlashinferA2ADispatchType
from sglang.srt.runtime_context import get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _RecordingCommunication:
    def dispatch(
        self,
        hidden_states,
        topk_ids,
        topk_weights=None,
        *,
        hidden_states_scale=None,
        **_kwargs,
    ):
        self.hidden_states = hidden_states
        self.hidden_states_scale = hidden_states_scale
        self.topk_ids = topk_ids
        self.topk_weights = topk_weights
        return SimpleNamespace(
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )


class _Transport(_RecordingCommunication):
    """A megakernel's all-to-all for one round."""

    def __init__(self, *, quantizes_nvfp4):
        self.quantizes_nvfp4 = quantizes_nvfp4

    def dispatch(self, hidden_states, topk_ids, topk_weights=None, **kwargs):
        self.kwargs = kwargs
        return super().dispatch(hidden_states, topk_ids, topk_weights, **kwargs)

    def combine(self, hidden_states):
        return hidden_states + 1


def _topk(rows):
    return StandardTopKOutput(
        topk_weights=torch.full((rows, 2), 0.5, dtype=torch.float32),
        topk_ids=torch.zeros((rows, 2), dtype=torch.int32),
        router_logits=None,
    )


def _make_dispatcher(*, dispatch_type, max_num_tokens, quant_config):
    dispatcher = object.__new__(FlashinferDispatcher)
    dispatcher.runner_backend = None
    dispatcher.dispatch_type = dispatch_type
    dispatcher.hidden_size = 128
    dispatcher.max_num_tokens = max_num_tokens
    dispatcher.ep_size = 1
    dispatcher.invalid_token_expert_id = 8
    dispatcher.payload_in_workspace = False
    dispatcher.quant_config = quant_config
    dispatcher.moe_a2a = _RecordingCommunication()
    dispatcher.decode_a2a_namespace = _WorkspaceNamespace.DECODE
    dispatcher.sp_prefill_moe_a2a = None
    return dispatcher


def _dispatch_without_dp(*, dispatcher, hidden_states, topk_output):
    with (
        patch(
            "sglang.srt.layers.moe.token_dispatcher.flashinfer.get_dp_global_num_tokens",
            return_value=None,
        ),
        patch(
            "sglang.srt.layers.moe.token_dispatcher.flashinfer.is_dp_attention_enabled",
            return_value=False,
        ),
    ):
        return dispatcher.dispatch(hidden_states=hidden_states, topk_output=topk_output)


class TestFlashinferDispatcher(CustomTestCase):
    def test_empty_mxfp8_dispatch_uses_same_payload_dtype_as_nonempty_rank(self):
        dispatcher = _make_dispatcher(
            dispatch_type=FlashinferA2ADispatchType.MXFP8,
            max_num_tokens=0,
            quant_config={"use_mxfp8": True},
        )
        topk_output = StandardTopKOutput(
            topk_weights=torch.empty((0, 1), dtype=torch.float32),
            topk_ids=torch.empty((0, 1), dtype=torch.int32),
            router_logits=None,
        )

        output = _dispatch_without_dp(
            dispatcher=dispatcher,
            hidden_states=torch.empty((0, 128), dtype=torch.bfloat16),
            topk_output=topk_output,
        )

        moe_a2a = dispatcher.moe_a2a
        self.assertEqual(
            [
                moe_a2a.hidden_states.dtype,
                moe_a2a.hidden_states_scale.dtype,
                moe_a2a.topk_ids.dtype,
                moe_a2a.topk_weights.dtype,
            ],
            [torch.float8_e4m3fn, torch.uint8, torch.int32, torch.float32],
        )
        self.assertEqual(output.hidden_states.dtype, torch.float8_e4m3fn)
        self.assertEqual(output.hidden_states_scale.dtype, torch.uint8)

    def test_int64_expert_ids_reach_moe_a2a_as_int32(self):
        """Expert IDs reach the A2A as int32 even when routing emits int64,
        as static EP dispatch does; FlashInfer's kernel rejects any other dtype."""
        dispatcher = _make_dispatcher(
            dispatch_type=FlashinferA2ADispatchType.BF16,
            max_num_tokens=4,
            quant_config={},
        )
        topk_ids = torch.tensor([[0, 5], [7, 2], [3, 3]], dtype=torch.int64)
        topk_output = StandardTopKOutput(
            topk_weights=torch.full((3, 2), 0.5, dtype=torch.float32),
            topk_ids=topk_ids,
            router_logits=None,
        )

        _dispatch_without_dp(
            dispatcher=dispatcher,
            hidden_states=torch.zeros((3, 128), dtype=torch.bfloat16),
            topk_output=topk_output,
        )

        moe_a2a = dispatcher.moe_a2a
        self.assertEqual(moe_a2a.topk_ids.dtype, torch.int32)
        self.assertTrue(torch.equal(moe_a2a.topk_ids, topk_ids.to(torch.int32)))

    def test_bypassed_topk_is_routed_before_moe_a2a(self):
        """Runners that fuse routing hand over bypassed top-k; the A2A still
        needs explicit expert IDs and weights, so routing must run first."""
        dispatcher = _make_dispatcher(
            dispatch_type=FlashinferA2ADispatchType.BF16,
            max_num_tokens=4,
            quant_config={},
        )
        hidden_states = torch.zeros((3, 128), dtype=torch.bfloat16)
        router_logits = torch.tensor(
            [[0.1, 3.0, 0.2, 2.0], [5.0, 0.0, 4.0, 0.1], [0.0, 0.1, 0.2, 9.0]]
        )
        logical_to_physical = torch.tensor([2, 0, 3, 1])
        topk_output = BypassedTopKOutput(
            hidden_states=hidden_states,
            raw_router_logits=router_logits,
            topk_config=TopKConfig(top_k=2, torch_native=True),
            expert_location_dispatch_info=ExpertLocationDispatchInfo(
                ep_dispatch_algorithm="static",
                partial_logical_to_rank_dispatch_physical_map=logical_to_physical,
                partial_logical_to_all_physical_map=logical_to_physical[:, None],
                partial_logical_to_all_physical_map_num_valid=torch.ones(
                    4, dtype=torch.int64
                ),
                num_physical_experts=4,
            ),
        )

        _dispatch_without_dp(
            dispatcher=dispatcher,
            hidden_states=hidden_states,
            topk_output=topk_output,
        )

        moe_a2a = dispatcher.moe_a2a
        expert_ids = moe_a2a.topk_ids
        self.assertEqual(expert_ids.dtype, torch.int32)
        self.assertEqual(
            expert_ids.sort(dim=-1).values.tolist(), [[0, 1], [2, 3], [1, 3]]
        )
        self.assertEqual(moe_a2a.topk_weights.shape, (3, 2))


class TestMegakernelA2ATransport(CustomTestCase):
    """A covered megakernel step's slot supplies the all-to-all of a dispatch round:
    the round's dispatch and its combine run on that one object, sized by the round's
    rank-uniform token geometry, and no other round runs on it."""

    def test_a_covered_round_dispatches_and_combines_on_the_slot_transport(self):
        dispatcher = _make_dispatcher(
            dispatch_type=FlashinferA2ADispatchType.BF16,
            max_num_tokens=4,
            quant_config={},
        )
        transport = _Transport(quantizes_nvfp4=False)
        asked = []
        slots = MegakernelSlots(
            moe_a2a_transport=lambda d, rows: asked.append((d, rows)) or transport
        )
        x = torch.ones((3, 128), dtype=torch.bfloat16)
        with get_forward().scoped(megakernel_slots=slots):
            _dispatch_without_dp(
                dispatcher=dispatcher, hidden_states=x, topk_output=_topk(3)
            )
            out = dispatcher.combine(FlashinferCombineInput(hidden_states=x))
        self.assertEqual(asked, [(dispatcher, 3)])
        self.assertIs(transport.hidden_states, x)
        self.assertTrue(torch.equal(out, x + 1))
        self.assertFalse(hasattr(dispatcher.moe_a2a, "hidden_states"))

        _dispatch_without_dp(
            dispatcher=dispatcher, hidden_states=x, topk_output=_topk(3)
        )
        self.assertIs(dispatcher.moe_a2a.hidden_states, x)

    def test_only_a_quantizing_transport_takes_bf16_rows_and_the_global_scale(self):
        """On an NVFP4 round SGLang quantizes unless the chosen transport quantizes in
        flight; a declining slot leaves the round to FlashInfer's all-to-all."""
        scale = torch.ones(1)
        x = torch.ones((3, 128), dtype=torch.bfloat16)
        packed = (torch.zeros((3, 64), dtype=torch.uint8), torch.ones((3, 8)))
        for name, transport in [
            ("quantizes", _Transport(quantizes_nvfp4=True)),
            ("does not quantize", _Transport(quantizes_nvfp4=False)),
            ("declines", None),
        ]:
            with self.subTest(name):
                dispatcher = _make_dispatcher(
                    dispatch_type=FlashinferA2ADispatchType.NVFP4,
                    max_num_tokens=4,
                    quant_config={"input_global_scale": scale},
                )
                quantize = MagicMock(return_value=packed)
                slots = MegakernelSlots(moe_a2a_transport=lambda d, rows: transport)
                with (
                    patch(
                        "sglang.srt.layers.moe.token_dispatcher.flashinfer.fp4_quantize",
                        quantize,
                        create=True,
                    ),
                    get_forward().scoped(megakernel_slots=slots),
                ):
                    _dispatch_without_dp(
                        dispatcher=dispatcher, hidden_states=x, topk_output=_topk(3)
                    )
                a2a = transport or dispatcher.moe_a2a
                if transport is not None and transport.quantizes_nvfp4:
                    quantize.assert_not_called()
                    self.assertIs(a2a.hidden_states, x)
                    self.assertIsNone(a2a.hidden_states_scale)
                    self.assertIs(a2a.kwargs["input_global_scale"], scale)
                else:
                    quantize.assert_called_once()
                    self.assertIs(a2a.hidden_states, packed[0])
                    self.assertIs(a2a.hidden_states_scale, packed[1])
                    self.assertNotIn("input_global_scale", getattr(a2a, "kwargs", {}))


class TestFlashinferRunnerDispatchFormats(CustomTestCase):
    def test_cutlass_preserves_prefill_and_decode_combine_formats(self):
        """AG prefill cannot use the decode workspace or A2A kernel layout."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as runner
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferCombineInput,
            FlashinferDispatchOutput,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardCombineInput,
            StandardDispatchOutput,
        )
        from sglang.srt.runtime_context import get_context, get_parallel

        layer = SimpleNamespace(
            moe_tp_size=1, moe_tp_rank=0, moe_ep_size=4, moe_ep_rank=0
        )
        config = MoeRunnerConfig(layer=layer)
        quant_info = runner.FlashInferCutlassMoeQuantInfo(
            quant_type="bf16", w13_weight=torch.empty(0), w2_weight=torch.empty(0)
        )
        hidden = torch.zeros((2, 128), dtype=torch.bfloat16)
        topk = StandardTopKOutput(
            torch.ones((2, 1)), torch.zeros((2, 1), dtype=torch.int32), None
        )

        for prefill in (True, False):
            with self.subTest(prefill=prefill):
                workspace = torch.empty_like(hidden)
                dispatch = (
                    StandardDispatchOutput(hidden, None, topk)
                    if prefill
                    else FlashinferDispatchOutput(hidden, None, topk, workspace)
                )

                def kernel(**kwargs):
                    # This flag changes FlashInfer's distributed input layout.
                    self.assertEqual(kwargs["enable_alltoall"], not prefill)
                    kwargs["output"].copy_(kwargs["input"] + 1)
                    return (kwargs["output"],)

                with (
                    get_context().override_server_args(model_path="dummy"),
                    get_parallel().override(tp_group=None),
                    patch.object(
                        runner,
                        "_flashinfer_cutlass_fused_moe",
                        return_value=(kernel, None),
                    ),
                    patch.object(runner, "_activation_type", return_value=None),
                ):
                    result = runner.fused_experts_flashinfer_to_flashinfer_cutlass(
                        dispatch, quant_info, config
                    )
                self.assertIsInstance(
                    result,
                    StandardCombineInput if prefill else FlashinferCombineInput,
                )
                torch.testing.assert_close(
                    result.hidden_states, torch.ones_like(hidden)
                )
                if not prefill:
                    self.assertIs(result.hidden_states, workspace)

    def test_cutedsl_preserves_prefill_and_decode_combine_formats(self):
        """AG prefill (including idle ranks) must reach RS, not A2A combine."""
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
            CuteDslFp4MoeQuantInfo,
            fused_experts_flashinfer_to_flashinfer_cutedsl_fp4,
        )
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferCombineInput,
            FlashinferDispatchOutput,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardCombineInput,
            StandardDispatchOutput,
        )

        # Replace only the GPU kernel boundary; routing and combine selection
        # execute the real runner on CPU tensors.
        wrapper = SimpleNamespace(run=lambda **kwargs: kwargs["x"] + 1)
        weight = torch.empty(0)
        quant_info = CuteDslFp4MoeQuantInfo(
            w13_weight=weight,
            w2_weight=weight,
            w13_weight_sf=weight,
            w2_weight_sf=weight,
            w1_alpha=weight,
            w2_alpha=weight,
            a1_scale=weight,
            a2_scale=weight,
            wrapper=wrapper,
            quant_mode="w4a16",
        )
        for num_tokens in (0, 2):
            hidden = torch.zeros((num_tokens, 128), dtype=torch.bfloat16)
            topk = StandardTopKOutput(
                torch.ones((num_tokens, 1)),
                torch.zeros((num_tokens, 1), dtype=torch.int32),
                None,
            )
            for prefill in (True, False):
                with self.subTest(num_tokens=num_tokens, prefill=prefill):
                    workspace = torch.empty_like(hidden)
                    dispatch = (
                        StandardDispatchOutput(hidden, None, topk)
                        if prefill
                        else FlashinferDispatchOutput(hidden, None, topk, workspace)
                    )
                    result = fused_experts_flashinfer_to_flashinfer_cutedsl_fp4(
                        dispatch, quant_info, MoeRunnerConfig()
                    )
                    self.assertIsInstance(
                        result,
                        StandardCombineInput if prefill else FlashinferCombineInput,
                    )
                    torch.testing.assert_close(
                        result.hidden_states, torch.ones_like(hidden)
                    )
                    if not prefill:
                        self.assertIs(result.hidden_states, workspace)


if __name__ == "__main__":
    unittest.main()
