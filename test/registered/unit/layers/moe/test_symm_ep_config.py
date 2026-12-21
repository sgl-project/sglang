"""CPU unit tests for SymmEP dispatcher binding, DP padding, FP8 gating, chunking, and startup validation."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.kernels.ops.moe.symm_ep import symm_ep_push_slot_bytes  # noqa: E402
from sglang.srt.arg_groups.moe_hook import validate_symm_ep  # noqa: E402
from sglang.srt.arg_groups.overrides import _a2a_fusion_adjustments  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers import dp_attention  # noqa: E402
from sglang.srt.layers.dp_attention import (  # noqa: E402
    DpPaddingMode,
    require_mlp_tp_gather,
)
from sglang.srt.layers.moe.fused_moe_triton import layer as moe_layer  # noqa: E402
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.symm_ep import dispatcher as symm_ep_dispatcher  # noqa: E402
from sglang.srt.layers.moe.symm_ep.dispatcher import SymmEPDispatcher  # noqa: E402
from sglang.srt.layers.moe.token_dispatcher.standard import (  # noqa: E402
    StandardCombineInput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402
from sglang.srt.layers.moe.utils import (  # noqa: E402
    MoeA2ABackend,
    post_experts_output_is_complete,
)

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class _StubCommunicator:
    """In-process single-rank stub matching SymmEPCommunicator's chunked contract."""

    def __init__(self, group, device, config, *, world_size: int = 4) -> None:
        self.group = group
        self.device = device
        self.config = config
        self.world_size = world_size
        self.rank = 0
        self.finalized = False
        self.dispatch_chunk_sizes: list[int] = []
        self.combine_chunk_sizes: list[int] = []

    def finalize(self) -> None:
        self.finalized = True

    def dispatch_bf16(self, x, topk_ids, topk_weights):
        m = x.shape[0]
        assert m <= self.config.max_tokens_per_rank
        self.dispatch_chunk_sizes.append(m)
        ep = self.world_size
        recv_x = torch.stack([x + r for r in range(ep)], dim=0).reshape(ep * m, -1)
        recv_ids = torch.stack([topk_ids for _ in range(ep)], dim=0).reshape(ep * m, -1)
        recv_w = torch.stack([topk_weights for _ in range(ep)], dim=0).reshape(
            ep * m, -1
        )
        recv_mask = torch.ones((ep * m,), dtype=torch.uint8, device=x.device)
        return recv_x, recv_ids, recv_w, recv_mask

    def dispatch_fp8_b128(self, x, topk_ids, topk_weights):
        m = x.shape[0]
        assert m <= self.config.max_tokens_per_rank
        self.dispatch_chunk_sizes.append(m)
        ep = self.world_size
        h = x.shape[1]
        q = x.to(torch.float8_e4m3fn)
        s = torch.ones((m, h // 128), dtype=torch.float32, device=x.device)
        recv_q = torch.stack([q for _ in range(ep)], dim=0).reshape(ep * m, h)
        recv_s = torch.stack([s * (r + 1) for r in range(ep)], dim=0).reshape(
            ep * m, h // 128
        )
        recv_ids = torch.stack([topk_ids for _ in range(ep)], dim=0).reshape(ep * m, -1)
        recv_w = torch.stack([topk_weights for _ in range(ep)], dim=0).reshape(
            ep * m, -1
        )
        recv_mask = torch.ones((ep * m,), dtype=torch.uint8, device=x.device)
        return recv_q, recv_s, recv_ids, recv_w, recv_mask

    def combine_bf16(
        self, local_out, orig_topk_ids, recv_active_mask, *, routed_scaling_factor=1.0
    ):
        m = orig_topk_ids.shape[0]
        assert m <= self.config.max_tokens_per_rank
        self.combine_chunk_sizes.append(m)
        ep = self.world_size
        view = local_out.view(ep, m, -1).float()
        mask = recv_active_mask.view(ep, m, 1).float()
        return ((view * mask).sum(dim=0) * routed_scaling_factor).bfloat16()

    def combine_routes_bf16(
        self,
        local_route_out,
        orig_topk_ids,
        orig_topk_weights,
        recv_topk_ids,
        *,
        routed_scaling_factor=1.0,
    ):
        m = orig_topk_ids.shape[0]
        assert m <= self.config.max_tokens_per_rank
        self.combine_chunk_sizes.append(m)
        ep = self.world_size
        view = local_route_out.view(ep, m, orig_topk_ids.shape[1], -1).float()
        weights = orig_topk_weights.unsqueeze(0).unsqueeze(-1)
        return ((view * weights).sum(dim=(0, 2)) * routed_scaling_factor).bfloat16()


def _make_runner_config(
    *,
    num_experts: int = 64,
    num_local_experts: int = 16,
    num_fused_shared_experts: int = 0,
    hidden_size: int = 4096,
    top_k: int = 8,
) -> MoeRunnerConfig:
    return MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        num_fused_shared_experts=num_fused_shared_experts,
        hidden_size=hidden_size,
        top_k=top_k,
    )


def _make_server_args(**overrides) -> SimpleNamespace:
    base = dict(
        moe_a2a_backend="symm_ep",
        speculative_moe_a2a_backend=None,
        nnodes=1,
        enable_eplb=False,
        ep_num_redundant_experts=0,
        enforce_shared_experts_fusion=False,
        tp_size=4,
        ep_size=4,
        moe_dp_size=1,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestSymmEPConfig(CustomTestCase):
    def test_create_moe_dispatcher_binds_moe_ep_group_not_tp_group(self):
        tp_cpu = object()
        ep_cpu = object()
        ep_dev = torch.device("cpu")
        tp_group = SimpleNamespace(
            cpu_group=tp_cpu, device=torch.device("cpu"), world_size=4
        )
        ep_group = SimpleNamespace(cpu_group=ep_cpu, device=ep_dev, world_size=4)
        fake_parallel = SimpleNamespace(
            tp_group=tp_group,
            moe_ep_group=ep_group,
            tp_size=4,
            moe_ep_size=4,
            moe_tp_size=1,
        )
        captured = {}

        def _fake_dispatcher(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(**kwargs)

        cfg = _make_runner_config(num_experts=64, num_local_experts=16)
        with (
            patch.object(
                moe_layer, "get_moe_a2a_backend", return_value=MoeA2ABackend.SYMM_EP
            ),
            patch.object(moe_layer, "get_parallel", return_value=fake_parallel),
            patch.object(moe_layer, "SymmEPDispatcher", side_effect=_fake_dispatcher),
            envs.SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK.override(512),
        ):
            moe_layer.create_moe_dispatcher(
                moe_runner_config=cfg,
                quant_method=None,
            )

        self.assertIs(captured["group"], ep_cpu)
        self.assertIsNot(captured["group"], tp_cpu)
        self.assertEqual(captured["device"], ep_dev)
        self.assertEqual(captured["max_tokens_per_rank"], 512)

    def test_create_moe_dispatcher_rejects_tp4_ep2_and_invalid_layouts(self):
        # 1. TP4 / EP2 (moe_tp_size == 2) must be rejected.
        ep2_group = SimpleNamespace(
            cpu_group=object(), device=torch.device("cpu"), world_size=2
        )
        tp4_ep2_parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=4),
            moe_ep_group=ep2_group,
            tp_size=4,
            moe_ep_size=2,
            moe_tp_size=2,
        )
        with (
            patch.object(
                moe_layer, "get_moe_a2a_backend", return_value=MoeA2ABackend.SYMM_EP
            ),
            patch.object(moe_layer, "get_parallel", return_value=tp4_ep2_parallel),
            self.assertRaisesRegex(ValueError, "moe_tp_size > 1"),
        ):
            moe_layer.create_moe_dispatcher(
                moe_runner_config=_make_runner_config(
                    num_experts=64, num_local_experts=32
                ),
                quant_method=None,
            )

        # 2. ep_size < 2 or ep_size > 32 or ep_group is None must be rejected.
        for bad_ep in (None, 1, 33):
            bad_group = (
                None
                if bad_ep is None
                else SimpleNamespace(
                    cpu_group=object(), device=torch.device("cpu"), world_size=bad_ep
                )
            )
            bad_parallel = SimpleNamespace(
                tp_group=bad_group,
                moe_ep_group=bad_group,
                tp_size=bad_ep or 1,
                moe_ep_size=bad_ep or 1,
                moe_tp_size=1,
            )
            with (
                self.subTest(bad_ep=bad_ep),
                patch.object(
                    moe_layer, "get_moe_a2a_backend", return_value=MoeA2ABackend.SYMM_EP
                ),
                patch.object(moe_layer, "get_parallel", return_value=bad_parallel),
                self.assertRaisesRegex(ValueError, "2 <= moe_ep_size <= 32"),
            ):
                moe_layer.create_moe_dispatcher(
                    moe_runner_config=_make_runner_config(
                        num_experts=64, num_local_experts=64
                    ),
                    quant_method=None,
                )

        # 3. Partition mismatch (e.g. redundant experts) must be rejected.
        ep4_group = SimpleNamespace(
            cpu_group=object(), device=torch.device("cpu"), world_size=4
        )
        ep4_parallel = SimpleNamespace(
            tp_group=ep4_group,
            moe_ep_group=ep4_group,
            tp_size=4,
            moe_ep_size=4,
            moe_tp_size=1,
        )
        with (
            patch.object(
                moe_layer, "get_moe_a2a_backend", return_value=MoeA2ABackend.SYMM_EP
            ),
            patch.object(moe_layer, "get_parallel", return_value=ep4_parallel),
            self.assertRaisesRegex(ValueError, "uniform expert partitioning"),
        ):
            moe_layer.create_moe_dispatcher(
                moe_runner_config=_make_runner_config(
                    num_experts=64, num_local_experts=17
                ),
                quant_method=None,
            )

        # 4. Fused shared experts must be rejected.
        with (
            patch.object(
                moe_layer, "get_moe_a2a_backend", return_value=MoeA2ABackend.SYMM_EP
            ),
            patch.object(moe_layer, "get_parallel", return_value=ep4_parallel),
            self.assertRaisesRegex(ValueError, "fused shared experts"),
        ):
            moe_layer.create_moe_dispatcher(
                moe_runner_config=_make_runner_config(
                    num_experts=64,
                    num_local_experts=16,
                    num_fused_shared_experts=1,
                ),
                quant_method=None,
            )

    def test_post_experts_output_is_complete_gates_tp_path_on_moe_tp_size(self):
        from sglang.srt.layers.moe import utils as moe_utils

        for moe_tp_size, expected_tp_complete in ((1, True), (2, False)):
            fake_parallel = SimpleNamespace(
                dwdp_size=1,
                moe_tp_size=moe_tp_size,
            )
            with (
                self.subTest(moe_tp_size=moe_tp_size),
                patch.object(moe_utils, "get_parallel", return_value=fake_parallel),
                patch.object(
                    moe_utils,
                    "should_use_flashinfer_cutlass_moe_fp4_allgather",
                    return_value=False,
                ),
                patch.object(
                    moe_utils,
                    "get_moe_a2a_backend",
                    return_value=MoeA2ABackend.SYMM_EP,
                ),
            ):
                self.assertEqual(
                    post_experts_output_is_complete(is_tp_path=True),
                    expected_tp_complete,
                )
                self.assertTrue(post_experts_output_is_complete(is_tp_path=False))

    def test_dp_attention_uniform_padding_enabled_for_symm_ep(self):
        from sglang.srt.layers.moe import utils as moe_utils

        # 1. DpPaddingMode.get_dp_padding_mode forces MAX_LEN for both prefill & decode.
        with (
            patch.object(dp_attention, "dp_gather_width", return_value=4),
            patch.object(
                moe_utils,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.SYMM_EP,
            ),
        ):
            self.assertEqual(
                DpPaddingMode.get_dp_padding_mode(True, [12, 0, 5, 1]),
                DpPaddingMode.MAX_LEN,
            )
            self.assertEqual(
                DpPaddingMode.get_dp_padding_mode(False, [8, 0, 2, 1]),
                DpPaddingMode.MAX_LEN,
            )

        # 2. require_mlp_tp_gather returns True for SYMM_EP even when all other
        # gather conditions (moe_dense_tp_size, enable_dp_lm_head, lm_head_vp) are off.
        fake_parallel = SimpleNamespace(
            attn_dp_enabled=True,
            num_dp_ranks=4,
            attn_dp_size=4,
            tp_size=4,
            moe_dense_tp_size=1,
            enable_dp_lm_head=True,
            attn_tp_size=1,
            attn_cp_size=1,
            lm_head_vp_size=1,
        )
        fake_exec = SimpleNamespace(moe=SimpleNamespace(elastic_ep_backend=None))
        with (
            patch.object(dp_attention, "get_parallel", return_value=fake_parallel),
            patch.object(dp_attention, "get_exec", return_value=fake_exec),
        ):
            self.assertTrue(
                require_mlp_tp_gather(moe_a2a_backend=MoeA2ABackend.SYMM_EP)
            )
            self.assertFalse(
                require_mlp_tp_gather(moe_a2a_backend=MoeA2ABackend.DEEPEP)
            )

    def test_should_use_fp8_dispatch_requires_block128_non_ue8m0_and_h_div_128(self):
        def _make_dispatcher(hidden_size: int = 4096) -> SymmEPDispatcher:
            with (
                patch.object(
                    symm_ep_dispatcher, "SymmEPCommunicator", _StubCommunicator
                ),
                patch.object(
                    symm_ep_dispatcher,
                    "uses_speculative_a2a_workspace",
                    return_value=False,
                ),
            ):
                return SymmEPDispatcher(
                    group=object(),
                    device=torch.device("cpu"),
                    moe_runner_config=_make_runner_config(hidden_size=hidden_size),
                )

        d = _make_dispatcher(hidden_size=4096)
        cases = [
            (
                "valid_block128",
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": False,
                    "weight_block_size": [128, 128],
                    "scale_fmt": None,
                },
                True,
            ),
            (
                "valid_block128_tuple_e4m3",
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": False,
                    "weight_block_size": (128, 128),
                    "scale_fmt": "e4m3",
                },
                True,
            ),
            (
                "per_tensor_fp8_none_block",
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": False,
                    "weight_block_size": None,
                    "scale_fmt": None,
                },
                False,
            ),
            (
                "missing_block_size",
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": False,
                },
                False,
            ),
            (
                "non_128_block_size",
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": False,
                    "weight_block_size": [64, 64],
                    "scale_fmt": None,
                },
                False,
            ),
            (
                "ue8m0_scale_fmt",
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": False,
                    "weight_block_size": [128, 128],
                    "scale_fmt": "ue8m0",
                },
                False,
            ),
            (
                "mxfp8_rejected",
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": True,
                    "weight_block_size": [128, 128],
                    "scale_fmt": None,
                },
                False,
            ),
            (
                "bf16_weights",
                {
                    "weight_dtype": torch.bfloat16,
                    "use_mxfp8": False,
                    "weight_block_size": [128, 128],
                    "scale_fmt": None,
                },
                False,
            ),
        ]
        for label, qcfg, expected in cases:
            with self.subTest(case=label):
                d.set_quant_config(qcfg)
                self.assertEqual(d._should_use_fp8_dispatch(), expected)

        # Hidden size not divisible by 128 must fall back to BF16.
        d_unaligned = _make_dispatcher(hidden_size=4000)
        d_unaligned.set_quant_config(
            {
                "weight_dtype": torch.float8_e4m3fn,
                "use_mxfp8": False,
                "weight_block_size": [128, 128],
                "scale_fmt": None,
            }
        )
        self.assertFalse(d_unaligned._should_use_fp8_dispatch())

    def test_dispatcher_transparent_chunking_cpu_bf16_fp8_and_routes(self):
        hidden_size, top_k, m, cap = 256, 4, 45, 16
        with (
            patch.object(symm_ep_dispatcher, "SymmEPCommunicator", _StubCommunicator),
            patch.object(
                symm_ep_dispatcher,
                "uses_speculative_a2a_workspace",
                return_value=False,
            ),
        ):
            d_chunked = SymmEPDispatcher(
                group=object(),
                device=torch.device("cpu"),
                moe_runner_config=_make_runner_config(
                    hidden_size=hidden_size, top_k=top_k
                ),
                max_tokens_per_rank=cap,
                allow_routes_combine=True,
            )
            d_ref = SymmEPDispatcher(
                group=object(),
                device=torch.device("cpu"),
                moe_runner_config=_make_runner_config(
                    hidden_size=hidden_size, top_k=top_k
                ),
                max_tokens_per_rank=m,
                allow_routes_combine=True,
            )

        g = torch.Generator().manual_seed(7)
        x = torch.randn((m, hidden_size), dtype=torch.bfloat16, generator=g)
        ids = torch.randint(0, 64, (m, top_k), dtype=torch.int32, generator=g)
        weights = torch.softmax(torch.randn((m, top_k), generator=g), dim=-1)
        topk_out = StandardTopKOutput(
            topk_weights=weights, topk_ids=ids, router_logits=None
        )

        # 1. BF16 dispatch + 2D combine
        out_c = d_chunked.dispatch(x, topk_out)
        out_r = d_ref.dispatch(x, topk_out)
        self.assertEqual(d_chunked.communicator.dispatch_chunk_sizes, [16, 16, 13])
        self.assertEqual(d_ref.communicator.dispatch_chunk_sizes, [45])
        self.assertTrue(torch.equal(out_c.hidden_states, out_r.hidden_states))
        self.assertTrue(
            torch.equal(out_c.topk_output.topk_ids, out_r.topk_output.topk_ids)
        )
        comb_c = d_chunked.combine(
            StandardCombineInput(hidden_states=out_c.hidden_states),
            routed_scaling_factor=2.0,
        )
        comb_r = d_ref.combine(
            StandardCombineInput(hidden_states=out_r.hidden_states),
            routed_scaling_factor=2.0,
        )
        self.assertEqual(d_chunked.communicator.combine_chunk_sizes, [16, 16, 13])
        self.assertEqual(d_ref.communicator.combine_chunk_sizes, [45])
        self.assertTrue(torch.equal(comb_c, comb_r))

        # 2. FP8-B128 dispatch + 3D routes combine
        fp8_cfg = {
            "weight_dtype": torch.float8_e4m3fn,
            "use_mxfp8": False,
            "weight_block_size": [128, 128],
            "scale_fmt": None,
        }
        d_chunked.set_quant_config(fp8_cfg)
        d_ref.set_quant_config(fp8_cfg)
        out_c_fp8 = d_chunked.dispatch(x, topk_out)
        out_r_fp8 = d_ref.dispatch(x, topk_out)
        self.assertIsNotNone(out_c_fp8.hidden_states_pre_quant)
        self.assertTrue(
            torch.equal(
                out_c_fp8.hidden_states_pre_quant[0].view(torch.uint8),
                out_r_fp8.hidden_states_pre_quant[0].view(torch.uint8),
            )
        )
        self.assertTrue(
            torch.equal(
                out_c_fp8.hidden_states_pre_quant[1],
                out_r_fp8.hidden_states_pre_quant[1],
            )
        )
        route_in = torch.randn(
            (4 * m, top_k, hidden_size), dtype=torch.bfloat16, generator=g
        )
        comb_routes_c = d_chunked.combine(
            StandardCombineInput(hidden_states=route_in), routed_scaling_factor=1.5
        )
        comb_routes_r = d_ref.combine(
            StandardCombineInput(hidden_states=route_in), routed_scaling_factor=1.5
        )
        self.assertTrue(torch.equal(comb_routes_c, comb_routes_r))

    def test_validate_symm_ep_startup_checks(self):
        from sglang.srt.arg_groups import moe_hook

        cuda_platform = SimpleNamespace(is_cuda=True)
        non_cuda_platform = SimpleNamespace(is_cuda=False)

        with patch.object(moe_hook, "get_platform", return_value=cuda_platform):
            validate_symm_ep(_make_server_args(tp_size=4, ep_size=4, moe_dp_size=1))
            validate_symm_ep(_make_server_args(tp_size=8, ep_size=4, moe_dp_size=2))

            reject_cases = [
                ("eplb", dict(enable_eplb=True), "EPLB"),
                ("redundant_experts", dict(ep_num_redundant_experts=4), "redundant"),
                (
                    "enforce_shared_fusion",
                    dict(enforce_shared_experts_fusion=True),
                    "fused shared",
                ),
                (
                    "num_fused_shared_experts",
                    dict(num_fused_shared_experts=1),
                    "fused shared",
                ),
                ("multinode", dict(nnodes=2), "nnodes == 1"),
                ("tp4_ep2", dict(tp_size=4, ep_size=2), "moe_tp_size > 1"),
                ("ep_size_1", dict(tp_size=1, ep_size=1), "2 <= ep_size <= 32"),
                ("ep_size_33", dict(tp_size=33, ep_size=33), "2 <= ep_size <= 32"),
            ]
            for label, overrides, pattern in reject_cases:
                with (
                    self.subTest(case=label),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    validate_symm_ep(_make_server_args(**overrides))

        with (
            patch.object(moe_hook, "get_platform", return_value=non_cuda_platform),
            self.assertRaisesRegex(ValueError, "CUDA"),
        ):
            validate_symm_ep(_make_server_args())

        self.assertEqual(
            _a2a_fusion_adjustments(
                SimpleNamespace(
                    moe_a2a_backend="symm_ep",
                    enable_waterfill=False,
                    disable_shared_experts_fusion=False,
                )
            ),
            {"disable_shared_experts_fusion": True},
        )

    def test_symm_ep_push_slot_bytes_bounds(self):
        s_default = symm_ep_push_slot_bytes(1, 4096, 8, world_size=4, semaphores=128)
        s_large_sem = symm_ep_push_slot_bytes(1, 4096, 8, world_size=4, semaphores=512)
        self.assertGreater(s_large_sem, s_default)
        self.assertEqual(s_large_sem % 128, 0)

        with self.assertRaises(AssertionError):
            symm_ep_push_slot_bytes(16, 4096, 8, world_size=1)
        with self.assertRaises(AssertionError):
            symm_ep_push_slot_bytes(16, 4096, 8, world_size=33)

    def test_fp8_pre_quant_reaches_triton_kernel_and_ignores_nan_placeholder(self):
        from sglang.srt.layers.moe.moe_runner import runner as runner_mod
        from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
        from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
        from sglang.srt.layers.moe.utils import MoeRunnerBackend

        cfg = MoeRunnerConfig(
            num_experts=8,
            num_local_experts=2,
            hidden_size=256,
            top_k=2,
            runner_backend=MoeRunnerBackend.TRITON,
        )
        with (
            patch.object(symm_ep_dispatcher, "SymmEPCommunicator", _StubCommunicator),
            patch.object(
                symm_ep_dispatcher,
                "uses_speculative_a2a_workspace",
                return_value=False,
            ),
            patch.object(
                runner_mod,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.SYMM_EP,
            ),
        ):
            disp = SymmEPDispatcher(
                group=object(),
                device=torch.device("cpu"),
                moe_runner_config=cfg,
                max_tokens_per_rank=16,
            )
            disp.set_quant_config(
                {
                    "weight_dtype": torch.float8_e4m3fn,
                    "use_mxfp8": False,
                    "weight_block_size": [128, 128],
                    "scale_fmt": None,
                }
            )
            moe_runner = MoeRunner(MoeRunnerBackend.TRITON, cfg)

        x = torch.full((4, 256), 1.5, dtype=torch.bfloat16)
        ids = torch.zeros((4, 2), dtype=torch.int32)
        weights = torch.full((4, 2), 0.5, dtype=torch.float32)
        disp_out = disp.dispatch(x, StandardTopKOutput(weights, ids, None))
        self.assertIsNotNone(disp_out.hidden_states_pre_quant)
        real_q, real_s = disp_out.hidden_states_pre_quant
        # Fill the BF16 placeholder with NaNs to prove nothing reads it.
        disp_out.hidden_states.fill_(float("nan"))

        qinfo = TritonMoeQuantInfo(
            w13_weight=torch.zeros((2, 256, 256), dtype=torch.float8_e4m3fn),
            w2_weight=torch.zeros((2, 256, 128), dtype=torch.float8_e4m3fn),
            use_fp8_w8a8=True,
            block_shape=[128, 128],
        )
        captured = {}

        def _fake_prep(*args, **kwargs):
            return (
                {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128},
                None,
                False,
                False,
                torch.zeros(16, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
                torch.tensor(16, dtype=torch.int32),
            )

        def _fake_seq(*args, **kwargs):
            captured["a1_q"] = kwargs.get("a1_q")
            captured["a1_scale"] = kwargs.get("a1_scale")
            # Return a finite result derived solely from a1_q and a1_scale.
            a1_q = kwargs["a1_q"]
            a1_scale = kwargs["a1_scale"]
            return (a1_q.float() * a1_scale.repeat_interleave(128, dim=-1)).bfloat16()

        with (
            patch(
                "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe._prepare_fused_moe_run",
                side_effect=_fake_prep,
            ),
            patch(
                "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe._fused_moe_kernel_sequence",
                side_effect=_fake_seq,
            ),
        ):
            combine_in = moe_runner.run(disp_out, qinfo)

        self.assertIs(captured["a1_q"], real_q)
        self.assertIs(captured["a1_scale"], real_s)
        self.assertFalse(torch.isnan(combine_in.hidden_states).any())
        out = disp.combine(combine_in)
        self.assertFalse(torch.isnan(out).any())

    def test_fp8_dispatch_runner_gating_and_explicit_rejection(self):
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner import runner as runner_mod
        from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
        from sglang.srt.layers.moe.utils import MoeRunnerBackend

        fp8_cfg = {
            "weight_dtype": torch.float8_e4m3fn,
            "use_mxfp8": False,
            "weight_block_size": [128, 128],
            "scale_fmt": None,
        }

        def _build(backend, *, use_fp8=None, apply_w_on_input=False):
            cfg = MoeRunnerConfig(
                num_experts=8,
                num_local_experts=2,
                hidden_size=256,
                top_k=2,
                runner_backend=backend,
                apply_router_weight_on_input=apply_w_on_input,
            )
            with (
                patch.object(
                    symm_ep_dispatcher, "SymmEPCommunicator", _StubCommunicator
                ),
                patch.object(
                    symm_ep_dispatcher,
                    "uses_speculative_a2a_workspace",
                    return_value=False,
                ),
            ):
                d = SymmEPDispatcher(
                    group=object(),
                    device=torch.device("cpu"),
                    moe_runner_config=cfg,
                    use_fp8=use_fp8,
                )
            d.set_quant_config(fp8_cfg)
            return d

        # Triton supports FP8 pre-quant.
        self.assertTrue(_build(MoeRunnerBackend.TRITON)._should_use_fp8_dispatch())
        # DeepGEMM supports FP8 pre-quant only when DEEPGEMM_SCALE_UE8M0 is False.
        with patch.object(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False):
            self.assertTrue(
                _build(MoeRunnerBackend.DEEP_GEMM)._should_use_fp8_dispatch()
            )
        with patch.object(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True):
            self.assertFalse(
                _build(MoeRunnerBackend.DEEP_GEMM)._should_use_fp8_dispatch()
            )
            with self.assertRaisesRegex(ValueError, "UE8M0"):
                _build(
                    MoeRunnerBackend.DEEP_GEMM, use_fp8=True
                )._should_use_fp8_dispatch()
        # Unsupported runner falls back to BF16 in auto mode and raises if explicit.
        self.assertFalse(_build(MoeRunnerBackend.HUMMING)._should_use_fp8_dispatch())
        with self.assertRaisesRegex(ValueError, "does not consume"):
            _build(MoeRunnerBackend.HUMMING, use_fp8=True)._should_use_fp8_dispatch()
        # apply_router_weight_on_input or static activation scales fall back to BF16.
        self.assertFalse(
            _build(
                MoeRunnerBackend.TRITON, apply_w_on_input=True
            )._should_use_fp8_dispatch()
        )
        d_static = _build(MoeRunnerBackend.TRITON)
        d_static.set_quant_config({**fp8_cfg, "has_static_a1_scale": True})
        self.assertFalse(d_static._should_use_fp8_dispatch())
        # MoeRunner rejects unsupported backends under SYMM_EP at construction.
        with (
            patch.object(
                runner_mod,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.SYMM_EP,
            ),
            self.assertRaisesRegex(ValueError, "supports only the 'triton'"),
        ):
            MoeRunner(
                MoeRunnerBackend.CUTLASS,
                MoeRunnerConfig(
                    num_experts=8,
                    num_local_experts=2,
                    hidden_size=256,
                    top_k=2,
                    runner_backend=MoeRunnerBackend.CUTLASS,
                ),
            )

    def test_exception_cleanup_and_mid_collective_poisoning(self):
        cfg = _make_runner_config(hidden_size=256, top_k=2)
        with (
            patch.object(symm_ep_dispatcher, "SymmEPCommunicator", _StubCommunicator),
            patch.object(
                symm_ep_dispatcher,
                "uses_speculative_a2a_workspace",
                return_value=False,
            ),
        ):
            d = SymmEPDispatcher(
                group=object(),
                device=torch.device("cpu"),
                moe_runner_config=cfg,
                max_tokens_per_rank=4,
            )

        x = torch.ones((2, 256), dtype=torch.bfloat16)
        tk = StandardTopKOutput(
            torch.full((2, 2), 0.5, dtype=torch.float32),
            torch.zeros((2, 2), dtype=torch.int32),
            None,
        )

        # 1. FP16 input rejected before touching state; subsequent BF16 dispatch works.
        with self.assertRaisesRegex(TypeError, "requires BF16"):
            d.dispatch(x.half(), tk)
        self.assertIsNone(d._active_state)

        # 2. combine() TypeError clears _active_state so subsequent requests succeed.
        out = d.dispatch(x, tk)
        with self.assertRaisesRegex(TypeError, "requires BF16"):
            d.combine(StandardCombineInput(hidden_states=out.hidden_states.half()))
        self.assertIsNone(d._active_state)

        # 3. combine() bad-shape ValueError also clears _active_state cleanly.
        out = d.dispatch(x, tk)
        with self.assertRaisesRegex(ValueError, "expected 2D shape"):
            d.combine(
                StandardCombineInput(
                    hidden_states=torch.zeros((2, 256), dtype=torch.bfloat16)
                )
            )
        self.assertIsNone(d._active_state)

        # 4. abort_active_dispatch() cleans up after a runner failure.
        d.dispatch(x, tk)
        d.abort_active_dispatch()
        self.assertIsNone(d._active_state)
        out_ok = d.dispatch(x, tk)
        comb_ok = d.combine(StandardCombineInput(hidden_states=out_ok.hidden_states))
        self.assertEqual(comb_ok.shape, (2, 256))

        # 5. Mid-collective failure on chunk 2 poisons dispatcher against reuse.
        orig_dispatch = d.communicator.dispatch_bf16
        call_count = 0

        def _fail_second_chunk(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("simulated peer link failure")
            return orig_dispatch(*args, **kwargs)

        d.communicator.dispatch_bf16 = _fail_second_chunk
        big_x = torch.ones((8, 256), dtype=torch.bfloat16)
        big_tk = StandardTopKOutput(
            torch.full((8, 2), 0.5, dtype=torch.float32),
            torch.zeros((8, 2), dtype=torch.int32),
            None,
        )
        with self.assertRaisesRegex(RuntimeError, "simulated peer link failure"):
            d.dispatch(big_x, big_tk)
        self.assertTrue(d._collective_poisoned)
        with self.assertRaisesRegex(RuntimeError, "mid-collective failure"):
            d.dispatch(x, tk)

    def test_validate_symm_ep_rejects_fp16_unaligned_hidden_runner_and_overlap(self):
        from sglang.srt.arg_groups import moe_hook

        cuda_platform = SimpleNamespace(is_cuda=True)
        with patch.object(moe_hook, "get_platform", return_value=cuda_platform):
            # Valid BF16 + aligned hidden_size + supported runner passes.
            valid_cfg = SimpleNamespace(
                dtype=torch.bfloat16,
                hidden_size=4096,
                hf_config=SimpleNamespace(n_routed_experts=64, num_experts_per_tok=8),
            )
            validate_symm_ep(
                _make_server_args(moe_runner_backend="triton", model_config=valid_cfg)
            )
            validate_symm_ep(
                _make_server_args(
                    moe_runner_backend="deep_gemm", model_config=valid_cfg
                )
            )

            extra_rejects = [
                ("fp16_cli_dtype", dict(dtype="float16"), "BF16 activations"),
                (
                    "fp16_model_cfg",
                    dict(
                        model_config=SimpleNamespace(
                            dtype=torch.float16, hidden_size=4096, hf_config=None
                        )
                    ),
                    "BF16 activations",
                ),
                (
                    "unaligned_hidden",
                    dict(
                        model_config=SimpleNamespace(
                            dtype=torch.bfloat16, hidden_size=4000, hf_config=None
                        )
                    ),
                    "multiple of 128",
                ),
                (
                    "unsupported_runner",
                    dict(moe_runner_backend="flashinfer_trtllm"),
                    "triton.*deep_gemm",
                ),
                ("tbo", dict(enable_two_batch_overlap=True), "overlap"),
                ("sbo", dict(enable_single_batch_overlap=True), "overlap"),
                (
                    "indivisible_experts",
                    dict(
                        model_config=SimpleNamespace(
                            dtype=torch.bfloat16,
                            hidden_size=4096,
                            hf_config=SimpleNamespace(
                                n_routed_experts=63, num_experts_per_tok=8
                            ),
                        )
                    ),
                    "divisible by ep_size",
                ),
                (
                    "topk_gt_32",
                    dict(
                        model_config=SimpleNamespace(
                            dtype=torch.bfloat16,
                            hidden_size=4096,
                            hf_config=SimpleNamespace(
                                n_routed_experts=64, num_experts_per_tok=33
                            ),
                        )
                    ),
                    "1 <= top_k <= 32",
                ),
            ]
            for label, overrides, pattern in extra_rejects:
                with (
                    self.subTest(case=label),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    validate_symm_ep(_make_server_args(**overrides))

    def test_deepseek_shared_experts_replicated_and_exact_sum_under_symm_ep(self):
        """Regression for P0-2: DeepSeek shared experts must be replicated (TP1)
        under SymmEP regardless of SGLANG_SHARED_EXPERT_TP1, yielding
        routed(10) + full_shared(1+2+3+4=10) == 20 on every rank."""
        import inspect

        from sglang.srt.layers.moe import utils as moe_utils
        from sglang.srt.models import deepseek_v2

        # 1. Source check: _shared_expert_use_tp1 includes is_symm_ep().
        init_src = inspect.getsource(deepseek_v2.DeepseekV2MoE.__init__)
        self.assertIn("get_moe_a2a_backend().is_symm_ep()", init_src)

        # 2. Deterministic multi-rank simulation for TP1/EP1, TP2/EP2, TP4/EP4,
        # with SGLANG_SHARED_EXPERT_TP1 both False and True, and with/without
        # shared experts.
        shard_values = [1.0, 2.0, 3.0, 4.0]
        for tp_size in (1, 2, 4):
            full_shared = sum(shard_values[:tp_size])
            for env_tp1 in (False, True):
                for has_shared in (True, False):
                    expected = 10.0 + (full_shared if has_shared else 0.0)
                    for rank in range(tp_size):
                        with (
                            self.subTest(
                                tp_size=tp_size,
                                env_tp1=env_tp1,
                                has_shared=has_shared,
                                rank=rank,
                            ),
                            envs.SGLANG_SHARED_EXPERT_TP1.override(env_tp1),
                        ):
                            a2a = (
                                MoeA2ABackend.SYMM_EP
                                if tp_size > 1
                                else MoeA2ABackend.NONE
                            )
                            fake_parallel = SimpleNamespace(
                                dwdp_size=1,
                                tp_size=tp_size,
                                tp_rank=rank,
                                moe_ep_size=tp_size,
                                moe_tp_size=1,
                            )
                            with (
                                patch.object(
                                    moe_utils,
                                    "get_moe_a2a_backend",
                                    return_value=a2a,
                                ),
                                patch.object(
                                    moe_utils,
                                    "get_parallel",
                                    return_value=fake_parallel,
                                ),
                                patch.object(
                                    moe_utils,
                                    "should_use_flashinfer_cutlass_moe_fp4_allgather",
                                    return_value=False,
                                ),
                                patch.object(
                                    moe_utils,
                                    "should_skip_mlp_all_reduce",
                                    return_value=False,
                                ),
                            ):
                                # Mirror DeepseekV2MoE._shared_expert_use_tp1 logic.
                                shared_tp1 = has_shared and (
                                    a2a.is_symm_ep() or env_tp1
                                )
                                routed = torch.full((4, 16), 10.0, dtype=torch.bfloat16)
                                if has_shared:
                                    shared_out = torch.full(
                                        (4, 16),
                                        full_shared
                                        if (shared_tp1 or tp_size == 1)
                                        else shard_values[rank],
                                        dtype=torch.bfloat16,
                                    )
                                else:
                                    shared_out = None

                                # Mirror DeepseekV2MoE._finalize_normal_output:
                                # non-replicated shared adds before AR; replicated
                                # shared adds after AR when _adds_replicated_output().
                                out = routed.clone()
                                if shared_out is not None and not shared_tp1:
                                    out = out + shared_out
                                # Under SYMM_EP, post_experts_all_reduce is a no-op
                                # because post_experts_output_is_complete is True.
                                reduce_ep = (
                                    tp_size > 1
                                    and not moe_utils.should_skip_post_experts_all_reduce(
                                        is_tp_path=False
                                    )
                                )
                                reduce_tp = (
                                    fake_parallel.moe_tp_size > 1
                                    and not moe_utils.should_skip_post_experts_all_reduce(
                                        is_tp_path=True
                                    )
                                )
                                self.assertFalse(reduce_ep)
                                self.assertFalse(reduce_tp)
                                if (
                                    shared_out is not None
                                    and shared_tp1
                                    and moe_utils.should_add_replicated_moe_output()
                                ):
                                    out = out + shared_out
                                self.assertTrue(
                                    torch.allclose(
                                        out,
                                        torch.full_like(out, expected),
                                    ),
                                    f"rank {rank} got {out[0, 0].item()} != {expected}",
                                )

    def test_single_chunk_and_chunk0_collective_failure_poisons_dispatcher(self):
        """Mid-collective failure on single-chunk (m<=cap) or chunk 0 must poison
        the dispatcher so skewed peer epochs can never cause silent deadlock,
        whereas pre-collective validation (allow_routes_combine=False) must NOT."""

        def _build(
            *,
            max_tokens_per_rank: int = 16,
            hidden_size: int = 128,
            top_k: int = 2,
            allow_routes_combine: bool = False,
            runner_backend=None,
        ):
            cfg = _make_runner_config(hidden_size=hidden_size, top_k=top_k)
            if runner_backend is not None:
                cfg.runner_backend = runner_backend
            with (
                patch.object(
                    symm_ep_dispatcher, "SymmEPCommunicator", _StubCommunicator
                ),
                patch.object(
                    symm_ep_dispatcher,
                    "uses_speculative_a2a_workspace",
                    return_value=False,
                ),
            ):
                return SymmEPDispatcher(
                    group=object(),
                    device=torch.device("cpu"),
                    moe_runner_config=cfg,
                    max_tokens_per_rank=max_tokens_per_rank,
                    allow_routes_combine=allow_routes_combine,
                )

        # Case 1: Single-chunk dispatch failure (m <= cap) poisons dispatcher.
        d_single = _build(max_tokens_per_rank=16, hidden_size=128, top_k=2)
        d_single.communicator.dispatch_bf16 = lambda *a, **kw: (_ for _ in ()).throw(
            RuntimeError("simulated single-chunk CUDA failure")
        )
        x = torch.randn((4, 128), dtype=torch.bfloat16)
        topk_out = StandardTopKOutput(
            topk_weights=torch.ones((4, 2), dtype=torch.float32),
            topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            router_logits=torch.zeros((4, 8), dtype=torch.float32),
        )
        with self.assertRaisesRegex(RuntimeError, "simulated single-chunk"):
            d_single.dispatch(x, topk_out)
        self.assertTrue(d_single._collective_poisoned)
        with self.assertRaisesRegex(RuntimeError, "cannot be reused"):
            d_single.dispatch(x, topk_out)

        # Case 2: Chunk-0 multi-chunk dispatch failure (m > cap) poisons dispatcher.
        d_chunk0 = _build(max_tokens_per_rank=4, hidden_size=128, top_k=2)
        d_chunk0.communicator.dispatch_bf16 = lambda *a, **kw: (_ for _ in ()).throw(
            RuntimeError("simulated chunk-0 failure")
        )
        x_big = torch.randn((8, 128), dtype=torch.bfloat16)
        topk_big = StandardTopKOutput(
            topk_weights=torch.ones((8, 2), dtype=torch.float32),
            topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            router_logits=torch.zeros((8, 8), dtype=torch.float32),
        )
        with self.assertRaisesRegex(RuntimeError, "simulated chunk-0"):
            d_chunk0.dispatch(x_big, topk_big)
        self.assertTrue(d_chunk0._collective_poisoned)

        # Case 3: Deterministic allow_routes_combine=False validation in combine()
        # clears _active_state WITHOUT poisoning the dispatcher.
        d_routes = _build(
            max_tokens_per_rank=16,
            hidden_size=128,
            top_k=2,
            allow_routes_combine=False,
        )
        d_routes.communicator.config = SimpleNamespace(
            max_tokens_per_rank=16, allow_routes_combine=False
        )
        d_routes.dispatch(x, topk_out)
        with self.assertRaisesRegex(RuntimeError, "allow_routes_combine=False"):
            d_routes.combine(
                StandardCombineInput(
                    hidden_states=torch.zeros((16, 2, 128), dtype=torch.bfloat16)
                )
            )
        self.assertIsNone(d_routes._active_state)
        self.assertFalse(d_routes._collective_poisoned)

        # Case 4: create_moe_dispatcher rejects quant methods without triton/deep_gemm runner.
        ep_group = SimpleNamespace(
            cpu_group=object(), device=torch.device("cpu"), world_size=4
        )
        fake_parallel = SimpleNamespace(
            tp_group=ep_group,
            moe_ep_group=ep_group,
            tp_size=4,
            moe_ep_size=4,
            moe_tp_size=1,
        )
        cfg_none_runner = _make_runner_config(num_experts=64, num_local_experts=16)
        cfg_none_runner.runner_backend = None
        with (
            patch.object(
                moe_layer, "get_moe_a2a_backend", return_value=MoeA2ABackend.SYMM_EP
            ),
            patch.object(moe_layer, "get_parallel", return_value=fake_parallel),
            self.assertRaisesRegex(ValueError, "requires the 'triton' or 'deep_gemm'"),
        ):
            moe_layer.create_moe_dispatcher(
                moe_runner_config=cfg_none_runner,
                quant_method=object(),
            )

    def test_sm120_deep_gemm_falls_back_to_bf16_and_rejects_pre_quant_fallthrough(self):
        """SM120 DeepGEMM must fall back to BF16 dispatch (never feed pre_quant
        into the corrupted masked/swizzled layout)."""
        from sglang.srt.layers.moe.moe_runner import deep_gemm, deep_gemm_sm120
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.utils import MoeRunnerBackend

        cfg = _make_runner_config(hidden_size=128, top_k=2)
        cfg.runner_backend = MoeRunnerBackend.DEEP_GEMM
        with (
            patch.object(symm_ep_dispatcher, "SymmEPCommunicator", _StubCommunicator),
            patch.object(
                symm_ep_dispatcher,
                "uses_speculative_a2a_workspace",
                return_value=False,
            ),
        ):
            d = SymmEPDispatcher(
                group=object(),
                device=torch.device("cpu"),
                moe_runner_config=cfg,
                max_tokens_per_rank=16,
            )
        d.set_quant_config(
            {
                "weight_dtype": torch.float8_e4m3fn,
                "use_mxfp8": False,
                "weight_block_size": [128, 128],
                "scale_fmt": None,
            }
        )
        with patch.object(deep_gemm_sm120, "_is_sm120", True):
            self.assertFalse(d._should_use_fp8_dispatch())

        # Direct call to pre_permute_standard_to_deep_gemm with pre_quant when
        # SM120 contiguous path is eligible must raise ValueError instead of
        # silently falling through to the wrong layout.
        hidden = torch.empty((1024, 128), dtype=torch.bfloat16)
        topk_out = StandardTopKOutput(
            topk_weights=torch.ones((1024, 2), dtype=torch.float32),
            topk_ids=torch.zeros((1024, 2), dtype=torch.int32),
            router_logits=torch.zeros((1024, 8), dtype=torch.float32),
        )
        pre_q = (
            torch.zeros((1024, 128), dtype=torch.float8_e4m3fn),
            torch.ones((1024, 1), dtype=torch.float32),
        )
        dispatch_out = StandardDispatchOutput(
            hidden_states=hidden,
            hidden_states_scale=pre_q[1],
            topk_output=topk_out,
            hidden_states_pre_quant=pre_q,
        )
        fake_qinfo = SimpleNamespace(
            w13_weight=torch.empty((8, 256, 128), dtype=torch.float8_e4m3fn),
            block_shape=[128, 128],
            use_mxfp8=False,
        )
        fake_rcfg = SimpleNamespace(
            num_experts=8,
            num_local_experts=8,
            top_k=2,
            no_combine=False,
        )
        with (
            patch.object(deep_gemm_sm120, "_is_sm120", True),
            self.assertRaisesRegex(ValueError, "SM120"),
        ):
            deep_gemm.pre_permute_standard_to_deep_gemm(
                dispatch_out, fake_qinfo, fake_rcfg, {}
            )

    def test_persistent_kernel_fused_sum_ar_rejection_and_extra_shared_expert_models(
        self,
    ):
        """Verify runs_persistent_kernel(), --enable-fused-moe-sum-all-reduce
        rejection, and shared-expert replication across additional MoE models."""
        from sglang.srt.arg_groups import moe_hook

        self.assertTrue(MoeA2ABackend.SYMM_EP.runs_persistent_kernel())

        with (
            patch.object(
                moe_hook, "get_platform", return_value=SimpleNamespace(is_cuda=True)
            ),
            self.assertRaisesRegex(ValueError, "enable-fused-moe-sum-all-reduce"),
        ):
            validate_symm_ep(_make_server_args(enable_fused_moe_sum_all_reduce=True))

        import pathlib

        models_root = (
            pathlib.Path(__file__).resolve().parents[5]
            / "python"
            / "sglang"
            / "srt"
            / "models"
        )
        for model_file, marker in [
            ("laguna.py", "post_experts_output_is_complete"),
            ("hunyuan_v3.py", "post_experts_output_is_complete"),
            ("kimi_linear.py", "post_experts_output_is_complete"),
            ("llama4.py", "post_experts_output_is_complete"),
            ("bailing_moe_linear.py", "post_experts_output_is_complete"),
            ("exaone_moe.py", "is_symm_ep()"),
            ("llada2.py", "is_symm_ep()"),
        ]:
            src = (models_root / model_file).read_text()
            self.assertIn(marker, src, f"{model_file} missing {marker}")

    def test_dispatch_with_pre_quant_does_not_overwrite_symm_ep_pre_quant(self):
        """Non-StandardDispatcher outputs (SymmEP [EP*M, H]) must never have
        hidden_states_pre_quant overwritten by a local [M, H] pre_quant_input."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatcher,
            StandardDispatchOutput,
        )

        topk_out = StandardTopKOutput(
            topk_weights=torch.ones((2, 2), dtype=torch.float32),
            topk_ids=torch.zeros((2, 2), dtype=torch.int32),
            router_logits=None,
        )
        local_hidden = torch.randn((2, 128), dtype=torch.bfloat16)
        local_pre_quant = (
            torch.zeros((2, 128), dtype=torch.float8_e4m3fn),
            torch.ones((2, 1), dtype=torch.float32),
        )
        dispatched_pre_quant = (
            torch.zeros((8, 128), dtype=torch.float8_e4m3fn),
            torch.ones((8, 1), dtype=torch.float32),
        )

        class _FakeSymmEPDispatcher:
            def dispatch(self, hidden_states, topk_output):
                return StandardDispatchOutput(
                    hidden_states=torch.empty((8, 128), dtype=torch.bfloat16),
                    hidden_states_scale=None,
                    topk_output=topk_output,
                    hidden_states_pre_quant=dispatched_pre_quant,
                )

        # SymmEP dispatcher: preserve [EP*M, H] hidden_states_pre_quant.
        fake_symm_moe = SimpleNamespace(dispatcher=_FakeSymmEPDispatcher())
        out_symm = FusedMoE._dispatch_with_pre_quant(
            fake_symm_moe, local_hidden, topk_out, local_pre_quant
        )
        self.assertIs(out_symm.hidden_states_pre_quant, dispatched_pre_quant)
        self.assertEqual(out_symm.hidden_states_pre_quant[0].shape, (8, 128))

        # StandardDispatcher: still attaches local pre_quant_input as expected.
        class _FakeStdDispatcher(StandardDispatcher):
            def __init__(self):
                pass

            def dispatch(self, hidden_states, topk_output):
                return StandardDispatchOutput(
                    hidden_states=hidden_states,
                    hidden_states_scale=None,
                    topk_output=topk_output,
                )

        fake_std_moe = SimpleNamespace(dispatcher=_FakeStdDispatcher())
        out_std = FusedMoE._dispatch_with_pre_quant(
            fake_std_moe, local_hidden, topk_out, local_pre_quant
        )
        self.assertIs(out_std.hidden_states_pre_quant, local_pre_quant)


if __name__ == "__main__":
    unittest.main()
