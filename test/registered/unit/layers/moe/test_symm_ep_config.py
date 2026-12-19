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


if __name__ == "__main__":
    unittest.main()
