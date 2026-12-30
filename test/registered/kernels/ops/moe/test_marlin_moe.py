import itertools
import unittest
from types import SimpleNamespace
from typing import Callable, Optional
from unittest import mock

import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    prepare_moe_nvfp4_layer_for_marlin,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_marlin_utils import awq_marlin_quantize, marlin_quantize
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=91, stage="base-b", runner_config="1-gpu-small")

set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))


def stack_and_dev(tensors: list[torch.Tensor]):
    dev = tensors[0].device
    return torch.stack(tensors, dim=0).to(dev)


def torch_experts(
    a: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    quant_dtype: Optional[torch.dtype] = None,
    apply_router_weights_on_input: bool = False,
    activation: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    assert (
        global_num_experts == -1
        or (global_num_experts == w1.shape[0] and expert_map is None)
        or (expert_map is not None and global_num_experts == expert_map.shape[0])
    ), "Invalid expert configuration"

    M, K = a.shape
    topk = topk_ids.shape[1]

    if apply_router_weights_on_input:
        assert topk == 1, "apply_router_weights_on_input only works with topk=1"
        a = a * topk_weight.to(a.dtype)

    a = a.view(M, -1, K).repeat(1, topk, 1).reshape(-1, K)

    out = torch.zeros(M * topk, w2.shape[1], dtype=a.dtype, device=a.device)

    num_experts = w1.shape[0]

    topk_ids = topk_ids.view(-1)
    if expert_map is not None:
        topk_ids = expert_map[topk_ids]

    f32 = torch.float32

    for i in range(num_experts):
        mask = topk_ids == i
        if mask.sum():
            if quant_dtype is None:
                tmp1 = a[mask] @ w1[i].transpose(0, 1)
                tmp2 = (activation or SiluAndMul())(tmp1)
                out[mask] = tmp2 @ w2[i].transpose(0, 1)

    if apply_router_weights_on_input:
        return out
    else:
        return (
            (out.view(M, -1, w2.shape[1]).to(f32) * topk_weight.view(M, -1, 1))
            .sum(dim=1)
            .to(out.dtype)
        )


def torch_moe(
    a: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    score: torch.Tensor,
    topk: int,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    activation: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)
    return torch_experts(
        a,
        w1,
        w2,
        topk_weight,
        topk_ids,
        global_num_experts,
        expert_map,
        activation=activation,
    )


def marlin_moe_generate_valid_test_cases():
    m_list = [1, 123, 666]
    n_list = [128, 1024]
    k_list = [256, 2048]
    e_list = [4, 12]
    topk_list = [2, 3]
    dtype_list = [torch.half, torch.bfloat16]
    group_size_list = [64, 128]
    act_order_list = [True, False]
    quant_type_list = [
        scalar_types.uint4,
        scalar_types.uint4b8,
    ]
    is_k_full_list = [True, False]

    all_combinations = itertools.product(
        m_list,
        n_list,
        k_list,
        e_list,
        topk_list,
        dtype_list,
        group_size_list,
        act_order_list,
        quant_type_list,
        is_k_full_list,
    )

    def is_valid(m, n, k, e, topk, dtype, group_size, act_order, quant_type, is_k_full):
        if group_size > 0 and k % group_size != 0:
            return False

        if act_order:
            if group_size in (-1, k, n):
                return False
            if quant_type not in [scalar_types.uint4b8]:
                return False
        else:
            if not is_k_full:
                return False

        return True

    cases = []
    for case in all_combinations:
        if is_valid(*case):
            cases.append(case)
    # End-to-end Marlin alignment with the production top-8 router shape.
    cases.append(
        (16, 128, 256, 128, 8, torch.bfloat16, 128, False, scalar_types.uint4, True)
    )
    return cases


class TestFusedMarlinMoe(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("This test requires a CUDA device.")
        torch.set_default_device("cuda")

    def test_fp8_w8a16_moe(self):
        from types import SimpleNamespace

        from sglang.srt.layers.quantization.marlin_utils_fp8 import (
            prepare_moe_fp8_layer_for_marlin,
        )
        from sglang.srt.lora.moe.base_gemm_provider.marlin import (
            MarlinFp8PairProvider,
        )
        from sglang.srt.lora.moe.quant_info import MoeLoraFp8MarlinQuantInfo

        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("FP8 Marlin MoE requires SM90 or newer")

        dim, experts = 128, 2
        rng = torch.Generator(device="cuda").manual_seed(3)
        w13 = torch.randn(experts, 2 * dim, dim, generator=rng).to(torch.float8_e4m3fn)
        w2 = torch.randn(experts, dim, dim, generator=rng).to(torch.float8_e4m3fn)
        layer = SimpleNamespace(
            w13_weight=w13,
            w2_weight=w2,
            w13_weight_scale=torch.full((experts, 2 * dim, 1), 0.125),
            w2_weight_scale=torch.full((experts, dim, 1), 0.0625),
            hidden_size=dim,
            intermediate_size_per_partition=dim,
            num_local_experts=experts,
            moe_runner_config=SimpleNamespace(
                is_gated=True, activation="silu", apply_router_weight_on_input=False
            ),
        )
        prepare_moe_fp8_layer_for_marlin(
            layer, [1, 128], torch.bfloat16, scales="weight_scale"
        )
        provider = MarlinFp8PairProvider(MoeLoraFp8MarlinQuantInfo.from_layer(layer))
        x = torch.randn(3, dim, generator=rng, dtype=torch.bfloat16)
        ids = torch.tensor([[0], [1], [1]], dtype=torch.int32)
        state = provider.prepare(x, ids, 1)
        gateup = x.new_zeros(provider.gateup_out_shape(state))
        provider.gateup(state, gateup)
        out = x.new_zeros(provider.down_out_shape(state))
        provider.down(state, SiluAndMul()(gateup), out)

        ref = torch_experts(
            x,
            w13.bfloat16() * 0.125,
            w2.bfloat16() * 0.0625,
            x.new_ones(ids.shape),
            ids,
        )
        self.assertLess(
            float((out.float() - ref.float()).norm() / ref.float().norm()), 0.02
        )

    def test_fused_marlin_moe(self):
        test_cases = marlin_moe_generate_valid_test_cases()

        for (
            m,
            n,
            k,
            e,
            topk,
            dtype,
            group_size,
            act_order,
            quant_type,
            is_k_full,
        ) in test_cases:
            with self.subTest(
                m=m,
                n=n,
                k=k,
                e=e,
                topk=topk,
                dtype=dtype,
                group_size=group_size,
                act_order=act_order,
                quant_type=quant_type,
                is_k_full=is_k_full,
            ):
                torch.manual_seed(0)

                has_zp = quant_type in [scalar_types.uint4, scalar_types.uint8]

                if act_order:
                    if group_size == -1:
                        continue
                    if group_size in (k, n):
                        continue
                    if has_zp:
                        continue
                else:
                    if not is_k_full:
                        continue

                a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
                w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 20
                w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 20

                e_map = None

                w_ref1_l = []
                qweight1_l = []
                scales1_l = []
                zeros1_l = []
                g_idx1_l = []
                sort_indices1_l = []

                for i in range(w1.shape[0]):
                    if has_zp:
                        w_ref1, qweight1, scales1, zeros1 = awq_marlin_quantize(
                            w1[i].transpose(1, 0), quant_type, group_size
                        )

                        w_ref1_l.append(w_ref1.T)
                        qweight1_l.append(qweight1)
                        scales1_l.append(scales1)
                        zeros1_l.append(zeros1)
                    else:
                        test_perm = torch.randperm(k)
                        w_ref1, qweight1, scales1, g_idx1, sort_indices1, _ = (
                            marlin_quantize(
                                w1[i].transpose(1, 0),
                                quant_type,
                                group_size,
                                act_order,
                                test_perm,
                            )
                        )

                        w_ref1_l.append(w_ref1.T)
                        qweight1_l.append(qweight1)
                        scales1_l.append(scales1)
                        g_idx1_l.append(g_idx1)
                        sort_indices1_l.append(sort_indices1)

                w_ref1 = stack_and_dev(w_ref1_l)
                qweight1 = stack_and_dev(qweight1_l).contiguous()
                scales1 = stack_and_dev(scales1_l)
                g_idx1 = stack_and_dev(g_idx1_l) if g_idx1_l else None
                zeros1 = stack_and_dev(zeros1_l) if zeros1_l else None
                sort_indices1 = (
                    stack_and_dev(sort_indices1_l) if sort_indices1_l else None
                )

                w_ref2_l = []
                qweight2_l = []
                scales2_l = []
                zeros2_l = []
                g_idx2_l = []
                sort_indices2_l = []

                for i in range(w2.shape[0]):
                    if has_zp:
                        w_ref2, qweight2, scales2, zeros2 = awq_marlin_quantize(
                            w2[i].transpose(1, 0), quant_type, group_size
                        )

                        w_ref2_l.append(w_ref2.T)
                        qweight2_l.append(qweight2)
                        scales2_l.append(scales2)
                        zeros2_l.append(zeros2)
                    else:
                        test_perm = torch.randperm(n)
                        w_ref2, qweight2, scales2, g_idx2, sort_indices2, _ = (
                            marlin_quantize(
                                w2[i].transpose(1, 0),
                                quant_type,
                                group_size,
                                act_order,
                                test_perm,
                            )
                        )

                        w_ref2_l.append(w_ref2.T)
                        qweight2_l.append(qweight2)
                        scales2_l.append(scales2)
                        g_idx2_l.append(g_idx2)
                        sort_indices2_l.append(sort_indices2)

                w_ref2 = stack_and_dev(w_ref2_l)
                qweight2 = stack_and_dev(qweight2_l).contiguous()
                scales2 = stack_and_dev(scales2_l)
                g_idx2 = stack_and_dev(g_idx2_l) if g_idx2_l else None
                zeros2 = stack_and_dev(zeros2_l) if zeros2_l else None
                sort_indices2 = (
                    stack_and_dev(sort_indices2_l) if sort_indices2_l else None
                )

                score = torch.randn((m, e), device="cuda", dtype=dtype)
                from sglang.srt.layers.moe.topk import fused_topk_torch_native

                topk_weights, topk_ids = fused_topk_torch_native(a, score, topk, False)
                if e == 128:
                    # Match the production router dtype for medium-batch alignment.
                    topk_ids = topk_ids.to(torch.int32)

                torch_output = torch_moe(
                    a,
                    w_ref1,
                    w_ref2,
                    score,
                    topk,
                    global_num_experts=e,
                    expert_map=e_map,
                )

                marlin_output = fused_marlin_moe(
                    a,
                    qweight1,
                    qweight2,
                    scales1,
                    scales2,
                    score,
                    topk_weights,
                    topk_ids,
                    global_num_experts=e,
                    expert_map=e_map,
                    g_idx1=g_idx1,
                    g_idx2=g_idx2,
                    sort_indices1=sort_indices1,
                    sort_indices2=sort_indices2,
                    w1_zeros=zeros1,
                    w2_zeros=zeros2,
                    num_bits=4,
                    is_k_full=is_k_full,
                )

                torch.testing.assert_close(
                    marlin_output, torch_output, atol=5e-2, rtol=0
                )

    def test_marlin_runner_soft_clamped_relu2(self):
        """Non-gated ReLU2 must honor the runner clamp and preserve the unclamped path."""
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.marlin import (
            MarlinMoeQuantInfo,
            fused_experts_none_to_marlin,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        x = torch.linspace(-8, 8, 512, device="cuda", dtype=torch.bfloat16).view(2, 256)
        # A negative unit diagonal gives uint4b8 an exact BF16 scale of 1/8,
        # avoiding the extra rounding from a positive diagonal's 1/7 scale.
        projection = -torch.eye(256, device=x.device, dtype=x.dtype)
        ref, packed, scales, *_ = marlin_quantize(
            projection, scalar_types.uint4b8, -1, False
        )
        info = MarlinMoeQuantInfo(
            w13_qweight=packed[None],
            w2_qweight=packed[None],
            w13_scales=scales[None],
            w2_scales=scales[None],
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
        )
        route = StandardTopKOutput(
            topk_weights=torch.ones(2, 1, device=x.device),
            topk_ids=torch.zeros(2, 1, dtype=torch.int32, device=x.device),
            router_logits=x.new_zeros(2, 1),
        )
        dispatch = StandardDispatchOutput(x, None, route)
        for limit in (None, 2.0):
            with self.subTest(limit=limit):
                config = MoeRunnerConfig(
                    activation="relu2", is_gated=False, gemm1_clamp_limit=limit
                )
                y = x @ ref
                if limit is not None:
                    y = (limit * torch.tanh(y.float() / limit)).to(x.dtype)
                expected = torch.relu(y).square() @ ref
                actual = fused_experts_none_to_marlin(dispatch, info, config)
                torch.testing.assert_close(
                    actual.hidden_states, expected, atol=1e-3, rtol=0.02
                )

    def test_fused_marlin_moe_gpt_oss_activation(self):
        """With gemm1_alpha and clamp_limit, the first GEMM's [gate | up] halves go
        through gate * sigmoid(alpha * gate) * (up + 1), gate clamped above and up
        clamped both ways, into the buffer the second GEMM reads."""
        alpha, limit = 1.702, 7.0
        e, topk, n, k, group_size = 4, 2, 128, 256, 128
        quant_type = scalar_types.uint4b8

        def gpt_oss(x: torch.Tensor) -> torch.Tensor:
            gate = x[:, :n].float().clamp(max=limit)
            up = x[:, n:].float().clamp(min=-limit, max=limit)
            return (gate * torch.sigmoid(alpha * gate) * (up + 1)).to(x.dtype)

        def quantize(w):
            refs, qweights, scales = [], [], []
            for i in range(w.shape[0]):
                ref, qweight, scale, _, _, _ = marlin_quantize(
                    w[i].transpose(1, 0),
                    quant_type,
                    group_size,
                    False,
                    torch.randperm(w.shape[2]),
                )
                refs.append(ref.T)
                qweights.append(qweight)
                scales.append(scale)
            return (
                stack_and_dev(refs),
                stack_and_dev(qweights).contiguous(),
                stack_and_dev(scales),
            )

        for m, dtype in itertools.product((1, 123), (torch.half, torch.bfloat16)):
            with self.subTest(m=m, dtype=dtype):
                torch.manual_seed(0)
                a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
                w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 20
                w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 20
                w_ref1, qweight1, scales1 = quantize(w1)
                w_ref2, qweight2, scales2 = quantize(w2)
                score = torch.randn((m, e), device="cuda", dtype=dtype)
                from sglang.srt.layers.moe.topk import fused_topk_torch_native

                topk_weights, topk_ids = fused_topk_torch_native(a, score, topk, False)
                torch_output = torch_moe(
                    a,
                    w_ref1,
                    w_ref2,
                    score,
                    topk,
                    global_num_experts=e,
                    activation=gpt_oss,
                )
                marlin_output = fused_marlin_moe(
                    a,
                    qweight1,
                    qweight2,
                    scales1,
                    scales2,
                    score,
                    topk_weights,
                    topk_ids,
                    global_num_experts=e,
                    num_bits=4,
                    clamp_limit=limit,
                    gemm1_alpha=alpha,
                )
                torch.testing.assert_close(
                    marlin_output, torch_output, atol=5e-2, rtol=0
                )

    def _run_expert_parallelism_test(self, *, remote_routes: bool = False):
        m_list = [1, 16, 128]
        e_list = [8, 16]

        for m in m_list:
            for e in e_list:
                with self.subTest(m=m, e=e):
                    torch.manual_seed(100)

                    n, k = 256, 256
                    topk = 2
                    ep_size = 2
                    group_size = 128
                    dtype = torch.bfloat16
                    quant_type = scalar_types.uint4b8

                    local_e = e // ep_size
                    e_ids = torch.arange(local_e, device="cuda", dtype=torch.int32)
                    e_map = torch.full((e,), -1, device="cuda", dtype=torch.int32)
                    e_map[e_ids] = torch.arange(
                        local_e, device="cuda", dtype=torch.int32
                    )

                    a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
                    w1_full = (
                        torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 20
                    )
                    w2_full = torch.randn((e, k, n), device="cuda", dtype=dtype) / 20

                    score = torch.randn((m, e), device="cuda", dtype=dtype)
                    if remote_routes:
                        score[0, e_ids] = -100.0
                    else:
                        score[:, e_ids] += 10.0

                    w1 = w1_full[e_ids]
                    w2 = w2_full[e_ids]

                    w_ref1_l, qweight1_l, scales1_l = [], [], []
                    for i in range(local_e):
                        test_perm = torch.randperm(k)
                        w_ref1, qweight1, scales1, _, _, _ = marlin_quantize(
                            w1[i].transpose(1, 0),
                            quant_type,
                            group_size,
                            False,
                            test_perm,
                        )
                        w_ref1_l.append(w_ref1.T)
                        qweight1_l.append(qweight1)
                        scales1_l.append(scales1)

                    w_ref2_l, qweight2_l, scales2_l = [], [], []
                    for i in range(local_e):
                        test_perm = torch.randperm(n)
                        w_ref2, qweight2, scales2, _, _, _ = marlin_quantize(
                            w2[i].transpose(1, 0),
                            quant_type,
                            group_size,
                            False,
                            test_perm,
                        )
                        w_ref2_l.append(w_ref2.T)
                        qweight2_l.append(qweight2)
                        scales2_l.append(scales2)

                    w_ref1 = stack_and_dev(w_ref1_l)
                    qweight1 = stack_and_dev(qweight1_l).contiguous()
                    scales1 = stack_and_dev(scales1_l)

                    w_ref2 = stack_and_dev(w_ref2_l)
                    qweight2 = stack_and_dev(qweight2_l).contiguous()
                    scales2 = stack_and_dev(scales2_l)

                    from sglang.srt.layers.moe.topk import fused_topk_torch_native

                    topk_weights, topk_ids = fused_topk_torch_native(
                        a, score, topk, False
                    )
                    if remote_routes:
                        marlin_topk_ids = e_map[topk_ids].to(torch.int32)
                        self.assertTrue((marlin_topk_ids == -1).any())
                        self.assertTrue((marlin_topk_ids[0] == -1).all())
                    else:
                        marlin_topk_ids = topk_ids

                    w_ref1_full = w1_full.clone()
                    w_ref2_full = w2_full.clone()
                    w_ref1_full[e_ids] = w_ref1
                    w_ref2_full[e_ids] = w_ref2

                    torch_output = torch_moe(
                        a,
                        w_ref1_full,
                        w_ref2_full,
                        score,
                        topk,
                        global_num_experts=e,
                        expert_map=e_map,
                    )

                    marlin_output = fused_marlin_moe(
                        a,
                        qweight1,
                        qweight2,
                        scales1,
                        scales2,
                        score,
                        topk_weights,
                        marlin_topk_ids,
                        global_num_experts=e,
                        expert_map=e_map,
                        num_bits=4,
                        is_k_full=True,
                    )

                    torch.testing.assert_close(
                        marlin_output, torch_output, atol=5e-2, rtol=0
                    )
                    if remote_routes:
                        torch.testing.assert_close(
                            marlin_output[0],
                            torch.zeros_like(marlin_output[0]),
                            atol=0,
                            rtol=0,
                        )

    def test_fused_marlin_moe_expert_parallelism(self):
        self._run_expert_parallelism_test(remote_routes=False)

    def test_fused_marlin_moe_expert_parallelism_remote_routes(self):
        self._run_expert_parallelism_test(remote_routes=True)

    def test_fused_marlin_moe_deterministic_is_batch_invariant(self):
        """Under --enable-deterministic-inference a token's output bits must not
        depend on the other tokens in the call (NVFP4, Qwen4-35B-A3B TP2 shape)."""
        e, hidden, inter, topk = 256, 2048, 256, 8
        g = torch.Generator(device="cpu").manual_seed(0)

        def u8(*shape):
            return torch.randint(
                0, 256, shape, generator=g, dtype=torch.uint8, device="cpu"
            ).cuda()

        def fp8_scale(*shape):
            scale = torch.rand(shape, generator=g, device="cpu") * 0.5 + 0.25
            return scale.to(torch.float8_e4m3fn).cuda()

        def param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        layer = SimpleNamespace(
            w13_weight=param(u8(e, 2 * inter, hidden // 2)),
            w2_weight=param(u8(e, hidden, inter // 2)),
            w13_weight_scale=param(fp8_scale(e, 2 * inter, hidden // 16)),
            w2_weight_scale=param(fp8_scale(e, hidden, inter // 16)),
            w13_weight_scale_2=param(torch.full((e,), 1 / 64, device="cuda")),
            w2_weight_scale_2=param(torch.full((e,), 1 / 64, device="cuda")),
            moe_runner_config=SimpleNamespace(is_gated=True),
            intermediate_size_per_partition=inter,
            params_dtype=torch.bfloat16,
            quant_config=SimpleNamespace(group_size=16),
        )
        prepare_moe_nvfp4_layer_for_marlin(layer)

        def tokens(m, seed):
            gen = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn(m, hidden, generator=gen, device="cpu") / 4
            logits = torch.randn(m, e, generator=gen, device="cpu")
            logits[:, :16] += 3  # a concentrated router: experts hold many tokens
            w, ids = torch.topk(torch.softmax(logits, -1), topk, dim=-1)
            w = w / w.sum(-1, keepdim=True)
            return (
                x.to(torch.bfloat16).cuda(),
                ids.to(torch.int32).cuda(),
                w.float().cuda(),
            )

        def run(x, ids, w):
            return fused_marlin_moe(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                gating_output=torch.empty(x.shape[0], e, device="cuda"),
                topk_weights=w,
                topk_ids=ids,
                global_num_experts=e,
                w1_global_scale=layer.w13_weight_scale_2,
                w2_global_scale=layer.w2_weight_scale_2,
                num_bits=4,
            )

        det = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=True)
        )
        published = SimpleNamespace(is_config_namespace_published=lambda name: True)
        mod = fused_marlin_moe.__module__
        with (
            mock.patch(f"{mod}.get_exec", return_value=det),
            mock.patch(f"{mod}.get_context", return_value=published),
        ):
            for n_target in (1, 8):
                xt, it, wt = tokens(n_target, 1)
                alone = run(xt, it, wt)
                # 3..4096 tokens: every M block size (8..64) and both tile paths
                for m in (3, 16, 64, 200, 512, 1500, 4096):
                    if m <= n_target:
                        continue
                    xp, ip, wp = tokens(m - n_target, 100 + m)
                    for pos in (0, m - n_target):
                        x = torch.cat([xp[:pos], xt, xp[pos:]])
                        ids = torch.cat([ip[:pos], it, ip[pos:]])
                        w = torch.cat([wp[:pos], wt, wp[pos:]])
                        with self.subTest(n_target=n_target, m=m, pos=pos):
                            out = run(x, ids, w)[pos : pos + n_target]
                            self.assertTrue(torch.equal(out, alone))
                x, ids, w = tokens(2700, 7)
                first = run(x, ids, w)
                for _ in range(5):
                    self.assertTrue(torch.equal(run(x, ids, w), first))


if __name__ == "__main__":
    unittest.main(verbosity=2)
