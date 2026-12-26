"""Multi-GPU (DP4/TP4/EP4) parity and CUDA-graph tests for MuseSpark1xMoE."""

import os
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import init_distributed_environment
from sglang.srt.distributed.communication_op import tensor_model_parallel_all_reduce
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    initialize_model_parallel,
)
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    dp_gather_replicate,
    dp_scatter,
    get_flags,
    get_global_dp_buffer,
    get_local_dp_buffer,
    initialize_dp_attention,
    set_dp_buffer_len,
)
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.layers.muse_spark import muse_spark_dp_comm as dp_comm
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.models import muse_spark as ms
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=90, stage="base-c", runner_config="4-gpu-b200")

IS_BLACKWELL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10
_TEST_SIZES = (1, 5, 8, 64, 96, 128, 192, 256)
_GRAPH_SIZES = (8, 64, 128, 256)


def _bf16_max_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    ai = a.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    bi = b.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    ao = torch.where((ai & 0x8000) != 0, 0x8000 - ai, ai)
    bo = torch.where((bi & 0x8000) != 0, 0x8000 - bi, bi)
    return int((ao - bo).abs().max().item())


def _pack_topk_ids(topk_ids: torch.Tensor, topk_scores: torch.Tensor) -> torch.Tensor:
    weight_bits = topk_scores.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    return (topk_ids.to(torch.int32) << 16) | weight_bits


def _stock_forward_dp_attention(moe: ms.MuseSpark1xMoE, x: torch.Tensor, fb):
    tp_group = get_parallel().tp_group
    global_hidden = get_global_dp_buffer(tp_group)
    dp_gather_replicate(global_hidden, x, fb)
    output = moe._forward_experts(global_hidden)
    if moe.tp_size > 1:
        output = tensor_model_parallel_all_reduce(output)
    if moe.post_expert_proj is not None:
        output = moe.post_expert_proj(output)
    local_out = get_local_dp_buffer(tp_group)
    dp_scatter(local_out, output, fb)
    return local_out


def _make_muse_config():
    return SimpleNamespace(
        hidden_size=8192,
        moe_hidden_size=4096,
        moe_intermediate_size=1280,
        num_local_experts=512,
        num_shared_experts=0,
        num_experts_per_tok=8,
        routed_scaling_factor=1.0,
        output_multiplier=1.0,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
    )


def _fill_randn(tensor: torch.Tensor, gen: torch.Generator, scale: float):
    tensor.copy_(
        torch.randn(tensor.shape, generator=gen, device=tensor.device, dtype=tensor.dtype)
        * scale
    )


def _populate_shared_weights(moe: ms.MuseSpark1xMoE, device: torch.device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for param, scale in (
            (moe.pre_expert_proj.weight, 0.02),
            (moe.post_expert_proj.weight, 0.02),
            (moe.gate.weight, 0.05),
            (moe.gate.e_score_correction_bias, 0.01),
            (moe.pre_expert_norm.weight, 0.05),
            (moe.experts.post_expert_norm.weight, 0.05),
        ):
            _fill_randn(param, gen, scale)


def _build_moe(config, rank: int, device: torch.device, *, nvfp4: bool, per_token: bool = False):
    quant_config = None
    if nvfp4:
        os.environ["SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION"] = "1" if per_token else "0"
        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            use_per_token_activation=per_token,
        )
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer_idx = 1 if nvfp4 else 0
        moe = ms.MuseSpark1xMoE(
            config=config,
            layer_idx=layer_idx,
            nvfp4_checkpoint=nvfp4,
            prefix=f"model.layers.{layer_idx}.mlp",
            quant_config=quant_config,
        ).to(device=device)
    finally:
        torch.set_default_dtype(prev_dtype)

    _populate_shared_weights(moe, device, seed=1001 if nvfp4 else 3001)
    gen = torch.Generator(device=device).manual_seed((2000 if nvfp4 else 4000) + rank)
    with torch.no_grad():
        exp = moe.experts
        if nvfp4:
            for w in (exp.gate_up_proj, exp.down_proj):
                w.copy_(torch.randint(0, 256, w.shape, generator=gen, device=device, dtype=torch.uint8))
            for s in (exp.gate_up_proj_weight_scale, exp.down_proj_weight_scale):
                s.copy_((torch.rand(s.shape, generator=gen, device=device) * 0.5 + 0.25).to(torch.float8_e4m3fn))
            exp.gate_up_proj_weight_scale_2.fill_(0.05)
            exp.down_proj_weight_scale_2.fill_(0.05)
            exp.gate_up_proj_input_scale.fill_(0.5)
            exp.down_proj_input_scale.fill_(0.5)
            exp.quant_method.process_weights_after_loading(exp)
            exp.set_post_expert_norm(exp.post_expert_norm)
        else:
            _fill_randn(exp.gate_up_proj, gen, 0.02)
            _fill_randn(exp.down_proj, gen, 0.02)
            exp.prepare_trtllm_weights(exp.post_expert_norm)
    return moe


@unittest.skipUnless(IS_BLACKWELL, "Requires Blackwell (SM100+) GPUs")
class TestMuseSparkDpAttentionMultiGpu(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_distributed_environment(world_size=-1, rank=-1, local_rank=-1, backend="nccl")
        cls.world_size = dist.get_world_size()
        cls.rank = dist.get_rank()
        cls.device = torch.device(f"cuda:{cls.rank % torch.cuda.device_count()}")
        torch.cuda.set_device(cls.device)

        parallel = dict(
            tp_size=cls.world_size,
            ep_size=cls.world_size,
            attn_dp_size=cls.world_size,
        )
        server_args = ServerArgs(model_path="dummy", **parallel)
        server_args.moe_a2a_backend = "none"
        server_args.moe_runner_backend = "flashinfer_trtllm"
        server_args.quantization = "modelopt_fp4"
        set_global_server_args_for_scheduler(server_args)
        publish(server_args, role="scheduler")
        initialize_moe_config()
        publish_build_topology(world_rank=cls.rank, **parallel)
        initialize_model_parallel()
        initialize_dp_attention(server_args)

        flags = get_flags().dp
        flags.buffer_hidden_size = 8192
        flags.buffer_dtype = torch.bfloat16
        flags.buffer_device = cls.device

        cls.config = _make_muse_config()
        cls.tp_group = get_parallel().tp_group
        cls.nvfp4_static = _build_moe(cls.config, cls.rank, cls.device, nvfp4=True, per_token=False)
        cls.bf16_moe = _build_moe(cls.config, cls.rank, cls.device, nvfp4=False)
        cls.dp_lease = dp_comm.get_dp_mnnvl_lease()

    @classmethod
    def tearDownClass(cls):
        del cls.nvfp4_static, cls.bf16_moe
        torch.cuda.empty_cache()
        destroy_model_parallel()
        destroy_distributed_environment()

    def _make_batch(self, sizes: list[int], is_max_len: bool):
        global_len = sum(sizes)
        local_len = sizes[self.rank]
        sizes_gpu = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        set_dp_buffer_len(
            global_len,
            local_len,
            is_max_len,
            global_num_tokens=sizes,
            global_num_tokens_gpu=sizes_gpu,
        )
        return SimpleNamespace(
            dp_padding_mode=DpPaddingMode.MAX_LEN if is_max_len else DpPaddingMode.SUM_LEN,
            global_num_tokens_cpu=sizes,
            global_num_tokens_padded_cpu=sizes,
            global_num_tokens_gpu=sizes_gpu,
            global_dp_buffer_len=global_len,
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
        )

    def _assert_rowwise_close(self, out: torch.Tensor, ref: torch.Tensor, min_cos: float, max_rel_l2: float):
        if out.numel() > 0:
            out_f, ref_f = out.float(), ref.float()
            local_min_cos = torch.nn.functional.cosine_similarity(out_f, ref_f, dim=-1).min()
            local_max_rel = ((out_f - ref_f).norm(dim=-1) / (ref_f.norm(dim=-1) + 1e-12)).max()
            local_finite = torch.isfinite(out).all().to(torch.int32)
        else:
            local_min_cos = torch.tensor(1.0, device=self.device, dtype=torch.float32)
            local_max_rel = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            local_finite = torch.tensor(1, device=self.device, dtype=torch.int32)
        # Reduce metrics across ranks so every rank fails together without NCCL desync.
        dist.all_reduce(local_min_cos, op=dist.ReduceOp.MIN)
        dist.all_reduce(local_max_rel, op=dist.ReduceOp.MAX)
        dist.all_reduce(local_finite, op=dist.ReduceOp.MIN)
        self.assertEqual(int(local_finite.item()), 1)
        self.assertGreaterEqual(float(local_min_cos.item()), min_cos)
        self.assertLessEqual(float(local_max_rel.item()), max_rel_l2)

    def _assert_parity(
        self,
        moe: ms.MuseSpark1xMoE,
        sizes: list[int],
        *,
        is_max_len: bool,
        min_cos: float,
        max_rel_l2: float,
        pass_router_input: bool = False,
    ):
        gen = torch.Generator(device=self.device).manual_seed(7000 + self.rank + sizes[self.rank] * 13)
        x = torch.randn((sizes[self.rank], moe.hidden_size), generator=gen, device=self.device, dtype=torch.bfloat16)
        fb = self._make_batch(sizes, is_max_len)
        with torch.no_grad():
            ref = _stock_forward_dp_attention(moe, x, fb)
            out = moe._forward_dp_attention(x, fb, router_input=x.float() if pass_router_input else None)
        torch.cuda.synchronize()
        self.assertEqual(out.shape, ref.shape)
        self._assert_rowwise_close(out, ref, min_cos, max_rel_l2)

    def _assert_cuda_graph_parity(self, moe: ms.MuseSpark1xMoE, m_local: int, min_cos: float, max_rel_l2: float):
        fb = self._make_batch([m_local] * self.world_size, is_max_len=True)
        x_buf = torch.randn((m_local, moe.hidden_size), device=self.device, dtype=torch.bfloat16)
        r_buf = x_buf.float()
        with torch.no_grad():
            for _ in range(3):
                moe._forward_dp_attention(x_buf, fb, router_input=r_buf)
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            y_buf = moe._forward_dp_attention(x_buf, fb, router_input=r_buf)
        torch.cuda.synchronize()
        dist.barrier()

        for step in range(4):
            gen = torch.Generator(device=self.device).manual_seed(9000 + step * 31 + self.rank)
            x_new = torch.randn((m_local, moe.hidden_size), generator=gen, device=self.device, dtype=torch.bfloat16)
            x_buf.copy_(x_new)
            r_buf.copy_(x_new.float())
            graph.replay()
            torch.cuda.synchronize()
            with torch.no_grad():
                opt_eager = moe._forward_dp_attention(x_new, fb, router_input=x_new.float())
                ref = _stock_forward_dp_attention(moe, x_new, fb)
            torch.cuda.synchronize()
            ulp = torch.tensor(_bf16_max_ulp_diff(y_buf, opt_eager), device=self.device, dtype=torch.int32)
            dist.all_reduce(ulp, op=dist.ReduceOp.MAX)
            self.assertEqual(int(ulp.item()), 0)
            self._assert_rowwise_close(y_buf, ref, min_cos, max_rel_l2)

    def test_nvfp4_row_pack_unpack_roundtrip_bitwise_exact(self):
        torch.manual_seed(123 + self.rank)
        for num_rows in (0, *_TEST_SIZES):
            for hidden in (256, 4096):
                for top_k in (2, 8):
                    for packed_only in (True, False):
                        for has_pts in (False, True):
                            hs_fp4 = torch.randint(0, 256, (num_rows, hidden // 2), dtype=torch.uint8, device=self.device)
                            hs_sf_u8 = torch.randint(0, 256, (num_rows, hidden // 16), dtype=torch.uint8, device=self.device)
                            topk_ids = torch.randint(0, 512, (num_rows, top_k), dtype=torch.int32, device=self.device)
                            if num_rows > 0:
                                topk_ids[0, 0] = 0
                            topk_scores = torch.rand((num_rows, top_k), dtype=torch.float32, device=self.device)
                            packed_topk = _pack_topk_ids(topk_ids, topk_scores)
                            pts = torch.rand((num_rows,), dtype=torch.float32, device=self.device) if has_pts else None

                            packed = dp_comm.pack_nvfp4_dp_rows(
                                hs_fp4,
                                hs_sf_u8.view(torch.float8_e4m3fn),
                                packed_topk,
                                topk_ids,
                                topk_scores,
                                pts,
                                expert_hidden_size=hidden,
                                top_k=top_k,
                                packed_only=packed_only,
                                has_pts=has_pts,
                            )
                            self.assertEqual((packed.numel() * packed.element_size()) % 16, 0)
                            out_fp4, out_sf, out_pts, out_scores, out_ids, out_pk = dp_comm.unpack_nvfp4_dp_rows(
                                packed,
                                expert_hidden_size=hidden,
                                top_k=top_k,
                                packed_only=packed_only,
                                has_pts=has_pts,
                            )
                            self.assertTrue(torch.equal(out_fp4, hs_fp4))
                            self.assertTrue(torch.equal(out_sf.view(torch.uint8), hs_sf_u8))
                            self.assertTrue(torch.equal(out_pk, packed_topk))
                            if has_pts:
                                self.assertTrue(torch.equal(out_pts.view(torch.int32), pts.view(torch.int32)))
                            else:
                                self.assertIsNone(out_pts)
                            if not packed_only:
                                self.assertTrue(torch.equal(out_ids, topk_ids))
                                self.assertTrue(torch.equal(out_scores.view(torch.int32), topk_scores.view(torch.int32)))

    def test_nvfp4_local_quant_and_mnnvl_gather_bitwise_exact(self):
        if not dp_comm.can_mnnvl_direct_ag(self.dp_lease):
            self.skipTest("MNNVL direct all-gather unavailable on this topology")
        for m in _TEST_SIZES:
            gen = torch.Generator(device=self.device).manual_seed(5500 + self.rank + m)
            local_e = torch.randn((m, self.config.moe_hidden_size), generator=gen, device=self.device, dtype=torch.bfloat16)
            fb = self._make_batch([m] * self.world_size, is_max_len=True)
            with torch.no_grad():
                global_e = torch.empty((m * self.world_size, self.config.moe_hidden_size), device=self.device, dtype=torch.bfloat16)
                dp_gather_replicate(global_e, local_e, fb)
                ref_fp4, ref_sf, _ = self.nvfp4_static.experts.prepare_input(global_e, self.nvfp4_static.pre_expert_norm)
                loc_fp4, loc_sf, loc_pts = self.nvfp4_static.experts.prepare_input(local_e, self.nvfp4_static.pre_expert_norm)
                dummy_pk = (
                    torch.arange(m * self.config.num_experts_per_tok, device=self.device, dtype=torch.int32)
                    .view(m, self.config.num_experts_per_tok)
                    + self.rank * 100000
                )
                loc_packed = dp_comm.pack_nvfp4_dp_rows(
                    loc_fp4,
                    loc_sf,
                    dummy_pk,
                    dummy_pk,
                    dummy_pk.view(torch.float32),
                    loc_pts,
                    expert_hidden_size=self.config.moe_hidden_size,
                    top_k=self.config.num_experts_per_tok,
                    packed_only=True,
                    has_pts=False,
                )
                g_packed = dp_comm._mnnvl_all_gather(self.dp_lease, loc_packed, m * self.world_size)
                self.assertIsNotNone(g_packed)
                g_fp4, g_sf, *_ = dp_comm.unpack_nvfp4_dp_rows(
                    g_packed,
                    expert_hidden_size=self.config.moe_hidden_size,
                    top_k=self.config.num_experts_per_tok,
                    packed_only=True,
                    has_pts=False,
                )
                self.assertTrue(torch.equal(g_fp4, ref_fp4))
                self.assertTrue(torch.equal(g_sf.view(torch.uint8), ref_sf.view(torch.uint8)))

    def test_mnnvl_reduce_scatter_parity(self):
        if self.dp_lease is None:
            self.skipTest("MNNVL collectives unavailable on this topology")
        for m in _TEST_SIZES:
            gen = torch.Generator(device=self.device).manual_seed(6600 + self.rank + m)
            partial = torch.randn((m * self.world_size, self.config.moe_hidden_size), generator=gen, device=self.device, dtype=torch.bfloat16)
            spec = dp_comm.DpGatherSpec(
                forward_batch=self._make_batch([m] * self.world_size, is_max_len=True),
                tp_group=self.tp_group,
                lease=self.dp_lease,
                use_mnnvl=True,
                is_max_len=True,
                global_len=m * self.world_size,
                expert_hidden_size=self.config.moe_hidden_size,
                top_k=self.config.num_experts_per_tok,
                gather_nvfp4=False,
                packed_only=True,
                has_pts=False,
                apply_bf16_norm=False,
            )
            with torch.no_grad():
                ref_local = tensor_model_parallel_all_reduce(partial.clone())[
                    self.rank * m : (self.rank + 1) * m
                ].contiguous()
                rs_local = dp_comm.dp_reduce_scatter_expert_output(
                    partial, spec, parallel=get_parallel(), local_len=m, needs_reduce=True
                )
            ulp = torch.tensor(_bf16_max_ulp_diff(rs_local, ref_local), device=self.device, dtype=torch.int32)
            dist.all_reduce(ulp, op=dist.ReduceOp.MAX)
            self.assertLessEqual(int(ulp.item()), 1)

    def test_nvfp4_static_end_to_end_and_cuda_graph(self):
        for m in _TEST_SIZES:
            self._assert_parity(self.nvfp4_static, [m] * self.world_size, is_max_len=True, min_cos=0.995, max_rel_l2=0.08, pass_router_input=(m % 2 == 0))
        self._assert_parity(self.nvfp4_static, [5, 0, 11, 3], is_max_len=False, min_cos=0.995, max_rel_l2=0.08, pass_router_input=True)
        for m in _GRAPH_SIZES:
            self._assert_cuda_graph_parity(self.nvfp4_static, m, 0.995, 0.08)

    def test_nvfp4_per_token_scale_end_to_end_and_cuda_graph(self):
        nvfp4_pts = _build_moe(self.config, self.rank, self.device, nvfp4=True, per_token=True)
        try:
            for m in (1, 5, 64, 128, 256):
                self._assert_parity(nvfp4_pts, [m] * self.world_size, is_max_len=True, min_cos=0.995, max_rel_l2=0.08, pass_router_input=True)
            self._assert_cuda_graph_parity(nvfp4_pts, 128, 0.995, 0.08)
        finally:
            del nvfp4_pts
            torch.cuda.empty_cache()

    def test_bf16_trtllm_end_to_end_and_cuda_graph(self):
        for m in _TEST_SIZES:
            self._assert_parity(self.bf16_moe, [m] * self.world_size, is_max_len=True, min_cos=0.9999, max_rel_l2=1e-2, pass_router_input=(m % 2 == 0))
        self._assert_parity(self.bf16_moe, [5, 0, 11, 3], is_max_len=False, min_cos=0.9999, max_rel_l2=1e-2, pass_router_input=True)
        for m in _GRAPH_SIZES:
            self._assert_cuda_graph_parity(self.bf16_moe, m, 0.9999, 1e-2)


if __name__ == "__main__":
    if "LOCAL_RANK" in os.environ:
        unittest.main()
    else:
        multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
