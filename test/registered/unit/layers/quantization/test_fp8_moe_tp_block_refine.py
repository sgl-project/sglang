"""Block-FP8 MoE whose TP shard splits checkpoint blocks must load and match TP1.

Qwen3.8-Flash-Next's MTP experts (128x128 blocks, 640 intermediate) put 320 rows
on each of two ranks; the layer used to be rejected. The ranks' outputs must sum
to the unsharded layer's output.
"""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as fused_moe_module
import sglang.srt.layers.quantization.fp8 as fp8_module
from sglang.srt import runtime_context
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    try_get_optimal_moe_config,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.fp8 import (
    Fp8Config,
    _tp_refined_moe_block_sizes,
)
from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
    check_quantized_moe_compatibility,
)
from sglang.srt.model_executor.weight_checker_comparator import (
    select_comparable_weight,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

E, H, I, TOPK, TP, BLOCK = 8, 512, 640, 2, 2, 128
DEVICE = torch.device("cuda")


def _quantize_blocks(w):
    """FP8 weight and FP32 per-128x128-block scales of a [rows, cols] matrix."""
    rows, cols = w.shape
    tiles = w.view(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    scale = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-6) / 448.0
    q = (tiles / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    return q.view(rows, cols), scale.float()


def _random_checkpoint():
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    shards = {}
    for expert_id in range(E):
        for shard_id, shape in (("w1", (I, H)), ("w3", (I, H)), ("w2", (H, I))):
            w = torch.randn(*shape, device=DEVICE, generator=gen) / 16
            # Vary block magnitudes so a scale applied to the wrong block shows.
            blocks = torch.rand(
                shape[0] // BLOCK, shape[1] // BLOCK, device=DEVICE, generator=gen
            )
            w *= (blocks + 0.5).repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
            shards[expert_id, shard_id] = _quantize_blocks(w)
    return shards


def _load(layer, shards):
    for (expert_id, shard_id), (weight, scale) in shards.items():
        prefix = "w2" if shard_id == "w2" else "w13"
        for name, tensor in (
            (f"{prefix}_weight", weight),
            (f"{prefix}_weight_scale_inv", scale),
        ):
            param = getattr(layer, name)
            param.weight_loader(
                param, tensor, name, shard_id=shard_id, expert_id=expert_id
            )


def _dequantize(weight, scale):
    return weight.float() * scale.repeat_interleave(BLOCK, dim=0).repeat_interleave(
        BLOCK, dim=1
    )


def _reference(shards, x, topk_weights, topk_ids):
    """FP32 experts on the dequantized checkpoint, without activation quantization."""
    x = x.float()
    out = torch.zeros_like(x)
    for expert_id in range(E):
        token, slot = (topk_ids == expert_id).nonzero(as_tuple=True)
        w1, w3, w2 = (_dequantize(*shards[expert_id, s]) for s in ("w1", "w3", "w2"))
        h = torch.nn.functional.silu(x[token] @ w1.T) * (x[token] @ w3.T)
        out.index_add_(0, token, topk_weights[token, slot, None] * (h @ w2.T))
    return out


def _relative_error(out, ref):
    return ((out - ref).norm() / ref.norm()).item()


class TestFp8MoETpBlockRefine(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29634)
        torch.set_default_device("cuda")

    @contextmanager
    def _runtime(self, backend, tp_size, tp_rank):
        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(runner_backend=backend),
            # One process stands in for each rank in turn; its groups stay at
            # width 1, and the layer does not reduce across ranks.
            patch.object(runtime_context, "_validate_parallel"),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=tp_size,
                moe_tp_rank=tp_rank,
                tp_size=tp_size,
                tp_rank=tp_rank,
            ),
        ):
            yield

    @staticmethod
    def _build(*, per_tensor=False):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        return FusedMoE(
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            layer_id=0,
            top_k=TOPK,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=None if per_tensor else [BLOCK, BLOCK],
            ),
            prefix="model.layers.0.mlp.experts",
        )

    def _forward(self, backend, shards, x, topk_output, *, tp_size, tp_rank):
        with self._runtime(backend, tp_size, tp_rank):
            model = torch.nn.Module()
            model.experts = self._build().cuda()
            _load(model.experts, shards)
            DefaultModelLoader.postprocess_weights(model, DEVICE)
            # The layer may write its result into the input.
            out = model.experts.forward(x.clone(), topk_output)
            if not isinstance(out, torch.Tensor):
                out = out[0] if isinstance(out, tuple) else out.hidden_states
            return model.experts.quant_method, out.float()

    def _assert_ranks_match_tp1(self, backend, *, blocks, num_tokens, tp_size=TP):
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts

        torch.manual_seed(0)
        shards = _random_checkpoint()
        x = torch.randn(num_tokens, H, dtype=torch.bfloat16) / 4
        with self._runtime(backend, tp_size=1, tp_rank=0):
            topk_output = select_experts(
                hidden_states=x,
                router_logits=torch.randn(num_tokens, E, dtype=torch.float32),
                topk_config=TopKConfig(top_k=TOPK, renormalize=True),
            )
        ref = _reference(shards, x, topk_output.topk_weights, topk_output.topk_ids)

        _, tp1 = self._forward(backend, shards, x, topk_output, tp_size=1, tp_rank=0)
        summed = torch.zeros_like(tp1)
        for rank in range(tp_size):
            method, out = self._forward(
                backend, shards, x, topk_output, tp_size=tp_size, tp_rank=rank
            )
            self.assertEqual(
                (method.weight_block_size, method.w2_weight_block_size), blocks
            )
            summed += out
        # Rounding activations to FP8 dominates both errors (5-7%); misplaced
        # weights or scales would be off by about the size of the output.
        tp1_err, tp2_err = _relative_error(tp1, ref), _relative_error(summed, ref)
        self.assertLess(tp2_err, 1.02 * tp1_err)
        return method

    def test_triton(self):
        # TP splits w13 along N and w2 along K; only those are refined.
        method = self._assert_ranks_match_tp1(
            MoeRunnerBackend.TRITON,
            blocks=([64, BLOCK], [BLOCK, 64]),
            num_tokens=33,
        )
        # The weight checker reads square checkpoint blocks; refined layers
        # must be refused, not dequantized with misplaced scales.
        with self.assertRaises(NotImplementedError):
            select_comparable_weight(method)

    def test_triton_refined_w2_tail(self):
        """A 160-wide shard needs five GEMM2 scale columns with a K block of 32."""
        with set_batch_invariant_mode(False):
            self._assert_ranks_match_tp1(
                MoeRunnerBackend.TRITON,
                blocks=([32, BLOCK], [BLOCK, 32]),
                num_tokens=33,
                tp_size=4,
            )

    def test_triton_down_tma(self):
        # A tuned down config with USE_TMA pre-quantizes the down activation;
        # its groups must follow w2's refined K block.
        def with_down_tma(*args, **kwargs):
            config, (down_config, extra) = try_get_optimal_moe_config(*args, **kwargs)
            return config, ({**(down_config or config), "USE_TMA": True}, extra)

        with (
            patch.object(fused_moe_module, "_moe_support_tma", return_value=True),
            patch.object(fused_moe_module, "try_get_optimal_moe_config", with_down_tma),
        ):
            self._assert_ranks_match_tp1(
                MoeRunnerBackend.TRITON,
                blocks=([64, BLOCK], [BLOCK, 64]),
                num_tokens=33,
            )

    def test_cpu_keeps_checkpoint_block(self):
        # CPU AMX experts run a kernel that takes the checkpoint block, so the
        # split shard must still be rejected at weight creation.
        with (
            patch.object(fp8_module, "_is_cpu", True),
            self._runtime(MoeRunnerBackend.TRITON, tp_size=TP, tp_rank=0),
            self.assertRaisesRegex(ValueError, "not divisible"),
        ):
            self._build()

    def test_startup_check_defers_to_fp8_moe(self):
        # The startup check runs after weights load; for fp8 checkpoints
        # Fp8MoEMethod decides at weight creation instead.
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                quantization_config={
                    "quant_method": "fp8",
                    "weight_block_size": [BLOCK, BLOCK],
                }
            ),
            hf_text_config=SimpleNamespace(moe_intermediate_size=I),
        )
        check_quantized_moe_compatibility(
            model_config=model_config, tp_size=TP, moe_ep_size=1, moe_dp_size=1
        )
        model_config.hf_config.quantization_config["quant_method"] = "other"
        with self.assertRaisesRegex(ValueError, "weight_block_size_n"):
            check_quantized_moe_compatibility(
                model_config=model_config, tp_size=TP, moe_ep_size=1, moe_dp_size=1
            )

    @unittest.skipUnless(
        deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0, "needs DeepGEMM with UE8M0 scales"
    )
    def test_deep_gemm_per_tensor_scales(self):
        """Non-power-of-two expert scales must give the same weights and packed
        scales as block quantization of the dequantized projections."""
        from sglang.srt.layers.quantization.fp8_utils import (
            quant_weight_ue8m0,
            transform_scale_ue8m0,
        )

        with self._runtime(MoeRunnerBackend.DEEP_GEMM, tp_size=1, tp_rank=0):
            layer = self._build(per_tensor=True).cuda()
            scales = (torch.arange(E, dtype=torch.float32) + 1.5) / 128
            layer.w13_weight.fill_(1)
            layer.w2_weight.fill_(1)
            layer.w13_weight_scale.copy_(scales[:, None])
            layer.w2_weight_scale.copy_(scales.flip(0))
            method = layer.quant_method
            method.process_weights_after_loading(layer)
            info = method.get_deep_gemm_quant_info(layer)

            for weight, packed, scale in (
                (info.w13_weight, info.w13_scale, scales),
                (info.w2_weight, info.w2_scale, scales.flip(0)),
            ):
                dequant = scale[:, None, None].expand_as(weight).bfloat16()
                expected, sf = quant_weight_ue8m0(dequant, [BLOCK, BLOCK])
                expected_sf = transform_scale_ue8m0(sf, mn=weight.shape[1])
                torch.testing.assert_close(packed, expected_sf, check_stride=True)
                self.assertTrue(
                    torch.equal(weight.view(torch.uint8), expected.view(torch.uint8))
                )

    @unittest.skipUnless(
        deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0, "needs DeepGEMM with UE8M0 scales"
    )
    def test_deep_gemm(self):
        # Below and above the token count where SM120 switches to its own
        # contiguous layout.
        # The fused SiTU quant kernels take 128-wide groups only.
        self.assertIsNone(
            _tp_refined_moe_block_sizes(
                weight_block_size=[BLOCK, BLOCK],
                intermediate_size_per_partition=I // TP,
                moe_tp_size=TP,
                hidden_size=H,
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                activation="situ",
            )
        )
        for num_tokens in (33, 1100):
            with self.subTest(num_tokens=num_tokens):
                self._assert_ranks_match_tp1(
                    MoeRunnerBackend.DEEP_GEMM,
                    blocks=([64, BLOCK], [BLOCK, 32]),
                    num_tokens=num_tokens,
                )


if __name__ == "__main__":
    unittest.main()
