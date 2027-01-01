"""Two ranks with 352-wide W4A16 expert shards must add up to the dequantized MoE."""

import unittest

import torch
import torch.nn.functional as F
from test_compressed_tensors_wna16_moe_gelu import QUANT_CONFIG, _random_shard

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsWNA16MoE,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_context, get_flags
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import assert_output_close, init_single_process_dist
from sglang.test.parallel_groups import parallel_scope
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

E, H, N_INTER, TOPK, M = 2, 2816, 704, 2, 32
TP = 2
GROUP_SIZE = 32
DEVICE = torch.device("cuda")


def _random_checkpoint(seed):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    shards, w13, w2 = {}, [], []
    for expert_id in range(E):
        dense = {}
        for shard_id, (rows, cols) in (
            ("w1", (N_INTER, H)),
            ("w3", (N_INTER, H)),
            ("w2", (H, N_INTER)),
        ):
            shards[expert_id, shard_id], dense[shard_id] = _random_shard(
                rows, cols, gen
            )
        w13.append(torch.cat([dense["w1"], dense["w3"]]))
        w2.append(dense["w2"])
    return shards, torch.stack(w13), torch.stack(w2)


def _reference(x, w13, w2, topk_weights, topk_ids):
    out = torch.zeros(x.shape[0], H, device=DEVICE)
    for t in range(x.shape[0]):
        for k in range(TOPK):
            e = int(topk_ids[t, k])
            gate_up = w13[e] @ x[t].float()
            h = F.gelu(gate_up[:N_INTER], approximate="tanh") * gate_up[N_INTER:]
            out[t] += topk_weights[t, k].float() * (w2[e] @ h)
    return out


class TestWNA16MoEMarlinPaddedShard(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29637)
        torch.set_default_device("cuda")
        cls.addClassCleanup(torch.set_default_device, None)

    def _rank_output(self, rank, shards, x, topk_output):
        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(runner_backend=MoeRunnerBackend.MARLIN),
            parallel_scope(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=TP,
                moe_tp_rank=rank,
                tp_size=TP,
                tp_rank=rank,
                attn_tp_size=TP,
                attn_tp_rank=rank,
            ),
        ):
            model = torch.nn.Module()
            model.experts = FusedMoE(
                num_experts=E,
                hidden_size=H,
                intermediate_size=N_INTER,
                layer_id=0,
                top_k=TOPK,
                params_dtype=torch.bfloat16,
                quant_config=CompressedTensorsConfig.from_config(QUANT_CONFIG),
                prefix="model.layers.0.mlp.experts",
                activation="gelu_tanh",
            ).cuda()
            self.assertIs(type(model.experts.scheme), CompressedTensorsWNA16MoE)
            self.assertEqual(model.experts.intermediate_size_per_partition, 352)
            for (expert_id, shard_id), tensors in shards.items():
                prefix = "w2" if shard_id == "w2" else "w13"
                for suffix, tensor in tensors.items():
                    name = f"{prefix}_{suffix}"
                    model.experts.weight_loader(
                        getattr(model.experts, name),
                        tensor,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
            DefaultModelLoader.postprocess_weights(model, DEVICE)
            out = model.experts.forward(x.clone(), topk_output)
            if not isinstance(out, torch.Tensor):
                out = out[0] if isinstance(out, tuple) else out.hidden_states
        return out.float()

    def test_tp_shards_sum_to_full_moe(self):
        shards, w13, w2 = _random_checkpoint(0)
        torch.manual_seed(0)
        x = torch.randn(M, H, dtype=torch.bfloat16)
        topk_output = select_experts(
            hidden_states=x,
            router_logits=torch.randn(M, E, dtype=torch.float32),
            topk_config=TopKConfig(top_k=TOPK, renormalize=True),
        )
        out = sum(self._rank_output(rank, shards, x, topk_output) for rank in range(TP))
        ref = _reference(x, w13, w2, topk_output.topk_weights, topk_output.topk_ids)
        eps = torch.finfo(torch.bfloat16).eps
        assert_output_close(
            self,
            out,
            ref,
            cos_threshold=0.999,
            rtol=4 * eps,
            atol=4 * eps * ref.abs().amax().item(),
        )


if __name__ == "__main__":
    unittest.main()
