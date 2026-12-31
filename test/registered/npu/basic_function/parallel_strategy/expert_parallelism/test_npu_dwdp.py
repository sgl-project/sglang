"""Reusing the first DWDP slot must preserve the second layer's weights."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase, run_distributed_test

register_npu_ci(est_time=125, suite="extra-b-test-2-npu-a3")


def _make_layer(rank, layer_id):
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig

    prefix = f"model.layers.{layer_id}.mlp.experts"
    config = ModelSlimConfig(
        {
            f"{prefix}.0.{proj}.weight": "W4A8_DYNAMIC"
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
    )
    with torch.device(f"npu:{rank}"):
        layer = FusedMoE(
            num_experts=4,
            hidden_size=2048,
            intermediate_size=2304,
            top_k=2,
            layer_id=layer_id,
            prefix=prefix,
            params_dtype=torch.bfloat16,
            quant_config=config,
        )
    for param in layer.parameters():
        param.zero_()

    reference = {}
    for index, name in enumerate(("w13_weight", "w2_weight")):
        # Give every packed word a unique position and tag its layer and projection.
        weight = getattr(layer, name)
        experts, n, k = weight.shape
        tag = 2 * layer_id + index
        full = torch.arange(2 * weight.numel() // 4, dtype=torch.int32)
        full = full.add_(tag << 24).reshape(2 * experts, k, n // 4)
        reference[name] = full
        weight.copy_(full.chunk(2)[rank].view(torch.int8).transpose(1, 2).contiguous())

        scale = getattr(layer, name + "_scale")
        values = torch.arange(2 * scale.numel(), dtype=torch.float32)
        values = values.add_(1 + (tag << 16)).reshape(2 * experts, 1, -1)
        reference[name + "_scale"] = values.view(torch.int32).long()
        scale.copy_(values.chunk(2)[rank].transpose(1, 2))

    layer.quant_method.process_weights_after_loading(layer)
    return layer, reference


def _read(tensor):
    if tensor.dtype == torch.int32:
        # Restore the storage dtype before converting packed NZ to ND.
        tensor = torch.ops.npu.npu_format_cast(tensor.view(torch.int8), 2).view(
            torch.int32
        )
    return tensor.cpu()


def _run(rank):
    from sglang.srt.distributed.parallel_state import init_world_group
    from sglang.srt.hardware_backend.npu.utils import init_npu_backend
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import SpawnRanks, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import parallel_scope, publish

    torch.npu.set_device(rank)
    init_npu_backend()
    args = ServerArgs(
        model_path="dummy",
        device="npu",
        tp_size=2,
        ep_size=2,
        attn_dp_size=2,
        dwdp_size=2,
        moe_dense_tp_size=1,
        enable_dp_lm_head=True,
        moe_runner_backend="ascend",
        disable_cuda_graph=True,
        cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(), prefill=PhaseConfig()),
    )
    publish(args, role="test", ranks=SpawnRanks(world_rank=rank))
    group = init_world_group([0, 1], local_rank=rank, backend="hccl")
    try:
        with parallel_scope(tp_group=group, moe_ep_group=group), torch.no_grad():
            layers, references = zip(*(_make_layer(rank, i) for i in range(3)))
            manager_cls = current_platform.get_dwdp_manager_cls()
            manager = manager_cls(args)
            manager.setup(SimpleNamespace(layers=layers))

            def check(i):
                manager.wait_prefetch(i)
                for name, expected in references[i].items():
                    torch.testing.assert_close(
                        _read(getattr(layers[i], name)),
                        expected,
                        rtol=0,
                        atol=0,
                        msg=lambda reason: f"Layer {i} {name}: {reason}",
                    )

            try:
                manager.prefetch_first_layers()
                check(0)
                check(1)
                manager.record_compute_and_prefetch_next(0)
                check(2)
                check(1)  # Reusing slot 0 must leave slot 1 intact.
                # The far end of the remote shard lies outside the resident pages.
                # Check physical reuse so three independent buffers cannot pass.
                edge = -1 if rank == 0 else 0
                torch.testing.assert_close(
                    _read(layers[0].w13_weight).flatten()[edge],
                    references[2]["w13_weight"].flatten()[edge],
                    rtol=0,
                    atol=0,
                )
            finally:
                manager.cleanup()
    finally:
        group.destroy()
        reset_context()


class TestNpuDwdp(CustomTestCase):
    def test_reconstruction_and_slot_reuse(self):
        import acl

        # CANN rejects FABRIC exports on standalone servers with ID 1023.
        for device in range(2):
            server_id, status = acl.rt.get_device_info(
                device, 404
            )  # ACL_DEV_ATTR_SUPER_POD_SERVER_ID
            self.assertEqual(status, 0)
            if server_id == 1023:
                self.skipTest("DWDP requires FABRIC-capable NPUs")
        run_distributed_test(_run, world_size=2, backend="gloo")


if __name__ == "__main__":
    unittest.main()
