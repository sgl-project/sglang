"""Exercise Qwen3-8B's FFN weight prefetch on eight A3 NPUs."""

import os
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=300, suite="extra-b-test-8-npu-a3", nightly=True)
register_npu_ci(est_time=300, suite="nightly-test-8-npu-a3", nightly=True)


def _run_prefill(rank, server_args, port_args):
    import torch_npu
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
    from sgl_kernel_npu.operators.utils.registry import get_impl_by_name

    from sglang.benchmark import model_batch
    from sglang.srt.hardware_backend.npu.cmo import prepare_weight_cache
    from sglang.srt.hardware_backend.npu.stream_management import warmup_npu_streams
    from sglang.srt.runtime_context import SpawnRanks, publish

    torch.npu.set_device(rank)
    assert get_hardware().generation is Generation.ARCH22
    publish(
        server_args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank)
    )
    model_batch._init_process_global_configs()
    runner, _ = model_batch.load_model(server_args, port_args, rank, rank)

    def prefill():
        runner.clear()
        reqs = model_batch.prepare_synthetic_inputs_for_latency_test(
            1, 8, custom_inputs=[list(range(1, 9))], output_len=1
        )
        _, logits, _ = runner.extend(reqs)
        runner.synchronize()
        return logits

    # Same inputs and weights, first with an idle prewarmed CMO stream,
    # then with a pre-hook that actually forks the stream.
    warmup_npu_streams()
    reference = prefill().float().cpu()

    ffn = runner.torch_runner.model.model.layers[0].mlp
    weights = [ffn.gate_up_proj.weight, ffn.down_proj.weight]

    # Qwen3's automatic hint is gated by the retired tc_piecewise backend.
    # Exercise the framework helper with the input of a real eager FFN call.
    def prefetch_weights(module, args):
        (hidden_states,) = args
        prepare_weight_cache(hidden_states, weights)

    with (
        ffn.register_forward_pre_hook(prefetch_weights),
        patch(
            "sgl_kernel_npu.operators.data_move.prefetch.get_impl_by_name",
            wraps=get_impl_by_name,
        ) as dispatch,
        patch.object(torch_npu, "npu_prefetch", wraps=torch_npu.npu_prefetch) as hint,
    ):
        logits = prefill()
    assert logits.isfinite().all()
    torch.testing.assert_close(logits.float().cpu(), reference, rtol=1e-2, atol=1e-3)

    assert dispatch.call_count == hint.call_count == 2
    gate, down = [call.args for call in hint.call_args_list]
    assert gate[0] is weights[0] and down[0] is weights[1]
    assert gate[0].shape == (3072, 4096) and down[0].shape == (4096, 1536)
    assert gate[1] is down[1] and gate[1].shape == (8, 4096)
    assert gate[0].dtype == down[0].dtype == gate[1].dtype == torch.bfloat16
    assert gate[0].device == down[0].device == gate[1].device == logits.device
    assert gate[2] == down[2] == 1_000_000_000


class TestQwen3FFNPrefetch(CustomTestCase):
    @patch.dict(os.environ, {"ASCEND_USE_FIA": "1"})
    def test_tp8_prefill(self):
        from sglang.srt.entrypoints.engine import _set_envs_and_config
        from sglang.srt.server_args import PortArgs, ServerArgs
        from sglang.test.ascend.test_ascend_utils import QWEN3_8B_WEIGHTS_PATH

        args = ServerArgs(
            model_path=QWEN3_8B_WEIGHTS_PATH,
            device="npu",
            dtype="bfloat16",
            attention_backend="ascend",
            tp_size=8,
            cuda_graph_backend_prefill="disabled",
            cuda_graph_backend_decode="disabled",
            context_length=512,
            max_total_tokens=1024,
        )
        args.resolve_once()
        _set_envs_and_config(args)
        torch.multiprocessing.spawn(
            _run_prefill, args=(args, PortArgs.init_new(args)), nprocs=8
        )


if __name__ == "__main__":
    unittest.main()
