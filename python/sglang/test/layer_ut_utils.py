"""Shared fixture plumbing for layer-level backend parity UTs.

Hand-written quantization references (oracle side) live in quant_ref_utils.
"""

import os

import torch

from sglang.test.test_utils import publish_build_topology


def init_single_process_dist(master_port: int = 29632, backend: str = "gloo"):
    """world=1 dist + model-parallel groups; srt layers require them even
    at tp=1."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(master_port))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )

    if not torch.distributed.is_initialized():
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0, backend=backend
        )
    if not model_parallel_is_initialized():
        # kwargs only: a positional backend would land in the
        # attention_data_parallel_size slot and explode on int // str.
        publish_build_topology(tp_size=1, ep_size=1, pp_size=1)
        initialize_model_parallel(backend=backend)


def setup_single_process_dist(cls):
    """Scope a local process group to a unittest class without taking over existing groups."""
    from contextlib import ExitStack
    from unittest.mock import patch

    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.srt.runtime_context import ParallelContext, RuntimeContext, use_context
    from sglang.srt.utils.network import get_free_port

    if model_parallel_is_initialized():
        return
    stack = ExitStack()
    cls.addClassCleanup(stack.close)
    stack.enter_context(use_context(RuntimeContext(ParallelContext())))
    if not torch.distributed.is_initialized():
        stack.callback(destroy_distributed_environment)
    stack.callback(destroy_model_parallel)
    with patch.dict(os.environ, MASTER_PORT=str(get_free_port())):
        init_single_process_dist()


def make_tp1_column_parallel_linear(
    quant_config,
    n: int,
    k: int,
    prefix: str = "model.layers.0.mlp.up_proj",
    bias: bool = False,
    params_dtype: torch.dtype = torch.bfloat16,
    **kwargs,
):
    from sglang.srt.layers.linear import ColumnParallelLinear

    return ColumnParallelLinear(
        input_size=k,
        output_size=n,
        bias=bias,
        params_dtype=params_dtype,
        quant_config=quant_config,
        prefix=prefix,
        parallel_group="replicated",
        **kwargs,
    ).cuda()


def make_compressed_tensors_w8a8_int8_config(
    weight_strategy: str = "channel",
    *,
    act_strategy: str = "token",
    act_type: str = "int",
    dynamic: bool = True,
    symmetric: bool = True,
):
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    return CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "ignore": [],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": weight_strategy,
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": act_type,
                        "strategy": act_strategy,
                        "symmetric": symmetric,
                        "dynamic": dynamic,
                    },
                }
            },
        }
    )


def load_linear_weights(layer, shard_id=None, **named_weights):
    """Feed checkpoint-format tensors through the real weight_loader."""
    for name, loaded in named_weights.items():
        if shard_id is None:
            layer.weight_loader_v2(getattr(layer, name), loaded)
        else:
            layer.weight_loader_v2(getattr(layer, name), loaded, shard_id)


def assert_output_close(tc, out, ref, cos_threshold=0.99, rtol=None, atol=None):
    tc.assertEqual(tuple(out.shape), tuple(ref.shape))
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.flatten(), dim=0
    ).item()
    tc.assertGreater(cos, cos_threshold)
    if rtol is not None:
        torch.testing.assert_close(out.float(), ref, rtol=rtol, atol=atol)
