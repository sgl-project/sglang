"""Wan VAE communication must follow the group that shards its activations."""

import os
import signal
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    destroy_model_parallel,
    get_decode_parallel_group_coordinator,
    get_sp_group,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelConv2d,
    chunk_height_for_parallel_decode,
    gather_variable_height,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    WanDecoder3d,
    WanEncoder3d,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

_DEV = current_platform.device_type


def _worker():
    rank = int(os.environ["LOCAL_RANK"])
    torch.get_device_module(_DEV).set_device(rank)
    init_distributed_environment(world_size=4, rank=rank, local_rank=rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Reuse torchrun workers, but create fresh model-parallel groups per topology.
    for sp_size, tp_size in ((1, 4), (2, 2), (4, 1)):
        if rank == 0:
            print(f"Checking Wan VAE SP={sp_size} TP={tp_size}", flush=True)
        initialize_model_parallel(
            tensor_parallel_degree=tp_size,
            sequence_parallel_degree=sp_size,
            ulysses_degree=sp_size,
            ring_degree=1,
        )
        _check_topology(sp_size)
        torch.distributed.barrier()
        destroy_model_parallel()
    torch.distributed.destroy_process_group()


def _check_topology(sp_size):
    sp_group = get_sp_group()
    decode_group = get_decode_parallel_group_coordinator()
    assert sp_group.world_size == sp_size
    assert decode_group.world_size == 4

    # distinct TP replicas catch collectives that accidentally use the decode group
    torch.manual_seed(42)
    full = torch.randn(1, 2, 9, 8, device=_DEV) + get_tp_group().rank_in_group
    local = chunk_height_for_parallel_decode(full, parallel_group=sp_group)
    gathered, heights = gather_variable_height(local, parallel_group=sp_group)
    torch.testing.assert_close(gathered, full, rtol=0, atol=0)
    assert heights == [part.shape[-2] for part in torch.tensor_split(full, sp_size, -2)]
    conv = SpatialParallelConv2d(
        2, 3, 3, stride=2, padding=1, parallel_group=sp_group
    ).to(_DEV)
    expected = F.conv2d(full, conv.weight, conv.bias, stride=2, padding=1)
    actual, _ = gather_variable_height(conv(local), parallel_group=sp_group)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    # exercise real Wan block construction, attention, downsampling and final gather
    for residual in (False, True):
        torch.manual_seed(123)
        kwargs = dict(
            dim=4,
            z_dim=2,
            dim_mult=(1, 2, 2),
            num_res_blocks=1,
            temperal_downsample=(False, False),
            is_residual=residual,
        )
        reference = WanEncoder3d(**kwargs).to(_DEV).eval()
        parallel = WanEncoder3d(**kwargs, use_parallel_encode=True).to(_DEV).eval()
        parallel.load_state_dict(reference.state_dict())
        if sp_size > 1:
            assert parallel.parallel_group is sp_group
            assert parallel.conv_in.parallel_group is sp_group
            assert parallel.conv_out.parallel_group is sp_group
        x = torch.randn(1, 3, 3, 32, 16, device=_DEV) + get_tp_group().rank_in_group
        with torch.inference_mode():
            torch.testing.assert_close(parallel(x), reference(x), rtol=1e-4, atol=1e-4)

    # default decoder callers must still use the full decode group, not SP
    torch.manual_seed(321)
    kwargs = dict(
        dim=4, z_dim=2, dim_mult=(1, 1), num_res_blocks=1, temperal_upsample=(False,)
    )
    reference = WanDecoder3d(**kwargs).to(_DEV).eval()
    parallel = WanDecoder3d(**kwargs, use_parallel_decode=True).to(_DEV).eval()
    parallel.load_state_dict(reference.state_dict())
    assert parallel.conv_in.parallel_group is None
    assert parallel.conv_in.world_size == decode_group.world_size
    z = torch.randn(1, 2, 1, 8, 4, device=_DEV)
    with torch.inference_mode():
        torch.testing.assert_close(parallel(z), reference(z), rtol=1e-4, atol=1e-4)


def test_wan_vae_parallel_groups():
    if _DEV == "cpu" or torch.get_device_module(_DEV).device_count() < 4:
        pytest.fail("requires four GPUs")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            __file__,
            "--worker",
        ],
        start_new_session=True,
    )
    try:
        returncode = process.wait(timeout=180)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, process.args)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker()
    else:
        sys.exit(pytest.main([__file__, *sys.argv[1:]]))
