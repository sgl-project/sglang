# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.configs.models.vaes.magi2 import (
    Magi2TurboVAEArchConfig,
    Magi2TurboVAEConfig,
)
from sglang.multimodal_gen.runtime.distributed import parallel_state
from sglang.multimodal_gen.runtime.models.vaes import common
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import Magi2TurboVAE

WORLD_SIZE = 2


class _DecodeGroup:
    world_size = WORLD_SIZE

    def __init__(self, rank):
        self.rank_in_group = rank
        self.gathered_dtypes = []

    def all_gather(self, packed, *, separate_tensors):
        assert separate_tensors
        self.gathered_dtypes.append(packed.dtype)
        received = [torch.empty_like(packed) for _ in range(self.world_size)]
        dist.all_gather(received, packed)
        return received


@torch.inference_mode()
def _compare_decodes(rank):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    arch = Magi2TurboVAEArchConfig(
        latent_channels=4,
        decoder_block_out_channels=(4, 4, 4, 4),
        decoder_layers_per_block=(1, 1, 1, 1, 1),
    )
    vae = Magi2TurboVAE(Magi2TurboVAEConfig(arch_config=arch)).eval()

    # Single-window fallback, exact two-window grid, and an uneven three-window
    # assignment with and without end padding. Batch 2 also exercises packing.
    for latent_frames, expected_calls in (
        (3, 1),
        (14, 1),
        (15, 2 - rank),
        (21, 2 - rank),
    ):
        z = torch.randn(2, 4, latent_frames, 2, 2)
        vae.use_parallel_decode = False
        expected = vae.decode(z)
        vae.use_parallel_decode = True
        with patch.object(vae.decoder, "forward", wraps=vae.decoder.forward) as decode:
            actual = vae.decode(z)

        assert decode.call_count == expected_calls
        assert actual.shape == (2, 3, (latent_frames - 1) * 4 + 1, 32, 32)
        assert torch.equal(
            actual.contiguous().view(torch.int32),
            expected.contiguous().view(torch.int32),
        )


@torch.inference_mode()
def _compare_autocast_decode(rank, group):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    arch = Magi2TurboVAEArchConfig(
        latent_channels=4,
        decoder_block_out_channels=(4, 4, 4, 4),
        decoder_layers_per_block=(1, 1, 1, 1, 1),
    )
    vae = Magi2TurboVAE(Magi2TurboVAEConfig(arch_config=arch)).eval()
    z = torch.randn(2, 4, 15, 2, 2, dtype=torch.float32)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        vae.use_parallel_decode = False
        expected = vae.decode(z)
        vae.use_parallel_decode = True
        actual = vae.decode(z)

    assert expected.dtype == torch.bfloat16
    assert actual.dtype == torch.bfloat16
    assert group.gathered_dtypes == [torch.bfloat16]
    assert torch.equal(
        actual.contiguous().view(torch.int16),
        expected.contiguous().view(torch.int16),
    )


def _decode_rank(rank, rendezvous, autocast):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=60),
    )
    group = _DecodeGroup(rank)
    try:
        with (
            patch.object(parallel_state, "_VAE_DECODE", group),
            patch.object(common, "model_parallel_is_initialized", return_value=True),
        ):
            if autocast:
                _compare_autocast_decode(rank, group)
            else:
                _compare_decodes(rank)
    finally:
        dist.destroy_process_group()


def test_two_decode_ranks_match_serial_turbo_vae(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_decode_rank, args=(rendezvous, False), nprocs=WORLD_SIZE)


def test_two_decode_ranks_preserve_autocast_dtype(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_decode_rank, args=(rendezvous, True), nprocs=WORLD_SIZE)
