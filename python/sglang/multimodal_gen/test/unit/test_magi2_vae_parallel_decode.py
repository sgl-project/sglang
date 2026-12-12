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

    def all_gather(self, packed, *, separate_tensors):
        assert separate_tensors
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


def _decode_rank(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=60),
    )
    try:
        with (
            patch.object(parallel_state, "_VAE_DECODE", _DecodeGroup(rank)),
            patch.object(common, "model_parallel_is_initialized", return_value=True),
        ):
            _compare_decodes(rank)
    finally:
        dist.destroy_process_group()


def test_two_decode_ranks_match_serial_turbo_vae(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_decode_rank, args=(rendezvous,), nprocs=WORLD_SIZE)
