# SPDX-License-Identifier: Apache-2.0
from contextlib import ExitStack
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes import kandinsky6_sr_vae as sr_vae


def _reference_condition(z, size, first):
    if not first:
        return F.interpolate(z, size=size, mode="nearest")
    frames, height, width = size
    head = F.interpolate(z[:, :, :1], size=(1, height, width), mode="nearest")
    if z.size(2) == 1:
        return head
    tail = F.interpolate(z[:, :, 1:], size=(frames - 1, height, width), mode="nearest")
    return torch.cat((head, tail), dim=2)


@torch.inference_mode()
def test_decoder_reuses_one_condition_per_resolution_and_segment():
    decoder = sr_vae._Decoder3D(
        ch=4,
        ch_mult=[1, 2],
        num_res_blocks=1,
        out_ch=3,
        z_channels=3,
        temporal_compress_times=2,
        temporal_compress_start_level=1,
    ).eval()
    actual_cache = sr_vae._SegmentCache()
    reference_cache = sr_vae._SegmentCache()
    generator = torch.Generator().manual_seed(823)
    for frames in (3, 2):
        z = torch.randn(1, 3, frames, 3, 5, generator=generator)
        with patch.object(
            sr_vae, "_resize_decoder_condition", wraps=sr_vae._resize_decoder_condition
        ) as resize:
            actual = decoder(z, actual_cache)
        assert resize.call_count == len(decoder.up)

        def resize_at_each_norm(_module, args):
            features, _ = args
            condition = _reference_condition(
                z, features.shape[-3:], reference_cache.first
            )
            return features, condition

        with ExitStack() as hooks:
            for module in decoder.modules():
                if isinstance(module, sr_vae._SpatialNorm3D):
                    hooks.enter_context(
                        module.register_forward_pre_hook(resize_at_each_norm)
                    )
            reference = decoder(z, reference_cache)
        assert torch.equal(actual, reference)
        actual_cache.first = reference_cache.first = False
