# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from diffusers.models.autoencoders import vae

from sglang.multimodal_gen.runtime.models.vaes import kl_blocks


@pytest.mark.parametrize("attention", [True, False])
@pytest.mark.parametrize("name", ["Encoder", "Decoder"])
def test_same_weights_give_the_same_output_as_diffusers(name, attention):
    kind = "Down" if name == "Encoder" else "Up"
    config = {
        "in_channels": 4,
        "out_channels": 3,
        f"{kind.lower()}_block_types": (f"{kind}{name}Block2D",) * 2,
        "block_out_channels": (8, 16),
        "norm_num_groups": 4,
        "mid_block_add_attention": attention,
    }
    theirs = getattr(vae, name)(**config)
    ours = getattr(kl_blocks, name)(**config)
    ours.load_state_dict(theirs.state_dict())
    sample = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        assert torch.equal(ours(sample), theirs(sample))
