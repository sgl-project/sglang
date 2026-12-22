"""MTP verify commits into the native Ascend MambaPool layout."""

import unittest

import torch

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    scatter_mamba_states_after_mtp_verify,
)
from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateShape,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


class TestVerifyCommitNPU(CustomTestCase):
    def test_conv_window_commit(self):
        layers = [0, 1]
        mamba = Mamba2CacheParams(
            layers=layers,
            shape=Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=1024,
                n_groups=1,
                num_heads=8,
                head_dim=128,
                state_size=256,
                conv_kernel=4,
            ),
        )

        def kda(head_dim):
            return KimiLinearCacheParams(
                layers=layers,
                shape=KimiLinearStateShape.create(
                    tp_world_size=1, num_heads=1, head_dim=head_dim, conv_kernel_size=4
                ),
            )

        # A 3x3 slot also needs a transpose even though both shapes match.
        for config, drafts in ((mamba, 4), (kda(64), 4), (kda(1), 1)):
            with self.subTest(config=type(config).__name__, drafts=drafts):
                pool = MambaPool(
                    size=4,
                    spec_state_size=2,
                    cache_params=config,
                    mamba_layer_ids=layers,
                    device="npu",
                    speculative_num_draft_tokens=drafts,
                )
                cache = pool.get_speculative_mamba2_params_all_layers()
                dst = cache.conv[0]
                src = cache.intermediate_conv_window[0]
                values = torch.arange(src.numel()).reshape(src.shape).remainder(251)
                src.copy_(values)
                dst.fill_(-1)

                # Commit slot 2 at the last step and track slot 1 at step 0.
                # The other two destinations are masked.
                scatter_mamba_states_after_mtp_verify(
                    cache,
                    state_indices_tensor=torch.tensor([2, 3], device="npu"),
                    last_correct_step_indices=torch.tensor(
                        [drafts - 1, -1], device="npu"
                    ),
                    mamba_track_indices=torch.tensor([4, 1], device="npu"),
                    mamba_steps_to_track=torch.tensor([-1, 0], device="npu"),
                    src_indices_raw=torch.tensor([1, 0], device="npu"),
                )

                expected = torch.full(dst.shape, -1, dtype=dst.dtype)
                expected[:, 2, -3:] = values[:, 1, -1].transpose(-1, -2)
                expected[:, 1, -3:] = values[:, 0, 0].transpose(-1, -2)
                torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
