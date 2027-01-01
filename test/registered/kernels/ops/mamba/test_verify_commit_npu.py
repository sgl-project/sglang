"""MTP verify commits into the native Ascend MambaPool layout."""

import unittest
from types import SimpleNamespace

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
    def test_large_temporal_commit_with_tracking(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendHybridLinearAttnBackend,
        )

        # A 128 x 128 GDN head spans two tiles. Tracking crosses a
        # checkpoint only for the first request.
        values = torch.arange(2 * 2 * 4 * 128 * 128, dtype=torch.float32).view(
            2, 2, 4, 1, 128, 128
        )
        expected = torch.full((2, 5, 1, 128, 128), -1.0)
        cache = SimpleNamespace(
            temporal=expected.to("npu"),
            intermediate_ssm=values.to("npu"),
            conv=[torch.zeros((2, 5, 6, 128), dtype=torch.bfloat16, device="npu")],
        )
        pool = SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda part: None)
        )
        backend = AscendHybridLinearAttnBackend(
            full_attn_backend=SimpleNamespace(
                token_to_kv_pool=pool,
                req_to_token_pool=None,
                runner_ids=None,
                needs_cpu_seq_lens=False,
            ),
            linear_attn_backend=SimpleNamespace(
                token_to_kv_pool=pool,
                needs_cpu_seq_lens=False,
                supports_prefill_graph_extend=lambda: False,
                state_pool=SimpleNamespace(
                    get_speculative_mamba2_params_all_layers=lambda: cache
                ),
            ),
            full_attn_layers=[],
        )
        slots = SimpleNamespace(
            working=torch.tensor([2, 3], device="npu", dtype=torch.int32),
            track=torch.tensor([1, 4], device="npu", dtype=torch.int32),
        )
        backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=torch.tensor([3, 1], device="npu"),
            mamba_track_indices=slots.track,
            mamba_steps_to_track=torch.tensor([0, -1], device="npu"),
            model=None,
            state_slots=slots,
        )
        expected[:, 2] = values[:, 0, 3]
        expected[:, 3] = values[:, 1, 1]
        expected[:, 1] = values[:, 0, 0]
        torch.testing.assert_close(cache.temporal.cpu(), expected, rtol=0, atol=0)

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
