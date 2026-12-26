import unittest
from unittest.mock import patch

from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
    trim_dflash_tight_vram_prefill_buckets,
    trim_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDFlashTightVramPrefillBuckets(CustomTestCase):
    def test_trim_preserves_common_sizes_and_max(self):
        buckets_1024 = generate_prefill_cuda_graph_batch_sizes(1024)
        self.assertEqual(len(buckets_1024), 38)
        trimmed = trim_prefill_cuda_graph_batch_sizes(buckets_1024)
        self.assertEqual(trimmed, [16, 32, 64, 128, 256, 512, 1024])
        self.assertIn(128, trimmed)
        self.assertIn(1024, trimmed)

        # Non-power-of-two max_bs keeps max_bs intact.
        buckets_1536 = generate_prefill_cuda_graph_batch_sizes(1536)
        trimmed_1536 = trim_prefill_cuda_graph_batch_sizes(buckets_1536)
        self.assertEqual(trimmed_1536[-1], 1536)
        self.assertIn(128, trimmed_1536)
        self.assertIn(1024, trimmed_1536)

        # Already-small bucket list stays untouched.
        small = [4, 8, 16, 32]
        self.assertEqual(trim_prefill_cuda_graph_batch_sizes(small), small)

    def _make_args(
        self, *, mem_fraction_static=0.91, locked_prefill_bs=False, spec="DFLASH"
    ):
        args = ServerArgs(
            model_path="dummy",
            speculative_algorithm=spec,
            speculative_draft_model_path="draft" if spec else None,
            mem_fraction_static=mem_fraction_static,
            chunked_prefill_size=1024,
        )
        args.cuda_graph_config = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, bs=[1, 2, 4, 8], max_bs=8),
            prefill=PhaseConfig(
                backend=Backend.BREAKABLE,
                bs=generate_prefill_cuda_graph_batch_sizes(1024),
                max_bs=1024,
            ),
        )
        args._cuda_graph_config_locked = (
            {(Phase.PREFILL, "bs")} if locked_prefill_bs else set()
        )
        return args

    def test_trims_on_32gb_rtx5090_for_dflash(self):
        args = self._make_args(mem_fraction_static=0.91)
        with patch(
            "sglang.srt.utils.get_device_memory_capacity", return_value=32 * 1024
        ):
            trim_dflash_tight_vram_prefill_buckets(args)
        resolved = resolution_result(args, "cuda_graph_config")
        self.assertEqual(resolved.prefill.bs, [16, 32, 64, 128, 256, 512, 1024])

    def test_trims_on_large_gpu_when_static_headroom_is_tight(self):
        args = self._make_args(mem_fraction_static=0.99)
        with patch(
            "sglang.srt.utils.get_device_memory_capacity", return_value=256 * 1024
        ):
            trim_dflash_tight_vram_prefill_buckets(args)
        resolved = resolution_result(args, "cuda_graph_config")
        self.assertEqual(resolved.prefill.bs, [16, 32, 64, 128, 256, 512, 1024])

    def test_untouched_on_large_gpu_with_ample_headroom(self):
        args = self._make_args(mem_fraction_static=0.90)
        with patch(
            "sglang.srt.utils.get_device_memory_capacity", return_value=256 * 1024
        ):
            trim_dflash_tight_vram_prefill_buckets(args)
        self.assertEqual(len(args.cuda_graph_config.prefill.bs), 38)

    def test_preserves_explicit_prefill_buckets(self):
        args = self._make_args(mem_fraction_static=0.91, locked_prefill_bs=True)
        with patch(
            "sglang.srt.utils.get_device_memory_capacity", return_value=32 * 1024
        ):
            trim_dflash_tight_vram_prefill_buckets(args)
        self.assertEqual(len(args.cuda_graph_config.prefill.bs), 38)

    def test_untouched_without_dflash(self):
        args = self._make_args(mem_fraction_static=0.91, spec=None)
        with patch(
            "sglang.srt.utils.get_device_memory_capacity", return_value=32 * 1024
        ):
            trim_dflash_tight_vram_prefill_buckets(args)
        self.assertEqual(len(args.cuda_graph_config.prefill.bs), 38)


if __name__ == "__main__":
    unittest.main()
