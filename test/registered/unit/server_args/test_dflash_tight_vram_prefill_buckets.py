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

        buckets_1536 = generate_prefill_cuda_graph_batch_sizes(1536)
        trimmed_1536 = trim_prefill_cuda_graph_batch_sizes(buckets_1536)
        self.assertEqual(trimmed_1536[-1], 1536)
        self.assertIn(128, trimmed_1536)
        self.assertIn(1024, trimmed_1536)

        small = [4, 8, 16, 32]
        self.assertEqual(trim_prefill_cuda_graph_batch_sizes(small), small)

    def _make_args(self, *, mem_fraction_static, locked_prefill_bs, spec):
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

    def test_prefill_buckets(self):
        for gib, fraction, locked, spec, trim in (
            (32, 0.91, False, "DFLASH", True),
            (256, 0.99, False, "DFLASH", True),
            (256, 0.90, False, "DFLASH", False),
            (32, 0.91, True, "DFLASH", False),
            (32, 0.91, False, None, False),
        ):
            with (
                self.subTest(gib=gib, fraction=fraction, locked=locked, spec=spec),
                patch(
                    "sglang.srt.utils.get_device_memory_capacity",
                    return_value=gib * 1024,
                ),
            ):
                args = self._make_args(
                    mem_fraction_static=fraction, locked_prefill_bs=locked, spec=spec
                )
                before = list(args.cuda_graph_config.prefill.bs)
                trim_dflash_tight_vram_prefill_buckets(args)
                resolved = resolution_result(args, "cuda_graph_config")
                expected = [16, 32, 64, 128, 256, 512, 1024] if trim else before
                self.assertEqual(resolved.prefill.bs, expected)


if __name__ == "__main__":
    unittest.main()
