import unittest
from types import SimpleNamespace

import numpy as np

from sglang.srt.configs.hy_v4_vl_processing import HYV4VLVideoProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestHYV4VideoSampling(CustomTestCase):
    def test_all_frames_preserve_order(self):
        processor = HYV4VLVideoProcessor()
        for count in (1, 2, 3, 4, 12):
            metadata = SimpleNamespace(total_num_frames=count, fps=30)
            indices = processor.sample_frames(metadata, num_frames=count)
            np.testing.assert_array_equal(indices, np.arange(count))
            self.assertEqual(indices.dtype, np.dtype(np.intp))

    def test_short_video_and_subsampling(self):
        processor = HYV4VLVideoProcessor()
        metadata = SimpleNamespace(total_num_frames=3, fps=30)
        np.testing.assert_array_equal(processor.sample_frames(metadata), [0, 1, 2])
        metadata.total_num_frames = 9
        np.testing.assert_array_equal(
            processor.sample_frames(metadata, num_frames=2), [2, 6]
        )


if __name__ == "__main__":
    unittest.main()
