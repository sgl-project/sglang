"""CPU TP head padding keeps each rank's block-quantized projection aligned."""

import unittest

from sglang.srt.configs.update_config import get_num_heads_padding_size
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _pad_vocab_size(size: int, multiple: int) -> int:
    return ((size + multiple - 1) // multiple) * multiple


class TestHeadPaddingForWeightBlocks(unittest.TestCase):
    def test_every_padded_rank_shard_is_block_aligned(self):
        for tp_size in range(1, 17):
            for head_dim in (32, 64, 96, 128, 160, 192, 256, 448, 576):
                for block in (32, 64, 128):
                    for heads in (1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 256):
                        with self.subTest(
                            tp_size=tp_size,
                            head_dim=head_dim,
                            block=block,
                            heads=heads,
                        ):
                            pad_size = get_num_heads_padding_size(
                                tp_size, [block, block], head_dim
                            )
                            padded = _pad_vocab_size(heads, pad_size)
                            self.assertEqual(padded % tp_size, 0)
                            self.assertEqual(
                                (padded // tp_size * head_dim) % block, 0
                            )

    def test_kv_head_padding_sizes(self):
        # MLA geometry (DeepSeek/Kimi): head_dim 192 with block_n 128 needs
        # two heads per rank, since 192 * 2 = 384 = 3 * 128.
        self.assertEqual(get_num_heads_padding_size(4, [128, 128], 192), 8)
        self.assertEqual(get_num_heads_padding_size(6, [128, 128], 192), 12)
        # 96 needs four heads per rank: 96 * 4 = 384.
        self.assertEqual(get_num_heads_padding_size(8, [128, 128], 96), 32)
        # A head_dim already divisible by block_n only needs TP sharding.
        self.assertEqual(get_num_heads_padding_size(4, [128, 128], 128), 4)
        # Unknown head_dim keeps the legacy padding rules.
        self.assertEqual(get_num_heads_padding_size(3, [128, 128]), 6)
        self.assertEqual(get_num_heads_padding_size(4, [128, 128]), 4)
        self.assertEqual(get_num_heads_padding_size(3, None, 192), 3)


if __name__ == "__main__":
    unittest.main()
