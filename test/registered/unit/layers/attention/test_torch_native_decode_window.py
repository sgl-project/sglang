import unittest
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention

from sglang.srt.layers.attention import torch_native_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTorchNativeDecodeWindow(CustomTestCase):
    def test_cpu_window_bounds(self):
        backend = torch_native_backend.TorchNativeAttnBackend.__new__(
            torch_native_backend.TorchNativeAttnBackend
        )
        generator = torch.Generator().manual_seed(0)
        seq_lens = torch.tensor([2, 3, 4])
        req_indices = torch.tensor([2, 0, 1])
        req_to_token = torch.randperm(24, generator=generator).reshape(3, 8)
        query = torch.randn((3, 2, 8), generator=generator)
        key = torch.randn((24, 2, 8), generator=generator)
        value = torch.randn((24, 2, 8), generator=generator)

        for hybrid, encoder_offset, window_left, read_lens in (
            (False, 0, 2, [2, 3, 3]),
            (False, 0, 0, [1, 1, 1]),
            (False, 2, 2, [2, 3, 4]),
            (True, 0, 2, [2, 3, 4]),
        ):
            with self.subTest(
                hybrid=hybrid, encoder_offset=encoder_offset, window_left=window_left
            ):
                backend.use_sliding_window_kv_pool = hybrid
                encoder_lens = torch.full_like(seq_lens, encoder_offset)
                output = torch.empty_like(query)
                with patch.object(
                    torch_native_backend,
                    "scaled_dot_product_attention",
                    wraps=scaled_dot_product_attention,
                ) as sdpa:
                    backend._run_sdpa_forward_decode(
                        query,
                        output,
                        key,
                        value,
                        req_to_token,
                        req_indices,
                        seq_lens,
                        encoder_lens if encoder_offset else None,
                        sliding_window_size=window_left,
                    )
                self.assertEqual(
                    [call.args[1].shape[-2] for call in sdpa.call_args_list], read_lens
                )

                for row, (req_idx, length) in enumerate(
                    zip(req_indices.tolist(), seq_lens.tolist(), strict=True)
                ):
                    indices = req_to_token[
                        req_idx, encoder_offset : encoder_offset + length
                    ]
                    window_mask = torch.arange(length) >= length - 1 - window_left
                    expected = scaled_dot_product_attention(
                        query[row : row + 1].transpose(0, 1).unsqueeze(0),
                        key[indices].transpose(0, 1).unsqueeze(0),
                        value[indices].transpose(0, 1).unsqueeze(0),
                        window_mask.unsqueeze(0),
                    )
                    torch.testing.assert_close(
                        output[row : row + 1], expected.squeeze(0).transpose(0, 1)
                    )


if __name__ == "__main__":
    unittest.main()
