import unittest
from unittest.mock import PropertyMock, patch

import torch
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsv4 import attn_glue_hip
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestFixedVerifyMetadata(unittest.TestCase):
    def test_request_major_metadata(self):
        page_size = 256
        max_seq_len = page_size * 1024 + 17
        mapping = (torch.arange(4097, dtype=torch.int64) * 11) % 3031
        mapping[-1] = -1
        req_to_token = (
            torch.arange(5 * (max_seq_len + 5), dtype=torch.int32)
            .reshape(5, -1)[:, :max_seq_len]
            .remainder_(4096)
        )
        req_to_token[3, ::page_size] = -7  # signed page division
        req_to_token[1, 126:129] = torch.tensor([0, 27, 27])
        prefix = torch.tensor([0, 126, page_size - 2, max_seq_len - 7])
        requests = torch.tensor([0, 1, 3, 4], dtype=torch.int32)
        # A physical padding bucket still has view rows. Its write locations
        # remain zero and are not interpreted by the metadata producer.
        out_loc = torch.arange(-1, 23)
        out_loc[:6] = 0
        old_loc = out_loc.clone()
        kernel = InterpretedFunction(attn_glue_hip._fixed_verify_metadata_kernel.fn)

        with (
            patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda,
            patch.object(attn_glue_hip, "_fixed_verify_metadata_kernel", kernel),
        ):
            cuda.return_value = True
            for extend in (None, torch.tensor([9, 0, 2, 6], dtype=torch.int32)):
                with self.subTest(extend=extend):
                    total, ext, causal, req, (pos, swa, lengths, pages), write_locs = (
                        attn_glue_hip.try_fixed_verify_metadata(
                            prefix,
                            requests,
                            out_loc,
                            extend,
                            req_to_token,
                            mapping,
                            max_seq_len,
                            page_size,
                            128,
                            6,
                        )
                    )
                    self.assertIsNone(write_locs)
                    ref_total = prefix + 6
                    ref_extend = 6 if extend is None else extend.to(prefix.dtype)
                    ref_ext = torch.minimum(
                        ref_total, torch.as_tensor(ref_extend)
                    ).clamp_min(1)
                    ref_len = (ref_total[:, None] + torch.arange(-5, 1)).reshape(-1)
                    ref_req = requests.repeat_interleave(6)
                    offsets = ref_len[:, None] - 1 - torch.arange(128)
                    full = req_to_token[ref_req[:, None], offsets.clamp_min(0)]
                    full.masked_fill_(offsets < 0, -1)
                    expected = (
                        ref_total,
                        ref_ext,
                        ref_len.to(torch.int32),
                        ref_req,
                        (ref_len - 1).to(torch.int32),
                        mapping[full].to(torch.int32),
                        ref_len.clamp(max=128).to(torch.int32),
                        req_to_token[ref_req, :max_seq_len:page_size] // page_size,
                    )
                    for actual, ref in zip(
                        (total, ext, causal, req, pos, swa, lengths, pages), expected
                    ):
                        torch.testing.assert_close(actual, ref)
                    torch.testing.assert_close(out_loc, old_loc)

                # Exercise a shorter, reordered next step at the same capacity.
                prefix.copy_(torch.tensor([0, 1, 5, 129]))
                requests.copy_(torch.tensor([0, 3, 1, 4]))

    def test_writer_locations_use_live_batch_view_on_replay(self):
        prefix = torch.tensor([2, 0], dtype=torch.int32)
        requests = torch.tensor([1, 0])
        raw_loc = torch.arange(24, 36)
        live_loc = torch.tensor([11, 0, -1, 5, 4, 5, 0, 0, 0, 0, 0, 0])
        mapping = torch.arange(64) * 2
        mapping[-1] = -1
        req_to_token = torch.arange(512, dtype=torch.int32).reshape(2, 256) % 32
        kernel = InterpretedFunction(attn_glue_hip._fixed_verify_metadata_kernel.fn)
        launches = []

        class CaptureKernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    launches.append((grid, args, kwargs))
                    return kernel[grid](*args, **kwargs)

                return launch

        args = (
            prefix,
            requests,
            raw_loc,
            None,
            req_to_token,
            mapping,
            256,
            256,
            128,
            6,
        )
        with (
            patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            ),
            patch.object(
                attn_glue_hip, "_fixed_verify_metadata_kernel", CaptureKernel()
            ),
        ):
            *_, mapped = attn_glue_hip.try_fixed_verify_metadata(
                *args, live_write_locs=live_loc
            )
            initial = mapped.clone()
            torch.testing.assert_close(mapped, mapping[live_loc].to(torch.int32))

            # Reuse the captured pointers and outputs with new requests, writer
            # locations and cache mapping. Padded rows and sentinels must refresh too.
            grid, kernel_args, keyword_args = launches[0]
            live_loc.copy_(torch.tensor([20, 1, -1, -1, 12, 0, 5, 1, 5, 0, 0, 0]))
            prefix.copy_(torch.tensor([0, 8]))
            requests.copy_(torch.tensor([0, 1]))
            mapping[5] = 3
            kernel[grid](*kernel_args, **keyword_args)
            self.assertFalse(torch.equal(initial, mapped))
            torch.testing.assert_close(mapped, mapping[live_loc].to(torch.int32))
            torch.testing.assert_close(raw_loc, torch.arange(24, 36))

            # Layouts the kernel cannot consume still get reader metadata, but
            # leave SWA writer addresses to the existing generic translation.
            *_, mapped = attn_glue_hip.try_fixed_verify_metadata(
                *args, live_write_locs=live_loc[::2]
            )
            self.assertIsNone(mapped)

    def test_declines_cpu_and_incompatible_shapes(self):
        prefix = torch.zeros(2, dtype=torch.int32)
        requests = torch.arange(2, dtype=torch.int32)
        out_loc = torch.zeros(12, dtype=torch.int64)
        req_to_token = torch.zeros((2, 256), dtype=torch.int32)
        mapping = torch.zeros(1, dtype=torch.int64)
        args = [
            prefix,
            requests,
            out_loc,
            None,
            req_to_token,
            mapping,
            256,
            256,
            128,
            6,
        ]
        with patch.object(attn_glue_hip, "_fixed_verify_metadata_kernel") as launch:
            self.assertIsNone(attn_glue_hip.try_fixed_verify_metadata(*args))
            with patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            ):
                for index, value in (
                    (1, requests[:1]),
                    (2, out_loc[:-1]),
                    (3, prefix.to(torch.float32)),
                    (4, req_to_token[:, ::2]),
                    (5, None),
                    (8, 64),
                    (9, 5),
                ):
                    with self.subTest(index=index):
                        bad = args.copy()
                        bad[index] = value
                        self.assertIsNone(attn_glue_hip.try_fixed_verify_metadata(*bad))
            launch.__getitem__.assert_not_called()


if __name__ == "__main__":
    unittest.main()
