# SPDX-License-Identifier: Apache-2.0
"""Single-GPU, checkpoint-free MI355X test for TP1 PP3 draft prefill.

Run under the same SGLANG_USE_AITER=1 ROCm environment as the server.
The measured interval starts *after* the common target-hidden projection.
"""

import statistics
import unittest

import torch


def _routes(m):
    """Report dispatch choices without changing the AITER tuning table."""
    from aiter.ops.gemm_op_a8w8 import AITER_CONFIGS, get_CKGEMM_config

    extra = {}
    try:
        from aiter.ops.opus._arch import _device_arch_and_cu

        gfx, cu = _device_arch_and_cu(torch.device("cuda:0"))
        extra = {"gfx": gfx, "cu_num": cu}
    except ImportError:
        pass
    table = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE
    for n in (9216, 5120):
        try:
            row = get_CKGEMM_config(m, n, 6144, table, **extra)
        except TypeError:
            row = get_CKGEMM_config(m, n, 6144, table)
        print(f"M31_ROUTE m={m} n={n} row={row or 'default CK'}", flush=True)


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "needs ROCm")
class TestM31PP4DraftContext(unittest.TestCase):
    @torch.inference_mode()
    def test_context(self):
        from aiter.ops.shuffle import shuffle_weight
        from sgl_kernel import rotary_embedding

        from sglang.kernels.ops.kvcache.cache_move import (
            set_kv_buffer_prefix_valid_tiled_fp8,
        )
        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_rmsnorm
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.models.minimax_common.amd import m31_pp_draft as impl

        self.assertTrue(fp8_utils._use_aiter_bpreshuffle_gfx95)
        self.assertFalse(fp8_utils.use_aiter_triton_gemm_w8a8_tuned_gfx950(9216, 6144))
        torch.manual_seed(3781)
        device = "cuda"
        f8 = torch.float8_e4m3fn
        bf16 = torch.bfloat16
        weights, scales = [], []
        for i in range(5):
            w = torch.randn((9216, 6144), device=device, dtype=bf16).to(f8)
            weights.append(shuffle_weight(w, (16, 16)))
            # Nonconstant, non-power-of-two scales, with a different range per
            # layer. A wrong Q/K boundary or a layer swap must be detectable.
            scales.append((torch.rand((72, 48), device=device) + i + 1) / 256)
        packed, scale = impl.stack_kv(weights, scales)
        self.assertEqual(packed.shape, (9216, 6144))
        self.assertEqual(scale.shape, (72, 48))
        for i, (w, s) in enumerate(zip(weights, scales)):
            self.assertTrue(torch.equal(scale[32 + i * 8 : 32 + (i + 1) * 8], s[64:]))
            got = packed[4096 + i * 1024 : 4096 + (i + 1) * 1024]
            self.assertTrue(
                torch.equal(got.view(torch.uint8), w[8192:].view(torch.uint8))
            )
        with self.assertRaises(ValueError):
            impl.stack_kv(weights, [s.view(torch.uint8) for s in scales])
        with self.assertRaises(ValueError):
            impl.stack_kv(weights, [s[:64] for s in scales])

        norm = torch.randn((5, 128), device=device, dtype=torch.float32) * 0.1
        theta = torch.randn((32768, 32), device=device)
        trig = torch.cat((theta.cos(), theta.sin()), dim=1).to(bf16)
        eps = 1e-6
        capacity = 128 + 2 * 4224

        def planes():
            return tuple(
                torch.full(
                    (capacity, 4, 128), 0x37, device=device, dtype=torch.uint8
                ).view(f8)
                for _ in range(5)
            )

        def run_shape(m):
            try:
                _routes(m)
            except (ImportError, AttributeError, TypeError) as exc:
                print(f"M31_ROUTE introspection unavailable {exc}", flush=True)
            x = torch.randn((m, 6144), device=device, dtype=bf16)
            row = torch.arange(m, device=device)
            # One long wrapped request and a second slot with a partial page.
            slot = (row >= m - 97).long()
            pos = torch.where(slot == 0, row + 4111, row - (m - 97) + 4222)
            keep = (slot != 0) | (row >= m - 97 - 4224)
            loc = torch.where(keep, 128 + 4224 * slot + pos.remainder(4224), 0)
            lengths = keep.int()
            ref_k, ref_v, got_k, got_v = planes(), planes(), planes(), planes()

            def reference(raw=None):
                for i, (w, s) in enumerate(zip(weights, scales)):
                    qkv = fp8_utils.aiter_w8a8_block_fp8_linear(x, w, [128, 128], s)
                    kv = qkv[:, 8192:]
                    if raw is not None:
                        raw[:, 1024 * i : 1024 * (i + 1)].copy_(kv)
                    k, v = kv.chunk(2, dim=1)
                    k = gemma_rmsnorm(k.reshape(-1, 128), norm[i], eps).view(m, 512)
                    rotary_embedding(pos, torch.empty_like(k), k, 128, trig, True)
                    # Independent stock FP8 cache conversion. Each input row
                    # is a width-one prefix, with sink rows explicitly masked.
                    set_kv_buffer_prefix_valid_tiled_fp8[(m, 1, 1)](
                        k,
                        v,
                        ref_k[i],
                        ref_v[i],
                        loc,
                        lengths,
                        1.0,
                        1.0,
                        k.stride(0),
                        v.stride(0),
                        512,
                        512,
                        1,
                        ROW_ELEMS=512,
                        ELEMS_PER_TILE=512,
                        FP8_MAX=448.0,
                        HEAD_ELEMS=512,
                        num_warps=4,
                    )

            def fused():
                kv = impl.project(x, packed, scale)
                impl.write_ring(kv, norm, trig, pos, loc, got_k, got_v, eps)
                return kv

            result = fused()
            raw = torch.empty((m, 5120), dtype=bf16, device=device)
            reference(raw=raw)

            def count_gemm_errors(predicted):
                diff = predicted.view(torch.int16) != raw.view(torch.int16)
                return diff.view(m, 5, 1024).sum(dim=(0, 2)).tolist()

            def count_byte_errors(keys, values):
                return [
                    (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()
                    for a, b in zip(keys + values, ref_k + ref_v)
                ]

            gemm_errors = count_gemm_errors(result)
            byte_errors = count_byte_errors(got_k, got_v)
            # Isolate writer errors even if GEMM arithmetic is ever different.
            oracle_k, oracle_v = planes(), planes()
            impl.write_ring(raw, norm, trig, pos, loc, oracle_k, oracle_v, eps)
            writer_errors = count_byte_errors(oracle_k, oracle_v)
            max_abs = (result.float() - raw.float()).abs().max().item()
            print(
                f"M31_CHECK m={m} gemm_per_layer={gemm_errors} max_abs={max_abs} "
                f"ring_per_plane={byte_errors} writer_only={writer_errors}",
                flush=True,
            )
            if m == 257:
                # Reproduce the rejected N=5120 routing for diagnosis only.
                narrow = fp8_utils.aiter_w8a8_block_fp8_linear(
                    x, packed[4096:], [128, 128], scale[32:]
                )
                print(
                    f"M31_REJECTED_5120 m={m} gemm_per_layer={count_gemm_errors(narrow)}",
                    flush=True,
                )
            self.assertTrue(torch.isfinite(result).all().item())
            self.assertEqual(gemm_errors, [0] * 5)
            self.assertEqual(writer_errors, [0] * 10)
            self.assertEqual(byte_errors, [0] * 10)

            def timed(fn):
                for _ in range(4):
                    fn()
                events = [torch.cuda.Event(enable_timing=True) for _ in range(21)]
                events[0].record()
                for event in events[1:]:
                    fn()
                    event.record()
                events[-1].synchronize()
                return statistics.median(
                    a.elapsed_time(b) for a, b in zip(events, events[1:])
                )

            ref_ms, fused_ms = timed(reference), timed(fused)
            print(
                f"M31_TP1_DRAFT_KV m={m} exact=True ref_ms={ref_ms:.4f} "
                f"fused_ms={fused_ms:.4f} speedup={ref_ms / fused_ms:.2f}x",
                flush=True,
            )

        for m in (257, 8192, 16384):
            with self.subTest(rows=m):
                run_shape(m)


if __name__ == "__main__":
    unittest.main()
