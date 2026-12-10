"""Raw FP8 cache readers must use the cache GPU, even after another GPU imports them."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import triton.language as tl

from sglang.kernels.jit.utils import common
from sglang.kernels.ops.attention.dsv4 import dequant_k_cache
from sglang.kernels.ops.attention.dsv4.triton_sparse_decode import (
    triton_mla_kernels_decode_fused as sparse_decode,
)
from sglang.kernels.ops.attention.dsv4.unified_kv_kernels import paged_decode
from sglang.kernels.ops.quantization import fp8_kernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _GpuOneTensor(torch.Tensor):
    """CPU storage with a mocked process-local device, for host dispatch tests."""

    @property
    def device(self):
        return torch.device("cuda", 1)

    @property
    def is_cuda(self):
        return True


def _on_gpu_one(tensor):
    return tensor.as_subclass(_GpuOneTensor)


class TestDsv4Fp8CacheDevice(CustomTestCase):
    @contextmanager
    def _mixed_devices(self, cache_target="gfx942"):
        import_target = "gfx950" if cache_target == "gfx942" else "gfx942"
        with (
            patch.object(common, "_ROCM_GCN_ARCH", None),
            patch.object(fp8_kernel, "_is_hip", True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=lambda device: SimpleNamespace(
                    gcnArchName={0: import_target, 1: cache_target}[device]
                ),
            ) as probe,
            patch.object(common, "_triton_hip_arch") as triton_probe,
            patch.object(common.subprocess, "check_output") as rocminfo,
        ):
            # Warm the other GPU's format first, as happens during worker imports.
            fp8_kernel.fp8_dtype_for_device()
            yield probe
            triton_probe.assert_not_called()
            rocminfo.assert_not_called()

    def test_dequant_and_requant_views_follow_cache_device(self):
        for target, dtype in (
            ("gfx942", torch.float8_e4m3fnuz),
            ("gfx950", torch.float8_e4m3fn),
        ):
            with self.subTest(target=target), self._mixed_devices(target) as probe:
                values = torch.tensor([1.0, -1.0, 0.5, 2.0]).repeat(112)
                cache = torch.zeros((1, 1152), dtype=torch.uint8)
                cache[0, :448] = values.to(dtype).view(torch.uint8)
                cache = _on_gpu_one(cache)
                tokens = torch.tensor([0], dtype=torch.int32)
                out = torch.empty((1, 1, 512), dtype=torch.bfloat16)
                kernel = MagicMock()
                with patch.object(
                    dequant_k_cache, "_dequantize_k_cache_paged_kernel", kernel
                ):
                    self.assertIs(
                        dequant_k_cache.dequantize_k_cache_paged_dsv4(
                            cache, tokens, page_size=1, out=out
                        ),
                        out,
                    )
                fp8_view = kernel.__getitem__.return_value.call_args.args[1]
                self.assertEqual(fp8_view.dtype, dtype)
                torch.testing.assert_close(
                    fp8_view[:448].float().as_subclass(torch.Tensor), values
                )
                requant_kernel = MagicMock()
                requant_out = torch.empty((1, 1, 512), dtype=dtype)
                with patch.object(
                    dequant_k_cache,
                    "_gather_dequant_requant_fp8_paged_kernel",
                    requant_kernel,
                ):
                    dequant_k_cache.gather_dequant_requant_fp8_paged_dsv4(
                        cache, tokens, page_size=1, out=requant_out
                    )
                self.assertEqual(
                    requant_kernel.__getitem__.return_value.call_args.args[1].dtype,
                    dtype,
                )
                self.assertEqual(probe.call_count, 2)

    def test_v41_preserves_ocp_cache_format_after_gfx942_import(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

        with (
            self._mixed_devices("gfx950"),
            patch.object(dequant_k_cache, "is_hip_runtime", return_value=True),
            patch.object(dequant_k_cache, "is_gfx95_supported", return_value=True),
        ):
            cache = _on_gpu_one(torch.zeros((1, 1152), dtype=torch.uint8))
            kernel = MagicMock()
            with patch.object(
                dequant_k_cache, "_dequantize_k_cache_paged_v41_fp8_kernel", kernel
            ):
                dequant_k_cache.dequantize_k_cache_paged_v41(
                    cache,
                    torch.tensor([0], dtype=torch.int32),
                    page_size=1,
                    out=torch.empty((1, 1, 512), dtype=torch.bfloat16),
                    layout=KVLayout.V41,
                )
            self.assertEqual(
                kernel.__getitem__.return_value.call_args.args[1].dtype,
                torch.float8_e4m3fn,
            )

    def test_all_sparse_dispatch_paths_specialize_for_cache_device(self):
        kernel_names = (
            "_fused_gather_attn_dsv4_kernel",
            "_fused_gather_attn_dsv4_splitk_kernel",
            "_fused_gather_attn_dsv4_dual_scope_kernel",
            "_fused_gather_attn_dsv4_dual_scope_splitk_kernel",
        )
        for target, dtype in (("gfx942", tl.float8e4b8), ("gfx950", tl.float8e4nv)):
            with (
                self.subTest(target=target),
                self._mixed_devices(target),
                ExitStack() as stack,
            ):
                kernels = {}
                for name in kernel_names:
                    kernels[name] = stack.enter_context(
                        patch.object(sparse_decode, name)
                    )
                for name in (
                    "_combine_splitk_kernel",
                    "_combine_splitk_kernel_2",
                    "_combine_splitk_kernel_8_optimized",
                ):
                    stack.enter_context(patch.object(sparse_decode, name))
                q = torch.zeros((1, 64, 512), dtype=torch.bfloat16)
                cache = _on_gpu_one(torch.zeros((1, 1152), dtype=torch.uint8))
                for topk in (1, 8192):
                    sparse_decode.fused_gather_attn_decode_dsv4(
                        q, cache, torch.zeros((1, topk), dtype=torch.int32), 1, 1.0
                    )
                indices = torch.zeros((1, 512), dtype=torch.int32)
                sparse_decode.fused_gather_attn_decode_dsv4_dual_scope(
                    q, cache, indices, 1, cache, indices, 1, 1.0
                )
                sparse_decode.fused_gather_attn_decode_dsv4_dual_scope_low_overhead(
                    q, cache, indices, 1, cache, indices, 1, 1.0
                )
                for name, kernel in kernels.items():
                    with self.subTest(kernel=name):
                        kernel.__getitem__.return_value.assert_called_once()
                        self.assertEqual(
                            kernel.__getitem__.return_value.call_args.kwargs[
                                "KV_FP8_TY"
                            ],
                            dtype,
                        )

    def test_unified_cache_accepts_actual_device_format(self):
        for target, dtype in (
            ("gfx942", torch.float8_e4m3fnuz),
            ("gfx950", torch.float8_e4m3fn),
        ):
            with (
                self.subTest(target=target),
                self._mixed_devices(target),
                patch.object(paged_decode, "_paged_decode_fused_kernel") as kernel,
            ):
                args = (
                    _on_gpu_one(torch.zeros((1, 16, 64), dtype=torch.bfloat16)),
                    _on_gpu_one(torch.ones((1, 64)).to(dtype)),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.zeros(16),
                    1.0,
                )
                paged_decode._sparse_attn_v4_paged_decode_triton(
                    *args, kv_scales=torch.ones((1, 1)), kv_splits=1
                )
                kernel.__getitem__.return_value.assert_called_once()
                wrong_dtype = (
                    torch.float8_e4m3fn
                    if dtype == torch.float8_e4m3fnuz
                    else torch.float8_e4m3fnuz
                )
                with self.assertRaisesRegex(RuntimeError, f"expected {dtype}"):
                    paged_decode._sparse_attn_v4_paged_decode_triton(
                        args[0],
                        args[1].to(wrong_dtype),
                        *args[2:],
                        kv_scales=torch.ones((1, 1)),
                        kv_splits=1,
                    )
                kernel.__getitem__.return_value.assert_called_once()

    def test_indexer_raw_cache_readers_follow_cache_device(self):
        from sglang.srt.layers.attention.dsv4 import indexer

        for target, dtype in (
            ("gfx942", torch.float8_e4m3fnuz),
            ("gfx950", torch.float8_e4m3fn),
        ):
            with self.subTest(target=target), self._mixed_devices(target):
                raw = torch.zeros(64 * 132, dtype=torch.uint8)
                raw[: 64 * 128] = torch.ones(64 * 128).to(dtype).view(torch.uint8)
                raw[64 * 128 :] = torch.ones(64).view(torch.uint8)
                cache = _on_gpu_one(raw.view(1, 64, 1, 132))
                args = (
                    torch.ones((1, 1, 1, 128)).to(torch.float8_e4m3fn),
                    cache,
                    torch.ones((1, 1)),
                    torch.tensor([1]),
                    torch.zeros((1, 1), dtype=torch.int32),
                    None,
                    1,
                )
                with patch.object(
                    indexer,
                    "_cached_arange",
                    side_effect=lambda n, device: torch.arange(n),
                ):
                    for reader in (
                        indexer.fp8_paged_mqa_logits_torch,
                        indexer.fp8_paged_mqa_logits_torch_sm120,
                    ):
                        with self.subTest(reader=reader.__name__):
                            got = reader(*args, clean_logits=False)
                            self.assertEqual(got.item(), 128.0)
                pool = MagicMock()
                pool.get_index_k_scale_buffer.return_value = (
                    _on_gpu_one(torch.ones((1, 128)).to(dtype).view(torch.uint8)),
                    torch.ones((1, 1)).view(torch.uint8),
                )
                k, scales = indexer.C4IndexerBackendMixin._gather_nonpaged_index_k(
                    c4_indexer=SimpleNamespace(layer_id=2),
                    token_to_kv_pool=pool,
                    plan=SimpleNamespace(
                        gather_seq_lens=torch.tensor([1]),
                        page_table=args[4],
                        seq_len_sum=1,
                        max_seq_len=1,
                    ),
                )
                self.assertEqual(k.dtype, dtype)
                self.assertTrue(torch.equal(k.float(), torch.ones((1, 128))))
                self.assertEqual(scales.item(), 1.0)

    def test_tilelang_factories_use_explicit_fp8_format(self):
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        for name in ("float8_e4m3fnuz", "float8_e4m3fn"):
            with (
                self.subTest(dtype=name),
                patch.object(
                    tilelang_kernel.tilelang,
                    "jit",
                    side_effect=lambda **kwargs: lambda fn: fn,
                ),
            ):
                factory = tilelang_kernel.fp8_paged_mqa_logits_kernel.__wrapped__
                kernel = factory(fp8_dtype=name)
                self.assertEqual(str(kernel.__annotations__["q"].dtype), name)
                # Generate TileLang IR without compiling or launching a GPU.
                source = tilelang_kernel.sparse_mla_fwd_decode_partial_fp8.func
                source = getattr(source, "orig_func", source)
                partial = source(16, 256, 0, 64, fp8_dtype=name)
                types = [str(buf.dtype) for buf in partial.buffer_map.values()]
                self.assertEqual(types[:2], [name, name])
        with patch.object(
            tilelang_kernel.tilelang,
            "jit",
            side_effect=lambda **kwargs: lambda fn: fn,
        ):
            legacy = tilelang_kernel.fp8_paged_mqa_logits_kernel.__wrapped__()
            self.assertEqual(
                str(legacy.__annotations__["q"].dtype), tilelang_kernel.FP8
            )

    def test_tilelang_wrappers_pass_cache_format_to_factory(self):
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        for target, dtype in (
            ("gfx942", torch.float8_e4m3fnuz),
            ("gfx950", torch.float8_e4m3fn),
        ):
            with (
                self.subTest(target=target),
                self._mixed_devices(target),
                patch.object(tilelang_kernel, "fp8_paged_mqa_logits_kernel") as factory,
            ):
                tilelang_kernel.tilelang_fp8_paged_mqa_logits(
                    torch.ones((1, 1, 4, 128)).to(torch.float8_e4m3fn),
                    _on_gpu_one(torch.zeros((1, 64, 1, 132), dtype=torch.uint8)),
                    torch.ones((1, 4)),
                    torch.tensor([1], dtype=torch.int32),
                    torch.zeros((1, 1), dtype=torch.int32),
                    None,
                    64,
                    clean_logits=False,
                )
                name = str(dtype).removeprefix("torch.")
                self.assertEqual(factory.call_args.kwargs["fp8_dtype"], name)
                self.assertEqual(factory.return_value.call_args.args[0].dtype, dtype)
                with (
                    patch.object(tilelang_kernel, "_is_hip", True),
                    patch.object(
                        tilelang_kernel, "_is_gfx95_supported", target == "gfx950"
                    ),
                    patch.object(
                        tilelang_kernel, "sparse_mla_fwd_decode_partial_fp8"
                    ) as partial,
                    patch.object(tilelang_kernel, "sparse_mla_fwd_decode_combine"),
                ):
                    partial.return_value.return_value = (
                        torch.zeros((1, 1, 16, 256), dtype=torch.bfloat16),
                        torch.zeros((1, 1, 16)),
                    )
                    tilelang_kernel.tilelang_sparse_fwd(
                        torch.ones((1, 16, 256), dtype=torch.bfloat16),
                        _on_gpu_one(torch.ones((1, 1, 256)).to(dtype)),
                        torch.zeros((1, 1, 64), dtype=torch.int32),
                        1.0,
                        d_v=256,
                    )
                    self.assertEqual(partial.call_args.kwargs["fp8_dtype"], name)
                    self.assertEqual(
                        partial.return_value.call_args.args[0].dtype, dtype
                    )

    def test_cuda_format_never_queries_hip_target(self):
        with (
            patch.object(fp8_kernel, "_is_hip", False),
            patch.object(common, "rocm_gcn_arch_name") as probe,
        ):
            self.assertEqual(fp8_kernel.fp8_dtype_for_device(1), torch.float8_e4m3fn)
            self.assertEqual(sparse_decode._kv_fp8_type(1), tl.float8e4nv)
            probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
