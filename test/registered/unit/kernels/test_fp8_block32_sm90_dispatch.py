"""CPU unit tests for SM90 block-32x32 FP8 GEMM dispatch, gating, and SM scaling."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.kernels as K
import sglang.kernels.arch as arch_module
from sglang.kernels import KernelBackend, PlatformInfo
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.kernels.ops.gemm import fp8_block32_sm90, fp8_kernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cuda_arch(
    major: int, minor: int, num_sms: int = 78, name: str = "NVIDIA H20"
) -> CudaArch:
    arch = CudaArch()
    arch.props = SimpleNamespace(
        major=major, minor=minor, multi_processor_count=num_sms, name=name
    )
    return arch


def _hip_arch(gcn_arch: str = "gfx950") -> HipArch:
    arch = HipArch()
    arch.props = SimpleNamespace(gcnArchName=gcn_arch, multi_processor_count=256)
    return arch


def _fake_tensor(
    shape,
    *,
    dtype,
    strides=None,
    is_cuda=True,
    device="cuda:0",
    contiguous=True,
):
    if strides is None:
        s = 1
        rev = []
        for dim in reversed(shape):
            rev.append(s)
            s *= dim
        strides = tuple(reversed(rev))

    def _stride(dim=None):
        return strides if dim is None else strides[dim]

    return SimpleNamespace(
        shape=tuple(shape),
        ndim=len(shape),
        dtype=dtype,
        is_cuda=is_cuda,
        device=device,
        stride=_stride,
        is_contiguous=lambda: contiguous,
    )


def _valid_fake_operands(m=16, n=5120, k=1024, **overrides):
    a_strides = overrides.pop("a_strides", None)
    as_strides = overrides.pop("as_strides", None)
    bs_strides = overrides.pop("bs_strides", None)
    b_contiguous = overrides.pop("b_contiguous", True)
    device = overrides.pop("device", "cuda:0")
    b_device = overrides.pop("b_device", device)
    is_cuda = overrides.pop("is_cuda", True)
    a_dtype = overrides.pop("a_dtype", torch.float8_e4m3fn)
    b_dtype = overrides.pop("b_dtype", torch.float8_e4m3fn)
    as_dtype = overrides.pop("as_dtype", torch.float32)
    bs_dtype = overrides.pop("bs_dtype", torch.float32)
    a_shape = overrides.pop("a_shape", (m, k))
    b_shape = overrides.pop("b_shape", (n, k))
    as_shape = overrides.pop("as_shape", (m, k // 32))
    bs_shape = overrides.pop("bs_shape", (n // 32, k // 32))
    assert not overrides, f"Unexpected overrides: {overrides}"

    return (
        _fake_tensor(
            a_shape,
            dtype=a_dtype,
            strides=a_strides,
            is_cuda=is_cuda,
            device=device,
            contiguous=(a_strides is None),
        ),
        _fake_tensor(
            b_shape,
            dtype=b_dtype,
            is_cuda=is_cuda,
            device=b_device,
            contiguous=b_contiguous,
        ),
        _fake_tensor(
            as_shape,
            dtype=as_dtype,
            strides=as_strides,
            is_cuda=is_cuda,
            device=device,
        ),
        _fake_tensor(
            bs_shape,
            dtype=bs_dtype,
            strides=bs_strides,
            is_cuda=is_cuda,
            device=device,
        ),
    )


class TestFp8Block32Sm90RegistryAndArch(CustomTestCase):
    def test_registry_spec_is_sm90_triton_only(self):
        spec = K.select_kernel(
            "gemm.fp8_block32_sm90_gemm", backend=KernelBackend.TRITON
        )
        self.assertEqual(
            spec.target,
            "sglang.kernels.ops.gemm.fp8_block32_sm90:fp8_block32_sm90_gemm",
        )
        self.assertTrue(
            spec.is_available(
                PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0)
            )
        )
        for platform in (
            PlatformInfo(device_type="cuda", cuda_arch_major=8, cuda_arch_minor=9),
            PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=1),
            PlatformInfo(device_type="cuda", cuda_arch_major=10, cuda_arch_minor=0),
            PlatformInfo(device_type="cuda", cuda_arch_major=12, cuda_arch_minor=0),
            PlatformInfo(device_type="hip"),
            PlatformInfo(device_type="musa"),
            PlatformInfo(device_type="cpu"),
        ):
            self.assertFalse(spec.is_available(platform), platform)

    def test_arch_gate_accepts_only_nvidia_sm90(self):
        operands = _valid_fake_operands()
        cases = [
            (_cuda_arch(9, 0, 78), True),
            (_cuda_arch(9, 0, 132), True),
            (_cuda_arch(8, 9, 128), False),
            (_cuda_arch(9, 1, 132), False),
            (_cuda_arch(10, 0, 148), False),
            (_cuda_arch(12, 0, 170), False),
            (_hip_arch("gfx950"), False),
            (DeviceArch(), False),
        ]
        for arch, expected in cases:
            with (
                self.subTest(arch=arch),
                patch.object(arch_module, "_DEVICE_ARCH", arch),
            ):
                self.assertIs(
                    fp8_block32_sm90.use_fp8_block32_sm90_gemm(
                        *operands, [32, 32], torch.bfloat16
                    ),
                    expected,
                )


class TestFp8Block32Sm90SplitKHeuristic(CustomTestCase):
    def test_split_k_scales_with_sm_count_and_overwave(self):
        # Underfilled narrow-N deep-K always picks strong split-K across SM90 SKUs.
        for sm in (78, 114, 132):
            self.assertGreaterEqual(
                fp8_block32_sm90._choose_split_k(14, 160, sm_count=sm), 8
            )

        # On medium-tile shapes, 132-SM needs at least as much split-K as 78-SM.
        for num_tiles, num_k in ((64, 40), (80, 32)):
            with self.subTest(num_tiles=num_tiles, num_k=num_k):
                sk_78 = fp8_block32_sm90._choose_split_k(num_tiles, num_k, sm_count=78)
                sk_132 = fp8_block32_sm90._choose_split_k(
                    num_tiles, num_k, sm_count=132
                )
                self.assertGreater(sk_78, 1)
                self.assertLessEqual(sk_78, sk_132)

        # Wide-N deep-K: allow_overwave=True splits to smooth tail waves, while
        # allow_overwave=False keeps sk=1 once tiles >= sm_count.
        self.assertGreater(
            fp8_block32_sm90._choose_split_k(
                200, 192, sm_count=132, allow_overwave=True
            ),
            1,
        )
        self.assertEqual(
            fp8_block32_sm90._choose_split_k(
                200, 192, sm_count=132, allow_overwave=False
            ),
            1,
        )

    def test_short_k_stays_single_split(self):
        # down_proj (N=5120 -> 80 SwapAB tiles, K=288 -> 9 k-groups): too short to split.
        for sm in (78, 114, 132):
            self.assertEqual(fp8_block32_sm90._choose_split_k(80, 9, sm_count=sm), 1)
            self.assertEqual(fp8_block32_sm90._choose_split_k(160, 9, sm_count=sm), 1)
            # Over-wave short/medium K stays single-split when k_groups // sk < 16.
            self.assertEqual(fp8_block32_sm90._choose_split_k(256, 24, sm_count=sm), 1)

    def test_reduce_block_n_scales_with_m_and_sm_count(self):
        for n in (576, 5120, 25600):
            for sm in (78, 132):
                bn_m1 = fp8_block32_sm90._reduce_block_n(1, n, sm)
                bn_m8 = fp8_block32_sm90._reduce_block_n(8, n, sm)
                bn_m32 = fp8_block32_sm90._reduce_block_n(32, n, sm)
                self.assertIn(bn_m1, (64, 128, 256, 512, 1024))
                self.assertLessEqual(bn_m1, bn_m8)
                self.assertLessEqual(bn_m8, bn_m32)
        # Small M on 132-SM must shrink block_n below 1024 to populate SMs.
        self.assertLess(fp8_block32_sm90._reduce_block_n(1, 5120, 132), 256)
        self.assertEqual(fp8_block32_sm90._reduce_block_n(32, 5120, 132), 1024)

    def test_boundary_invariants(self):
        for sm in (0, 1, 78, 114, 132):
            for num_n in (1, 9, 28, 64, 80, 160, 200):
                for num_k in (1, 2, 5, 9, 32, 160):
                    for allow_overwave in (False, True):
                        sk = fp8_block32_sm90._choose_split_k(
                            num_n, num_k, sm_count=sm, allow_overwave=allow_overwave
                        )
                        self.assertIn(sk, (1, 2, 4, 8, 16))
                        self.assertGreaterEqual(sk, 1)
                        self.assertLessEqual(sk, num_k)
                        if sm <= 0 or num_k <= 1:
                            self.assertEqual(sk, 1)


class TestFp8Block32Sm90EligibilityAndValidation(CustomTestCase):
    def test_predicate_accepts_valid_variants_and_rejects_invalid(self):
        sm90 = _cuda_arch(9, 0, 78)
        with patch.object(arch_module, "_DEVICE_ARCH", sm90):
            # Tuple block_size, M=0, strided A with multiple-of-32 row stride, K=32 singleton scale dim.
            self.assertTrue(
                fp8_block32_sm90.use_fp8_block32_sm90_gemm(
                    *_valid_fake_operands(m=0, n=64, k=32), (32, 32), torch.bfloat16
                )
            )
            self.assertTrue(
                fp8_block32_sm90.use_fp8_block32_sm90_gemm(
                    *_valid_fake_operands(m=16, n=128, k=1024, a_strides=(1792, 1)),
                    [32, 32],
                    torch.bfloat16,
                )
            )
            self.assertTrue(
                fp8_block32_sm90.use_fp8_block32_sm90_gemm(
                    *_valid_fake_operands(
                        m=8, n=64, k=32, as_strides=(1, 8), bs_strides=(1, 2)
                    ),
                    [32, 32],
                    torch.bfloat16,
                )
            )

            rejected = [
                ("block_128", _valid_fake_operands(), [128, 128], torch.bfloat16),
                ("block_16_32", _valid_fake_operands(), [16, 32], torch.bfloat16),
                ("fp16_out", _valid_fake_operands(), [32, 32], torch.float16),
                ("fp32_out", _valid_fake_operands(), [32, 32], torch.float32),
                ("cpu", _valid_fake_operands(is_cuda=False), [32, 32], torch.bfloat16),
                (
                    "device_mismatch",
                    _valid_fake_operands(b_device="cuda:1"),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "bad_n_mod64",
                    _valid_fake_operands(n=96, bs_shape=(3, 32)),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "bad_k_mod32",
                    _valid_fake_operands(k=48, as_shape=(16, 2), bs_shape=(160, 2)),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "bad_a_stride0",
                    _valid_fake_operands(a_strides=(1040, 1)),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "bad_a_stride1",
                    _valid_fake_operands(a_strides=(32, 2)),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "non_contig_b",
                    _valid_fake_operands(b_contiguous=False),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "non_contig_as",
                    _valid_fake_operands(as_strides=(1, 16)),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "int32_scales",
                    _valid_fake_operands(as_dtype=torch.int32),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "3d_a",
                    _valid_fake_operands(a_shape=(2, 8, 1024), as_shape=(2, 8, 32)),
                    [32, 32],
                    torch.bfloat16,
                ),
                (
                    "negative_a_stride",
                    _valid_fake_operands(a_strides=(-1024, 1)),
                    [32, 32],
                    torch.bfloat16,
                ),
            ]
            for name, operands, block_size, out_dtype in rejected:
                with self.subTest(case=name):
                    self.assertFalse(
                        fp8_block32_sm90.use_fp8_block32_sm90_gemm(
                            *operands, block_size, out_dtype
                        )
                    )

    def test_direct_entrypoint_raises_on_contract_violations(self):
        a = torch.empty((4, 64), dtype=torch.float8_e4m3fn)
        b = torch.empty((64, 64), dtype=torch.float8_e4m3fn)
        a_s = torch.empty((4, 2), dtype=torch.float32)
        b_s = torch.empty((2, 2), dtype=torch.float32)

        # CPU tensors must fail explicitly instead of silently falling back.
        with self.assertRaises(ValueError):
            fp8_block32_sm90.fp8_block32_sm90_gemm(a, b, a_s, b_s)

        # Shape/scale mismatches raise ValueError.
        with self.assertRaises(ValueError):
            fp8_block32_sm90.fp8_block32_sm90_gemm(
                a, torch.empty((96, 64), dtype=torch.float8_e4m3fn), a_s, b_s
            )
        with self.assertRaises(ValueError):
            fp8_block32_sm90.fp8_block32_sm90_gemm(
                a, b, torch.empty((4, 1), dtype=torch.float32), b_s
            )

    def test_public_entrypoint_rejects_non_sm90_cuda_devices(self):
        a, b, a_s, b_s = _valid_fake_operands(m=8, n=64, k=64, device="cuda:1")
        out = _fake_tensor((8, 64), dtype=torch.bfloat16, device="cuda:1")
        via_registry = K.get_kernel("gemm.fp8_block32_sm90_gemm")

        for cap in ((8, 0), (8, 9), (10, 0)):
            with (
                self.subTest(capability=cap),
                patch.object(torch.version, "hip", None),
                patch.object(
                    torch.cuda, "get_device_capability", return_value=cap
                ) as mock_cap,
                patch.object(
                    fp8_block32_sm90,
                    "_fp8_block32_sm90_gemm_custom_op",
                    side_effect=AssertionError("launched on non-SM90 device"),
                ),
            ):
                with self.assertRaises(ValueError):
                    via_registry(a, b, a_s, b_s, out=out)
                mock_cap.assert_called_once_with("cuda:1")

        # ROCm reports CUDA-like devices and can return (9, 0) on gfx90a; must reject.
        with (
            patch.object(torch.version, "hip", "6.3"),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch.object(
                fp8_block32_sm90,
                "_fp8_block32_sm90_gemm_custom_op",
                side_effect=AssertionError("launched on ROCm"),
            ),
        ):
            with self.assertRaises(ValueError):
                fp8_block32_sm90.fp8_block32_sm90_gemm(a, b, a_s, b_s, out=out)

        # NVIDIA SM90 passes validation and invokes the custom op.
        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch.object(
                fp8_block32_sm90, "_fp8_block32_sm90_gemm_custom_op"
            ) as mock_op,
        ):
            res = fp8_block32_sm90.fp8_block32_sm90_gemm(a, b, a_s, b_s, out=out)
            self.assertIs(res, out)
            mock_op.assert_called_once_with(out, a, b, a_s, b_s)

    def test_needs_int64_offsets_checks_actual_strided_extents(self):
        # Strided A with small numel but max element offset >= 2**31 must enable int64.
        a_strided, _, a_s_small, b_s_small = _valid_fake_operands(
            m=32769, n=64, k=32, a_strides=(65536, 1)
        )
        self.assertTrue(
            fp8_block32_sm90._needs_int64_offsets(
                a_strided, a_s_small, b_s_small, 32769, 64, 32, 1, 1, 64
            )
        )

        # Same logical shape contiguous stays on 32-bit offsets.
        a_contig, _, a_s_contig, b_s_contig = _valid_fake_operands(m=32769, n=64, k=32)
        self.assertFalse(
            fp8_block32_sm90._needs_int64_offsets(
                a_contig, a_s_contig, b_s_contig, 32769, 64, 32, 1, 1, 64
            )
        )

        # Strided As and Bs whose max offsets cross 2**31 must enable int64.
        _, _, a_s_strided, _ = _valid_fake_operands(
            m=32769, n=64, k=32, as_strides=(65536, 1)
        )
        self.assertTrue(
            fp8_block32_sm90._needs_int64_offsets(
                a_contig, a_s_strided, b_s_contig, 32769, 64, 32, 1, 1, 64
            )
        )

        _, _, _, b_s_strided = _valid_fake_operands(
            m=32, n=64, k=32, bs_strides=(2**31, 1)
        )
        self.assertTrue(
            fp8_block32_sm90._needs_int64_offsets(
                a_contig, a_s_contig, b_s_strided, 32, 64, 32, 1, 1, 64
            )
        )

        # Split-K partials buffer crossing 2**31 elements must enable int64.
        a_ok, _, a_s_ok, b_s_ok = _valid_fake_operands(m=16385, n=65536, k=64)
        self.assertTrue(
            fp8_block32_sm90._needs_int64_offsets(
                a_ok, a_s_ok, b_s_ok, 16385, 65536, 64, 2, 2, 64
            )
        )


class TestW8A8BlockFp8MatmulTritonDispatch(CustomTestCase):
    def test_sm90_fast_path_respects_determinism(self):
        a = torch.empty((8, 64), dtype=torch.float8_e4m3fn)
        b = torch.empty((64, 64), dtype=torch.float8_e4m3fn)
        a_s = torch.empty((8, 2), dtype=torch.float32)
        b_s = torch.empty((2, 2), dtype=torch.float32)
        fast_out = torch.full((8, 64), 1.0, dtype=torch.bfloat16)
        fallback_out = torch.full((8, 64), 2.0, dtype=torch.bfloat16)

        def _fake_prepare(A, B, As, Bs, block_size, output_dtype, output=None):
            return A.shape[0], B.shape[0], A.shape[1], fallback_out

        class _DummyKernel:
            def __getitem__(self, grid):
                return lambda *args, **kwargs: None

        # Default (no published exec namespace, batch-invariant off): routes any
        # eligible SM90 GPU directly to the fast path before prepare & JSON lookup.
        with (
            patch.object(
                fp8_kernel,
                "prepare_block_fp8_matmul_inputs",
                side_effect=AssertionError("redundant prepare called on fast path"),
            ),
            patch.object(
                fp8_kernel,
                "get_w8a8_block_fp8_configs",
                side_effect=AssertionError("config lookup called on SM90 fast path"),
            ),
            patch.object(fp8_kernel, "use_fp8_block32_sm90_gemm", return_value=True),
            patch.object(
                fp8_kernel, "fp8_block32_sm90_gemm", return_value=fast_out
            ) as mock_fast,
            patch.object(
                fp8_kernel, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(
                fp8_kernel,
                "get_context",
                return_value=SimpleNamespace(
                    is_config_namespace_published=lambda name: False
                ),
            ),
        ):
            out = fp8_kernel.w8a8_block_fp8_matmul_triton(
                a, b, a_s, b_s, [32, 32], output_dtype=torch.bfloat16
            )
            self.assertIs(out, fast_out)
            mock_fast.assert_called_once_with(a, b, a_s, b_s, validate=False)

        # Both deterministic inference and standalone batch-invariant mode must
        # stay on the single-accumulator fallback.
        for mode, batch_inv, det_inf in (
            ("deterministic_inference", False, True),
            ("batch_invariant_only", True, False),
        ):
            with (
                self.subTest(mode=mode),
                patch.object(
                    fp8_kernel, "prepare_block_fp8_matmul_inputs", _fake_prepare
                ),
                patch.object(
                    fp8_kernel, "use_fp8_block32_sm90_gemm", return_value=True
                ),
                patch.object(
                    fp8_kernel,
                    "fp8_block32_sm90_gemm",
                    side_effect=AssertionError(f"fast path ran in {mode}"),
                ),
                patch.object(
                    fp8_kernel,
                    "is_batch_invariant_mode_enabled",
                    return_value=batch_inv,
                ),
                patch.object(
                    fp8_kernel,
                    "get_context",
                    return_value=SimpleNamespace(
                        is_config_namespace_published=lambda name: (
                            det_inf and name == "exec"
                        )
                    ),
                ),
                patch.object(
                    fp8_kernel,
                    "get_exec",
                    return_value=SimpleNamespace(
                        deterministic=SimpleNamespace(
                            enable_deterministic_inference=det_inf
                        )
                    ),
                ),
                patch.object(
                    fp8_kernel, "get_w8a8_block_fp8_configs", return_value=None
                ),
                patch.object(
                    fp8_kernel,
                    "get_platform",
                    return_value=SimpleNamespace(is_sm90=True),
                ),
                patch.object(fp8_kernel, "_w8a8_block_fp8_matmul", _DummyKernel()),
            ):
                out = fp8_kernel.w8a8_block_fp8_matmul_triton(
                    a, b, a_s, b_s, [32, 32], output_dtype=torch.bfloat16
                )
                self.assertIs(out, fallback_out)

        # Standalone batch-invariant mode strips SPLIT_K/SWAP_AB on block-32
        # fallback JSON configs (guaranteeing batch-invariant block-32 fallback),
        # while preserving deterministic-only JSON stripping on other block sizes.
        a_128 = torch.empty((16, 128), dtype=torch.float8_e4m3fn)
        b_128 = torch.empty((128, 128), dtype=torch.float8_e4m3fn)
        a_s_128 = torch.empty((16, 1), dtype=torch.float32)
        b_s_128 = torch.empty((1, 1), dtype=torch.float32)
        a_32 = torch.empty((16, 5120), dtype=torch.float8_e4m3fn)
        b_32 = torch.empty((576, 5120), dtype=torch.float8_e4m3fn)
        a_s_32 = torch.empty((16, 160), dtype=torch.float32)
        b_s_32 = torch.empty((18, 160), dtype=torch.float32)
        json_cfg_128 = {
            16: {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 32,
                "SWAP_AB": True,
                "num_warps": 4,
                "num_stages": 3,
            }
        }
        json_cfg_32 = {
            16: {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 32,
                "SWAP_AB": True,
                "SPLIT_K": 16,
                "num_warps": 4,
                "num_stages": 3,
            }
        }
        launched = []

        class _TrackingKernel:
            def __init__(self, tag):
                self.tag = tag

            def __getitem__(self, _grid):
                def _run(*args, **kwargs):
                    launched.append(
                        (self.tag, "SWAP_AB" in kwargs, "SPLIT_K" in kwargs)
                    )

                return _run

        cases = (
            (
                "block128_batch_invariant_only",
                (a_128, b_128, a_s_128, b_s_128),
                [128, 128],
                json_cfg_128,
                True,
                False,
                ("hopper", True, False),
            ),
            (
                "block128_deterministic",
                (a_128, b_128, a_s_128, b_s_128),
                [128, 128],
                json_cfg_128,
                False,
                True,
                ("default", False, False),
            ),
            (
                "block32_batch_invariant_only",
                (a_32, b_32, a_s_32, b_s_32),
                [32, 32],
                json_cfg_32,
                True,
                False,
                ("default", False, False),
            ),
        )
        for mode, operands, bsize, jcfg, batch_inv, det_inf, expected_launch in cases:
            launched.clear()
            with (
                self.subTest(mode=mode),
                patch.object(
                    fp8_kernel, "prepare_block_fp8_matmul_inputs", _fake_prepare
                ),
                patch.object(
                    fp8_kernel,
                    "is_batch_invariant_mode_enabled",
                    return_value=batch_inv,
                ),
                patch.object(
                    fp8_kernel,
                    "get_context",
                    return_value=SimpleNamespace(
                        is_config_namespace_published=lambda name: (
                            det_inf and name == "exec"
                        )
                    ),
                ),
                patch.object(
                    fp8_kernel,
                    "get_exec",
                    return_value=SimpleNamespace(
                        deterministic=SimpleNamespace(
                            enable_deterministic_inference=det_inf
                        )
                    ),
                ),
                patch.object(
                    fp8_kernel, "get_w8a8_block_fp8_configs", return_value=jcfg
                ),
                patch.object(
                    fp8_kernel,
                    "get_platform",
                    return_value=SimpleNamespace(is_sm90=True),
                ),
                patch.object(
                    fp8_kernel,
                    "_w8a8_block_fp8_matmul_hopper",
                    _TrackingKernel("hopper"),
                ),
                patch.object(
                    fp8_kernel, "_w8a8_block_fp8_matmul", _TrackingKernel("default")
                ),
            ):
                fp8_kernel.w8a8_block_fp8_matmul_triton(
                    *operands,
                    bsize,
                    output_dtype=torch.bfloat16,
                )
            self.assertEqual(launched, [expected_launch])

    def test_cold_torch_compile_and_int32_dim_bounds(self):
        h20 = _cuda_arch(9, 0, 78, "NVIDIA H20")
        w_128 = _fake_tensor((128, 128), dtype=torch.float8_e4m3fn)
        ws_128 = _fake_tensor((1, 1), dtype=torch.float32)

        # Non-block32 / non-BF16 callers must short-circuit before probing current_arch().
        with patch.object(
            fp8_block32_sm90,
            "current_arch",
            side_effect=AssertionError("current_arch should not be called"),
        ):
            self.assertFalse(
                fp8_block32_sm90.supports_fp8_block32_sm90_weight(
                    w_128, ws_128, [128, 128], torch.bfloat16
                )
            )
            self.assertFalse(
                fp8_block32_sm90.supports_fp8_block32_sm90_weight(
                    w_128, ws_128, [32, 32], torch.float16
                )
            )

        # Cold torch.compile(fullgraph=True) with _DEVICE_ARCH = None must not
        # fail inside PlatformInfo.detect() for either [128, 128] or [32, 32].
        x_cpu = torch.zeros((4, 64), dtype=torch.bfloat16)
        w_cpu = torch.zeros((64, 64), dtype=torch.float8_e4m3fn)
        ws_cpu = torch.ones((2, 2), dtype=torch.float32)
        for bsize in ([128, 128], [32, 32]):
            with self.subTest(cold_compile_block_size=bsize):
                orig_arch = arch_module._DEVICE_ARCH
                arch_module._DEVICE_ARCH = None
                torch._dynamo.reset()
                try:

                    def _fn(x):
                        ok = fp8_block32_sm90.supports_fp8_block32_sm90_weight(
                            w_cpu, ws_cpu, bsize, torch.bfloat16
                        )
                        return x + (1.0 if ok else 0.0)

                    compiled = torch.compile(
                        _fn, backend=lambda gm, _ex: gm, fullgraph=True
                    )
                    out = compiled(x_cpu)
                    torch.testing.assert_close(out, x_cpu)
                finally:
                    arch_module._DEVICE_ARCH = orig_arch
                    torch._dynamo.reset()

        # Dimensions above _MAX_BLOCK32_DIM must be rejected so int32 tile indices cannot wrap.
        huge_n = (1 << 31) + 64
        huge_k = (1 << 31) + 32
        with patch.object(arch_module, "_DEVICE_ARCH", h20):
            w_huge_n = _fake_tensor((huge_n, 32), dtype=torch.float8_e4m3fn)
            ws_huge_n = _fake_tensor((huge_n // 32, 1), dtype=torch.float32)
            self.assertFalse(
                fp8_block32_sm90.supports_fp8_block32_sm90_weight(
                    w_huge_n, ws_huge_n, [32, 32], torch.bfloat16
                )
            )
            a_huge_n = _fake_tensor((1, 32), dtype=torch.float8_e4m3fn)
            as_huge_n = _fake_tensor((1, 1), dtype=torch.float32)
            with self.assertRaisesRegex(ValueError, "Unsupported shape"):
                fp8_block32_sm90.fp8_block32_sm90_gemm(
                    a_huge_n, w_huge_n, as_huge_n, ws_huge_n, validate=True
                )

            w_huge_k = _fake_tensor((64, huge_k), dtype=torch.float8_e4m3fn)
            ws_huge_k = _fake_tensor((2, huge_k // 32), dtype=torch.float32)
            self.assertFalse(
                fp8_block32_sm90.supports_fp8_block32_sm90_weight(
                    w_huge_k, ws_huge_k, [32, 32], torch.bfloat16
                )
            )

    def test_launch_switches_to_tensor_cuda_device(self):
        a, b, a_s, b_s = _valid_fake_operands(m=1, n=5120, k=288, device="cuda:1")
        out = _fake_tensor((1, 5120), dtype=torch.bfloat16, device="cuda:1")
        entered = []

        class _FakeDeviceCtx:
            def __init__(self, dev):
                self.dev = dev

            def __enter__(self):
                entered.append(("enter", self.dev))

            def __exit__(self, *exc):
                entered.append(("exit", self.dev))

        class _FakeKernel:
            def __getitem__(self, grid):
                def _run(*args, **kwargs):
                    entered.append(("launch", grid))

                return _run

        h20 = _cuda_arch(9, 0, 78, "NVIDIA H20")
        with (
            patch.object(arch_module, "_DEVICE_ARCH", h20),
            patch.object(fp8_block32_sm90, "is_h20", return_value=True),
            patch.object(torch.cuda, "device", _FakeDeviceCtx),
            patch.object(fp8_block32_sm90, "_fp8_block32_gemv_kernel", _FakeKernel()),
        ):
            fp8_block32_sm90._launch_fp8_block32_sm90_gemm(out, a, b, a_s, b_s)

        self.assertEqual(
            entered,
            [("enter", "cuda:1"), ("launch", (160,)), ("exit", "cuda:1")],
        )

    def test_is_h20_and_deepgemm_hybrid_preference(self):
        from sglang.srt.utils import device as device_utils

        for is_sm90, name, expected in (
            (True, "NVIDIA H20", True),
            (True, "NVIDIA H20-3e", True),
            (True, "NVIDIA H20 96GB", True),
            (True, "NVIDIA H200", False),
            (True, "NVIDIA H100 80GB HBM3", False),
            (True, None, False),
            (False, "NVIDIA H20", False),
            (False, "NVIDIA A100", False),
        ):
            device_utils.is_h20.cache_clear()
            try:
                with (
                    self.subTest(is_sm90=is_sm90, name=name),
                    patch.object(
                        device_utils,
                        "get_platform",
                        return_value=SimpleNamespace(is_sm90=is_sm90),
                    ),
                    patch.object(torch.cuda, "current_device", return_value=0),
                    patch.object(device_utils, "get_device_name", return_value=name),
                ):
                    self.assertEqual(device_utils.is_h20(), expected)
            finally:
                device_utils.is_h20.cache_clear()

        with patch.object(fp8_block32_sm90, "_sm_count", return_value=78):
            # M <= 16: narrow/medium N (< 0.75 * sm_count tiles) or short K (<= 320).
            self.assertTrue(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(1, 576, 5120)
            )
            self.assertTrue(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(16, 3200, 5120)
            )
            self.assertTrue(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(16, 5120, 288)
            )
            self.assertFalse(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(16, 4096, 4096)
            )
            self.assertFalse(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(16, 5120, 1024)
            )
            # 17 <= M <= 64: very narrow N (<= sm_count // 4 tiles).
            self.assertTrue(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(64, 576, 5120)
            )
            self.assertFalse(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(64, 1856, 5120)
            )
            # M > 64 and M == 0 stay on DeepGEMM.
            self.assertFalse(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(128, 576, 5120)
            )
            self.assertFalse(
                fp8_block32_sm90.prefers_fp8_block32_sm90_over_deepgemm(0, 576, 5120)
            )

    def test_validate_false_still_validates_caller_out(self):
        a, b, a_s, b_s = _valid_fake_operands(m=8, n=64, k=32, device="cuda:0")
        bad_outs = (
            (
                "non_contiguous",
                _fake_tensor(
                    (8, 64),
                    dtype=torch.bfloat16,
                    device="cuda:0",
                    strides=(1, 8),
                    contiguous=False,
                ),
            ),
            (
                "wrong_shape",
                _fake_tensor((8, 128), dtype=torch.bfloat16, device="cuda:0"),
            ),
            (
                "wrong_dtype",
                _fake_tensor((8, 64), dtype=torch.float16, device="cuda:0"),
            ),
            (
                "wrong_device",
                _fake_tensor((8, 64), dtype=torch.bfloat16, device="cuda:1"),
            ),
        )
        for case, bad_out in bad_outs:
            with (
                self.subTest(case=case),
                patch.object(
                    fp8_block32_sm90,
                    "_fp8_block32_sm90_gemm_custom_op",
                    side_effect=AssertionError(f"kernel ran with {case}"),
                ),
                self.assertRaises(ValueError),
            ):
                fp8_block32_sm90.fp8_block32_sm90_gemm(
                    a, b, a_s, b_s, out=bad_out, validate=False
                )


class TestDeepGemmHybridLinearRoutingCpu(CustomTestCase):
    """CPU mock tests covering dispatch_w8a8_block_fp8_linear and H20 hybrid op."""

    def test_dispatch_binds_h20_hybrid_once_and_static_check_skips_m(self):
        from functools import partial

        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.layers.quantization.fp8_utils import Fp8GemmRunnerBackend

        # 1. dispatch_w8a8_block_fp8_linear enables H20 hybrid only for SM90
        # block-32 + auto + H20 + non-deterministic/batch-invariant.
        for backend, on_h20, opt_out, expected_hybrid in (
            (Fp8GemmRunnerBackend.AUTO, True, False, True),
            (Fp8GemmRunnerBackend.AUTO, True, True, False),
            (Fp8GemmRunnerBackend.AUTO, False, False, False),
            (Fp8GemmRunnerBackend.DEEP_GEMM, True, False, False),
        ):
            with (
                self.subTest(backend=backend, on_h20=on_h20, opt_out=opt_out),
                patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                patch.object(
                    fp8_utils,
                    "get_platform",
                    return_value=SimpleNamespace(is_sm90=True, is_sm100=False),
                ),
                patch.object(
                    fp8_utils, "get_fp8_gemm_runner_backend", return_value=backend
                ),
                patch.object(fp8_utils, "is_h20", return_value=on_h20),
                patch.object(
                    fp8_utils,
                    "is_batch_invariant_or_deterministic",
                    return_value=opt_out,
                ),
            ):
                fn = fp8_utils.dispatch_w8a8_block_fp8_linear(
                    weight_block_size=[32, 32], act_scale_ue8m0=True
                )
                self.assertIsInstance(fn, partial)
                self.assertIs(
                    fn.func, fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
                )
                self.assertEqual(
                    bool(fn.keywords.get("enable_h20_block32_hybrid", False)),
                    expected_hybrid,
                )

        # 2. Static eligibility check must reject [128, 128] without inspecting M.
        h20 = _cuda_arch(9, 0, 78, "NVIDIA H20")
        x_bf16 = _fake_tensor((8, 5120), dtype=torch.bfloat16, device="cuda:0")
        w = _fake_tensor((576, 5120), dtype=torch.float8_e4m3fn, device="cuda:0")
        w_s = _fake_tensor(
            (576 // 32, 5120 // 32), dtype=torch.float32, device="cuda:0"
        )
        with (
            patch.object(arch_module, "_DEVICE_ARCH", h20),
            patch.object(
                fp8_utils,
                "prefers_fp8_block32_sm90_over_deepgemm",
                side_effect=AssertionError("M heuristic called during static check"),
            ),
        ):
            self.assertFalse(
                fp8_utils._can_use_h20_block32_hybrid_static(
                    x_bf16, w, w_s, [128, 128], torch.bfloat16, None
                )
            )
            self.assertTrue(
                fp8_utils._can_use_h20_block32_hybrid_static(
                    x_bf16, w, w_s, [32, 32], torch.bfloat16, None
                )
            )

    def test_hybrid_op_direct_output_bias_prequant_k32_and_deepgemm_fallback(self):
        from sglang.srt.layers.quantization import fp8_utils

        # Direct output + bias + BF16 K=32 (must pass column_major_scales=True when ue8m0=False).
        x_32 = torch.ones((4, 32), dtype=torch.bfloat16)
        w_32 = torch.ones((64, 32), dtype=torch.float8_e4m3fn)
        w_s_32 = torch.ones((2, 1), dtype=torch.float32)
        bias = torch.full((64,), 2.0, dtype=torch.bfloat16)
        out_buf = torch.empty((4, 64), dtype=torch.bfloat16)
        q_stub = torch.ones((4, 32), dtype=torch.float8_e4m3fn)
        s_stub = torch.ones((4, 1), dtype=torch.float32)

        def _fake_gemm(q, weight, q_s, weight_s, out=None, validate=True):
            self.assertFalse(validate)
            target = (
                out
                if out is not None
                else torch.empty((q.shape[0], weight.shape[0]), dtype=torch.bfloat16)
            )
            target.fill_(3.0)
            return target

        with (
            patch.object(fp8_utils, "_use_fp8_block_gemv", return_value=False),
            patch.object(
                fp8_utils, "_can_use_h20_block32_hybrid_static", return_value=True
            ),
            patch.object(
                fp8_utils,
                "_h20_block32_hybrid_fp8_linear_op",
                side_effect=fp8_utils._run_h20_block32_hybrid_fp8_linear,
            ),
            patch.object(
                fp8_utils, "is_batch_invariant_or_deterministic", return_value=False
            ),
            patch.object(
                fp8_utils,
                "prefers_fp8_block32_sm90_over_deepgemm",
                return_value=True,
            ),
            patch.object(
                fp8_utils,
                "sglang_per_token_group_quant_fp8",
                return_value=(q_stub, s_stub),
            ) as mock_quant,
            patch.object(fp8_utils, "fp8_block32_sm90_gemm", side_effect=_fake_gemm),
            patch.object(
                fp8_utils,
                "w8a8_block_fp8_matmul_deepgemm",
                side_effect=AssertionError("DeepGEMM should not run on hybrid path"),
            ),
        ):
            res = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                x_32,
                w_32,
                [32, 32],
                w_s_32,
                bias=bias,
                act_scale_ue8m0=False,
                output=out_buf,
                enable_h20_block32_hybrid=True,
            )
            self.assertIs(res, out_buf)
            torch.testing.assert_close(
                res, torch.full((4, 64), 5.0, dtype=torch.bfloat16)
            )
            mock_quant.assert_called_once()
            self.assertEqual(mock_quant.call_args.args[1], 32)
            self.assertEqual(
                mock_quant.call_args.kwargs,
                {"column_major_scales": True, "scale_ue8m0": False},
            )

        # Pre-quantized input must skip quantization and pass input_scale directly.
        with (
            patch.object(fp8_utils, "_use_fp8_block_gemv", return_value=False),
            patch.object(
                fp8_utils, "_can_use_h20_block32_hybrid_static", return_value=True
            ),
            patch.object(
                fp8_utils,
                "_h20_block32_hybrid_fp8_linear_op",
                side_effect=fp8_utils._run_h20_block32_hybrid_fp8_linear,
            ),
            patch.object(
                fp8_utils, "is_batch_invariant_or_deterministic", return_value=False
            ),
            patch.object(
                fp8_utils,
                "prefers_fp8_block32_sm90_over_deepgemm",
                return_value=True,
            ),
            patch.object(
                fp8_utils,
                "sglang_per_token_group_quant_fp8",
                side_effect=AssertionError("quant called for pre-quantized input"),
            ),
            patch.object(
                fp8_utils, "fp8_block32_sm90_gemm", side_effect=_fake_gemm
            ) as mock_gemm,
        ):
            res = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                q_stub,
                w_32,
                [32, 32],
                w_s_32,
                input_scale=s_stub,
                bias=bias,
                enable_h20_block32_hybrid=True,
            )
            torch.testing.assert_close(
                res, torch.full((4, 64), 5.0, dtype=torch.bfloat16)
            )
            mock_gemm.assert_called_once()

        # When M heuristic declines (e.g. large M) inside the custom op, falls back to DeepGEMM.
        def _fake_dg(A, B, As, Bs, block_size, output_dtype, output=None):
            output.fill_(7.0)
            return output

        with (
            patch.object(fp8_utils, "_use_fp8_block_gemv", return_value=False),
            patch.object(
                fp8_utils, "_can_use_h20_block32_hybrid_static", return_value=True
            ),
            patch.object(
                fp8_utils,
                "_h20_block32_hybrid_fp8_linear_op",
                side_effect=fp8_utils._run_h20_block32_hybrid_fp8_linear,
            ),
            patch.object(
                fp8_utils, "is_batch_invariant_or_deterministic", return_value=False
            ),
            patch.object(
                fp8_utils,
                "prefers_fp8_block32_sm90_over_deepgemm",
                return_value=False,
            ),
            patch.object(fp8_utils, "_deepgemm_block_fp8_supported", return_value=True),
            patch.object(
                fp8_utils, "_ue8m0_deepgemm_skips_block32", return_value=False
            ),
            patch.object(
                fp8_utils,
                "fp8_block32_sm90_gemm",
                side_effect=AssertionError("hybrid ran when M heuristic declined"),
            ),
            patch.object(
                fp8_utils, "w8a8_block_fp8_matmul_deepgemm", side_effect=_fake_dg
            ) as mock_dg,
        ):
            res = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                q_stub,
                w_32,
                [32, 32],
                w_s_32,
                input_scale=s_stub,
                enable_h20_block32_hybrid=True,
            )
            torch.testing.assert_close(
                res, torch.full((4, 64), 7.0, dtype=torch.bfloat16), rtol=0, atol=0
            )
            mock_dg.assert_called_once()


if __name__ == "__main__":
    unittest.main()
