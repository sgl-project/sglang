"""Unit tests for chunked host memory registration in Engram _HostTable. CPU only."""

import unittest
from unittest.mock import patch

import sglang.srt.layers.engram as engram_mod
from sglang.srt.layers.engram import (
    _HOST_REGISTER_CHUNK_BYTES,
    _register_host_memory,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeCudart:
    def __init__(self, fail_on_call: int | None = None, err_code: int = 2):
        self.register_calls: list[tuple[int, int, int]] = []
        self.unregister_calls: list[int] = []
        self._fail_on_call = fail_on_call
        self._err_code = err_code

    def cudaHostRegister(self, ptr: int, size: int, flags: int) -> int:
        self.register_calls.append((ptr, size, flags))
        if (
            self._fail_on_call is not None
            and len(self.register_calls) == self._fail_on_call
        ):
            return self._err_code
        return 0

    def cudaHostUnregister(self, ptr: int) -> int:
        self.unregister_calls.append(ptr)
        return 0


class TestEngramHostRegister(CustomTestCase):
    def test_default_chunk_size_is_64_mib(self):
        self.assertEqual(_HOST_REGISTER_CHUNK_BYTES, 64 << 20)

    def test_cuda_registers_large_region_in_fixed_chunks_with_tail(self):
        fake = _FakeCudart()
        base = 0x10000000
        chunk = 64
        nbytes = 150
        with (
            patch.object(engram_mod, "_is_hip", False),
            patch.object(engram_mod.torch.cuda, "cudart", return_value=fake),
        ):
            device_ptr = _register_host_memory(base, nbytes, chunk_bytes=chunk)

        self.assertEqual(device_ptr, base)
        self.assertEqual(
            fake.register_calls,
            [
                (base, 64, 0),
                (base + 64, 64, 0),
                (base + 128, 22, 0),
            ],
        )
        self.assertEqual(fake.unregister_calls, [])

    def test_cuda_small_region_registers_in_single_call(self):
        fake = _FakeCudart()
        base = 0x20000000
        with (
            patch.object(engram_mod, "_is_hip", False),
            patch.object(engram_mod.torch.cuda, "cudart", return_value=fake),
        ):
            device_ptr = _register_host_memory(base, 64, chunk_bytes=64)

        self.assertEqual(device_ptr, base)
        self.assertEqual(fake.register_calls, [(base, 64, 0)])
        self.assertEqual(fake.unregister_calls, [])

    def test_cuda_chunk_failure_unregisters_previous_chunks_in_reverse(self):
        fake = _FakeCudart(fail_on_call=3, err_code=2)
        base = 0x30000000
        with (
            patch.object(engram_mod, "_is_hip", False),
            patch.object(engram_mod.torch.cuda, "cudart", return_value=fake),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"cudaHostRegister\(22 bytes at offset 128/150\) failed: 2",
            ):
                _register_host_memory(base, 150, chunk_bytes=64)

        self.assertEqual(
            fake.register_calls,
            [
                (base, 64, 0),
                (base + 64, 64, 0),
                (base + 128, 22, 0),
            ],
        )
        self.assertEqual(fake.unregister_calls, [base + 64, base])

    def test_hip_keeps_single_registration_for_contiguous_device_ptr(self):
        fake = _FakeCudart()
        base = 0x40000000
        mapped_device_ptr = 0x90000000
        with (
            patch.object(engram_mod, "_is_hip", True),
            patch.object(engram_mod.torch.cuda, "cudart", return_value=fake),
            patch.object(
                engram_mod, "_registered_device_ptr", return_value=mapped_device_ptr
            ) as mock_dev_ptr,
        ):
            device_ptr = _register_host_memory(base, 150, chunk_bytes=64)

        self.assertEqual(device_ptr, mapped_device_ptr)
        self.assertEqual(fake.register_calls, [(base, 150, 0)])
        mock_dev_ptr.assert_called_once_with(base)


if __name__ == "__main__":
    unittest.main()
