"""After `import tilelang`, TileLang's HIP stub must return the same device properties
as the HIP runtime, and an AITER kernel loaded after it must still launch. Each check
runs in a fresh process so tilelang is imported before anything else."""

import importlib.util
import subprocess
import sys
import unittest

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

# Offsets are ROCm's hipDeviceProp_tR0600 ABI (offsetof in ROCm 7 headers).
_STUB_PROPS_CHECK = """
import ctypes
import struct
import sys

import torch
import tilelang

stub = next(
    (
        line.rstrip().split(maxsplit=5)[5]
        for line in open("/proc/self/maps")
        if line.rstrip().endswith("/libstub_hip.so")
    ),
    None,
)
if stub is None:
    sys.exit("tilelang loaded no libstub_hip.so")
buf = ctypes.create_string_buffer(4096)
status = ctypes.CDLL(stub).hipGetDevicePropertiesR0600(buf, 0)
if status != 0:
    sys.exit(f"hipGetDevicePropertiesR0600 returned {status}")
seen = {
    "name": buf.raw[:256].split(b"\\0")[0].decode(),
    "total_memory": struct.unpack_from("<Q", buf.raw, 288)[0],
    "warp_size": struct.unpack_from("<i", buf.raw, 308)[0],
    "multi_processor_count": struct.unpack_from("<i", buf.raw, 388)[0],
}
props = torch.cuda.get_device_properties(0)
expected = {key: getattr(props, key) for key in seen}
if seen != expected:
    sys.exit(f"stub {seen} != runtime {expected}")
"""

_AITER_AFTER_TILELANG = """
import torch
import tilelang
from aiter import biased_grouped_topk

logits = torch.randn(34, 288, dtype=torch.float32, device="cuda")
bias = torch.randn(288, dtype=torch.float32, device="cuda")
weights = torch.empty(34, 8, dtype=torch.float32, device="cuda")
ids = torch.empty(34, 8, dtype=torch.int32, device="cuda")
biased_grouped_topk(logits, bias, weights, ids, 1, 1, True, 2.5)
torch.zeros(1, device="cuda").add_(1)
torch.cuda.synchronize()
"""


@unittest.skipUnless(is_hip(), "ROCm only")
@unittest.skipUnless(importlib.util.find_spec("tilelang"), "tilelang not installed")
class TestTileLangHipDeviceProps(CustomTestCase):
    def _run(self, code):
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_stub_device_props_match_runtime(self):
        self._run(_STUB_PROPS_CHECK)

    @unittest.skipUnless(importlib.util.find_spec("aiter"), "aiter not installed")
    def test_aiter_launch_after_import_tilelang(self):
        self._run(_AITER_AFTER_TILELANG)


if __name__ == "__main__":
    unittest.main()
