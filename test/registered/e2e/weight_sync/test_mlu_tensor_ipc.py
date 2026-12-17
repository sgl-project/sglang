"""A fresh producer shares MLU storage with a receiver exposing only that card."""

import os
import subprocess
import sys
import unittest

import torch

from sglang.srt.utils.serialization import MultiprocessingSerializer
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-2-mlu")


def _run_in_subprocess(function, visible_devices, payload=None, timeout=90):
    script = "import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]]()"
    subprocess.run(
        [sys.executable, "-c", script, __file__, function],
        input=payload,
        env=dict(os.environ, CN_VISIBLE_DEVICES=visible_devices),
        check=True,
        timeout=timeout,
    )


def _consume():
    tensor = MultiprocessingSerializer.deserialize(sys.stdin.buffer.read())
    assert tensor.device == torch.device("mlu:0")
    torch.testing.assert_close(tensor.cpu(), torch.tensor([1.0, 2.0]))
    tensor.add_(1)
    torch.mlu.synchronize(0)


def _produce():
    tensor = torch.tensor([1.0, 2.0], device="mlu:1")
    torch.mlu.synchronize(1)

    # Keep the exporting tensor alive until the consumer exits.
    _run_in_subprocess("_consume", "1", MultiprocessingSerializer.serialize(tensor))

    # The consumer's in-place update must be visible in the original tensor.
    torch.testing.assert_close(tensor.cpu(), torch.tensor([2.0, 3.0]))


class TestMLUTensorIPC(CustomTestCase):
    def test_tensor_ipc(self):
        # Start fresh so another test's reducer registration cannot mask a bug.
        _run_in_subprocess("_produce", "0,1", timeout=120)


if __name__ == "__main__":
    unittest.main()
