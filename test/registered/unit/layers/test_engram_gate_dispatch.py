import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.layers import engram
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _tensor_metadata(shape, dtype, *, device_index=0, contiguous=True):
    return SimpleNamespace(
        shape=torch.Size(shape),
        ndim=len(shape),
        dtype=dtype,
        device=SimpleNamespace(type="npu", index=device_index),
        is_contiguous=lambda: contiguous,
    )


class TestEngramGateDispatch(CustomTestCase):
    def test_cpu_fallback_keeps_image_rows(self):
        x = torch.zeros(2, 2, 3)
        kv = torch.zeros(2, 9)
        kv[:, -3:] = torch.tensor([2.0, 4.0, 6.0])
        weight = torch.ones(2, 3)

        with patch.object(engram, "fused_engram_gate") as fused:
            result = engram.engram_gate(
                x, kv, weight, weight, 1e-6, 0.0, torch.tensor([1, 9]), 9
            )

        fused.assert_not_called()
        torch.testing.assert_close(
            result, torch.tensor([[[1.0, 2.0, 3.0]] * 2, [[0.0, 0.0, 0.0]] * 2])
        )

    def test_supported_inputs_use_ascend_fused_gate(self):
        for width, ids_dtype in (
            (4096, None),
            (5120, torch.int32),
            (4096, torch.int64),
        ):
            with self.subTest(width=width, ids_dtype=ids_dtype):
                x = _tensor_metadata((256, 4, width), torch.bfloat16)
                kv = _tensor_metadata((256, 5 * width), torch.bfloat16)
                weight = _tensor_metadata((4, width), torch.float32)
                ids = None if ids_dtype is None else _tensor_metadata((256,), ids_dtype)
                image_id = None if ids is None else 9
                with (
                    patch.object(npu_utils, "is_npu_arch35", return_value=True),
                    patch.object(engram, "fused_engram_gate") as fused,
                ):
                    result = engram.engram_gate(
                        x, kv, weight, weight, 1e-6, 1e-6, ids, image_id
                    )
                self.assertIs(result, fused.return_value)
                fused.assert_called_once_with(
                    x, kv, weight, weight, 1e-6, 1e-6, ids, image_id, ascend_950=True
                )

    def test_unsupported_npu_inputs_stay_on_fallback(self):
        x = _tensor_metadata((256, 4, 4096), torch.bfloat16)
        ids = _tensor_metadata((256,), torch.int32)
        with patch.object(npu_utils, "is_npu_arch35", return_value=False):
            self.assertFalse(engram._supports_ascend_950_gate(x, ids, 9))

        cases = {
            "short batch": (
                _tensor_metadata((255, 4, 4096), torch.bfloat16),
                None,
                None,
            ),
            "other width": (
                _tensor_metadata((256, 4, 2048), torch.bfloat16),
                None,
                None,
            ),
            "float32": (_tensor_metadata((256, 4, 4096), torch.float32), None, None),
            "missing image ID": (x, ids, None),
            "wrong ID shape": (x, _tensor_metadata((256, 1), torch.int32), 9),
            "other ID device": (
                x,
                _tensor_metadata((256,), torch.int32, device_index=1),
                9,
            ),
            "wrong ID dtype": (x, _tensor_metadata((256,), torch.float32), 9),
            "strided IDs": (
                x,
                _tensor_metadata((256,), torch.int32, contiguous=False),
                9,
            ),
        }
        with patch.object(npu_utils, "is_npu_arch35", return_value=True):
            for name, args in cases.items():
                with self.subTest(name=name):
                    self.assertFalse(engram._supports_ascend_950_gate(*args))


if __name__ == "__main__":
    unittest.main()
