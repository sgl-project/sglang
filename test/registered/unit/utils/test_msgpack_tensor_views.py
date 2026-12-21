import unittest

import msgspec
import torch

from sglang.srt.utils.msgpack_utils import enc_hook, ext_hook
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestMsgpackTensorViews(CustomTestCase):
    def test_broadcast_lazy_views_stay_compact(self):
        value = torch.tensor([1 + 2j, 3 - 4j]).conj()[1]
        for scalar in (value, value.imag):
            tensor = scalar.expand(4096)
            encoded = msgspec.msgpack.encode(tensor, enc_hook=enc_hook)
            self.assertLess(len(encoded), 256)
            restored = msgspec.msgpack.decode(encoded, ext_hook=ext_hook)
            torch.testing.assert_close(restored, tensor, atol=0, rtol=0)

    def test_lazy_view_values_survive_transport(self):
        base = torch.tensor([1 + 2j, 3 - 4j])
        conjugated = base.conj()
        # imag of a conjugate scalar is a lazy negative real view.
        negative = conjugated[0].imag
        self.assertTrue(conjugated.is_conj())
        self.assertTrue(negative.is_neg())
        for tensor in (conjugated, negative, base, base.real):
            with self.subTest(dtype=tensor.dtype, shape=tensor.shape):
                encoded = msgspec.msgpack.encode(tensor, enc_hook=enc_hook)
                restored = msgspec.msgpack.decode(encoded, ext_hook=ext_hook)
                torch.testing.assert_close(restored, tensor, atol=0, rtol=0)
        self.assertTrue(conjugated.is_conj())
        self.assertTrue(negative.is_neg())


if __name__ == "__main__":
    unittest.main()
