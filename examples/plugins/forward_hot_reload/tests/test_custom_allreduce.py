"""How a hot recapture captures custom all-reduce, against stand-in communicators.

Needs no GPU and no SGLang: the process groups are a stubbed parallel_state.
"""

import os
import sys
import types
import unittest
from unittest.mock import patch

from sglang_forward_hot_reload import custom_allreduce as car


class Comm:
    def __init__(self, disabled=False):
        self.disabled = disabled
        self.enable_register_for_capturing = True


def groups(*comms):
    parallel_state = types.ModuleType("sglang.srt.distributed.parallel_state")
    parallel_state._groups = {
        f"group-{i}": (lambda group=types.SimpleNamespace(ca_comm=comm): group)
        for i, comm in enumerate(comms)
    }
    return {parallel_state.__name__: parallel_state}


class TestCustomAllreduceCapture(unittest.TestCase):
    def capture(self, comms, registered="0", fail=False):
        """Register flags of ``comms`` seen inside copy_in()."""
        seen = []
        with (
            patch.dict(sys.modules, groups(*comms)),
            patch.dict(os.environ, {car.REGISTERED_OPT_IN: registered}),
        ):
            try:
                with car.copy_in():
                    seen = [
                        getattr(c, "enable_register_for_capturing", None) for c in comms
                    ]
                    if fail:
                        raise RuntimeError("capture failed")
            except RuntimeError:
                pass
            mode = car.capture_mode()
        return seen, mode

    def test_copy_in_while_capturing_and_registered_again_after(self):
        tp, off = Comm(), Comm(disabled=True)
        # Groups can share a communicator, and a disabled one is left alone.
        seen, mode = self.capture([tp, tp, off])
        self.assertEqual(seen, [False, False, True])
        self.assertEqual(mode, "copy_in")
        self.assertTrue(tp.enable_register_for_capturing)

    def test_registered_again_after_a_failed_capture(self):
        tp = Comm()
        seen, _ = self.capture([tp], fail=True)
        self.assertEqual(seen, [False])
        self.assertTrue(tp.enable_register_for_capturing)

    def test_registered_capture_on_request(self):
        tp = Comm()
        seen, mode = self.capture([tp], registered="1")
        self.assertEqual(seen, [True])
        self.assertEqual(mode, "registered")

    def test_mode_without_custom_allreduce_or_its_switch(self):
        self.assertEqual(self.capture([])[1], None)
        self.assertEqual(self.capture([Comm(disabled=True)])[1], None)
        other = types.SimpleNamespace(disabled=False)
        seen, mode = self.capture([Comm(), other])
        self.assertEqual(mode, "registered")
        self.assertFalse(hasattr(other, "enable_register_for_capturing"))

    def test_no_sglang(self):
        with patch.dict(sys.modules, {"sglang.srt.distributed.parallel_state": None}):
            self.assertEqual(car.capture_mode(), None)
            with car.copy_in():
                pass


if __name__ == "__main__":
    unittest.main()
