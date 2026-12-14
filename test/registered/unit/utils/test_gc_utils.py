from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

import gc
import unittest
import weakref

from sglang.srt.utils.gc_utils import _describe, refreeze_gc


class _Target:
    pass


class TestGcUtils(unittest.TestCase):
    def test_describe_dead_weakref_proxy(self):
        target = _Target()
        proxy = weakref.proxy(target)
        del target
        gc.collect()
        # isinstance(proxy, types.FunctionType) raises ReferenceError on a dead proxy.
        self.assertEqual(_describe(proxy), type(proxy).__qualname__)

    def test_describe_function_and_object(self):
        def _sample():
            return None

        self.assertTrue(_describe(_sample).startswith("function "))
        self.assertEqual(_describe(_Target()), "_Target")

    def test_refreeze_gc_handles_dead_weakref_proxy_in_cycle(self):
        saved_enabled = gc.isenabled()
        saved_threshold = gc.get_threshold()
        try:
            a = []
            b = [a]
            a.append(b)
            target = _Target()
            dead_proxy = weakref.proxy(target)
            proxy_type = type(dead_proxy).__qualname__
            a.append(dead_proxy)
            # Freeze the cyclic container while reachable, then drop all external
            # references and the proxy's referent so refreeze_gc() encounters a
            # dead weakref.proxy inside gc.garbage.
            gc.freeze()
            del target, dead_proxy, a, b

            counts = refreeze_gc("test")
            self.assertGreaterEqual(counts[proxy_type], 1)
            self.assertEqual(len(gc.garbage), 0)
        finally:
            gc.unfreeze()
            gc.set_threshold(*saved_threshold)
            if saved_enabled:
                gc.enable()
            else:
                gc.disable()


if __name__ == "__main__":
    unittest.main()
