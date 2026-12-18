import gc
import unittest
import weakref

from sglang.srt.utils.gc_utils import _describe, refreeze_gc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _Node:
    def __init__(self, parent=None):
        self.parent, self.children = parent, []
        if parent is not None:
            parent.children.append(self)


class TestRefreezeGC(CustomTestCase):
    def test_finds_and_frees_frozen_cyclic_garbage(self):
        root = _Node()
        for _ in range(10):
            _Node(root)
        try:
            gc.collect()
            gc.freeze()
            del root
            gc.collect()
            garbage = refreeze_gc("test")
            gc.unfreeze()
            self.assertEqual(garbage["_Node"], 11)
            self.assertFalse(any(type(o) is _Node for o in gc.get_objects()))
        finally:
            gc.unfreeze()

    def test_dead_weakref_proxy_in_frozen_cycle_does_not_raise(self):
        # A dead weakref.proxy inside a frozen reference cycle ends up in
        # gc.garbage under DEBUG_SAVEALL; _describe must not call isinstance()
        # (which dereferences __class__ and raises ReferenceError).
        class _Target:
            pass

        class _CallableTarget:
            def __call__(self):
                return None

        target = _Target()
        callable_target = _CallableTarget()
        proxy = weakref.proxy(target)
        callable_proxy = weakref.proxy(callable_target)

        a = _Node()
        b = _Node(a)
        a.children.append(proxy)
        b.children.append(callable_proxy)
        try:
            gc.collect()
            gc.freeze()
            # Drop referents so both proxies become dead before refreeze_gc.
            del target, callable_target
            del a, b, proxy, callable_proxy
            gc.collect()

            garbage = refreeze_gc("test-dead-proxy")
            gc.unfreeze()
            self.assertEqual(garbage["_Node"], 2)
            self.assertEqual(gc.garbage, [])
        finally:
            gc.unfreeze()

    def test_describe_handles_dead_weakref_proxy_directly(self):
        class _Target:
            pass

        t = _Target()
        p = weakref.proxy(t)
        del t
        self.assertEqual(_describe(p), type(p).__qualname__)


if __name__ == "__main__":
    unittest.main()
