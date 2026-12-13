"""Injected into a serving command's processes through PYTHONPATH.

Chains to any sitecustomize that was already on the path, then patches the
prefill graph runner with ``sglang.test.kv_canary.read_fence_probe`` the moment
it is imported; every other import is untouched.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_RUNNER_MODULE = "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"


def _chain_previous_sitecustomize() -> None:
    path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is None or spec.origin == __file__:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


class _PostImportHook(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._active = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _RUNNER_MODULE or self._active:
            return None
        self._active = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self._active = False
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchingLoader(spec.loader)
        return spec


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        from sglang.test.kv_canary import read_fence_probe

        read_fence_probe.patch(module)


_chain_previous_sitecustomize()
sys.meta_path.insert(0, _PostImportHook())
