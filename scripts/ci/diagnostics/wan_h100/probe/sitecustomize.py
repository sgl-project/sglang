"""Opt-in only; the launcher and warmups must not import the measurement worker."""

import os
import sys
from functools import wraps
from importlib.machinery import PathFinder

TARGET = "sglang.multimodal_gen.runtime.pipelines_core.stages.base"


def install(cls):
    original = cls.__call__
    if getattr(original, "_wan720_probe", False):
        return

    @wraps(original)
    def measured(stage, batch, server_args):
        if batch.is_warmup:
            return original(stage, batch, server_args)
        from wan_probe import measure

        return measure(original, stage, batch, server_args)

    measured._wan720_probe = True
    cls.__call__ = measured


class Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            raise ImportError(TARGET)
        execute = spec.loader.exec_module

        def load(module):
            execute(module)
            install(module.PipelineStage)

        spec.loader.exec_module = load
        return spec


if "WAN_ARM" in os.environ or "WAN_ROOT" in os.environ:
    if TARGET in sys.modules:
        install(sys.modules[TARGET].PipelineStage)
    else:
        sys.meta_path.insert(0, Finder())
