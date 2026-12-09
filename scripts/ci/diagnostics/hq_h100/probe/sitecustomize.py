"""Install only in opted-in workers; never import SGLang/torch in the launcher."""

import os
import sys
from importlib.machinery import PathFinder

TARGET = "sglang.multimodal_gen.runtime.pipelines_core.stages.base"


def install(cls):
    from functools import wraps
    from unittest.mock import patch

    original = cls.__call__
    if getattr(original, "_hq_probe", False):
        return

    @wraps(original)
    def measured(self, batch, server_args):
        if server_args.pipeline_class_name != "LTX2TwoStageHQPipeline":
            return original(self, batch, server_args)
        from hq_probe import cache_events, call_stage

        if type(self).__name__ == "TextEncodingStage":
            from sglang.multimodal_gen.runtime.cache import conditioning

            debug = conditioning.logger.debug

            def observe(msg, *args, **kwargs):
                if args[:2] == ("Gemma3ForConditionalGeneration", "forward"):
                    if msg == "Conditioning cache hit: %s.%s":
                        cache_events.append([bool(batch.is_warmup), "hit"])
                    elif msg == "Conditioning cache store: %s.%s, %d bytes":
                        cache_events.append([bool(batch.is_warmup), "store", args[2]])
                return debug(msg, *args, **kwargs)

            with patch.object(conditioning.logger, "debug", observe):
                if batch.is_warmup:
                    return original(self, batch, server_args)
                return observed(self, batch, server_args)
        if batch.is_warmup:
            return original(self, batch, server_args)
        return observed(self, batch, server_args)

    def observed(self, batch, server_args):
        from hq_probe import call_stage

        forward = self.forward
        # Stay inside the original verification, profiler and media-budget scopes.
        with patch.object(
            self,
            "forward",
            lambda batch, server_args: call_stage(self, batch, server_args, forward),
        ):
            return original(self, batch, server_args)

    measured._hq_probe = True
    cls.__call__ = measured


class Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        execute = spec.loader.exec_module

        def loaded(module):
            execute(module)
            install(module.PipelineStage)

        spec.loader.exec_module = loaded
        return spec


if os.getenv("HQ_TRACE_MODE") or os.getenv("HQ_TRACE_DIR"):
    if TARGET in sys.modules:
        install(sys.modules[TARGET].PipelineStage)
    else:
        sys.meta_path.insert(0, Finder())
