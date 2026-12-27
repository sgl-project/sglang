"""Deprecated name of sglang.benchmark.model_batch; this module will be removed in the next release."""

import runpy
import sys
import warnings

warnings.warn(
    "sglang.benchmark.one_batch is renamed to sglang.benchmark.model_batch; "
    "the old name will be removed in the next release.",
    FutureWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    runpy.run_module(
        "sglang.benchmark.model_batch", run_name="__main__", alter_sys=True
    )
else:
    from sglang.benchmark import model_batch

    sys.modules[__name__] = model_batch
