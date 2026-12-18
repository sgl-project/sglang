"""Deprecated name of sglang.benchmark.server_traffic; this module will be removed in the next release."""

import runpy
import sys
import warnings

warnings.warn(
    "sglang.benchmark.serving is renamed to sglang.benchmark.server_traffic; "
    "the old name will be removed in the next release.",
    FutureWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    runpy.run_module(
        "sglang.benchmark.server_traffic", run_name="__main__", alter_sys=True
    )
else:
    from sglang.benchmark import server_traffic

    sys.modules[__name__] = server_traffic
