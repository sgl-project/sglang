# SPDX-License-Identifier: Apache-2.0
"""CPU coverage that needs the diffusion extras and the unit test fixtures."""

from sglang.multimodal_gen.test.unit.conftest import (  # noqa: F401
    default_global_server_args,
    single_process_model_parallel,
)
from sglang.multimodal_gen.test.unit.sana_wm.conftest import (  # noqa: F401
    single_threaded_cpu,
)
