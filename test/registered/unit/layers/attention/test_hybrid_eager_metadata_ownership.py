# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


@pytest.mark.parametrize(
    "model_owns_metadata,draft_extend,prepare_linear",
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_hybrid_eager_metadata_respects_ownership(
    model_owns_metadata, draft_extend, prepare_linear
):
    full = SimpleNamespace(
        model_owns_eager_linear_attention_metadata=model_owns_metadata,
        init_forward_metadata=Mock(),
    )
    linear = SimpleNamespace(init_forward_metadata=Mock())
    hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
    hybrid.full_attn_backend = full
    hybrid.attn_backend_list = [full, linear]
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: draft_extend)
    )

    hybrid.init_forward_metadata(batch)

    full.init_forward_metadata.assert_called_once_with(batch)
    if prepare_linear:
        linear.init_forward_metadata.assert_called_once_with(batch)
    else:
        linear.init_forward_metadata.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
