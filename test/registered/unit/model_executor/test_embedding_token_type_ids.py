import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([None, [0, 1, 1]], [0, 0, 0, 1, 1]),
        ([[0, 1], None], [0, 1, 0, 0, 0]),
        ([[0, 1], [0, 0, 1]], [0, 1, 0, 0, 1]),
        ([None, None], None),
    ],
)
def test_embedding_token_type_ids(rows, expected):
    """Each packed input token keeps its segment ID regardless of batch order."""
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(
                token_type_ids=ids,
                token_indices_to_pool=None,
                return_pooled_hidden_states=False,
                decision_layout=None,
            )
            for ids in rows
        ],
        extend_lens=[2, 3],
        device="cpu",
        model_config=SimpleNamespace(is_matryoshka=False),
    )
    forward = SimpleNamespace(is_prefill_only=True, token_type_ids=None)
    with published_topology():
        ForwardBatch._maybe_init_non_generation_fields(forward, batch)
    if expected is None:
        assert forward.token_type_ids is None
    else:
        torch.testing.assert_close(forward.token_type_ids, torch.tensor(expected))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
