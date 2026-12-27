import pytest

from sglang.srt.fault_tolerance import utils
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize("strategy", [None, "pause", "continue"])
def test_ft_recovery_update(strategy):
    topology = dict(tp_size=4, attn_dp_size=2, enable_fault_tolerance=bool(strategy))
    with get_context().override_server_args(
        **topology, fault_tolerance_on_error_strategy=strategy or "continue"
    ):
        assert utils.get_ft_strategy() == strategy
        update = utils.make_ft_recovery_update([2, 3])
        expected = [1] if strategy == "continue" else None
        assert (update.dp_ranks if update else None) == expected
