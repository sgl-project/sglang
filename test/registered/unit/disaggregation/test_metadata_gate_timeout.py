# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.disaggregation import utils
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


@pytest.mark.parametrize(
    "enabled,metadata_arrives", [(False, False), (True, True), (True, False)]
)
def test_metadata_timeout_follows_transfer_success(
    monkeypatch, enabled, metadata_arrives
):
    monkeypatch.setenv(
        "SGLANG_DISAGGREGATION_METADATA_TIMEOUT", "3" if enabled else "0"
    )
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(utils.time, "monotonic", clock)
    mgr = Mock()
    request = DecodeRequest(
        req=SimpleNamespace(bootstrap_room=42, bootstrap_host="prefill"),
        kv_receiver=SimpleNamespace(kv_mgr=mgr),
        metadata_buffer_index=0,
    )
    buffers = SimpleNamespace(bootstrap_room=torch.zeros((1, 1), dtype=torch.int64))

    waiting = [KVPoll.Transferring]
    utils._apply_metadata_gate(waiting, [request], buffers)
    assert request.metadata_wait_started_at is None

    first_success = [KVPoll.Success]
    utils._apply_metadata_gate(first_success, [request], buffers)
    assert first_success == [KVPoll.Transferring]
    mgr.record_failure.assert_not_called()

    if metadata_arrives:
        buffers.bootstrap_room[0, 0] = 42
    clock.return_value = 13.0
    later_success = [KVPoll.Success]
    utils._apply_metadata_gate(later_success, [request], buffers)

    if enabled and not metadata_arrives:
        assert later_success == [KVPoll.Failed]
        mgr.update_status.assert_called_once_with(42, KVPoll.Failed)
        assert "metadata is missing" in mgr.record_failure.call_args.args[1]
    else:
        assert later_success == [
            KVPoll.Success if metadata_arrives else KVPoll.Transferring
        ]
        mgr.record_failure.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
