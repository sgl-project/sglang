# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups import pd_disaggregation_hook
from sglang.srt.managers import disagg_service
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


def test_fake_prefill_is_admitted_without_starting_a_bootstrap_server(monkeypatch):
    args = ServerArgs(
        model_path="dummy",
        disaggregation_mode="prefill",
        disaggregation_transfer_backend="fake",
    )
    pd_disaggregation_hook.handle_pd_disaggregation(args)
    monkeypatch.setattr(
        disagg_service,
        "get_disagg",
        lambda: SimpleNamespace(
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="fake",
            enable_pd_role_switch=False,
        ),
    )
    assert disagg_service.start_disagg_service() is None
    assert disagg_service.start_disagg_service_for_rust_server() is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
