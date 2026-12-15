# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt import platforms
from sglang.srt.model_executor.runner import base_cuda_graph_runner as runner
from sglang.srt.platforms.interface import PlatformEnum, SRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class ExternalPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT

    def uses_unaligned_decode_graph_buckets(self, server_args):
        return server_args.platform_runner


@pytest.mark.parametrize("platform_runner", [True, False])
def test_graph_bucket_alignment_depends_on_the_platform_runner(
    monkeypatch, platform_runner
):
    monkeypatch.setattr(platforms, "_current_platform", ExternalPlatform())
    graph = SimpleNamespace(
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[2, 1, 2, 8])),
        torch_compile_max_bs=8,
    )
    monkeypatch.setattr(
        runner,
        "get_exec",
        lambda: SimpleNamespace(
            graph=graph, overlap=SimpleNamespace(enable_two_batch_overlap=False)
        ),
    )
    monkeypatch.setattr(
        runner,
        "get_flags",
        lambda: SimpleNamespace(capture=SimpleNamespace(enable_torch_compile=True)),
    )
    monkeypatch.setattr(runner.DllmConfig, "from_server_args", lambda _: None)
    monkeypatch.setattr(runner, "can_defer_cp_decode_attn_tp", lambda: False)
    monkeypatch.setattr(runner, "get_cuda_graph_batch_size_alignment", lambda **_: 4)
    model_runner = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(size=3),
        server_args=SimpleNamespace(platform_runner=platform_runner),
    )
    expected = ([1, 2], []) if platform_runner else ([4], [4])
    assert runner.get_batch_sizes_to_capture(model_runner) == expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
