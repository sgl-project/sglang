import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.kernels.ops.attention.dsv4 import topk as dsv4_topk
from sglang.srt.layers.attention.dsa import dsa_topk_backend
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _runner(*, device="cuda", is_draft_worker=False):
    return SimpleNamespace(
        device=device,
        is_draft_worker=is_draft_worker,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
    )


def test_prewarm_selects_runtime_variants_and_reuses_builders():
    exec_cfg = SimpleNamespace(kernel=SimpleNamespace(dsa_topk_backend="sgl-kernel"))
    spec_cfg = SimpleNamespace(speculative_dsa_topk_backend="flashinfer")
    parallel_cfg = SimpleNamespace(attn_dcp_size=1)
    with (
        patch.object(dsa_topk_backend, "is_cuda", return_value=True),
        patch.object(dsa_topk_backend, "is_deepseek_dsa", return_value=True),
        patch.object(dsa_topk_backend, "get_exec", return_value=exec_cfg),
        patch.object(dsa_topk_backend, "get_spec", return_value=spec_cfg),
        patch.object(dsa_topk_backend, "get_parallel", return_value=parallel_cfg),
        patch.object(
            dsa_topk_backend.envs.SGLANG_OPT_USE_TOPK_V2, "get", return_value=True
        ),
        patch.object(dsa_topk_backend.warmup, "submit") as submit,
    ):
        DSATopKBackend.prewarm(_runner(is_draft_worker=False))
        DSATopKBackend.prewarm(_runner(is_draft_worker=True))
        assert submit.call_count == 1
        default_builder = submit.call_args_list[0].args[0]
        assert default_builder is dsv4_topk.topk_v2_warmup_builder()
        assert default_builder.func is dsv4_topk._jit_topk_v2_module
        assert default_builder.args == (False, False, False)

        parallel_cfg.attn_dcp_size = 4
        spec_cfg.speculative_dsa_topk_backend = "sgl-kernel"
        DSATopKBackend.prewarm(_runner(is_draft_worker=True))
        assert submit.call_count == 3
        second_default = submit.call_args_list[1].args[0]
        det_builder = submit.call_args_list[2].args[0]
        assert second_default is default_builder
        assert det_builder is dsv4_topk.topk_v2_warmup_builder(deterministic=True)
        assert det_builder.func is dsv4_topk._jit_topk_v2_module
        assert det_builder.args == (True, False, False)


@pytest.mark.parametrize(
    "is_cuda_val,device,is_dsa,backend_name,use_v2",
    [
        (False, "cuda", True, "sgl-kernel", True),
        (True, "cpu", True, "sgl-kernel", True),
        (True, "cuda", False, "sgl-kernel", True),
        (True, "cuda", True, "flashinfer", True),
        (True, "cuda", True, "torch", True),
        (True, "cuda", True, "sgl-kernel", False),
    ],
)
def test_prewarm_short_circuits_when_disabled_or_non_cuda(
    is_cuda_val, device, is_dsa, backend_name, use_v2
):
    exec_cfg = SimpleNamespace(kernel=SimpleNamespace(dsa_topk_backend=backend_name))
    parallel_cfg = SimpleNamespace(attn_dcp_size=4)
    with (
        patch.object(dsa_topk_backend, "is_cuda", return_value=is_cuda_val),
        patch.object(dsa_topk_backend, "is_deepseek_dsa", return_value=is_dsa),
        patch.object(dsa_topk_backend, "get_exec", return_value=exec_cfg),
        patch.object(dsa_topk_backend, "get_parallel", return_value=parallel_cfg),
        patch.object(
            dsa_topk_backend.envs.SGLANG_OPT_USE_TOPK_V2, "get", return_value=use_v2
        ),
        patch.object(dsa_topk_backend.warmup, "submit") as submit,
    ):
        DSATopKBackend.prewarm(_runner(device=device))
        submit.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
