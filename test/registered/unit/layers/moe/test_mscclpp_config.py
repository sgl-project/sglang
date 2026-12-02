from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups import moe_hook
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.moe_hook import handle_a2a_moe, validate_mscclpp_model
from sglang.srt.arg_groups.overrides import _a2a_fusion_adjustments
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def test_mscclpp_ep_spanning_accepts_matching_sizes(monkeypatch) -> None:
    monkeypatch.setattr(
        moe_utils,
        "get_parallel",
        lambda: SimpleNamespace(moe_ep_size=4, tp_size=4),
    )

    moe_utils._validate_mscclpp_ep_spanning(MoeA2ABackend.MSCCLPP)


def test_mscclpp_ep_spanning_rejects_mismatched_sizes(monkeypatch) -> None:
    monkeypatch.setattr(
        moe_utils,
        "get_parallel",
        lambda: SimpleNamespace(moe_ep_size=2, tp_size=4),
    )

    with pytest.raises(
        ValueError,
        match=r"requires --ep-size to equal --tp-size.*--ep-size 2.*--tp-size 4",
    ):
        moe_utils._validate_mscclpp_ep_spanning(MoeA2ABackend.MSCCLPP)


def test_non_mscclpp_backend_does_not_require_ep_spanning(monkeypatch) -> None:
    def unexpected_parallel_access():
        raise AssertionError("non-MSCCL++ validation should not read topology")

    monkeypatch.setattr(moe_utils, "get_parallel", unexpected_parallel_access)

    moe_utils._validate_mscclpp_ep_spanning(MoeA2ABackend.NONE)


@pytest.mark.parametrize(
    "overlap_flag",
    ["enable_two_batch_overlap", "enable_single_batch_overlap"],
)
def test_initialize_moe_config_rejects_mscclpp_batch_overlap(
    monkeypatch, overlap_flag
) -> None:
    overlap = SimpleNamespace(
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
    )
    setattr(overlap, overlap_flag, True)
    monkeypatch.setattr(
        moe_utils,
        "get_exec",
        lambda: SimpleNamespace(
            moe=SimpleNamespace(
                moe_a2a_backend="mscclpp",
                moe_runner_backend="triton",
                deepep_mode="auto",
                mscclpp_mode="latency",
                mscclpp_ep_layout="expert_major",
            ),
            overlap=overlap,
        ),
    )
    monkeypatch.setattr(
        moe_utils,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_moe_runner_backend=None,
            speculative_moe_a2a_backend=None,
        ),
    )
    monkeypatch.setattr(
        moe_utils,
        "get_flags",
        lambda: SimpleNamespace(moe=SimpleNamespace()),
    )
    monkeypatch.setattr(
        moe_utils,
        "get_parallel",
        lambda: SimpleNamespace(moe_ep_size=1, tp_size=1),
    )

    with pytest.raises(
        ValueError,
        match=r"--enable-two-batch-overlap.*--enable-single-batch-overlap",
    ):
        moe_utils.initialize_moe_config()


@pytest.mark.parametrize(
    "overlap_flag",
    ["enable_two_batch_overlap", "enable_single_batch_overlap"],
)
def test_handle_a2a_moe_rejects_mscclpp_batch_overlap(overlap_flag) -> None:
    server_args = ServerArgs(
        model_path="dummy",
        moe_a2a_backend="mscclpp",
        **{overlap_flag: True},
    )

    with pytest.raises(
        ValueError,
        match=r"--enable-two-batch-overlap.*--enable-single-batch-overlap",
    ):
        handle_a2a_moe(server_args)


def _patch_architectures(monkeypatch, architectures) -> None:
    monkeypatch.setattr(
        moe_hook,
        "model_config_of",
        lambda server_args: SimpleNamespace(
            hf_config=SimpleNamespace(architectures=architectures)
        ),
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen3MoeForCausalLM",
        "Qwen2MoeForCausalLM",
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
    ],
)
def test_validate_mscclpp_model_accepts_validated_architectures(
    monkeypatch, architecture
) -> None:
    _patch_architectures(monkeypatch, [architecture])

    validate_mscclpp_model(server_args=None)


@pytest.mark.parametrize(
    "architectures",
    [["Glm4MoeForCausalLM"], ["MixtralForCausalLM"], []],
)
def test_validate_mscclpp_model_rejects_unvalidated_architectures(
    monkeypatch, architectures
) -> None:
    _patch_architectures(monkeypatch, architectures)

    with pytest.raises(ValueError, match=r"MSCCL\+\+ MoE A2A is not validated"):
        validate_mscclpp_model(server_args=None)


def test_handle_a2a_moe_rejects_unvalidated_mscclpp_model(monkeypatch) -> None:
    _patch_architectures(monkeypatch, ["Glm4MoeForCausalLM"])
    server_args = ServerArgs(model_path="dummy", moe_a2a_backend="mscclpp")

    with pytest.raises(
        ValueError,
        match=r"MSCCL\+\+ MoE A2A is not validated.*Glm4MoeForCausalLM",
    ):
        handle_a2a_moe(server_args)


def test_mscclpp_fusion_adjustments_disable_shared_experts_fusion() -> None:
    view = SimpleNamespace(
        moe_a2a_backend="mscclpp",
        enable_waterfill=False,
        disable_shared_experts_fusion=False,
    )

    assert _a2a_fusion_adjustments(view) == {"disable_shared_experts_fusion": True}


def test_handle_a2a_moe_disables_mscclpp_shared_experts_fusion(monkeypatch) -> None:
    _patch_architectures(monkeypatch, ["DeepseekV3ForCausalLM"])
    server_args = ServerArgs(model_path="dummy", moe_a2a_backend="mscclpp")

    handle_a2a_moe(server_args)

    assert resolved_view(server_args).disable_shared_experts_fusion is True


def test_handle_a2a_moe_rejects_mscclpp_enforced_shared_experts_fusion() -> None:
    server_args = ServerArgs(
        model_path="dummy",
        moe_a2a_backend="mscclpp",
        enforce_shared_experts_fusion=True,
    )

    with pytest.raises(ValueError, match=r"--enforce-shared-experts-fusion"):
        handle_a2a_moe(server_args)
