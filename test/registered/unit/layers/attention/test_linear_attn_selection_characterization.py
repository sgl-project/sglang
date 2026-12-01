"""The fact-based linear-attention kernel choice equals the runner-based one.

``select_linear_attn_backends`` decides from launch, model and platform facts
alone. This pins it, case by case, to the functions the attention-backend
wrapper used before: the GDN and KDA prefill defaults, which read a runner, and
``resolve_linear_attn_backends``, which read the published flags.
"""

import itertools
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear import gdn_backend, kda_backend
from sglang.srt.layers.attention.linear.selection import (
    LinearAttnFamily,
    LinearAttnLaunch,
    LinearAttnModelFacts,
    LinearAttnPlatformFacts,
    select_linear_attn_backends,
)
from sglang.srt.layers.attention.linear.utils import resolve_linear_attn_backends
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.runtime_context import get_context, get_exec, get_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_LAUNCH_AXES = dict(
    backend=("triton", "flashinfer"),
    prefill_backend=(None, "triton", "flashinfer"),
    decode_backend=(None, "flashinfer"),
    verify_backend=(None, "triton"),
    deterministic_inference=(False, True),
    chunked_prefill_size=(None, 8192, 32768, 40000),
    dynamic_chunking=(False, True),
    two_batch_overlap=(False, True),
    full_prefill_cuda_graph=(False, True),
)

_MODELS = (
    LinearAttnModelFacts(
        family=LinearAttnFamily.GDN,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        state_dtype=torch.bfloat16,
    ),
    LinearAttnModelFacts(
        family=LinearAttnFamily.GDN,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        state_dtype=torch.float32,
    ),
    LinearAttnModelFacts(
        family=LinearAttnFamily.GDN,
        linear_key_head_dim=64,
        linear_value_head_dim=128,
        state_dtype=torch.bfloat16,
    ),
    LinearAttnModelFacts(family=LinearAttnFamily.KDA, kda_gate_lower_bound=-5.0),
    LinearAttnModelFacts(family=LinearAttnFamily.KDA, kda_gate_lower_bound=None),
    LinearAttnModelFacts(family=LinearAttnFamily.OTHER),
)

# (is_cuda, is_npu, capability, cuda version, FlashInfer GDN prefill available)
_PLATFORMS = (
    (True, False, (10, 0), "13.0", True),
    (True, False, (10, 0), "13.0", False),
    (True, False, (10, 0), "12.9", True),
    (True, False, (10, 3), "13.0", True),
    (True, False, (9, 0), "12.9", True),
    (True, False, (8, 0), "12.9", True),
    (False, False, None, None, True),
    (False, True, None, None, True),
)


def _runner(model: LinearAttnModelFacts):
    return SimpleNamespace(
        model_config=SimpleNamespace(),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(
                part_view=lambda part: SimpleNamespace(
                    mamba_cache=SimpleNamespace(
                        temporal=SimpleNamespace(dtype=model.state_dtype)
                    )
                )
            )
        ),
    )


def _old_choice(model: LinearAttnModelFacts, is_npu: bool):
    """What the attention-backend wrapper computed from a runner."""
    runner = _runner(model)
    prefill_default = None
    if model.family is LinearAttnFamily.GDN and not is_npu:
        prefill_default = gdn_backend.flashinfer_gdn_prefill_default(runner)
    elif model.family is LinearAttnFamily.KDA and not is_npu:
        prefill_default = kda_backend.flashinfer_kda_prefill_default(runner)
    return resolve_linear_attn_backends(prefill_default=prefill_default)


def _model_patches(stack: ExitStack, model: LinearAttnModelFacts) -> None:
    gdn = SimpleNamespace(
        linear_key_head_dim=model.linear_key_head_dim,
        linear_value_head_dim=model.linear_value_head_dim,
    )
    kda = SimpleNamespace(
        linear_attn_config={"gate_lower_bound": model.kda_gate_lower_bound}
    )
    stack.enter_context(
        patch.object(gdn_backend, "hybrid_gdn_config", return_value=gdn)
    )
    stack.enter_context(
        patch("sglang.srt.configs.hybrid_arch.hybrid_kda_config", return_value=kda)
    )


def _platform_patches(stack: ExitStack, platform) -> LinearAttnPlatformFacts:
    is_cuda, is_npu, capability, cuda_version, available = platform
    for module in (gdn_backend, kda_backend):
        stack.enter_context(patch.object(module, "is_cuda", return_value=is_cuda))
    stack.enter_context(
        patch.object(torch.cuda, "get_device_capability", return_value=capability)
    )
    stack.enter_context(patch.object(torch.version, "cuda", cuda_version))
    stack.enter_context(
        patch(
            "sglang.srt.layers.attention.linear.kernels.gdn_flashinfer."
            "is_flashinfer_gdn_prefill_available",
            return_value=available,
        )
    )
    return LinearAttnPlatformFacts(
        is_cuda=is_cuda,
        is_npu=is_npu,
        device_capability=capability,
        cuda_version=cuda_version,
        flashinfer_gdn_prefill_available=lambda: available,
    )


def _launch_overrides(stack: ExitStack, launch: dict) -> None:
    graph = SimpleNamespace(
        prefill=SimpleNamespace(
            backend=(
                CudaGraphBackend.FULL
                if launch["full_prefill_cuda_graph"]
                else CudaGraphBackend.BREAKABLE
            )
        )
    )
    stack.enter_context(
        get_exec().mamba.override(
            linear_attn_backend=launch["backend"],
            linear_attn_decode_backend=launch["decode_backend"],
            linear_attn_prefill_backend=launch["prefill_backend"],
            linear_attn_verify_backend=launch["verify_backend"],
        )
    )
    stack.enter_context(
        get_exec().deterministic.override(
            enable_deterministic_inference=launch["deterministic_inference"]
        )
    )
    stack.enter_context(
        get_exec().overlap.override(
            enable_two_batch_overlap=launch["two_batch_overlap"]
        )
    )
    stack.enter_context(get_exec().graph.override(cuda_graph_config=graph))
    stack.enter_context(
        get_schedule().override(
            chunked_prefill_size=launch["chunked_prefill_size"],
            enable_dynamic_chunking=launch["dynamic_chunking"],
        )
    )


class TestLinearAttnSelectionCharacterization(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def test_selection_equals_the_runner_based_choice(self):
        names = list(_LAUNCH_AXES)
        launches = [
            dict(zip(names, values))
            for values in itertools.product(*_LAUNCH_AXES.values())
        ]
        checked = 0
        defaulted = set()
        for platform in _PLATFORMS:
            for model in _MODELS:
                with ExitStack() as fixture:
                    platform_facts = _platform_patches(fixture, platform)
                    _model_patches(fixture, model)
                    for launch in launches:
                        with ExitStack() as scope:
                            _launch_overrides(scope, launch)
                            old = _old_choice(model, is_npu=platform[1])
                            new = select_linear_attn_backends(
                                launch=LinearAttnLaunch.from_published(),
                                model=model,
                                platform=platform_facts,
                            )
                        if old != new:
                            self.fail(
                                f"platform={platform} model={model} "
                                f"launch={launch}: old={old} new={new}"
                            )
                        checked += 1
                        if (
                            launch["prefill_backend"] is None
                            and launch["backend"] == "triton"
                            and new.prefill.is_flashinfer()
                        ):
                            defaulted.add(model.family)
        self.assertEqual(checked, len(_PLATFORMS) * len(_MODELS) * len(launches))
        # The grid reaches both auto-defaults, not only the flag fallbacks.
        self.assertEqual(defaulted, {LinearAttnFamily.GDN, LinearAttnFamily.KDA})

    def test_launch_reads_the_published_flags(self):
        with get_exec().mamba.override(
            linear_attn_backend="triton",
            linear_attn_prefill_backend="flashinfer",
            linear_attn_decode_backend=None,
            linear_attn_verify_backend=None,
        ):
            launch = LinearAttnLaunch.from_published()
        self.assertEqual(launch.backend, "triton")
        self.assertEqual(launch.prefill_backend, "flashinfer")
        self.assertIsNone(launch.decode_backend)


if __name__ == "__main__":
    unittest.main()
