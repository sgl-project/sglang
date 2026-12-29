"""Shared fakes for the megakernel unit tests: one spec, one model, server arguments."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from msgspec.structs import replace

from sglang.kernels.plugin_kernels.megakernel import spec as registry
from sglang.kernels.plugin_kernels.megakernel.spec import (
    Numerics,
    NumericsKind,
    Step,
)
from sglang.srt.kernel_plugins.megakernel.binding import ForwardBinding
from sglang.srt.kernel_plugins.nvidia import adapters
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(
    est_time=0, stage="base-a", runner_config="cpu", disabled="megakernel test fakes"
)

ARCH, ISA = "FakeMegaForCausalLM", "sm_103"


class FakeRequirements(registry.Requirements, frozen=True):
    resident_blocks: int = 0


class FakeSpec(registry.MegakernelSpec, frozen=True):
    requires: FakeRequirements
    binding: str = ""
    prefill_graph: bool = False
    tensor_verify_binding_kind: int = 0
    tensor_verify_build: object = None


class FakeBuilt:
    """Covers steps of 1-4 rows and records the steps it ran."""

    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None

    def __init__(self, widths):
        self.widths = tuple(w for w in widths if w <= 4)
        self.steps, self.views = [], []

    def summary(self):
        return "fake"

    def plan(self, input_ids, forward_batch, *args, **kwargs):
        rows = int(input_ids.shape[0])
        return Step(mode="decode", rows=rows) if rows in self.widths else None

    def forward(self, step, original, input_ids, positions, forward_batch, **kw):
        self.steps.append(step.rows)
        self.views.append(step.view)
        return "megakernel"


def _build(model, hf_config, context):
    model.context = context
    return FakeBuilt(context.widths)


SPEC = FakeSpec(
    name="fake",
    requires=FakeRequirements(
        device_targets=frozenset({ISA}),
        tp_sizes=frozenset({4}),
        server_args={"speculative_algorithm": frozenset()},
    ),
    numerics=Numerics(kind=NumericsKind.BITWISE),
    max_rows=8,
    build=_build,
    api_version=registry.MEGAKERNEL_API_VERSION,
)
# an empty field accepts any value
ANY_TP = replace(SPEC, requires=replace(SPEC.requires, tp_sizes=frozenset()))
# specs that need the replicated input embedding, which the flag sets when it is unset
# (FLAG_SETS_ENV); the second also needs a variable the flag never sets
REPLICATION = "SGLANG_ENABLE_EMBED_REPLICATION"
REPLICATED = replace(SPEC, requires=replace(SPEC.requires, env={REPLICATION: True}))
REPLICATED_AND_BROADCAST = replace(
    SPEC,
    requires=replace(
        SPEC.requires, env={REPLICATION: True, "SGLANG_DSA_TOPK_BROADCAST": True}
    ),
)
# a draft spec: builds no width, offers only the draft sampler
DRAFT = replace(
    SPEC,
    max_rows=0,
    build=lambda model, hf, ctx: SimpleNamespace(
        widths=(),
        summary=lambda: "draft sampler",
        draft_sampler=print,
        draft_loop=None,
        draft_extend=None,
        begin_draft_round=None,
        graph_variants=None,
    ),
)
# a draft spec offering two of the EAGLE entries
EAGLE_DRAFT = replace(
    DRAFT,
    build=lambda model, hf, ctx: SimpleNamespace(
        widths=(),
        draft_sampler=None,
        draft_loop=print,
        draft_extend=None,
        begin_draft_round=repr,
        graph_variants=None,
    ),
)


class Lm(torch.nn.Module):
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return "standard"


def batch(rows):
    return SimpleNamespace(batch_size=rows, input_ids=torch.zeros(rows))


class FakeForwardBinding(ForwardBinding):
    entry_point = "fake_forward"
    flag_sets_env = frozenset({REPLICATION})
    adapters = adapters

    def get_device_target(self, device_id):
        return ISA

    def target_before_init(self, device_id):
        return ISA

    def free_memory(self):
        return 0

    def is_capturing(self):
        return torch.cuda.is_current_stream_capturing()

    def check_spec(self, spec, why):
        spec, reasons = super().check_spec(spec, why)
        if spec is not None and not hasattr(spec.requires, "resident_blocks"):
            return None, ["missing requires.resident_blocks"]
        return spec, reasons

    def device_reasons(self, spec, device_id):
        sms = torch.cuda.get_device_properties(device_id).multi_processor_count
        if sms < spec.requires.resident_blocks:
            return [
                f"partitioned GPUs: {sms} SMs, the persistent grids need {spec.requires.resident_blocks}"
            ]
        return []


FORWARD = FakeForwardBinding()


def use_cuda_binding(test):
    from sglang.srt import platforms
    from sglang.srt.kernel_plugins.nvidia import settings
    from sglang.srt.platforms.cuda import CudaSRTPlatform

    platform = CudaSRTPlatform()
    test.enterContext(patch.object(settings, "current_platform", platform))
    test.enterContext(patch.object(platforms, "_current_platform", platform))
    test.enterContext(
        patch.object(platform, "get_megakernel_binding", return_value=FORWARD)
    )


def server_args(**kw):
    """Arguments as the resolution step sees them, with the graph config resolved."""
    defaults = {
        "model_path": "dummy",
        "tp_size": 4,
        "kv_cache_dtype": "fp8_e4m3",
        "speculative_algorithm": "DSPARK",
        "speculative_num_draft_tokens": 6,
        "cuda_graph_config": default_cuda_graph_config(),
    }
    return ServerArgs(**{**defaults, **kw})


class FakeDFlashRuntime:
    """A DFLASH runtime (kimi_k31_dflash_binding.py) recording what it was built with."""

    bindings = frozenset({"block_size", "mask_token_id"})
    guards = {"block_size": 8, "selector_sampling": True, "tp_size": 4}
    draft_graph_tail_hook = None

    def __init__(self, binding, built):
        self.binding, self.built = binding, built


class FakeDSparkRuntime:
    """A DSPARK runtime (dspark_runtime_binding.py) recording what it was built with."""

    bindings = frozenset({"gamma", "draft_sampler"})
    target_graph_runner = None
    draft_graph_runner = None

    def __init__(self, binding, built):
        self.binding, self.built = binding, built
