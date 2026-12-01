"""Shared fakes for the megakernel unit tests: one spec, one model, server arguments."""

from types import SimpleNamespace

import torch
from msgspec.structs import replace

from sglang.kernels.plugin_kernels.nvidia import spec as registry
from sglang.kernels.plugin_kernels.nvidia.spec import (
    Feature,
    MegakernelSpec,
    Numerics,
    NumericsKind,
    Requirements,
    Step,
)
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(
    est_time=0, stage="base-a", runner_config="cpu", disabled="megakernel test fakes"
)

ARCH, ISA = "FakeMegaForCausalLM", "sm_103"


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


SPEC = MegakernelSpec(
    name="fake",
    requires=Requirements(isas=frozenset({ISA}), tp_sizes=frozenset({4})),
    features=frozenset({Feature.SPECULATIVE_DECODING}),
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

    def __init__(self, binding, built):
        self.binding, self.built = binding, built


class FakeDSparkRuntime:
    """A CPU round owner with a deferred write and a side-effect-free decline."""

    bindings = frozenset({"graph_owners", "gamma"})
    guards = {}

    def __init__(self, binding, built):
        from sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding import (
            DSparkAdmission,
            GraphMetadataPhaseAdapter,
            GraphOwner,
        )

        self.binding, self.built = binding, built
        self.admission = DSparkAdmission(
            batch_sizes=frozenset({2}), features=frozenset({"coordination"})
        )
        self.graphs = binding.pull("graph_owners")
        self.events = []
        self.pending = False
        self.metadata = GraphMetadataPhaseAdapter()
        for key in getattr(built, "graph_keys", ()):
            self.graphs.register(key, GraphOwner("plugin", self.tail, self.metadata))

    def tail(self, *args):
        self.events.append("tail")

    def capture_draft_graphs(self, capture_stock, *, capture_decode_cuda_graph):
        self.events.append("attach")
        try:
            return capture_stock(capture_decode_cuda_graph=capture_decode_cuda_graph)
        finally:
            self.events.append("disarm")

    def decode_round(self, batch, **kwargs):
        if not batch.serve:
            return None
        self.binding.start_round()
        self.graphs.replay(batch.graph_key, batch.hidden)
        self.graphs.commit(
            batch.graph_key, batch.hidden, lambda: self.events.append("commit")
        )
        self.pending = True
        return batch.result

    def finish_previous_round(self):
        if self.pending:
            self.events.append("join")
            self.pending = False

    def reset_cache(self):
        self.events.append("reset")
