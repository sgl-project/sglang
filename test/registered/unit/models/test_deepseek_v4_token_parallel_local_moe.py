"""Which layers keep a second, unsharded expert set for DeepSeek-V4.1 token-parallel
prefill (SGLANG_DSV4_TOKEN_PARALLEL_LOCAL_MOE_LAYERS).

The copy costs a layer's experts per rank, and its MoE output is only the whole
sum when the rank holds every expert, so the cases pin where it must not exist.
"""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest

import sglang.srt.utils as srt_utils
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.models.deepseek_common.amd import deepseek_v4_token_parallel as tp
from sglang.srt.runtime_context import get_context, get_exec, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# DeepSeek-V4.1-Flash: the token-parallel region ends at the last KV source layer.
CONFIG = SimpleNamespace(model_type="deepseek_v41", kv_source_layer_ids=[4, 12, 20])


def _keeps(monkeypatch, layer_id, *, num_layers=20, prefill=True, **changes):
    setup = dict(
        gfx950=True,
        model_type="deepseek_v41",
        moe_tp_size=4,
        moe_ep_size=1,
        a2a_backend=MoeA2ABackend.NONE,
        bounded_replay=True,
    )
    setup.update(changes)
    monkeypatch.setattr(srt_utils, "is_hip", lambda: setup["gfx950"])
    monkeypatch.setattr(srt_utils, "is_gfx95_supported", lambda: setup["gfx950"])
    config = SimpleNamespace(**vars(CONFIG) | {"model_type": setup["model_type"]})
    tp_size = setup["moe_ep_size"] * setup["moe_tp_size"]
    with ExitStack() as stack:
        # The config bags exist only inside the server-args override: enter in order.
        stack.enter_context(get_context().override_server_args(model_path="dummy"))
        stack.enter_context(envs.SGLANG_DSV4_TOKEN_PARALLEL_PREFILL.override(prefill))
        stack.enter_context(
            envs.SGLANG_DSV4_TOKEN_PARALLEL_LOCAL_MOE_LAYERS.override(num_layers)
        )
        stack.enter_context(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO, a2a_backend=setup["a2a_backend"]
            )
        )
        stack.enter_context(
            get_parallel().override(
                moe_ep_size=setup["moe_ep_size"],
                moe_ep_rank=0,
                moe_tp_size=setup["moe_tp_size"],
                moe_tp_rank=0,
                tp_size=tp_size,
                tp_rank=0,
                attn_tp_size=tp_size,
                attn_tp_rank=0,
            )
        )
        stack.enter_context(
            get_exec().features.override(
                enable_decoder_swa_bounded_replay=setup["bounded_replay"]
            )
        )
        return tp.keeps_local_experts(config, layer_id)


def test_the_switch_covers_its_layers_and_no_more(monkeypatch) -> None:
    assert _keeps(monkeypatch, 0, num_layers=8)
    assert _keeps(monkeypatch, 7, num_layers=8)
    assert not _keeps(monkeypatch, 8, num_layers=8)
    assert not _keeps(monkeypatch, 0, num_layers=0)


def test_the_layer_count_is_clamped_to_the_token_parallel_region(monkeypatch) -> None:
    """Layers from the last KV source layer on never run token-parallel: a copy
    there would only take memory from the KV pool."""
    assert _keeps(monkeypatch, 19, num_layers=40)
    assert not _keeps(monkeypatch, 20, num_layers=40)
    assert not _keeps(monkeypatch, 39, num_layers=40)


@pytest.mark.parametrize(
    "changes",
    [
        dict(prefill=False),
        dict(gfx950=False),
        dict(model_type="deepseek_v4"),
        dict(moe_tp_size=1),
        dict(a2a_backend=MoeA2ABackend.DEEPEP),
        dict(bounded_replay=False),
    ],
)
def test_no_copy_where_token_parallel_prefill_cannot_run(monkeypatch, changes) -> None:
    assert not _keeps(monkeypatch, 0, **changes)


def test_no_copy_under_expert_parallelism(monkeypatch) -> None:
    """With EP a rank's module holds only its slice of the experts, so a local MoE
    would return a partial sum that nothing reduces."""
    assert not _keeps(monkeypatch, 0, moe_tp_size=4, moe_ep_size=2)
