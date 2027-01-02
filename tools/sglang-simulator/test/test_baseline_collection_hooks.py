"""CPU regression tests for baseline collection on interleaved PP batches."""

import json
import sys
from types import SimpleNamespace

import pytest
from sglang_simulator.tools.collect_baseline import hooks
from sglang_simulator.tools.train_ml_time_predictor.draft_profile import (
    fit_draft_profile_from_root,
)

from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import ParallelContext, RuntimeContext, use_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


@pytest.mark.parametrize(
    "raw_width, resolved_width, result_width, expected_width",
    [(6, 6, None, 6), (None, 4, None, 4), (6, 6, 4, 4), (None, None, None, None)],
)
def test_collection_hook_correlates_interleaved_pp_batches_and_verify_width(
    monkeypatch, tmp_path, raw_width, resolved_width, result_width, expected_width
):
    class Scheduler:
        spec_algorithm = SpeculativeAlgorithm.EAGLE
        process_input_requests = init_profiler = None

        def run_batch(self, batch):
            return SimpleNamespace(speculative_num_draft_tokens=result_width)

        def process_batch_result(self, batch, committed):
            for req in batch.reqs:
                req.output_ids.extend([1] * committed)
                if not self.spec_algorithm.is_none():
                    req.spec_verify_ct += 1

    def batch(rid):
        return SimpleNamespace(
            reqs=[SimpleNamespace(rid=rid, output_ids=[], spec_verify_ct=0)],
            forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=SimpleNamespace(tolist=lambda: [16]),
        )

    # Avoid importing GPU-only dependencies of the health check helper.
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.utils",
        SimpleNamespace(is_health_check_generate_req=lambda req: False),
    )
    monkeypatch.setattr(hooks, "_synchronize_device", lambda: None)
    state = hooks.CollectionState()
    monkeypatch.setattr(hooks, "COLLECTION_STATE", state)
    state.start()
    hooks.SchedulerCollectionHook.hook(Scheduler)
    sched = Scheduler()
    sched.server_args = ServerArgs(
        model_path="dummy",
        speculative_algorithm="EAGLE",
        speculative_num_draft_tokens=raw_width,
    )
    if resolved_width != raw_width:
        declare_resolution(
            sched.server_args,
            "auto_params",
            speculative_num_draft_tokens=resolved_width,
        )
    ctx = RuntimeContext(parallel=ParallelContext())
    ctx.set_server_args(sched.server_args)
    with (
        use_context(ctx),
        ctx.parallel.override(attn_dp_enabled=False, pp_size=2, pp_rank=0),
    ):
        a, b = batch("A"), batch("B")
        sched.run_batch(a)
        sched.run_batch(b)
        # PP can process an earlier batch via a snapshot with no collection ID.
        sched.process_batch_result(SimpleNamespace(reqs=a.reqs), 3)
        sched.process_batch_result(b, 2)
        sched.spec_algorithm = SpeculativeAlgorithm.NONE
        plain = batch("plain")
        sched.run_batch(plain)
        sched.process_batch_result(plain, 1)

    first, second, ordinary = state.schedule_batches
    for row, rid, count in ((first, "A", 3), (second, "B", 2)):
        assert row["request_infos"][0]["rid"] == rid
        assert row["committed"] == [count]
        assert row["verify_ct"] == [1]
        assert row.get("verify_width") == expected_width
        assert "result_wall" in row
    assert ordinary["verify_width"] == 0
    assert ordinary["committed"] == [1]
    assert "verify_ct" not in ordinary

    trace = tmp_path / "TP0.schedule_batch.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in state.schedule_batches))
    fit = fit_draft_profile_from_root(
        trace, width=4 if expected_width is None else None
    )
    assert fit.num_steps == 2
    assert fit.config == [0, 1, 1] + [0] * ((expected_width or 4) - 3)
