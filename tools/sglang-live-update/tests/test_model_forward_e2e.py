"""Opt-in GPU regression for native source edits on a warm Qwen3 engine."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    "live_update" not in os.environ.get("SGLANG_REQUIRED_PLUGINS", "").split(","),
    reason="Run in a fresh process with SGLANG_REQUIRED_PLUGINS=live_update",
)


def _probe(source):
    # A different token for capture distinguishes real replay from eager fallback.
    start = source.index(
        "                return self.logits_processor(",
        source.index("class Qwen3ForCausalLM("),
    )
    end = source.index("\n            else:", start)
    call = source[start:end].replace(
        "return self.logits_processor(", "out = self.logits_processor("
    )
    return (
        source[:start]
        + call
        + """
                token = 42 if torch.cuda.is_current_stream_capturing() else 43
                out.next_token_logits[:, token] = 10000
                return out"""
        + source[end:]
    )


def _reject_wrong_target(session, files, target):
    from unittest.mock import Mock

    from sglang_live_update.trial import run_trial

    reporter = Mock()
    with pytest.raises(ValueError, match="changed"):
        run_trial(
            session,
            files,
            lambda: pytest.fail("workload ran"),
            target=target,
            reporter=reporter,
        )
    reporter.report_coverage.assert_not_called()


def _check_kernel_trial(session, root, generate, baseline):
    from sglang_live_update.trial import run_trial

    path = "kernels/ops/attention/decode_attention.py"
    source = (root / path).read_text()
    # Disable the decode attention output for this trial only. Prefill should
    # still produce the first token, then the captured suffix must change.
    files = {path: source.replace("out = acc / e_sum * v_scale", "out = acc * 0.0")}
    target = path + "::_fwd_kernel_stage2"
    _reject_wrong_target(session, files, path + "::_fwd_kernel_stage1")
    hits = []

    class Report:
        def report_plan(self, reply):
            assert reply.success, reply
            assert reply.plan.kernel_paths == (path,)

        def report_coverage(self, *, revision, target, expected_ranks, observed_ranks):
            assert revision
            assert expected_ranks == (0,)
            hits.append((target, observed_ranks))

    def run(workload):
        return run_trial(
            session,
            files,
            workload,
            target=target,
            reporter=Report(),
            observed=lambda tokens: tokens[1:] != baseline[1:],
        )

    result = run(generate)
    assert result[0] == baseline[0]
    assert hits == [(target, (0,))]
    assert generate() == baseline

    def failed_workload():
        raise RuntimeError("evaluation failed")

    with pytest.raises(RuntimeError, match="evaluation failed"):
        run(failed_workload)
    assert generate() == baseline
    assert hits == [(target, (0,))]


def test_qwen3_forward_recapture_and_undo():
    import torch
    from sglang_live_update.client import ForwardSession

    import sglang as sgl
    from sglang.srt.live_update.lifecycle import Level

    path = "srt/models/qwen3.py"
    source = (Path(sgl.__file__).parent / path).read_text()
    files = {path: _probe(source)}
    engine = sgl.Engine(
        model_path="Qwen/Qwen3-0.6B",
        disable_prefill_cuda_graph=True,
        cuda_graph_max_bs_decode=2,
        mem_fraction_static=0.5,
        attention_backend="triton",
        disable_overlap_schedule=True,
    )

    def generate():
        return engine.generate(
            "The capital of France is",
            {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True},
        )["output_ids"]

    try:
        session = ForwardSession(engine)
        generate()
        assert session.finish_warmup().success
        baseline = generate()
        assert baseline != [43, 42, 42, 42]
        preview = session.check(files)
        assert preview.success, preview
        assert preview.tree_digest and preview.capabilities["capability_epoch"]
        assert not session.check(files, capability_epoch="stale").success
        assert not session.apply(files, capability_epoch="stale").success
        assert preview.plan.level == Level.MODEL_FORWARD
        assert generate() == baseline
        assert not session.apply({path: source + "\nNEW_CONSTANT = 42\n"}).success
        free = []
        for _ in range(3):
            update = session.apply(files)
            assert update.success, update
            try:
                with pytest.raises(RuntimeError, match="active Model Forward"):
                    session.undo("stale")
                assert generate() == [43, 42, 42, 42]
            finally:
                restored = session.undo(update.tx_id)
            assert restored.success
            assert update.capabilities["pid"] == restored.capabilities["pid"]
            assert generate() == baseline
            free.append(torch.cuda.mem_get_info()[0])
        # Same one-GiB post-warmup slack as the independent plugin benchmark.
        assert min(free) >= free[0] - (1 << 30), free

        _reject_wrong_target(session, files, path + "::Qwen3ForCausalLM.load_weights")
        _reject_wrong_target(session, files, path + "::Missing.forward")
        _check_kernel_trial(session, Path(sgl.__file__).parent, generate, baseline)

        # Raise before any CUDA work. A rejected graph must leave the original usable.
        broken = source.replace(
            "        hidden_states = self.model(",
            "        if torch.cuda.is_current_stream_capturing():\n"
            '            raise RuntimeError("capture probe failed")\n'
            "        hidden_states = self.model(",
        )
        with pytest.raises(RuntimeError, match="capture probe failed"):
            session.apply({path: broken})
        assert generate() == baseline
        update = session.apply(files)
        assert update.success, update
        try:
            assert generate() == [43, 42, 42, 42]
        finally:
            session.undo(update.tx_id)
        assert generate() == baseline
    finally:
        engine.shutdown()
