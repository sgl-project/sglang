"""Exercise the read-done event on a single-request TRT-LLM MHA prefill.

The server test arms the probe for one cached extension. Overwrite the shared
row on the forward stream at read_done and restore it after graph replay.
"""

from __future__ import annotations

import os
import re
import sys
from types import SimpleNamespace

from sglang.srt.environ import envs

INJECT_DIR = os.path.join(os.path.dirname(__file__), "read_fence_probe_inject")
MARKER = "[read_fence_probe]"
_PROBE_EVENT_RE = re.compile(
    re.escape(MARKER) + r" step=(-?\d+) prefix=(\d+) extend=(\d+) rewritten=(\d+)"
)
_TARGET_STATS_RE = re.compile(
    r"\[canary\] runner=target step=(\d+) protected_tokens=\d+ "
    r"verify_tokens=(\d+) write_tokens=(\d+) sweep_passes=\d+ violations=(\d+)"
)


def check_cached_extension(log_text: str) -> bool:
    """Return False while waiting for the marker or delayed target statistics."""
    # The event and the statistics can arrive on different streams.
    stats = {}
    for record in _TARGET_STATS_RE.findall(log_text):
        step, verified, written, violations = map(int, record)
        if violations:
            raise AssertionError(f"Step {step} reported {violations} canary violations")
        stats[step] = verified, written

    events = _PROBE_EVENT_RE.findall(log_text)
    for event in events:
        step, prefix, extend, rewritten = map(int, event)
        if step <= 1 or min(prefix, extend) <= 0 or rewritten != prefix + extend - 1:
            raise AssertionError(f"Invalid cached extension {event}")
        if step not in stats or step - 1 not in stats:
            return False
        verified, written = stats[step]
        prev_verify, prev_write = stats[step - 1]
        # One FULL band, no sweeps. HEAD and TAIL each visit every live slot.
        actual = verified - prev_verify, written - prev_write
        expected = 2 * prefix, 2 * extend
        if actual != expected:
            raise AssertionError(
                f"Step {step} expected (verify, write)={expected}, got {actual}"
            )
    return bool(events)


def patch(runner) -> None:
    """Install only in the test server's prefill graph runner."""
    arm_file = envs.SGLANG_TEST_READ_FENCE_PROBE_ARM_FILE.get()
    if not arm_file:
        return
    publish = runner.maybe_publish_prefill_shared_read_done
    execute = runner.PrefillCudaGraphRunner.execute
    replay_body = runner.PrefillCudaGraphRunner._execute_body_capture
    saved_rows = []

    def publish_and_overwrite(
        model_runner, shared_read_ends, device_module, *, canary_batch=None
    ):
        if canary_batch is None or not os.path.exists(arm_file):
            return publish(
                model_runner, shared_read_ends, device_module, canary_batch=canary_batch
            )

        class _Event(device_module.Event):
            def record(self, stream=None):
                super().record(stream)
                # Use the live CPU lengths, independent of the canary plan and
                # the graph bucket. Preserve the last slot for the allocator.
                (prefix,) = canary_batch.extend_prefix_lens_cpu
                (extend,) = canary_batch.extend_seq_lens_cpu
                table = model_runner.req_to_token_pool.req_to_token
                # Indexing by a 1-D tensor already copies the selected row.
                index = (
                    canary_batch.req_pool_indices.view(1),
                    slice(prefix + extend - 1),
                )
                saved = table[index]
                saved_rows.append((self, table, index, saved))
                table[index] = 0
                step = model_runner.canary_manager.prefix_generation + 1
                print(
                    f"{MARKER} step={step} prefix={prefix} extend={extend} "
                    f"rewritten={saved.numel()}",
                    file=sys.stderr,
                    flush=True,
                )

        return publish(
            model_runner,
            shared_read_ends,
            SimpleNamespace(Event=_Event),
            canary_batch=canary_batch,
        )

    def check_before_replay(self, *args, **kwargs):
        # Only the event that triggered this overwrite proves timely publication.
        if (
            len(saved_rows) == 1
            and self.model_runner.shared_read_done_event is saved_rows[0][0]
        ):
            print(f"{MARKER} before_replay", file=sys.stderr, flush=True)
        return replay_body(self, *args, **kwargs)

    def execute_and_restore(self, forward_batch, **kwargs):
        try:
            return execute(self, forward_batch, **kwargs)
        finally:
            while saved_rows:
                _, table, index, saved = saved_rows.pop()
                table[index] = saved

    runner.maybe_publish_prefill_shared_read_done = publish_and_overwrite
    runner.PrefillCudaGraphRunner._execute_body_capture = check_before_replay
    runner.PrefillCudaGraphRunner.execute = execute_and_restore
