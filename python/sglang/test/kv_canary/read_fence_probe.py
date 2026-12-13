"""A probe for a full prefill graph's read fence. At the prefill's read-done
event, the rows of its request table are given away, as a scheduler would hand
them to another request once the event has fired; they are given back once the
forward is enqueued. Every read the prefill makes of those rows must come before
the event: a canary that resolved its rows after it finds them taken and reports
them, and an attention backend that read them after it computes garbage.

Each row keeps its last slot: once the event has fired, the scheduler reads a
live row's last slot to place the next token in its page.

Installed in a server's processes by putting ``INJECT_DIR`` on their
PYTHONPATH: its ``sitecustomize`` patches the prefill graph runner when it is
imported. With ``SGLANG_TEST_READ_FENCE_PROBE_ARM_FILE`` set, the probe gives
rows away only while that file exists, so one server can run the same requests
with and without it; unset, it always does."""

from __future__ import annotations

import os
import sys

from sglang.srt.environ import envs

INJECT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "read_fence_probe_inject"
)
MARKER = "[read_fence_probe] a prefill's rows were given away at its read-done event"


def _armed() -> bool:
    arm_file = envs.SGLANG_TEST_READ_FENCE_PROBE_ARM_FILE.get()
    return arm_file is None or os.path.exists(arm_file)


def patch(runner) -> None:
    """Wrap the runner module's read-done publication and its graph runner's
    ``execute``."""
    import torch

    publish = runner.maybe_publish_prefill_shared_read_done
    execute = runner.PrefillCudaGraphRunner.execute
    given_away = []
    announced = []

    def give_away(model_runner, batch) -> None:
        if not _armed():
            return
        table = model_runner.req_to_token_pool.req_to_token
        lens = batch.seq_lens.to(device=table.device, dtype=torch.int64)
        columns = torch.arange(table.shape[1], device=table.device)
        taken = columns[None, :] < (lens[:, None] - 1)
        rows, cols = torch.nonzero(taken, as_tuple=True)
        if rows.numel() == 0:
            return
        rows = batch.req_pool_indices.to(table.device)[rows]
        given_away.append((table, rows, cols, table[rows, cols].clone()))
        table[rows, cols] = 0
        # Only once a cell was actually given away.
        if not announced:
            announced.append(True)
            print(MARKER, file=sys.stderr, flush=True)

    def publish_and_give_away(
        model_runner, shared_read_ends, device_module, *, canary_batch=None
    ):
        if canary_batch is None:
            return publish(
                model_runner, shared_read_ends, device_module, canary_batch=None
            )

        class _Event(device_module.Event):
            def record(self, stream=None):
                super().record(stream)
                give_away(model_runner, canary_batch)

        class _DeviceModule:
            Event = _Event

            def __getattr__(self, name):
                return getattr(device_module, name)

        return publish(
            model_runner, shared_read_ends, _DeviceModule(), canary_batch=canary_batch
        )

    def execute_and_give_back(self, forward_batch, **kwargs):
        try:
            return execute(self, forward_batch, **kwargs)
        finally:
            while given_away:
                table, rows, cols, saved = given_away.pop()
                table[rows, cols] = saved

    runner.maybe_publish_prefill_shared_read_done = publish_and_give_away
    runner.PrefillCudaGraphRunner.execute = execute_and_give_back
