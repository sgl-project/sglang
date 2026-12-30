# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import suppress
from typing import Any, Coroutine


class BackgroundJobs:
    """Own generation tasks until completion or server shutdown."""

    def __init__(self, kind: str):
        self.kind = kind
        self.tasks: dict[str, asyncio.Task[None]] = {}

    def start(self, job_id: str, job: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(job, name=f"{self.kind}-job-{job_id}")
        self.tasks[job_id] = task
        task.add_done_callback(lambda completed: self._discard(job_id, completed))
        return task

    def _discard(self, job_id: str, task: asyncio.Task[None]) -> None:
        if self.tasks.get(job_id) is task:
            del self.tasks[job_id]

    async def shutdown(self) -> None:
        tasks = list(self.tasks.values())
        self.tasks.clear()
        # Let newly scheduled jobs enter their cleanup scope before cancelling them.
        await asyncio.sleep(0)
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task
