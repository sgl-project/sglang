from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


def _make_scheduler(*, is_output_rank: bool) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.worker = SimpleNamespace(is_output_rank=is_output_rank)
    return scheduler


def _make_reqs() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(request_id="req-0", num_outputs_per_prompt=1),
        SimpleNamespace(request_id="req-1", num_outputs_per_prompt=1),
    ]


def test_non_output_rank_splits_empty_file_path_batch():
    """A merged file-path batch on a non-output rank carries neither outputs nor
    paths; splitting it must succeed instead of reporting a split failure."""
    scheduler = _make_scheduler(is_output_rank=False)

    split = scheduler._split_batched_output(OutputBatch(), _make_reqs())

    assert split is not None
    assert len(split) == 2
    assert all(o.output is None and o.output_file_paths is None for o in split)
    assert all(o.error is None for o in split)


@pytest.mark.parametrize(
    "output_batch",
    [
        OutputBatch(output=torch.tensor(9)),
        OutputBatch(output_file_paths="out.png"),
    ],
    ids=["scalar_output", "scalar_file_path"],
)
def test_non_output_rank_rejects_unsplittable_output(output_batch):
    """A non-output rank must not copy an output without a batch dim to every
    request; only a batch with no outputs at all is exempt."""
    scheduler = _make_scheduler(is_output_rank=False)

    assert scheduler._split_batched_output(output_batch, _make_reqs()) is None


def test_output_rank_still_rejects_empty_batch():
    scheduler = _make_scheduler(is_output_rank=True)

    assert scheduler._split_batched_output(OutputBatch(), _make_reqs()) is None
