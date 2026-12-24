from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


def _split_batch(output_batch: OutputBatch, *, is_output_rank: bool):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.worker = SimpleNamespace(is_output_rank=is_output_rank)
    reqs = [
        SimpleNamespace(request_id=f"req-{i}", num_outputs_per_prompt=1)
        for i in range(2)
    ]
    return scheduler._split_batched_output(output_batch, reqs)


def test_non_output_rank_splits_empty_batch():
    split = _split_batch(OutputBatch(), is_output_rank=False)

    assert split is not None
    assert len(split) == 2
    assert all(o.output is None and o.output_file_paths is None for o in split)


@pytest.mark.parametrize(
    "output_batch",
    [
        OutputBatch(output=torch.tensor(9)),
        OutputBatch(output_file_paths="out.png"),
    ],
    ids=["scalar_output", "scalar_file_path"],
)
def test_non_output_rank_rejects_unsplittable_output(output_batch):
    assert _split_batch(output_batch, is_output_rank=False) is None


def test_output_rank_rejects_empty_batch():
    assert _split_batch(OutputBatch(), is_output_rank=True) is None
