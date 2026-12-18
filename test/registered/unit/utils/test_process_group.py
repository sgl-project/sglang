"""What point_to_point_pyobj and broadcast_pyobj deliver, over real gloo.

An object arrives as the object that was sent: same type, contents and
attributes. An empty list or dict travels as a lone size; every other object
as a size and a pickled payload.
"""

import os
import tempfile
import unittest
from collections import OrderedDict
from datetime import timedelta
from unittest.mock import patch

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.utils.process_group import broadcast_pyobj, point_to_point_pyobj
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _TaggedDict(dict):
    """A dict subclass with state outside its items."""

    def __init__(self, tag):
        super().__init__()
        self.tag = tag


# (object, messages it takes: a lone size, or a size and a payload)
_PAYLOADS = [
    ([], 1),
    ({}, 1),
    (["x"], 2),
    ({"r": True}, 2),
    # Empty, but neither a plain list nor a plain dict.
    ((), 2),
    (set(), 2),
    (OrderedDict(), 2),
    (_TaggedDict("t"), 2),
]


def _identity(obj):
    return type(obj), obj, vars(obj) if isinstance(obj, _TaggedDict) else None


def _transport_worker(rank, store_path):
    """Rank 0 sends every payload to rank 1, point to point and by broadcast."""
    store = dist.FileStore(store_path, 2)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    group = dist.group.WORLD
    if rank == 0:
        # An object without a length is refused before anything is sent.
        for send in (
            lambda: point_to_point_pyobj(None, rank, group, 0, 1, async_send=True),
            lambda: broadcast_pyobj(None, rank, group, src=0),
        ):
            try:
                send()
            except TypeError:
                continue
            raise AssertionError("None was sent")
    for sent, messages in _PAYLOADS:
        with patch.object(dist, "irecv", wraps=dist.irecv) as irecv:
            got = point_to_point_pyobj(sent, rank, group, 0, 1, async_send=True)
        if rank == 0:
            assert len(got) == messages, (sent, got)
            for work in got:
                work.wait()
        else:
            assert _identity(got) == _identity(sent), (sent, got)
            assert irecv.call_count == messages, (sent, irecv.call_count)

        with patch.object(dist, "broadcast", wraps=dist.broadcast) as broadcast:
            got = broadcast_pyobj(sent if rank == 0 else None, rank, group, src=0)
        assert _identity(got) == _identity(sent), (rank, sent, got)
        assert broadcast.call_count == messages, (rank, sent, broadcast.call_count)
    dist.barrier()
    dist.destroy_process_group()


class TestPyobjTransportsOnGloo(CustomTestCase):
    def test_objects_arrive_as_sent_and_empty_list_or_dict_in_one_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _transport_worker,
                args=(os.path.join(tmp, "store"),),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
