"""Check the staged fan-out's registered source offsets with real GPU WRITEs."""

import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.disaggregation.common.staging_buffer import (
    StagingBuffer,
    scatter_staging_to_kv,
)
from sglang.srt.disaggregation.nixl.buffers import PEER_STAGING_KEY
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.nixl.transport import NixlTransport
from sglang.srt.disaggregation.transport.base import Status
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import published_topology

register_cuda_ci(est_time=20, stage="extra-b", runner_config="8-gpu-h20")


class TestNixlStagingFanout(unittest.TestCase):
    def test_registered_source_stays_disjoint_until_both_writes_complete(self):
        with (
            published_topology(device="cuda"),
            torch.cuda.device(0),
            ExitStack() as cleanup,
        ):
            agents = []
            for device in range(3):
                agent = NixlTransport.create(
                    backend="UCX",
                    backend_params={},
                    num_threads=0,
                    gpu_id=device,
                    init_timeout_s=60,
                )
                agents.append(agent)
            # Keep each destination registered until the sender closes its imports.
            for agent in reversed(agents):
                cleanup.callback(agent.close)

            mgr = object.__new__(NixlKVManager)
            mgr.transport = agents[0]
            mgr._staging_keys, mgr._peers, mgr.decode_kv_args_table = {}, {}, {}
            mgr.kv_args = SimpleNamespace(
                gpu_id=0, engine_rank=0, kv_data_ptrs=[1], total_kv_head_num=2
            )
            mgr.attn_tp_size = 1
            mgr.enable_staging = True
            mgr.is_mla_backend = mgr.is_hybrid_mla_backend = False
            page_size, head_dim = 2, 32
            pages = np.array([2, 0], dtype=np.int32)
            tokens = [4, 5, 0, 1]
            rows = torch.arange(6 * 2 * head_dim, device="cuda:0").reshape(
                6, 2, head_dim
            )
            kv = [(rows + bias).remainder(251).to(torch.uint8) for bias in (0, 97)]
            mgr.kv_buffer_tensors = dict(
                k_buffers=kv[:1], v_buffers=kv[1:], page_size=page_size
            )
            size = 2 * len(tokens) * head_dim
            guard = 32
            src = StagingBuffer(2 * size, "cuda", 0)
            mgr._register_staging_memory(src.get_ptr(), src.get_size())
            reqs, dests = [], []
            for rank, receiver in enumerate(agents[1:]):
                device = rank + 1
                dst = StagingBuffer(size + 2 * guard, "cuda", device)
                dst.buffer.fill_(255)
                torch.cuda.synchronize(device)
                receiver.register(
                    PEER_STAGING_KEY, dst.get_ptr(), dst.get_size(), device
                )
                name = receiver.agent_name
                if isinstance(name, bytes):
                    name = name.decode("ascii")
                remote = agents[0].import_registration(
                    agent_name=name,
                    metadata=receiver.agent_metadata,
                    bases={PEER_STAGING_KEY: dst.get_ptr()},
                    devices={PEER_STAGING_KEY: device},
                )
                mgr._peers[name] = SimpleNamespace(remote=remote)
                mgr.decode_kv_args_table[name] = SimpleNamespace(
                    decode_tp_rank=rank,
                    decode_tp_size=2,
                    staging_base_ptr=dst.get_ptr(),
                    requires_dcp_relayout=False,
                )
                reqs.append(SimpleNamespace(agent_name=name, dst_kv_indices=pages))
                dests.append(dst)
            torch.cuda.set_device(0)
            views = mgr._staging_views(
                src,
                SimpleNamespace(prefill_kv_indices=pages, index_slice=slice(0, 2)),
                reqs,
            )
            handles = []
            for rank, req in enumerate(reqs):
                view = views[req.agent_name]
                offset = view.get_ptr() - src.get_ptr()
                self.assertEqual(offset, rank * size)
                (handle,) = mgr.send_kvcache_staged(
                    req.agent_name,
                    pages,
                    guard,
                    size,
                    rank,
                    2,
                    page_size * head_dim,
                    staging_buffer=view,
                    src_offset=offset,
                )
                handles.append(handle)
            deadline = time.monotonic() + 15
            for handle in handles:
                while (result := agents[0].status(handle)).status is Status.PENDING:
                    self.assertLess(time.monotonic(), deadline, "NIXL WRITE timed out")
                    time.sleep(0)
                self.assertIs(result.status, Status.DONE, result.reason)
            for rank, dst in enumerate(dests):
                torch.cuda.set_device(dst.gpu_id)
                self.assertTrue((dst.buffer[:guard] == 255).all().item())
                self.assertTrue((dst.buffer[-guard:] == 255).all().item())
                out = [
                    torch.full(
                        (6, 1, head_dim), 255, dtype=torch.uint8, device=dst.device
                    )
                    for _ in kv
                ]
                dest_pages = torch.tensor([1, 2], device=dst.device)
                scatter_staging_to_kv(
                    dst.buffer[guard:-guard],
                    out[:1],
                    out[1:],
                    dest_pages,
                    page_size,
                    1,
                    2,
                    rank,
                    2,
                )
                for data, received in zip(kv, out):
                    expected = torch.full_like(received, 255)
                    expected[2:6, 0] = data[tokens, rank].to(dst.device)
                    self.assertTrue(torch.equal(received, expected))


if __name__ == "__main__":
    unittest.main()
