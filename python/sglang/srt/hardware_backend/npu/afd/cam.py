"""A3 Push CAM. The native package supplies operators only, no vLLM runtime.

The separate CAM group consists of A sources followed by F shards. SGLang
owns any TP token slicing and restoration. Each nonempty slice is one CAM
source (wire TP=1), so PA and DA may have different TP widths.
"""

import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d as c10d

IDLE_CHECK_SECONDS = 120


def load_ops():
    root = Path(os.environ["SGLANG_NPU_AFD_OPS"])
    (ext,) = root.glob("_C_ascend*.so")
    torch.ops.load_library(str(ext))
    ops = torch.ops.afd_ascend
    for name in ("dispatch_send", "dispatch_recv", "combine_send", "combine_recv"):
        getattr(ops, "afd_async_" + name)
    return ops


def open_cam(cfg, shape, rank):
    if cfg.transport == "camp2p":
        from .camp2p import SyncCAM

        return SyncCAM(cfg, shape, rank)
    if cfg.executor == "mega":
        from .mega import MegaCAM

        return MegaCAM(cfg, shape, rank)
    return CAM(cfg, shape, rank)


class CAM:
    def __init__(self, cfg, shape, rank):
        self.cfg, self.shape, self.rank = cfg, shape, rank
        # BATCH_SIZE_FACTOR is a process-wide native ABI knob. Default to
        # a power of two that covers even a fully skewed dispatch.
        rows = cfg.max_tokens * shape.topk
        if rows > 262144:
            raise ValueError("CAM capacity exceeded")
        os.environ.setdefault(
            "BATCH_SIZE_FACTOR", str((1 << (rows - 1).bit_length()) / 262144)
        )
        self.ops = load_ops()
        size = cfg.attention + cfg.ffn
        if not 0 <= rank < size:
            raise ValueError("AFD rank out of range")
        # In the worst case every selected expert is on the same F rank.
        local_experts = cfg.experts_per_rank(shape.experts)
        if int(
            262144 * float(os.getenv("BATCH_SIZE_FACTOR", "1"))
        ) < cfg.max_tokens * min(shape.topk, local_experts):
            raise ValueError(
                "BATCH_SIZE_FACTOR too small for one maximum-size CAM dispatch"
            )
        timeout = timedelta(seconds=cfg.timeout)
        host, port = cfg.address.rsplit(":", 1)
        # Other ranks publish their contract below, which also acts as a
        # startup barrier. A standby FFN should only dial the new store once
        # the listening socket exists, avoiding TCPStore retry backoff.
        if cfg.elastic_dir:
            from .elastic import rendezvous_store

            self.store = rendezvous_store(cfg, shape, rank, timeout)
        else:
            self.store = dist.TCPStore(host, int(port), size, rank == 0, timeout)
        store = dist.PrefixStore("sglang_afd", self.store)
        signature = (
            cfg.signature(shape)
            + "|close-ack|"
            + "|".join(
                os.environ.get(key, "")
                for key in ("BATCH_SIZE_FACTOR", "HCCL_BUFFSIZE")
            )
        )
        if store.add(f"owner/{rank}", 1) != 1:
            raise ValueError(f"Duplicate AFD rank {rank}")
        store.set(f"cfg/{rank}", signature)
        for peer in range(size):
            if store.get(f"cfg/{peer}").decode() != signature:
                raise ValueError(f"Incompatible CAM config on rank {peer}")
        # This world crosses independent SGLang and FFN processes. A subgroup
        # of the SGLang default world cannot include ranks from another job.
        self._connect(store, port, timeout)
        self.anchor = torch.zeros(1, dtype=torch.bfloat16, device="npu")
        self.args = torch.empty(1, dtype=torch.float16, device="npu")
        self.common = (
            shape.hidden,
            shape.topk,
            cfg.ffn,
            cfg.attention,
            local_experts,
            rank,
            size,
        )
        self._barrier = store
        self.fence("initialized")
        self._warmup()

    @staticmethod
    def _group(store, size, rank, name, timeout):
        group, _ = c10d._new_process_group_helper(
            size,
            rank,
            [],
            dist.Backend("hccl"),
            store,
            group_name=name,
            timeout=timeout,
        )
        c10d._world.pg_group_ranks[group] = {i: i for i in range(size)}
        return group

    def _connect(self, store, port, timeout):
        self.pg = self._group(
            store,
            self.cfg.attention + self.cfg.ffn,
            self.rank,
            f"sglang_afd_{port}",
            timeout,
        )
        backend = self.pg._get_backend(torch.device("npu"))
        self.name = backend.get_hccl_comm_name(self.rank, init_comm=True)

    def send_probe(self, layer):
        s = self.shape
        x = self.anchor.new_ones((1, s.hidden))
        ids = torch.arange(s.topk, dtype=torch.int32, device=x.device).view(1, -1)
        weights = torch.full(
            ids.shape, 1.0 / s.topk, device=x.device, dtype=torch.float32
        )
        return x, self.combine(self.dispatch(layer, x, ids, weights))

    def _warmup(self):
        # The first MC2 launch materializes windows on every peer. P cannot
        # wait for D to receive real KV before D has joined that first launch.
        if self.rank < self.cfg.attention:
            x, y = self.send_probe(0)
            torch.testing.assert_close(y, x, rtol=0.02, atol=0.02)
        else:

            def echo(x, scale, counts, info):
                return (x.float() * scale[:, None]).bfloat16()

            for _ in range(self.cfg.attention):
                self.transaction(echo)
        torch.npu.synchronize()
        self.fence("ready")

    def fence(self, tag):
        self._barrier.set(f"{tag}/{self.rank}", "1")
        self._barrier.wait(
            [f"{tag}/{i}" for i in range(self.cfg.attention + self.cfg.ffn)]
        )

    def source_fence(self, tag):
        self._barrier.set(f"{tag}/{self.rank}", "1")
        self._barrier.wait([f"{tag}/{i}" for i in range(self.cfg.attention)])

    def dispatch(self, layer, x, ids, weights):
        if not 0 < len(x) <= self.cfg.max_tokens or x.dtype != torch.bfloat16:
            raise ValueError("CAM needs 1..max_tokens BF16 rows")
        if (
            x.shape != (len(x), self.shape.hidden)
            or ids.shape != (len(x), self.shape.topk)
            or ids.shape != weights.shape
        ):
            raise ValueError("bad CAM dispatch shape")
        self.ops.afd_async_dispatch_send(
            x.contiguous(),
            ids,
            self.args,
            0,
            self.cfg.max_tokens,
            len(x),
            *self.common,
            layer,
            1,
            1,
            self.name,
        )
        return ids, weights

    def combine(self, pending):
        ids, weights = pending
        return self.ops.afd_async_combine_recv(
            self.anchor, ids, weights, self.args, 0, len(ids), *self.common, self.name
        )

    def transaction(self, executor):
        x, scale, info, counts = self.ops.afd_async_dispatch_recv(
            self.anchor,
            self.args,
            0,
            self.cfg.max_tokens,
            *self.common,
            1,
            1,
            self.name,
        )
        out = executor(x, scale, counts, info)
        self.ops.afd_async_combine_send(
            out,
            self.args,
            info,
            0,
            self.cfg.max_tokens,
            *self.common,
            1,
            self.name,
        )
        return info

    def close(self):
        torch.npu.synchronize()
        self._close_groups(self.pg)

    def _close_groups(self, *groups):
        self.fence("done")
        for group in groups:
            if group is not None:
                dist.destroy_process_group(group)
        # Rank 0 owns the TCPStore. A peer can publish "done" and still
        # be waiting for the reply when rank 0 drops the last server handle.
        if self.rank == 0:
            size = self.cfg.attention + self.cfg.ffn
            self._barrier.wait([f"closed/{i}" for i in range(1, size)])
        else:
            self._barrier.set(f"closed/{self.rank}", "1")
