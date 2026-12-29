"""Every Ulysses path of USPAttention gives the same bytes with the exchange
pipelined over head groups as with the sequential exchange.

The pipeline only engages on a same-host Ulysses group with peer-to-peer access,
so nothing in the single-GPU suite reaches it. Runs on 2 ranks, and on 4 when
four GPUs are visible; the collective (NCCL/RCCL) head-group pipeline runs on 4
ranks on any platform, the SDMA one on 2 on ROCm:

    pytest -v python/sglang/multimodal_gen/test/single_test_file/test_usp_pipelined_attention_multi_gpu.py
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.utils import get_hip_version
from sglang.test.test_utils import CustomTestCase


def _worker() -> int:
    import torch.distributed as dist

    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1, sp_size=world, ulysses_degree=world
    )

    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
        IPC_A2A,
    )
    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
        IPC_A2A_MULTI,
    )
    from sglang.multimodal_gen.runtime.layers.attention.layer import (
        PIPELINED_ATTENTION_BACKENDS,
        USPAttention,
    )
    from sglang.multimodal_gen.runtime.layers.attention.parallel import usp
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.server_args import set_global_server_args
    from sglang.multimodal_gen.test.unit.conftest import _make_unit_server_args

    set_global_server_args(_make_unit_server_args())
    peers = [d for d in range(world) if d != rank]
    if not all(torch.cuda.can_device_access_peer(rank, d) for d in peers):
        print("SKIP no peer-to-peer access between the devices", flush=True)
        return 0

    heads, kv_heads, dim, s_local, n_rep = 16, 8, 64, 96, 24
    failures, ran = [], []
    verified_varlen = False
    backends = [b for b in PIPELINED_ATTENTION_BACKENDS]

    def shard(batch, rows, h, seed):
        torch.manual_seed(seed)  # identical full tensors on every rank
        full = torch.randn(batch, rows * world, h, dim, device="cuda").bfloat16()
        return full[:, rank * rows : (rank + 1) * rows].contiguous()

    def replicated(batch, rows, h, seed):
        torch.manual_seed(seed)
        return torch.randn(batch, rows, h, dim, device="cuda").bfloat16()

    def both(label, call):
        """`call()` sequentially and pipelined (two forced groups) must agree."""
        outs = []
        for groups in (0, 2):
            envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = groups
            with torch.inference_mode(), set_forward_context(0, None, None):
                outs.append(call())
        envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = -1
        if not torch.equal(outs[0], outs[1]):
            failures.append(label)
        ran.append(label)

    def filled(label, layer, q, k, v):
        """q/k written into the exchange blocks by fill_all (copies here) must give
        the sequential exchange's bits."""

        def fill_all(blocks, part):
            rows = (q, k)[part][0]
            for head_start, head_count, *dst in blocks:
                dst[part].copy_(rows[:, head_start : head_start + head_count])

        outs = []
        for groups, call in (
            (0, lambda: layer(q, k, v)),
            (2, lambda: layer.forward_qk_filled(q, k, v, fill_all)),
        ):
            envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = groups
            with torch.inference_mode(), set_forward_context(0, None, None):
                outs.append(call())
        envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = -1
        if outs[1] is None or not torch.equal(outs[0], outs[1]):
            failures.append(label)
        ran.append(label)

    for backend in backends:
        try:
            layer = USPAttention(
                num_heads=heads,
                head_size=dim,
                causal=False,
                required_attention_backend=backend,
                prefix=f"test.{backend.name}",
            )
        except Exception as e:  # noqa: BLE001 - a backend this GPU cannot build
            print(f"backend {backend.name} unavailable here: {e}", flush=True)
            continue
        if layer.backend is not backend:
            print(
                f"backend {backend.name} resolved to {layer.backend.name}", flush=True
            )
            continue
        name = backend.name
        for batch in (1, 2):
            q, k, v = (shard(batch, s_local, heads, 10 + i) for i in range(3))
            both(f"{name} dense b{batch}", lambda: layer(q, k, v))
            if batch == 1:
                filled(f"{name} q/k filled exchange", layer, q, k, v)

            lengths = [s_local] + [s_local - 1] * (world - 1)
            local = tuple(t[:, : lengths[rank]].contiguous() for t in (q, k, v))
            checked = len(IPC_A2A_MULTI.verified)
            both(f"{name} varlen b{batch}", lambda: layer(*local, seq_lens=lengths))
            verified_varlen |= len(IPC_A2A_MULTI.verified) > checked

            rep = [replicated(batch, n_rep, heads, 20 + i) for i in range(3)]
            joined = [torch.cat([r, t], dim=1) for r, t in zip(rep, (q, k, v))]
            both(
                f"{name} replicated prefix b{batch}",
                lambda: layer(*joined, num_replicated_prefix=n_rep),
            )
            mask = torch.ones(batch, n_rep + s_local, dtype=torch.bool, device="cuda")
            mask[:, n_rep // 2 : n_rep] = False  # padded text tokens
            both(
                f"{name} replicated prefix + key mask b{batch}",
                lambda: layer(*joined, num_replicated_prefix=n_rep, attn_mask=mask),
            )
            trailing = [torch.cat([t, r], dim=1) for r, t in zip(rep, (q, k, v))]
            both(
                f"{name} replicated suffix b{batch}",
                lambda: layer(*trailing, num_replicated_suffix=n_rep),
            )
            k_rep, v_rep = (replicated(batch, n_rep, heads, 30 + i) for i in range(2))
            both(
                f"{name} replicated KV prefix b{batch}",
                lambda: layer.forward_with_replicated_kv_prefix(q, k_rep, v_rep, k, v),
            )
            key_mask = torch.ones(batch, s_local, dtype=torch.bool, device="cuda")
            key_mask[:, -s_local // 4 :] = rank % 2 == 0  # ragged across ranks
            both(
                f"{name} gathered key mask b{batch}",
                lambda: layer(q, k, v, attn_mask=key_mask),
            )
        if name == "DYNAMIC_CUDNN_SDPA" and torch.cuda.get_device_capability()[0] >= 10:
            # FA4 in place of cuDNN: every group attends straight into the output rows
            layer.attn_impl._use_cudnn_sdpa = lambda *args: False
            q, k, v = (shard(1, s_local, heads, 60 + i) for i in range(3))
            both(f"{name} FA4 into dense b1", lambda: layer(q, k, v))
            filled(f"{name} FA4 into q/k filled exchange", layer, q, k, v)
            del layer.attn_impl._use_cudnn_sdpa
        gqa = USPAttention(
            num_heads=heads,
            head_size=dim,
            num_kv_heads=kv_heads,
            causal=False,
            required_attention_backend=backend,
            prefix=f"test.gqa.{backend.name}",
        )
        q = shard(1, s_local, heads, 40)
        k, v = (shard(1, s_local, kv_heads, 41 + i) for i in range(2))
        both(f"{name} GQA dense", lambda: gqa(q, k, v))

        # the first call of a shape checks the pipeline against a sequential
        # exchange on per-call buffers: no staging sized for it stays behind
        usp.drop_a2a_staging_buffers()
        IPC_A2A.drop_staging()
        checked = len(IPC_A2A_MULTI.verified)
        q, k, v = (shard(1, 2 * s_local, heads, 50 + i) for i in range(3))
        envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = 2
        with torch.inference_mode(), set_forward_context(0, None, None):
            layer(q, k, v)
        envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = -1
        if len(IPC_A2A_MULTI.verified) != checked + 1:
            failures.append(f"{name}: a new shape was not checked")
        if usp._A2A_STAGING_BUFFERS or IPC_A2A.staging:
            failures.append(
                f"{name}: the first-sight check left sequential staging behind "
                f"({list(usp._A2A_STAGING_BUFFERS)}, {len(IPC_A2A.staging)} IPC pairs)"
            )

        # a new shape the pool already covers is checked the same way, but
        # keeps the pool (each rank has room for both) instead of re-sharing
        # every buffer over IPC
        pool = IPC_A2A_MULTI.pools.get(torch.bfloat16)
        checked = len(IPC_A2A_MULTI.verified)
        q, k, v = (shard(1, s_local + 32, heads, 70 + i) for i in range(3))
        envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = 2
        with torch.inference_mode(), set_forward_context(0, None, None):
            layer(q, k, v)
        envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS = -1
        if len(IPC_A2A_MULTI.verified) != checked + 1:
            failures.append(f"{name}: a new shape within the pool was not checked")
        if pool is None or IPC_A2A_MULTI.pools.get(torch.bfloat16) is not pool:
            failures.append(f"{name}: a first sight within the pool rebuilt it")
        if usp._A2A_STAGING_BUFFERS or IPC_A2A.staging:
            failures.append(
                f"{name}: the in-pool first-sight check left sequential staging behind"
            )

    # a comparison where every arm quietly fell back would pass while testing
    # nothing: the pipeline must have run and verified every layout
    if not ran:
        failures.append("no pipelined backend could be built")
    if not verified_varlen:
        failures.append("no uneven shard layout reached the IPC pipeline")
    if IPC_A2A_MULTI.mismatched:
        failures.append(
            f"pipeline disagreed with the sequential exchange: {IPC_A2A_MULTI.mismatched}"
        )
    if len(IPC_A2A_MULTI.verified) < len({label.split(" b")[0] for label in ran}):
        failures.append(
            f"pipeline verified {len(IPC_A2A_MULTI.verified)} layouts for {len(ran)} cases"
        )

    verdict = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(verdict)
    if failures:
        print(f"rank{rank} MISMATCH: {failures}", flush=True)
    if rank == 0:
        print(f"ran: {ran}", flush=True)
        print(
            f"USP_PIPELINE_PARITY {'FAIL' if verdict.item() else 'PASS'} world={world}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if verdict.item() else 0


def _collective_worker(sdma: bool = False) -> int:
    """The head-group pipeline against the sequential packed exchange."""
    import torch.distributed as dist

    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1, sp_size=world, ulysses_degree=world
    )
    from sglang.multimodal_gen.runtime.distributed.device_communicators.mori_ulysses import (
        MORI_ULYSSES,
    )
    from sglang.multimodal_gen.runtime.layers.attention.parallel import usp

    if sdma:
        envs.SGLANG_DIFFUSION_IPC_A2A_MULTI = True

    def attend(q, k, v):
        # head-independent but row-order dependent, like attention
        return torch.cumsum(q.float() * k.flip(0).float(), dim=0).to(q.dtype) + v

    rows, dim = 37, 128
    failures = []
    for heads_per_rank in (8, 14):
        heads = heads_per_rank * world
        torch.manual_seed(rank)
        qkv = torch.randn(rows, 3 * heads * dim, device="cuda").bfloat16()
        # q/k/v are views of a fused projection, as in MiniMax-H3
        q, k, v = (t.view(rows, heads, dim) for t in qkv.split(heads * dim, dim=-1))
        with torch.inference_mode():
            gathered = usp._usp_input_all_to_all_packed_qkv(q, k, v)
            ref = usp._usp_output_all_to_all(attend(*gathered)[None], head_dim=2)[0]
            for groups in (2, heads_per_rank // 2):
                out = usp.ulysses_head_group_pipelined_attention(
                    q, k, v, attend, groups
                )
                if not torch.equal(out, ref):
                    failures.append(f"{heads_per_rank} heads/rank, {groups} groups")
    if sdma and MORI_ULYSSES.op is None:
        failures.append("the SDMA pipeline fell back to RCCL")

    verdict = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(verdict)
    if failures:
        print(f"rank{rank} MISMATCH: {failures}", flush=True)
    if rank == 0:
        print(
            f"USP_PIPELINE_PARITY {'FAIL' if verdict.item() else 'PASS'} world={world}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if verdict.item() else 0


class TestUspPipelinedAttentionMultiGpu(CustomTestCase):
    def _run(self, world: int, port: int, worker: str = "--worker"):
        if worker == "--worker" and not current_platform.is_cuda():
            self.skipTest("the copy-engine pipeline is CUDA-only")
        if torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} GPUs")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={world}",
                f"--master-port={port}",
                __file__,
                worker,
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        print(proc.stdout if proc.returncode else proc.stdout[-4000:])
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        self.assertEqual(proc.returncode, 0, "pipelined USPAttention diverged")
        if "SKIP" not in proc.stdout:
            self.assertIn(f"USP_PIPELINE_PARITY PASS world={world}", proc.stdout)

    def test_two_ranks_match_sequential_bitwise(self):
        self._run(2, 29547)

    def test_four_ranks_match_sequential_bitwise(self):
        self._run(4, 29557)

    def test_collective_pipeline_matches_sequential_bitwise(self):
        self._run(4, 29567, worker="--collective-worker")

    def test_sdma_pipeline_matches_sequential_bitwise(self):
        if get_hip_version() < (7, 14):
            self.skipTest("the SDMA pipeline needs HIP 7.14")
        pytest.importorskip("mori.ops.ulysses_a2a")
        self._run(2, 29577, worker="--sdma-worker")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker())
    if "--collective-worker" in sys.argv:
        raise SystemExit(_collective_worker())
    if "--sdma-worker" in sys.argv:
        raise SystemExit(_collective_worker(sdma=True))
    raise SystemExit(pytest.main([__file__, "-v"]))
