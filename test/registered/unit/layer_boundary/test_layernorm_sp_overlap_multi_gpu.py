"""An overlapped LayerNorm SP pass (srt/layers/layernorm_sp_overlap) on two GPUs: a toy
layer stack that runs in two token blocks, with the copy-engine collectives of one under
the compute of the other, leaves on every rank the rows of the same stack run at once, and
a small GLM-5.3-Flash computes what it does when the blocks are two passes.

Usage:
    python3 test_layernorm_sp_overlap_multi_gpu.py
"""

import json
import multiprocessing as mp
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.benchmark import model_batch
from sglang.kernels.ops.layernorm import mhc
from sglang.srt.distributed.device_communicators.pynccl_wrapper import NCCLLibrary
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.layernorm_sp_overlap import (
    MIN_NCCL_VERSION,
    CopyEngineCollectives,
    OverlappedPass,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# On ROCm an overlapped pass needs gfx950.
register_amd_ci(est_time=200, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

WORLD_SIZE = 2
HIDDEN = 4096
ROWS = 4096
STAGES = 8
# The first block's padding row is the first row of the second, whose own padding lies
# behind the pass.
CUT = 2305


# Everything below is integers under 2^24, which float32 adds exactly in any order.
def read(residual):
    return torch.remainder(residual, 17) - 8


def update(residual, output):
    return torch.remainder(residual + output, 101)


def run_stage(stage, rows, state, weight):
    """Every row's output, and the state a later block continues from."""
    if stage % 2:
        output = rows * rows
    else:
        output = torch.cumsum(rows, 0) + state
        layernorm_sp.wait_for_residual_step()
    if stage % 4 < 2:
        # Longer than a block's collectives. In the other stages those are longer.
        for _ in range(4):
            torch.mm(weight, weight)
    return output, output[-1]


def run_at_once(hidden_states, weight):
    residual = hidden_states
    for stage in range(STAGES):
        output, _ = run_stage(stage, read(residual), 0, weight)
        residual = update(residual, sum(output * (r + 1) for r in range(WORLD_SIZE)))
    return residual


def run_overlapped(rank, collectives, hidden_states, weight):
    overlap = OverlappedPass(collectives)
    windows = (collectives.attention_rows, collectives.ffn_rows)
    blocks = [
        SimpleNamespace(start=start, stop=stop, attn_metadata=[])
        for start, stop in ((0, CUT), (CUT, ROWS))
    ]
    for block in blocks:
        with overlap.communicate(block, hidden_states):
            block.residual = layernorm_sp.shard_token_rows(
                hidden_states[block.start : block.stop], group=collectives
            )
            overlap.gather(block, read(block.residual), windows[0])

    for stage in range(STAGES):
        state = 0
        for block in blocks:
            with overlap.compute(block):
                rows = windows[stage % 2][block.start : block.stop]
                output, state = run_stage(stage, rows, state, weight)
                partial = output * (rank + 1)
            with overlap.communicate(block, partial):
                output = layernorm_sp.reduce_scatter_token_rows(
                    partial, group=collectives
                )
                del partial  # The block keeps it until the side stream has read it.
                block.residual = update(block.residual, output)
                is_last = stage + 1 == STAGES
                value = block.residual if is_last else read(block.residual)
                overlap.gather(block, value, windows[(stage + 1) % 2])

    return overlap.finish(windows[STAGES % 2][:ROWS])


def worker(rank, port):
    os.environ["NCCL_CUMEM_ENABLE"] = "1"
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    group = SimpleNamespace(
        world_size=WORLD_SIZE,
        rank_in_group=rank,
        cpu_group=dist.new_group(backend="gloo"),
        device=device,
    )
    collectives = CopyEngineCollectives(group, ROWS, HIDDEN, torch.float32)
    weight = torch.rand(HIDDEN, HIDDEN, device=device)
    # Every pass gathers into the windows of the one before it.
    for index in range(3):
        numbers = torch.Generator().manual_seed(index)
        hidden_states = torch.randint(0, 101, (ROWS, HIDDEN), generator=numbers)
        hidden_states = hidden_states.to(device, torch.float32)
        rows = run_overlapped(rank, collectives, hidden_states, weight)
        expected = run_at_once(hidden_states, weight)
        assert torch.equal(rows, expected), f"rank {rank}, pass {index}"

    dist.barrier()
    dist.destroy_process_group()


# Three KDA layers with a dense FFN, and one with DSA and an MoE. With one expert per token
# the MoE adds nothing up in an order that changes between runs.
MODEL_CONFIG = {
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "vision_config": {"depth": 1, "swiglu_limit": 10.0},
    "text_config": {
        "num_hidden_layers": 4,
        "vocab_size": 1024,
        "pad_token_id": 0,
        "num_key_value_heads": 64,
        "n_routed_experts": 16,
        "num_experts_per_tok": 1,
        "swiglu_limit": 10.0,
        "gate_lower_bound": -5.0,
        "mhc": True,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_topk": 2048,
        "index_kpool": 4,
        "index_kpool_always_select_tail": True,
        "index_kpool_compress": True,
    },
}


def model_worker(rank, server_args, port_args):
    with patch.object(model_batch, "get_tokenizer"):
        runner, _, _ = model_batch._load_rank_model(
            server_args, port_args, rank, rank, set_cpu_affinity=False
        )
    # With the dummy weights, attention and FFNs would hardly change the residual.
    for seed, (name, weight) in enumerate(runner.torch_runner.model.named_parameters()):
        torch.manual_seed(seed)
        weight.data.normal_(mean=1.0 if "norm" in name else 0.0, std=0.02)

    def logits_after(prompt, pass_ends):
        runner.clear()
        [req] = model_batch.prepare_synthetic_inputs_for_latency_test(
            1, len(prompt), [prompt]
        )
        for end in pass_ends:
            req.extend_end = end
            _, logits, _ = runner.extend([req])
            req.prefix_len = end
        return logits

    def compare_with_two_passes(tokens, tolerance):
        assert layernorm_sp.runs_overlapped(ForwardMode.EXTEND, tokens)
        prompt = torch.arange(tokens).mul(37).remainder(1021).tolist()
        overlapped = logits_after(prompt, [tokens])
        with get_parallel().override(layernorm_sp_overlap_min_tokens=0):
            in_two_passes = logits_after(prompt, [tokens // 2, tokens])
        error = (overlapped - in_two_passes).abs().max().item()
        assert error <= tolerance, f"rank {rank}, {tokens} tokens: {error}"

    compare_with_two_passes(2048, tolerance=0)
    # PyTorch's mHC, as after a failure of AITER's.
    with patch.object(mhc, "_AITER_MHC_RUNTIME_DISABLED", True):
        compare_with_two_passes(2048, tolerance=0)
    # Beyond index_topk tokens the attention adds up the tokens that it selects, in an order
    # that changes between runs.
    compare_with_two_passes(4096, tolerance=0.1)


@unittest.skipIf(torch.cuda.device_count() < WORLD_SIZE, f"requires {WORLD_SIZE} GPUs")
class TestOverlappedPass(CustomTestCase):
    def setUp(self):
        if NCCLLibrary().ncclGetRawVersion() < MIN_NCCL_VERSION:
            self.skipTest("requires NCCL 2.29.2 or RCCL 2.30.4")

    def test_same_rows_as_the_pass_at_once(self):
        self.run_on_every_rank(worker, get_open_port())

    def test_model_computes_the_blocks_as_two_passes(self):
        with tempfile.TemporaryDirectory() as model_path:
            with open(os.path.join(model_path, "config.json"), "w") as f:
                json.dump(MODEL_CONFIG, f)
            server_args = ServerArgs(
                model_path=model_path,
                load_format="dummy",
                skip_tokenizer_init=True,
                dtype="bfloat16",
                tp_size=WORLD_SIZE,
                enable_layernorm_sp=True,
                layernorm_sp_overlap_min_tokens=2048,
                chunked_prefill_size=4096,
                dsa_prefill_backend="tilelang",
                dsa_decode_backend="tilelang",
                disable_cuda_graph=True,
                disable_radix_cache=True,
                max_running_requests=2,
                max_mamba_cache_size=8,
                max_total_tokens=8192,
                mem_fraction_static=0.2,
            )
            server_args.resolve_once()
            port_args = PortArgs.init_new(server_args)
            self.run_on_every_rank(model_worker, server_args, port_args)

    def run_on_every_rank(self, target, *args):
        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(target=target, args=(rank, *args)) for rank in range(WORLD_SIZE)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=300)
            # When one rank has failed the other waits for it in a collective.
            if p.exitcode != 0:
                for other in procs:
                    other.kill()
        self.assertEqual([p.exitcode for p in procs], [0] * WORLD_SIZE)


if __name__ == "__main__":
    unittest.main()
