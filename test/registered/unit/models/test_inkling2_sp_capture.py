"""Inkling2 prefill SP with auxiliary hidden-state captures (DSpark's draft features): a step that SP applies to
takes the SP path while the forward collects captures, and every rank returns the full-row path's final hidden and
packed captures, bitwise. Without captures the SP path returns the final hidden alone, as before.

CPU: each rank is a thread, PyNccl's all-gather an exchange between them. The model is built through its
constructor from a tiny config; its layers, attention residual and norm are row-wise stand-ins, so a rank's window
computes its rows as the full-row path does. The window layout is inkling2_sp_hip's own; the last rank's block pads
(T % W != 0)."""

import contextlib
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.configs.inkling2 import Inkling2ModelConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import inkling2
from sglang.srt.models.inkling_common import inkling2_sp_hip
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN, LAYERS = 8, 3
TOKENS = inkling2_sp_hip.MIN_TOKENS + 1


class _Exchange:
    """PyNccl's all_gather across the rank threads."""

    def __init__(self, world):
        self.barrier = threading.Barrier(world, timeout=30)
        self.blocks = [None] * world


class _RankNccl:
    def __init__(self, exchange, rank):
        self.exchange, self.rank = exchange, rank
        self.gathers = 0

    def change_state(self, enable):
        return contextlib.nullcontext()

    def all_gather(self, out, block):
        self.gathers += 1
        exchange = self.exchange
        exchange.blocks[self.rank] = block.clone()
        exchange.barrier.wait()
        out.copy_(torch.cat(exchange.blocks))
        exchange.barrier.wait()  # every rank has read the blocks before the next gather writes them


class _Layer(nn.Module):
    """Row-wise: the residual partial scaled and shifted by the layer's own constant."""

    def __init__(self, index):
        super().__init__()
        self.index = index
        self.mlp = SimpleNamespace(experts=SimpleNamespace(aiter_moe=object()))

    def forward(self, state, positions, forward_batch):
        state.partial = state.partial * 0.5 + (self.index + 1)


class _AttnRes(nn.Module):
    def compute_output(self, blocks, partial):
        return partial * 3


class _Norm(nn.Module):
    def forward(self, x):
        return x - 1


def _model(sp_prefill, layers_to_capture):
    config = Inkling2ModelConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=HIDDEN,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_layers_per_attn_res_block=1,
        vocab_size=8,
        padded_vocab_size=8,
    )
    # Captures take lm_head's dtype, as when the checkpoint loads in bfloat16.
    with set_default_torch_dtype(torch.bfloat16):
        model = inkling2.Inkling2CausalLLM(config, None, "")
    model.layers = nn.ModuleList(_Layer(i) for i in range(LAYERS))
    model.attn_res, model.norm = _AttnRes(), _Norm()
    model.layers_to_capture = list(layers_to_capture)
    model.sp_prefill = sp_prefill
    return model


def _batch(comms=None):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, aux_hidden_states_buffer=None, comms=comms
    )


# One sequence of TOKENS rows, no conv-state slots to sync: the window layout only.
_CONV_META = SimpleNamespace(
    precomputed=dict(
        si=torch.zeros(TOKENS, dtype=torch.long),
        safe_idx=None,
        cache_mask=None,
        cu=torch.tensor([0, TOKENS]),
    ),
    query_start_loc=torch.tensor([0, TOKENS], dtype=torch.int32),
    cache_indices=torch.tensor([0]),
    track_conv_indices=None,
)


class TestSpPrefillCaptures(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")

    def _run(self, world, layers_to_capture):
        x = torch.randn((TOKENS, HIDDEN), generator=torch.Generator().manual_seed(0))
        positions = torch.arange(TOKENS)
        captures = bool(layers_to_capture)
        steps = []

        @contextlib.contextmanager
        def step(forward_batch, tokens, conv_meta):
            sp = inkling2_sp_hip._build_step(
                forward_batch.comms, tokens, conv_meta, None, None
            )
            steps.append(sp)
            yield sp

        backend = SimpleNamespace(conv_state_metadata=lambda layer, batch: _CONV_META)
        # The stand-in layers gather no MoE parts, so any rows per rank serve.
        sp_comms = SimpleNamespace(max_tokens=2 * TOKENS, world=world, rows_multiple=1)
        with (
            mock.patch.object(inkling2_sp_hip, "_COMMS", sp_comms),
            mock.patch.object(inkling2_sp_hip, "step", step),
            mock.patch.object(inkling2, "get_attn_backend", lambda: backend),
        ):
            want = _model(False, layers_to_capture)(None, positions, _batch(), x)
            self.assertEqual(steps, [])
            exchange = _Exchange(world)
            ranks = [
                SimpleNamespace(
                    world=world, rank=r, pynccl=_RankNccl(exchange, r), max_tokens=0
                )
                for r in range(world)
            ]
            # Built before any rank runs: construction sets the process-wide default dtype.
            models = [_model(True, layers_to_capture) for _ in ranks]
            with ThreadPoolExecutor(world) as pool:
                futures = [
                    pool.submit(model, None, positions, _batch(comms), x)
                    for model, comms in zip(models, ranks)
                ]
                got = [f.result() for f in futures]

        self.assertEqual(len(steps), world, "every rank takes the SP path")
        for comms, out in zip(ranks, got):
            # one gather per capture before a layer, one for the final hidden
            self.assertEqual(comms.pynccl.gathers, max(1, len(layers_to_capture)))
            if captures:
                self.assertIsInstance(out, tuple)
                self.assertTrue(torch.equal(out[0], want[0]), f"rank {comms.rank}")
                self.assertEqual(out[1].dtype, torch.bfloat16)
                self.assertTrue(torch.equal(out[1], want[1]), f"rank {comms.rank}")
            else:
                self.assertIsInstance(out, torch.Tensor)
                self.assertTrue(torch.equal(out, want), f"rank {comms.rank}")

    def test_sp_prefill_collects_captures(self):
        for world, layers_to_capture in [
            (2, [0, 2, LAYERS]),
            (4, [1, LAYERS]),
            (2, []),
        ]:
            with self.subTest(world=world, layers_to_capture=layers_to_capture):
                self._run(world, layers_to_capture)


if __name__ == "__main__":
    unittest.main()
