"""Kimi-K3.1's gfx950 post-MoE junction (SGLANG_OPT_K3_MOE_AR_JUNCTION) replaces TP8
collectives, so every rank must take or decline it alike, from shapes and the batch mode
only, before any communication; and its Python constants must match the kernel's."""

import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication import k3_moe_ar_junction_hip as junction_ops
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.models.kimi_k3_amd import moe as moe_mod
from sglang.srt.runtime_context import get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

H, L = junction_ops.HIDDEN_SIZE, junction_ops.LATENT_SIZE
_KERNEL = (
    Path(junction_ops.__file__).parents[2]
    / "jit/csrc/kimi_k3/comm/moe_ar_junction_hip.cuh"
)


def _moe_hip(*, junction=object(), max_tokens=384, gather_ok=True, latent=L):
    hip = object.__new__(moe_mod.KimiK3MoEHip)
    hip.moe = SimpleNamespace(
        moe_hidden_size=latent,
        routed_expert_norm=SimpleNamespace(weight=torch.empty(L, dtype=torch.bfloat16)),
    )
    hip._fused_latent_tail_eligible = True
    hip.next_attn_read = SimpleNamespace(
        junction=junction,
        max_tokens=max_tokens,
        bank=SimpleNamespace(require=lambda: object()),
        writes_block=False,
    )
    hip.gather_ok = gather_ok
    return hip


def _takes(hip, rows, *, dtype=torch.bfloat16, prefix="ok", hidden_size=H):
    hidden = torch.empty(rows, hidden_size, dtype=dtype)
    if prefix == "ok":
        prefix = torch.empty(rows, hidden_size, dtype=torch.bfloat16)
    stub = SimpleNamespace(gather_covers=lambda *a: hip.gather_ok)
    with (
        patch.object(moe_mod, "k3_moe_ar_junction_hip", junction_ops, create=True),
        patch.object(moe_mod, "attn_residual_hip", stub, create=True),
    ):
        return hip._junction_takes(hidden, prefix) is not None


class TestJunctionDecline(CustomTestCase):
    def test_default_off(self):
        self.assertFalse(envs.SGLANG_OPT_K3_MOE_AR_JUNCTION.get())

    def test_takes_decode_up_to_the_kernel_rows(self):
        hip = _moe_hip()
        self.assertTrue(_takes(hip, 1))
        self.assertTrue(_takes(hip, junction_ops.MAX_ROWS))
        self.assertFalse(_takes(_moe_hip(max_tokens=1000), junction_ops.MAX_ROWS + 1))
        self.assertFalse(_takes(_moe_hip(max_tokens=192), 193))

    def test_declines_uncovered_batches(self):
        hip = _moe_hip()
        self.assertFalse(_takes(_moe_hip(junction=None), 16))
        self.assertFalse(_takes(_moe_hip(gather_ok=False), 16))
        self.assertFalse(_takes(hip, 16, dtype=torch.float32))
        # the kernels are built for Kimi-K3.1's hidden 7168 and latent 3584 only
        self.assertFalse(_takes(hip, 16, hidden_size=4096))
        self.assertFalse(_takes(_moe_hip(latent=2048), 16))
        self.assertFalse(_takes(hip, 16, prefix=None))
        # the gather reads the prefix with the shared output's row stride
        strided = torch.empty(16, 2 * H, dtype=torch.bfloat16)[:, :H]
        self.assertFalse(_takes(hip, 16, prefix=strided))

    def test_decision_ignores_the_prefix_address(self):
        # A pointer test could differ across ranks, and a rank declining alone leaves the
        # others spinning in the pull; the gather's alignment is asserted where it runs.
        flat = torch.empty(16 * H + 1, dtype=torch.bfloat16)
        unaligned = flat[1:].view(16, H)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)
        self.assertTrue(_takes(_moe_hip(), 16, prefix=unaligned))

    def test_declines_prefill(self):
        hip = _moe_hip()
        for mode, taken in (
            (ForwardMode.EXTEND, False),
            (ForwardMode.MIXED, False),
            (ForwardMode.DRAFT_EXTEND_V2, False),
            (ForwardMode.IDLE, False),
            (ForwardMode.DECODE, True),
            (ForwardMode.TARGET_VERIFY, True),
        ):
            batch = SimpleNamespace(forward_mode=mode)
            with get_forward().scoped(forward_batch=batch):
                self.assertEqual(_takes(hip, 32), taken, mode)
        # a prefill graph's capture publishes no batch
        with prefill_graph_scope(full_graph=False):
            self.assertFalse(_takes(hip, 32))


class TestJunctionKernelContract(CustomTestCase):
    def test_python_constants_match_the_kernel(self):
        src = _KERNEL.read_text()
        consts = dict(re.findall(r"\b(k\w+) = (\d+)", src))
        self.assertEqual(int(consts["kMaxRows"]), junction_ops.MAX_ROWS)
        self.assertEqual(int(consts["kL"]), L)
        self.assertEqual(int(consts["kH"]), H)
        self.assertEqual(int(consts["kSlice"]), junction_ops.SLICE_SIZE)
        self.assertEqual(int(consts["kMaxBlocks"]), junction_ops._MAX_BLOCKS)

    def test_peer_table_stays_on_cpu_under_a_default_device(self):
        # The host wrappers accept only a CPU table; model construction runs under a
        # default CUDA device, where a bare torch.tensor landed on the GPU.
        with torch.device("meta"):
            table = junction_ops.peer_table([[i] * 8 for i in range(5)])
        self.assertEqual(table.device.type, "cpu")
        self.assertEqual((tuple(table.shape), table.dtype), ((5, 8), torch.int64))

    def test_pull_blocks_stay_in_the_flag_slots(self):
        for rows in range(junction_ops.PULL_MIN_ROWS, junction_ops.MAX_ROWS + 1):
            self.assertTrue(24 <= junction_ops.pull_blocks(rows) <= 32)
        self.assertTrue(junction_ops.uses_pull(junction_ops.PULL_MIN_ROWS))
        self.assertFalse(junction_ops.uses_pull(junction_ops.PULL_MIN_ROWS - 1))

    def test_unit_sq_makes_the_gather_rms_exactly_one(self):
        # the gather's inv_rms = 1 / sqrt(sum_k sq[k, t] / 3584 + tail_eps), tail_eps 0
        sq = junction_ops.make_unit_sq(200, torch.device("cpu"))
        self.assertEqual(tuple(sq.shape), (7, 200))
        inv_rms = 1.0 / torch.sqrt(sq.sum(0) / L + 0.0)
        self.assertTrue(torch.equal(inv_rms, torch.ones(200)))


def _model(num_layers=3):
    def layer():
        return SimpleNamespace(
            mlp=SimpleNamespace(_hip=SimpleNamespace(next_attn_read=None)),
            _ffn_writes_stream=True,
            _sp_moe=False,
            self_attention_res_proj=object(),
            self_attention_res_norm=object(),
            input_layernorm=object(),
            is_block_write_layer=False,
        )

    return SimpleNamespace(
        attn_bank=object(),
        layers=[layer() for _ in range(num_layers)],
        start_layer=0,
        end_layer=num_layers,
        config=object(),
    )


class TestJunctionLink(CustomTestCase):
    def _link(self, created):
        model = _model()
        made = []

        def make():
            made.append(1)
            return created

        with (
            patch.object(moe_mod, "_moe_hip", lambda layer: layer.mlp._hip),
            patch.object(moe_mod, "_ll_comm", lambda: object()),
            patch.object(moe_mod, "is_kimi_k31", lambda config: True),
            patch.object(moe_mod, "_moe_ar_junction_comm", make),
            patch.object(moe_mod, "k3_moe_ar_junction_hip", junction_ops, create=True),
        ):
            moe_mod.link_column_tails_hip(model)
        reads = [layer.mlp._hip.next_attn_read for layer in model.layers[:-1]]
        return made, {r.junction for r in reads}

    def test_off_makes_no_communicator(self):
        made, junctions = self._link(object())
        self.assertEqual((made, junctions), ([], {None}))

    def test_on_hands_every_tail_the_communicator(self):
        comm = object()
        with envs.SGLANG_OPT_K3_MOE_AR_JUNCTION.override(True):
            made, junctions = self._link(comm)
        self.assertEqual((made, junctions), ([1], {comm}))


if __name__ == "__main__":
    unittest.main()
