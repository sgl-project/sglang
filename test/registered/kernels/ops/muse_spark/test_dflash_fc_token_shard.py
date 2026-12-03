"""DFlash context projection on a sequence-parallel Muse Spark target's token shards
(SGLANG_ROCM_MUSE_DFLASH_FC_TOKEN_SHARD): each rank projects its rows of the packed captures
(DFlash2DraftModel.project_context_shard), the target gathers the projected rows, and project_target_hidden only
applies the norm to them."""

import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.models import dflash
from sglang.srt.models.dflash import DFlash2DraftModel
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

_OUT, _IN = 64, 5 * 64


class _RowRMSNorm(nn.Module):
    # Depends on the whole row, so a norm applied to the captures instead of the projection changes the result.
    def forward(self, x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-5)).to(x.dtype)


class _NoGather:
    def all_gather(self, x, dim=-1):
        raise AssertionError("the draft must not all-gather here")


def _fc():
    torch.manual_seed(0)
    return nn.Linear(_IN, _OUT, bias=False).to(torch.bfloat16)


def _draft(fc):
    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(model)
    model.fc = fc
    model.hidden_norm = _RowRMSNorm()
    model.token_shards_context_fc = True
    model.context_projected_by_target = False
    model.quantizable = False
    # The base class's own fc splits are off, so unprojected captures run the replicated fc.
    model.fc_tp_columns = None
    model.shards_context_fc = False
    model.num_context_features = 5
    model.config = types.SimpleNamespace(hidden_size=_OUT)
    return model


class TestDFlashContextOnTarget(unittest.TestCase):
    def test_projects_any_rows_of_the_fc_input(self):
        fc = _fc()
        model = _draft(fc)
        shard = torch.randn(51, _IN).to(torch.bfloat16)
        self.assertTrue(torch.equal(model.project_context_shard(shard), fc(shard)))
        self.assertEqual(model.project_context_shard(shard[:0]).shape, (0, _OUT))
        self.assertIsNone(model.project_context_shard(shard.float()))
        self.assertIsNone(model.project_context_shard(shard[:, :-64].contiguous()))
        self.assertIsNone(model.project_context_shard(shard[0]))

    def test_switch_off_keeps_the_captures(self):
        model = _draft(_fc())
        model.token_shards_context_fc = False
        shard = torch.randn(51, _IN).to(torch.bfloat16)
        self.assertIsNone(model.project_context_shard(shard))

    def test_token_shards_then_the_norm_match_the_replicated_fc(self):
        # A Muse target's 4 ranks each project their ceil(203 / 4) = 51-row shard (the last one padded).
        fc = _fc()
        model = _draft(fc)
        tokens, tp = 203, 4
        hidden = torch.randn(51 * tp, _IN).to(torch.bfloat16)
        parts = [
            model.project_context_shard(hidden[r * 51 : (r + 1) * 51])
            for r in range(tp)
        ]
        gathered = torch.cat(parts)[:tokens]
        model.context_projected_by_target = True
        out = model.project_target_hidden(gathered)
        self.assertTrue(torch.equal(out, model.hidden_norm(gathered)))
        torch.testing.assert_close(out, model.hidden_norm(fc(hidden[:tokens])))

    def test_projected_input_passes_only_for_a_projecting_target(self):
        # A [N, hidden] input is taken as already projected only when a Muse target said so; any other draft
        # rejects it like every wrong-width input.
        model = _draft(_fc())
        projected = torch.randn(10, _OUT).to(torch.bfloat16)
        parallel = types.SimpleNamespace(tp_rank=0, tp_size=4, tp_group=_NoGather())
        with mock.patch.object(dflash, "get_parallel", return_value=parallel):
            with self.assertRaises(ValueError):
                model.project_target_hidden(projected)
            model.context_projected_by_target = True
            out = model.project_target_hidden(projected)
        self.assertTrue(torch.equal(out, model.hidden_norm(projected)))

    def test_captures_are_still_projected_under_a_projecting_target(self):
        # Prefills without sequence parallelism and every verify hand over the captures themselves.
        fc = _fc()
        model = _draft(fc)
        model.context_projected_by_target = True
        hidden = torch.randn(10, _IN).to(torch.bfloat16)
        parallel = types.SimpleNamespace(tp_rank=0, tp_size=4, tp_group=_NoGather())
        with mock.patch.object(dflash, "get_parallel", return_value=parallel):
            out = model.project_target_hidden(hidden)
        self.assertTrue(torch.equal(out, model.hidden_norm(fc(hidden))))


class TestDFlashContextOnTargetOnDevice(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_token_shards_match_the_replicated_projection(self):
        # Muse Spark's fc on every TP4 rank's SP token shard (ceil(M / 4) rows), concatenated.
        torch.manual_seed(0)
        out_f, in_f = 8192, 5 * 8192
        weight = (torch.randn(out_f, in_f, device="cuda") * in_f**-0.5).to(
            torch.bfloat16
        )
        for tokens in (2048, 4097, 16384):
            shard = -(-tokens // 4)
            hidden = torch.randn(shard * 4, in_f, device="cuda").to(torch.bfloat16)
            parts = [
                F.linear(hidden[r * shard : (r + 1) * shard], weight) for r in range(4)
            ]
            torch.testing.assert_close(
                torch.cat(parts)[:tokens], F.linear(hidden[:tokens], weight)
            )


if __name__ == "__main__":
    unittest.main()
