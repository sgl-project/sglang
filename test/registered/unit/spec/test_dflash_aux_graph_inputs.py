import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen3
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=8, stage="base-b", runner_config="1-gpu-small")


class TestDFlashAuxGraphInputs(CustomTestCase):
    def test_shared_target_output_and_eager_fallback(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                self._check_replay(overlap)

    def _check_replay(self, overlap):
        hidden = torch.zeros(8, 16, device="cuda")
        other = torch.zeros_like(hidden)
        cache = torch.empty_like(hidden)
        loc = torch.arange(8, device="cuda")
        seen_corrector_locs = torch.empty_like(loc)
        worker = object.__new__(DFlashWorkerV2)
        runner = SimpleNamespace(buffers=SimpleNamespace(aux_hidden_states=hidden))
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(decode_cuda_graph_runner=runner)
        )
        worker.device = hidden.device
        worker.draft_model = SimpleNamespace(fc_tp_columns=None)
        worker._use_aux_graph = True
        worker._megakernel_aux = None
        worker._batched_small_copy = False
        worker._aux_graphs = {}
        worker._share_aux_hidden = not overlap
        worker._aux_overlap = overlap
        worker._aux_pending = False
        worker._aux_stream = worker._aux_done = None

        def append(*, target_hidden, cache_loc, corrector_locs, **kwargs):
            cache.index_copy_(0, cache_loc, target_hidden)
            if corrector_locs is not None:
                seen_corrector_locs[: corrector_locs.numel()].copy_(corrector_locs)

        worker._append_target_hidden_to_draft_kv_by_loc = append
        for value, (source, rows) in enumerate(
            [(hidden, 4), (hidden, 8), (hidden, 4), (other, 4), (hidden, 4)]
        ):
            worker._join_aux()
            cache.fill_(-1)
            source.fill_(value)
            worker._append_target_hidden_decode(
                target_hidden=source[:rows],
                cache_loc=loc[:rows],
                cache_loc_2d=loc[:rows].view(1, rows),
                positions=loc[:rows],
                commit_lens=torch.tensor([rows], device="cuda", dtype=torch.int32),
                corrector_locs=None if overlap else loc[:rows] + value,
            )
            worker._join_aux()
            if not overlap:
                self.assertTrue(
                    torch.equal(seen_corrector_locs[:rows], loc[:rows] + value)
                )
            self.assertTrue((cache[:rows] == value).all().item())
            self.assertTrue((cache[rows:] == -1).all().item())
            entry = worker._aux_graphs[((rows, 16), (1, rows))]
            self.assertEqual(
                entry[0][0].data_ptr() == hidden.data_ptr(), not overlap and value < 3
            )


class TestQwen3DFlashAuxOutput(CustomTestCase):
    def setUp(self):
        def layer(positions, hidden, batch, capture_output):
            if capture_output is not None:
                capture_output(hidden)
            return hidden.add_(1)

        model = object.__new__(qwen3.Qwen3Model)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(model_type="qwen3", hidden_size=4)
        model.quant_config = None
        model.pp_group = SimpleNamespace(
            world_size=1, is_first_rank=True, is_last_rank=True
        )
        model.start_layer, model.end_layer = 0, 4
        model.layers = [layer] * model.end_layer
        model.norm = torch.nn.Identity()
        model.embed_tokens = torch.nn.Embedding(
            8, 4, device="cuda", dtype=torch.bfloat16
        )
        self.lm = object.__new__(qwen3.Qwen3ForCausalLM)
        torch.nn.Module.__init__(self.lm)
        self.lm.model = model
        self.lm.pp_group = model.pp_group
        self.lm.set_dflash_layers_to_capture([0, 2])
        self.parallel = SimpleNamespace(tp_size=1, dp_size=1)
        self.schedule = SimpleNamespace(runs_ahead_of_forwards=False)
        self.spec = SimpleNamespace(speculative_algorithm="DFLASH")
        self.deterministic = SimpleNamespace(rl_on_policy_target=None)
        runtime = patch.multiple(
            qwen3,
            get_exec=lambda: SimpleNamespace(deterministic=self.deterministic),
            get_parallel=lambda: self.parallel,
            get_schedule=lambda: self.schedule,
            get_spec=lambda: self.spec,
        )
        runtime.start()
        self.addCleanup(runtime.stop)

    def test_packed_output(self):
        model = self.lm.model
        for dtype in (torch.float16, torch.bfloat16):
            model.embed_tokens.to(dtype)
            buffer = torch.full((8, 8), -1, device="cuda", dtype=dtype)
            for n in (4, 8, 2):
                x = torch.arange(n * 4, device="cuda", dtype=dtype).reshape(n, 4)
                batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
                tail = buffer[n:].clone()
                eager, snapshots = model(None, None, batch, input_embeds=x.clone())
                batch.aux_hidden_states_buffer = buffer[:n]
                output, packed = model(None, None, batch, input_embeds=x.clone())
                self.assertTrue(packed.is_set_to(buffer[:n]))
                self.assertTrue(torch.equal(output, eager))
                self.assertTrue(torch.equal(packed, torch.cat(snapshots, -1)))
                self.assertTrue(torch.equal(packed, torch.cat((x + 1, x + 3), -1)))
                self.assertTrue(torch.equal(buffer[n:], tail))

    def test_unsupported_capture(self):
        model = self.lm.model
        self.assertEqual(self.lm.get_aux_hidden_states_width(), 8)
        for ids in ([], [0, 0], [-1, 1], [0, 3]):
            with self.subTest(ids=ids):
                self.lm.set_dflash_layers_to_capture(ids)
                self.assertEqual(self.lm.get_aux_hidden_states_width(), 0)
        self.lm.set_dflash_layers_to_capture([0, 2])
        for owner, field, value in (
            (self.parallel, "tp_size", 2),
            (self.parallel, "dp_size", 2),
            (model.pp_group, "world_size", 2),
            (self.schedule, "runs_ahead_of_forwards", True),
            (self.deterministic, "rl_on_policy_target", "fsdp"),
            (model, "quant_config", object()),
            (self.spec, "speculative_algorithm", "DSPARK"),
        ):
            with self.subTest(field=field), patch.object(owner, field, value):
                self.assertEqual(self.lm.get_aux_hidden_states_width(), 0)
        x = model.embed_tokens.weight.new_zeros((2, 4))
        for mode, out in (
            (ForwardMode.EXTEND, x.new_zeros((2, 8))),
            (ForwardMode.TARGET_VERIFY, x.new_zeros((3, 8))),
            (ForwardMode.TARGET_VERIFY, x.new_zeros((2, 7))),
            (ForwardMode.TARGET_VERIFY, x.new_zeros((2, 8)).float()),
            (ForwardMode.TARGET_VERIFY, x.new_zeros((2, 16))[:, ::2]),
            (ForwardMode.TARGET_VERIFY, torch.zeros(2, 8, dtype=x.dtype)),
        ):
            batch = SimpleNamespace(forward_mode=mode, aux_hidden_states_buffer=out)
            _, snapshots = model(None, None, batch, input_embeds=x.clone())
            self.assertIsInstance(snapshots, list)
            self.assertTrue(
                torch.equal(torch.cat(snapshots, -1), torch.cat((x + 1, x + 3), -1))
            )
            self.assertEqual(out.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
