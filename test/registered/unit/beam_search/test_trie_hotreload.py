import gc
import unittest
from concurrent.futures import wait
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from sglang.srt.beam_search import coordinator
from sglang.srt.beam_search.trie_config import load_trie_output_head_config
from sglang.srt.managers.io_struct import ReloadSIDTrieReqInput
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=25, stage="base-b", runner_config="1-gpu-small")


class TestTrieHotReload(unittest.TestCase):
    device = "cpu"

    def write(self, code, start=2):
        token = torch.tensor([code])
        offsets = torch.tensor([0, 1])
        save_file(
            dict(
                root_token_ids=token,
                level1_token_ids=token.clone(),
                level2_token_ids=token.clone(),
                level1_offsets=offsets,
                level2_offsets=offsets.clone(),
            ),
            self.path,
            metadata=dict(
                format_version="1",
                token_start=str(start),
                codebook_size="4",
                num_codebooks="3",
            ),
        )

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "catalog.safetensors")
        self.write(0)
        config = load_trie_output_head_config(self.path)
        with patch.object(coordinator, "get_beam_trie_config", return_value=config):
            self.beam = coordinator.BeamCoordinator(
                model_config=SimpleNamespace(vocab_size=16, is_encoder_decoder=False),
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
                dllm_enabled=False,
                max_req_len=128,
                req_to_token_pool=SimpleNamespace(device=self.device, size=8),
                token_to_kv_pool_allocator=SimpleNamespace(page_size=1, size=256),
                tree_cache=SimpleNamespace(
                    supports_swa=lambda: False, supports_mamba=lambda: False
                ),
                future_map=None,
            )
        self.catalog = self.beam.trie_catalog
        self.addCleanup(self.catalog.loader.shutdown)

    def admit(self):
        params = SamplingParams(max_new_tokens=3, ignore_eos=True, beam_width=1)

        class Request(SimpleNamespace):
            pass

        req = Request(
            sampling_params=params, origin_input_ids=[1], session_id=None, lora_id=None
        )
        recv = SimpleNamespace(
            session_params=None,
            return_logprob=False,
            return_hidden_states=False,
            return_sampling_mask=False,
            return_routed_experts=False,
        )
        with patch.multiple(
            coordinator,
            get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
            get_schedule=lambda: SimpleNamespace(page_size=1),
            get_memory=lambda: SimpleNamespace(
                enable_hisparse=False, enable_hierarchical_cache=False
            ),
            get_parallel=lambda: SimpleNamespace(pp_size=1),
            is_dp_attention_enabled=lambda: False,
        ):
            self.assertIsNone(self.beam.validate_and_init(req, recv))
        return req.beam_group

    def finish_reload(self):
        self.assertFalse(wait([self.catalog.pending], timeout=30).not_done)
        result, request = self.beam.poll_trie_reload()
        self.assertIs(request, self.catalog.request)
        return result

    def start(self, version):
        return self.catalog.start(
            ReloadSIDTrieReqInput(path=self.path, version=version)
        )

    def score(self, group, code):
        logits = torch.arange(16, device=self.device, dtype=torch.float32)[None]
        values, tokens = self.beam.group_topk_logprobs(group, [logits])
        start = 2 + 4 * group.num_generated
        normalizer = torch.stack((logits.logsumexp(1), logits.new_zeros(1)), dim=1)
        compact = self.beam.group_topk_logprobs(
            group, [logits[:, start : start + 4]], [normalizer]
        )
        self.assertTrue(torch.equal(compact[0], values))
        self.assertTrue(torch.equal(compact[1], tokens))
        token = start + code
        self.assertEqual(tokens.item(), token)
        self.assertTrue(
            torch.equal(
                values, logits[:, token : token + 1] - logits.logsumexp(1, keepdim=True)
            )
        )
        self.beam.select_group(group, values, tokens, group.num_generated)

    def test_epoch_isolation_and_drain(self):
        old = self.admit()
        self.score(old, 0)
        self.write(1)
        self.assertIsNone(self.start("v2"))
        self.assertFalse(self.start("concurrent").success)
        self.assertEqual(self.catalog.active_slot, 0)
        self.score(old, 0)
        result = self.finish_reload()
        self.assertTrue(result.success, result.message)
        self.assertEqual(self.catalog.active_slot, 1)
        new = self.admit()
        self.assertFalse(self.start("v3").success)
        self.score(old, 0)
        self.beam._retire_group(old)
        self.assertIsNone(self.start("v3"))
        self.assertTrue(self.finish_reload().success)
        for _ in range(3):
            self.score(new, 1)
        self.beam._retire_group(new)

    def test_rollback(self):
        initial = self.catalog.active
        if self.device != "cpu":
            gc.collect()
            baseline = torch.cuda.memory_allocated()
        for code, start in [(4, 2), (0, 3), (1, 2)]:
            self.write(code, start)
            if code == 1:
                Path(self.path).write_bytes(b"bad")
            self.assertIsNone(self.start("invalid"))
            result = self.finish_reload()
            self.assertFalse(result.success)
            self.assertIs(self.catalog.active, initial)
            self.assertIs(self.beam.trie_constraint, initial.constraint)
            if self.device != "cpu":
                self.assertEqual(torch.cuda.memory_allocated(), baseline)

    def test_http(self):
        from sglang.srt.entrypoints import http_server
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        parallel = SimpleNamespace(tp_size=1, pp_size=1, dp_size=1)
        scheduler = SimpleNamespace(beam_coordinator=self.beam, tp_size=1)

        async def dispatch(obj):
            reply = Scheduler.reload_sid_trie(scheduler, obj)
            return [reply or self.finish_reload()]

        class Manager(TokenizerControlMixin):
            auto_create_handle_loop = staticmethod(lambda: None)
            reload_sid_trie_communicator = staticmethod(dispatch)

        app = FastAPI()
        app.router.routes.extend(
            r
            for r in http_server.app.routes
            if isinstance(r, APIRoute) and r.path == "/reload_sid_trie"
        )
        state = SimpleNamespace(tokenizer_manager=Manager())
        with (
            patch.object(http_server, "_global_state", state),
            patch(
                "sglang.srt.managers.tokenizer_control_mixin.get_parallel",
                return_value=parallel,
            ),
            patch("sglang.srt.managers.scheduler.get_parallel", return_value=parallel),
            TestClient(app) as client,
        ):

            def post(version):
                return client.post(
                    "/reload_sid_trie", json=dict(path=self.path, version=version)
                )

            self.assertEqual(post(" ").status_code, 422)
            response = post("v2")
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["previous_version"], "bundled")
            self.assertEqual(body["active_version"], "v2")
            self.assertGreaterEqual(body["reload_ms"], 0)
            self.assertEqual(post("v2").status_code, 400)
            parallel.tp_size = 2
            self.assertEqual(post("v3").status_code, 400)
            self.assertEqual(self.catalog.active.version, "v2")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestCudaTrieHotReload(TestTrieHotReload):
    device = "cuda:0"

    def test_repeated_reload(self):
        gc.collect()
        samples = []
        for i in range(20):
            code = (i + 1) % 4
            self.write(code)
            self.assertIsNone(self.start(str(i)))
            result = self.finish_reload()
            self.assertTrue(result.success, result.message)
            group = self.admit()
            for _ in range(3):
                self.score(group, code)
            self.beam._retire_group(group)
            del group
            torch.cuda.synchronize()
            samples.append(torch.cuda.memory_allocated())
        self.assertEqual(len(set(samples)), 1, samples)


if __name__ == "__main__":
    unittest.main()
