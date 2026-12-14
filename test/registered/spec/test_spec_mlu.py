"""MLU speculative decoding in eager and graph modes.

The identical target and draft make broken draft positions/cache lengths visible
as a drop in greedy acceptance. Attention numerical tests separately cover MLA.
"""

import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import DeepseekV3Config, Qwen2Config

import sglang as sgl
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.mlu.test_utils import QWEN3_0_6B_WEIGHTS_PATH
from sglang.test.parallel_groups import parallel_scope
from sglang.test.test_utils import CustomTestCase, published_topology

register_mlu_ci(est_time=480, suite="extra-test-1-mlu")


class _MLUStandaloneFixture:
    attention_backend = "mlu"
    speculative_topk = 1
    num_draft_tokens = 4
    disable_cuda_graph = True

    @classmethod
    def setUpClass(cls):
        cls.engine = sgl.Engine(
            model_path=QWEN3_0_6B_WEIGHTS_PATH,
            device="mlu",
            attention_backend=cls.attention_backend,
            speculative_algorithm="STANDALONE",
            speculative_draft_model_path=QWEN3_0_6B_WEIGHTS_PATH,
            speculative_num_steps=3,
            speculative_num_draft_tokens=cls.num_draft_tokens,
            speculative_eagle_topk=cls.speculative_topk,
            disable_cuda_graph=cls.disable_cuda_graph,
            cuda_graph_bs_decode=[1, 2, 4],
            max_total_tokens=1024,
            context_length=512,
            max_running_requests=4,
            mem_fraction_static=0.9,
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "engine", None) is not None:
            cls.engine.shutdown()

    def _generate(self, lengths, *, prompt=None, input_ids=None, **params):
        outputs = self.engine.generate(
            prompt=prompt,
            input_ids=input_ids,
            sampling_params=[
                {"max_new_tokens": n, "ignore_eos": True, **params} for n in lengths
            ],
        )
        self.assertEqual(
            [o["meta_info"]["completion_tokens"] for o in outputs], lengths
        )
        for output in outputs:
            self.assertGreater(output["meta_info"]["spec_verify_ct"], 0)
        return outputs

    def test_greedy_cache_reuse_and_acceptance(self):
        page_size = self.engine.get_server_info()["page_size"]
        tokenizer = self.engine.tokenizer_manager.tokenizer
        short_ids = tokenizer.encode("1, 2, 3, 4,", add_special_tokens=False)
        # Prefix matching leaves the final prompt token for prefill.
        input_ids = [short_ids[:page_size], list(range(100, 100 + 2 * page_size + 1))]
        first = self._generate([17, 32], input_ids=input_ids, temperature=0)
        for output in first:
            self.assertGreater(output["meta_info"]["spec_accept_length"], 2.5)

        second = self._generate([17, 32], input_ids=input_ids, temperature=0)
        self.assertEqual(second[0]["meta_info"]["cached_tokens"], 0)
        self.assertGreaterEqual(second[1]["meta_info"]["cached_tokens"], page_size)


class TestMLUSpecDecode(_MLUStandaloneFixture, CustomTestCase):
    def test_sampled_verify(self):
        self._generate(
            [32, 32],
            prompt=["The capital of France is", "The first ten positive integers are"],
            temperature=0.8,
            top_k=20,
            top_p=0.9,
        )


class TestMLUSpecDecodeGraph(_MLUStandaloneFixture, CustomTestCase):
    disable_cuda_graph = False

    def test_regex_constrained_generation(self):
        output = self.engine.generate(
            "Return a four-digit number.",
            sampling_params={
                "regex": "[0-9]{4}",
                "temperature": 0.8,
                "top_k": 20,
                "max_new_tokens": 12,
            },
        )
        self.assertRegex(output["text"], r"^[0-9]{4}\Z")
        self.assertGreater(output["meta_info"]["spec_verify_ct"], 0)


class TestMLUTritonTreeDecode(_MLUStandaloneFixture, CustomTestCase):
    attention_backend = "triton"
    speculative_topk = 2
    num_draft_tokens = 7

    def test_mixed_sampling(self):
        prompts = ["The capital of France is", "Count from one to ten:"]
        params = [
            {"temperature": 0, "max_new_tokens": 17, "ignore_eos": True},
            {
                "temperature": 0.8,
                "top_k": 20,
                "top_p": 0.9,
                "max_new_tokens": 29,
                "ignore_eos": True,
            },
        ]
        outputs = self.engine.generate(prompts, sampling_params=params)
        self.assertEqual(
            [o["meta_info"]["completion_tokens"] for o in outputs], [17, 29]
        )
        for output in outputs:
            self.assertGreater(output["meta_info"]["spec_verify_ct"], 0)


class _MLUMTPFixture(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        model_dir = tempfile.TemporaryDirectory(prefix="mlu-mtp-")
        cls.addClassCleanup(model_dir.cleanup)
        cls.model_config().save_pretrained(model_dir.name)
        cls.engine_kwargs = dict(
            model_path=model_dir.name,
            load_format="dummy",
            skip_tokenizer_init=True,
            device="mlu",
            attention_backend="mlu",
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
            cuda_graph_bs_decode=[1, 2, 4],
            random_seed=42,
            max_total_tokens=512,
            context_length=256,
            max_running_requests=4,
            mem_fraction_static=0.9,
        )

    def _check_mtp_generate(self, engine):
        outputs = engine.generate(
            input_ids=[[5, 7, 9], [11, 13, 15, 17]],
            sampling_params={
                "temperature": 0,
                "max_new_tokens": 16,
                "ignore_eos": True,
            },
        )
        self._check_mtp_outputs(outputs, [16, 16])

    def _check_mtp_outputs(self, outputs, lengths):
        self.assertEqual([len(o["output_ids"]) for o in outputs], lengths)
        for output in outputs:
            self.assertTrue(all(0 <= token < 1024 for token in output["output_ids"]))
            self.assertGreater(output["meta_info"]["spec_verify_ct"], 0)


class TestMLUMLAMTP(_MLUMTPFixture):
    """Exercise real EAGLE hidden-state handoff with tiny random DeepSeek weights."""

    @classmethod
    def model_config(cls):
        return DeepseekV3Config(
            architectures=["DeepseekV3ForCausalLM"],
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=128,
            moe_layer_freq=1,
            scoring_func="sigmoid",
            topk_method="noaux_tc",
            rope_theta=10000,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=8,
            num_nextn_predict_layers=1,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            first_k_dense_replace=1,
            kv_lora_rank=512,
            q_lora_rank=128,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            vocab_size=1024,
            max_position_embeddings=512,
            rope_scaling=None,
            torch_dtype="bfloat16",
        )

    def test_mtp_generate(self):
        with sgl.Engine(**self.engine_kwargs, disable_cuda_graph=True) as engine:
            self._check_mtp_generate(engine)

    def test_eagle3_generate(self):
        draft = self.model_config()
        draft.architectures = ["Eagle3DeepseekV2ForCausalLM"]
        draft.eagle_config = {"eagle_aux_hidden_state_layer_ids": [0]}
        draft.draft_vocab_size = draft.vocab_size
        with tempfile.TemporaryDirectory() as draft_dir:
            draft.save_pretrained(draft_dir)
            kwargs = dict(self.engine_kwargs, speculative_algorithm="EAGLE3")
            with sgl.Engine(
                **kwargs,
                speculative_draft_model_path=draft_dir,
                disable_cuda_graph=True,
            ) as engine:
                self._check_mtp_generate(engine)

    def test_eagle3_draft_weight_sharing(self):
        """Check which EAGLE3 weights are shared with the target on MLU."""
        from sglang.srt.models.kimi_k25_eagle3 import Eagle3DeepseekV2ForCausalLM
        from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        group = SimpleNamespace(
            rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True
        )
        with (
            published_topology(device="mlu"),
            parallel_scope(tp_group=group, attn_tp_group=group, pp_group=group),
            torch.device("mlu"),
        ):
            target = Eagle3DeepseekV2ForCausalLM(self.model_config())
            embed, head = target.get_embed_and_head()
            worker = object.__new__(EagleDraftWorker)
            worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE3
            worker.hot_token_id = None
            target_runner = SimpleNamespace(
                model=target,
                model_config=SimpleNamespace(model_path="dummy", revision=None),
                load_config=None,
            )
            worker.target_worker = SimpleNamespace(model_runner=target_runner)
            for share_head in (False, True):
                with self.subTest(share_head=share_head):
                    config = self.model_config()
                    config.draft_vocab_size = None if share_head else config.vocab_size
                    draft = Eagle3DeepseekV2ForCausalLM(config)
                    own_head = draft.lm_head.weight
                    worker.draft_runner = SimpleNamespace(model=draft)
                    worker.init_lm_head()
                    self.assertIs(draft.get_input_embeddings().weight, embed)
                    self.assertIs(
                        draft.lm_head.weight, head if share_head else own_head
                    )


def _run_scheduler_with_replay_log(log_path, *args, **kwargs):
    """Record completed MLU graph replays in the scheduler process."""
    from sglang.srt.hardware_backend.mlu.graph_runner.full_graph_backend import (
        FullMLUGraphBackend,
    )
    from sglang.srt.managers.scheduler import run_scheduler_process

    replay = FullMLUGraphBackend.replay

    def record_replay(backend, shape_key, forward_batch, **kwargs):
        output = replay(backend, shape_key, forward_batch, **kwargs)
        runner = backend._cuda_graph_runner
        with open(log_path, "a") as log:
            log.write(
                f"{runner.capture_forward_mode.name} {runner.raw_bs} {shape_key.size}\n"
            )
        return output

    with patch.object(FullMLUGraphBackend, "replay", record_replay):
        return run_scheduler_process(*args, **kwargs)


@contextmanager
def _record_graph_replays():
    from sglang.srt.entrypoints.engine import Engine

    with (
        tempfile.NamedTemporaryFile(mode="r") as replay_log,
        patch.object(
            Engine,
            "run_scheduler_process_func",
            staticmethod(partial(_run_scheduler_with_replay_log, replay_log.name)),
        ),
    ):
        yield replay_log


class TestMLUMTPGraph(_MLUMTPFixture):
    """Dense MiMo exercises MTP with graph replay."""

    @classmethod
    def model_config(cls):
        return Qwen2Config(
            architectures=["MiMoForCausalLM"],
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_nextn_predict_layers=1,
            vocab_size=1024,
            max_position_embeddings=512,
            torch_dtype="bfloat16",
        )

    @contextmanager
    def _expect_graph_replays(self, replay_log, *, raw_bs, graph_bs):
        if replay_log is None:
            yield
            return
        replay_log.seek(0, os.SEEK_END)
        yield
        replays = set(replay_log.read().splitlines())
        for mode in ("TARGET_VERIFY", "DECODE", "DRAFT_EXTEND_V2"):
            self.assertIn(f"{mode} {raw_bs} {graph_bs}", replays)

    def test_rejection_sampling_with_mixed_greedy_requests(self):
        prompts = [[5, 7, 9], [11, 13, 15, 17]]
        lengths = [9, 17]
        for use_graph in (False, True):
            with (
                self.subTest(use_graph=use_graph),
                _record_graph_replays() if use_graph else nullcontext() as replay_log,
                sgl.Engine(
                    **self.engine_kwargs,
                    speculative_use_rejection_sampling=True,
                    disable_cuda_graph=not use_graph,
                ) as engine,
            ):
                # Reuse the same graph bucket as the first row switches to greedy.
                for temperatures in ((0.85, 0.9), (0, 0.9)):
                    params = [
                        dict(temperature=t, top_k=40, max_new_tokens=n, ignore_eos=True)
                        for t, n in zip(temperatures, lengths)
                    ]
                    with self._expect_graph_replays(replay_log, raw_bs=2, graph_bs=2):
                        outputs = engine.generate(
                            input_ids=prompts, sampling_params=params
                        )
                    self._check_mtp_outputs(outputs, lengths)
                    if temperatures[0] == 0:
                        greedy = engine.generate(
                            input_ids=prompts[0], sampling_params=params[0]
                        )
                        self.assertEqual(outputs[0]["output_ids"], greedy["output_ids"])

    def test_graph_matches_eager_with_padding_and_cache_reuse(self):
        # BS=3 pads to the captured BS=4; requests finish at different rounds.
        prompts = [[5, 7, 9], [11, 13, 15, 17], list(range(31, 66))]
        lengths = [7, 29, 17]
        params = [
            {"temperature": 0, "max_new_tokens": n, "ignore_eos": True} for n in lengths
        ]
        with (
            _record_graph_replays() as replay_log,
            sgl.Engine(
                **self.engine_kwargs,
                speculative_draft_attention_backend="mlu",
                disable_cuda_graph=False,
            ) as graph,
        ):
            with self._expect_graph_replays(
                replay_log, raw_bs=len(prompts), graph_bs=4
            ):
                graph_outputs = [
                    graph.generate(input_ids=prompts, sampling_params=params)
                    for _ in range(2)
                ]
            info = graph.get_server_info()
            self.assertFalse(info["disable_overlap_schedule"])

        with sgl.Engine(
            **self.engine_kwargs, disable_cuda_graph=True, disable_overlap_schedule=True
        ) as eager:
            self.assertTrue(eager.get_server_info()["disable_overlap_schedule"])
            expected = eager.generate(input_ids=prompts, sampling_params=params)
        expected_ids = [o["output_ids"] for o in expected]
        for outputs in graph_outputs:
            self._check_mtp_outputs(outputs, lengths)
            self.assertEqual([o["output_ids"] for o in outputs], expected_ids)


if __name__ == "__main__":
    unittest.main()
