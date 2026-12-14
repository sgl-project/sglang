import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.arg_groups.fields.exec_ import ExecDllm
from sglang.srt.arg_groups.fields.mm import Mm
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import _dllm_attention_backend
from sglang.srt.dllm.algorithm import get_algorithm_cls
from sglang.srt.dllm.algorithm.hierarchy_block import HierarchyBlock
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.managers.req import Req
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.models.fast_dvlm import (
    Fast_dVLMForConditionalGeneration,
    _flatten_weight_name,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MASK = 99
VOCAB = 128
HIGH = 20.0
LOW = 0.5


def _algorithm(block_size=8, sub_block_size=4, threshold=0.9):
    config = DllmConfig(
        algorithm="HierarchyBlock",
        algorithm_config={"sub_block_size": sub_block_size, "threshold": threshold},
        block_size=block_size,
        mask_id=MASK,
        max_running_requests=4,
        inherits_next_token=True,
    )
    return HierarchyBlock(config)


def _batch(rows, prompt_mask=None):
    input_ids = torch.tensor(rows, dtype=torch.long)
    return SimpleNamespace(
        batch_size=input_ids.shape[0],
        input_ids=input_ids.view(-1).clone(),
        dllm_prompt_mask=prompt_mask,
        dllm_eager=False,
    )


class _Model:
    hierarchy_block_causal_passes = (
        Fast_dVLMForConditionalGeneration.hierarchy_block_causal_passes
    )

    def __init__(self):
        self.causal = False

    def set_block_attention_causal(self, causal):
        self.causal = causal


class _OracleRunner:
    """Logits at block position p peak at targets[:, p + 1] (token shift).

    Under bidirectional attention the peaks move to bidirectional_targets
    when given, so tests can tell which attention produced a token.
    """

    def __init__(
        self, targets, peaks, bidirectional_targets=None, fail_on_forward=None
    ):
        self.targets = torch.tensor(targets)
        self.bidirectional_targets = torch.tensor(
            targets if bidirectional_targets is None else bidirectional_targets
        )
        self.peaks = torch.as_tensor(peaks, dtype=torch.float32)
        self.model = _Model()
        self.forwards = []
        self.eager = []
        self.fail_on_forward = fail_on_forward

    def forward(self, forward_batch, pp_proxy_tensors=None):
        if self.fail_on_forward == len(self.forwards):
            raise RuntimeError("forward failed")
        self.forwards.append((self.model.causal, forward_batch.input_ids.clone()))
        self.eager.append(forward_batch.dllm_eager)
        targets = self.targets if self.model.causal else self.bidirectional_targets
        batch_size, width = targets.shape
        block_size = width - 1
        logits = torch.zeros(batch_size, block_size, VOCAB)
        peak = self.peaks.expand(batch_size, block_size)
        logits.scatter_(-1, targets[:, 1:].unsqueeze(-1), peak.unsqueeze(-1))
        return SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=logits.view(-1, VOCAB)),
            can_run_graph=False,
        )


class TestHierarchyBlockRun(unittest.TestCase):
    def test_registered(self):
        self.assertIs(get_algorithm_cls("HierarchyBlock"), HierarchyBlock)

    def test_sub_blocks_resolve_in_order_and_kv_is_written_causally(self):
        targets = [[10, 11, 12, 13, 14, 15, 16, 17, 18]]
        runner = _OracleRunner(targets, HIGH)
        batch = _batch([[MASK] * 8])

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [10])

        causal_flags = [causal for causal, _ in runner.forwards]
        self.assertEqual(causal_flags, [False, False, True])
        # Only the causal forward skips CUDA graphs captured bidirectionally.
        self.assertEqual(runner.eager, causal_flags)
        # Sub-block 1 stays masked until sub-block 0 is resolved.
        self.assertEqual(runner.forwards[1][1][4:].tolist(), [MASK] * 4)
        self.assertEqual(next_ids[0].tolist(), targets[0][:8])
        self.assertEqual(states, [18])
        self.assertFalse(runner.model.causal)
        self.assertFalse(batch.dllm_eager)

    def test_low_confidence_still_unmasks_one_token_per_step(self):
        targets = [[10, 11, 12, 13, 14, 15, 16, 17, 18]]
        runner = _OracleRunner(targets, LOW)
        batch = _batch([[MASK] * 8])

        _, next_ids, _, _, _ = _algorithm().run(runner, batch, [10])

        # Seven masks after seeding: seven denoise forwards, then one causal.
        self.assertEqual(len(runner.forwards), 8)
        self.assertEqual([c for c, _ in runner.forwards].count(True), 1)
        self.assertEqual(next_ids[0].tolist(), targets[0][:8])

    def test_prompt_only_block_still_returns_carried_state(self):
        targets = [[1, 2, 3, 4, 5, 6, 7, 8, 42]]
        runner = _OracleRunner(targets, HIGH)
        batch = _batch([targets[0][:8]])

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [None])

        self.assertEqual([c for c, _ in runner.forwards], [True])
        self.assertEqual(next_ids, [])
        self.assertEqual(states, [42])

    def test_requests_in_a_batch_keep_their_own_state(self):
        targets = [
            [10, 11, 12, 13, 14, 15, 16, 17, 18],
            [1, 2, 3, 20, 21, 22, 23, 24, 25],
        ]
        runner = _OracleRunner(targets, [[HIGH] * 8, [LOW] * 8])
        batch = _batch([[MASK] * 8, [1, 2, 3] + [MASK] * 5])

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [10, 77])

        self.assertEqual(next_ids[0].tolist(), targets[0][:8])
        # Position 0 holds a prompt token, so the carried token is not used.
        self.assertEqual(batch.input_ids.view(2, 8)[1, :3].tolist(), [1, 2, 3])
        self.assertEqual(next_ids[1].tolist(), targets[1][3:8])
        self.assertEqual(states, [18, 25])
        # One causal forward seeds after the prompt tail, one writes the KV.
        self.assertEqual([c for c, _ in runner.forwards].count(True), 2)
        self.assertTrue(runner.forwards[0][0])
        self.assertTrue(runner.forwards[-1][0])

    def test_first_token_after_prompt_tail_is_predicted_causally(self):
        causal = [[1, 2, 3, 20, 21, 22, 23, 24, 25]]
        bidirectional = [[1, 2, 3, 60, 21, 22, 23, 24, 25]]
        runner = _OracleRunner(causal, HIGH, bidirectional_targets=bidirectional)
        batch = _batch([[1, 2, 3] + [MASK] * 5])

        _, next_ids, _, _, _ = _algorithm().run(runner, batch, [None])

        self.assertEqual(next_ids[0].tolist(), causal[0][3:8])

    def test_literal_mask_in_prompt_is_not_denoised(self):
        targets = [[5, MASK, 6, 30, 31, 32, 33, 34, 35]]
        runner = _OracleRunner(targets, HIGH)
        prompt_mask = torch.tensor([[True, True, True] + [False] * 5])
        batch = _batch([[5, MASK, 6] + [MASK] * 5], prompt_mask=prompt_mask)

        _, next_ids, _, _, _ = _algorithm().run(runner, batch, [None])

        self.assertEqual(batch.input_ids[1].item(), MASK)
        self.assertEqual(next_ids[0].tolist(), targets[0][3:8])

    def test_exact_logit_ties_pick_the_first_token(self):
        """Logits carry bf16 precision, so the top two can be exactly equal. The
        reference takes argmax (the first index), and topk orders ties the other way."""

        class TiedRunner(_OracleRunner):
            def forward(self, forward_batch, pp_proxy_tensors=None):
                self.forwards.append(
                    (self.model.causal, forward_batch.input_ids.clone())
                )
                logits = torch.zeros(forward_batch.input_ids.numel(), VOCAB)
                logits[:, 10] = HIGH
                logits[:, 60] = HIGH
                return SimpleNamespace(
                    logits_output=SimpleNamespace(full_logits=logits),
                    can_run_graph=False,
                )

        runner = TiedRunner([[0] * 9], HIGH)
        batch = _batch([[MASK] * 8])

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [10])

        self.assertEqual(next_ids[0].tolist(), [10] * 8)
        self.assertEqual(states, [10])

    def test_predicted_mask_token_is_never_emitted(self):
        """A model whose top prediction is the mask token must not stall a step
        or leave a mask token in the output."""
        targets = [[10] + [MASK] * 8]
        runner = _OracleRunner(targets, HIGH)
        batch = _batch([[MASK] * 8])

        _, next_ids, _, _, _ = _algorithm().run(runner, batch, [10])

        self.assertNotIn(MASK, next_ids[0].tolist())
        self.assertLessEqual(len(runner.forwards), 8)

    def test_failed_causal_forward_restores_the_graph_state(self):
        # Forwards 0 and 1 denoise; forward 2 is the causal KV write.
        runner = _OracleRunner(
            [[10, 11, 12, 13, 14, 15, 16, 17, 18]], HIGH, fail_on_forward=2
        )
        batch = _batch([[MASK] * 8])
        with self.assertRaises(RuntimeError):
            _algorithm().run(runner, batch, [10])
        self.assertFalse(runner.model.causal)
        self.assertFalse(batch.dllm_eager)

    def test_sub_block_size_must_divide_block_size(self):
        with self.assertRaises(ValueError):
            _algorithm(block_size=8, sub_block_size=3)

    def test_empty_batch_does_not_read_logits(self):
        runner = SimpleNamespace(
            model=_Model(),
            forward=lambda fb, pp_proxy_tensors=None: SimpleNamespace(
                logits_output=None, can_run_graph=False
            ),
        )
        batch = SimpleNamespace(
            batch_size=0,
            input_ids=torch.empty(0, dtype=torch.long),
            dllm_prompt_mask=None,
        )

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [])

        self.assertEqual((next_ids, states), ([], []))

    def test_plain_model_uses_shared_batching_without_causal_passes(self):
        targets = [
            [10, 11, 12, 13, 14, 15, 16, 17, 18],
            [1, 2, 20, 21, 22, 23, 24, 25, 26],
        ]
        runner = _OracleRunner(targets, HIGH)
        # No opt-in flag or attention-switch method on a plain model.
        runner.model = SimpleNamespace(causal=False)
        batch = _batch([[MASK] * 8, [1, 2] + [MASK] * 6])

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [10, None])

        self.assertEqual(
            [ids.tolist() for ids in next_ids], [targets[0][:8], targets[1][2:8]]
        )
        self.assertEqual(states, [18, 26])
        self.assertEqual([causal for causal, _ in runner.forwards], [False] * 3)
        self.assertEqual(runner.eager, [False] * 3)

    def test_plain_prompt_only_block_returns_inherited_tokens(self):
        runner = _OracleRunner([[1, 2, 3, 4, 5, 6, 7, 8, 42]], HIGH)
        runner.model = SimpleNamespace(causal=False)
        batch = _batch([[1, 2, 3, 4, 5, 6, 7, 8]])

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [None])

        self.assertEqual(next_ids, [])
        self.assertEqual(states, [42])
        self.assertEqual([causal for causal, _ in runner.forwards], [False])

    def test_prompt_tail_is_seeded_only_once_per_run(self):
        runner = _OracleRunner([[1, 2, 12, 13, 14, 15, 16, 17, 18]], LOW)
        batch = _batch(
            [[1, 2] + [MASK] * 6],
            prompt_mask=torch.tensor([[True, True] + [False] * 6]),
        )

        _, next_ids, _, states, _ = _algorithm().run(runner, batch, [None])

        self.assertEqual(next_ids[0].tolist(), [12, 13, 14, 15, 16, 17])
        self.assertEqual(states, [18])
        self.assertEqual(
            [causal for causal, _ in runner.forwards], [True] + [False] * 5 + [True]
        )

    def test_carried_tokens_are_prepared_again_for_the_next_run(self):
        algorithm = _algorithm()
        runner = _OracleRunner([[10, 11, 12, 13, 14, 15, 16, 17, 18]], HIGH)
        _, _, _, states, _ = algorithm.run(runner, _batch([[MASK] * 8]), [10])
        next_runner = _OracleRunner([[18, 21, 22, 23, 24, 25, 26, 27, 28]], HIGH)

        _, next_ids, _, next_states, _ = algorithm.run(
            next_runner, _batch([[MASK] * 8]), states
        )

        self.assertEqual(next_runner.forwards[0][1][0].item(), 18)
        self.assertEqual(next_ids[0].tolist(), [18, 21, 22, 23, 24, 25, 26, 27])
        self.assertEqual(next_states, [28])

    def test_failed_prompt_seed_restores_attention_and_graph_mode(self):
        runner = _OracleRunner(
            [[1, 2, 12, 13, 14, 15, 16, 17, 18]], HIGH, fail_on_forward=0
        )
        batch = _batch([[1, 2] + [MASK] * 6])

        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            _algorithm().run(runner, batch, [None])

        self.assertFalse(runner.model.causal)
        self.assertFalse(batch.dllm_eager)

    def test_fdfo_config_is_rejected_before_execution(self):
        config = DllmConfig(
            algorithm="HierarchyBlock",
            algorithm_config={},
            block_size=8,
            mask_id=MASK,
            max_running_requests=4,
            first_done_first_out_mode=True,
        )
        with self.assertRaisesRegex(ValueError, "synchronous scheduling"):
            HierarchyBlock(config)


class TestFastDVLMWeightNames(unittest.TestCase):
    def test_nested_checkpoint_names_map_to_qwen2_5_vl_params(self):
        """The Fast-dVLM release nests weights under model.language_model. and
        model.visual.; Qwen2.5-VL's loader keys on the flat names."""
        cases = {
            "model.language_model.layers.0.mlp.gate_proj.weight": "model.layers.0.mlp.gate_proj.weight",
            "model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
            "model.visual.blocks.0.attn.qkv.weight": "visual.blocks.0.attn.qkv.weight",
            "lm_head.weight": "lm_head.weight",
            "model.layers.0.self_attn.q_proj.weight": "model.layers.0.self_attn.q_proj.weight",
        }
        for name, expected in cases.items():
            self.assertEqual(_flatten_weight_name(name), expected)


class TestHierarchyBlockLaunch(unittest.TestCase):
    def _server_args(self, **overrides):
        args = dict(
            device="cuda",
            # Upstream defaults, so a changed default cannot hide behind the test.
            dllm_fdfo=ExecDllm().dllm_fdfo,
            enable_multimodal=Mm().enable_multimodal,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL),
                prefill=PhaseConfig(backend=Backend.FULL),
            ),
        )
        args.update(overrides)
        return SimpleNamespace(**args)

    def test_decode_graphs_stay_on_and_prefill_graphs_go_off(self):
        """Denoise forwards replay decode-phase graphs; the eager causal forwards
        are DLLM_EXTEND too and must not fall through to a prefill graph."""
        server_args = self._server_args()

        HierarchyBlock.configure_server_args(server_args)

        resolved = resolving_view(server_args).cuda_graph_config
        self.assertEqual(resolved.decode.backend, Backend.FULL)
        self.assertEqual(resolved.prefill.backend, Backend.DISABLED)

    def test_multimodal_is_off_unless_explicitly_requested(self):
        """The checkpoint carries a vision sub-config, so it would otherwise be
        served as multimodal, which needs an image processor and image support
        on the dLLM path that do not exist yet."""
        server_args = self._server_args()
        HierarchyBlock.configure_server_args(server_args)
        self.assertFalse(resolving_view(server_args).enable_multimodal)
        with self.assertRaises(ValueError):
            HierarchyBlock.configure_server_args(
                self._server_args(enable_multimodal=True)
            )

    def test_default_launch_runs_blocks_synchronously(self):
        server_args = self._server_args()
        HierarchyBlock.configure_server_args(server_args)
        self.assertFalse(resolving_view(server_args).dllm_fdfo)

    def test_rejects_non_cuda_devices(self):
        with self.assertRaises(ValueError):
            HierarchyBlock.configure_server_args(self._server_args(device="cpu"))

    def test_only_backends_that_read_attn_type_per_forward_are_kept(self):
        def view(backend):
            return SimpleNamespace(
                dllm_algorithm="HierarchyBlock",
                attention_backend=backend,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                cuda_graph_config=CudaGraphConfig(),
            )

        for backend in ("flashinfer", "triton", "fa3"):
            self.assertEqual(_dllm_attention_backend(view(backend)), {})
        self.assertEqual(
            _dllm_attention_backend(view("trtllm_mha")),
            {
                "attention_backend": "flashinfer",
                "prefill_attention_backend": "flashinfer",
                "decode_attention_backend": "flashinfer",
            },
        )


def _req(prompt, algorithm="HierarchyBlock", inherits=True):
    sampling_params = SamplingParams(max_new_tokens=16, temperature=0)
    sampling_params.normalize(None)
    return Req(
        rid="hierarchy-block",
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=sampling_params,
        vocab_size=VOCAB,
        dllm_config=DllmConfig(algorithm, {}, 4, MASK, 4, inherits_next_token=inherits),
    )


def _cache_with(tokens):
    cache = RadixCache.create_simulated(page_size=4)
    cache.insert(
        InsertParams(key=RadixKey(array("q", tokens)), value=torch.arange(len(tokens)))
    )
    return cache


class TestHierarchyBlockPrefixReuse(unittest.TestCase):
    def test_last_committed_block_is_recomputed(self):
        """The inherited token comes from the forward over the last committed
        block, so a cache hit must not skip that block."""
        prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        req = _req(prompt)

        req.init_next_round_input(_cache_with(prompt))

        self.assertEqual(req.prefix_len, 4)
        self.assertTrue(req.is_dllm_prefill())

    def test_algorithms_without_inherited_token_keep_upstream_reuse(self):
        prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        req = _req(prompt, algorithm="LowConfidence", inherits=False)

        req.init_next_round_input(_cache_with(prompt))

        self.assertEqual(req.prefix_len, 8)


class TestHierarchyBlockResultProcessing(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(disable_overlap_schedule=True)
        )

    def _scheduler(self, inherits):
        return SimpleNamespace(
            dllm_config=SimpleNamespace(
                block_size=4,
                requires_separate_context_encoding=False,
                first_done_first_out_mode=False,
                inherits_next_token=inherits,
            ),
            token_to_kv_pool_allocator=Mock(),
            metrics_reporter=SimpleNamespace(
                num_generated_tokens=0, report_prefill_stats=Mock()
            ),
            output_streamer=Mock(),
            _finish_dllm_request_if_needed=Mock(),
        )

    def _batch(self, reqs):
        return SimpleNamespace(
            reqs=reqs,
            batch_size=lambda: len(reqs),
            forward_mode=ForwardMode.DLLM_EXTEND,
            prefill_stats=None,
            dp_cooperation_info=None,
            return_logprob=False,
        )

    def _result(self, next_token_ids, states):
        return SimpleNamespace(
            copy_done=None,
            next_token_ids=next_token_ids,
            dllm_algo_state=states,
            accept_length_per_req_cpu=None,
            can_run_cuda_graph=False,
        )

    def _staged(self, prompt):
        req = _req(prompt)
        req.init_next_round_input()
        req.extend_end = len(req.full_untruncated_fill_ids)
        return req

    def test_prompt_only_block_stores_state_without_emitting(self):
        reqs = [self._staged([1, 2, 3, 4]), self._staged([5, 6, 7, 8])]

        SchedulerDllmMixin.process_batch_result_dllm(
            self._scheduler(True), self._batch(reqs), self._result([], [40, 41])
        )

        self.assertEqual([r.dllm_algo_state for r in reqs], [40, 41])
        self.assertEqual([list(r.output_ids) for r in reqs], [[], []])

    def test_generated_block_stores_state_and_emits(self):
        req = self._staged([1, 2])
        tokens = torch.tensor([20, 21])

        SchedulerDllmMixin.process_batch_result_dllm(
            self._scheduler(True), self._batch([req]), self._result([tokens], [22])
        )

        self.assertEqual(req.dllm_algo_state, 22)
        self.assertEqual(list(req.output_ids), [20, 21])

    def test_other_algorithms_leave_request_state_alone(self):
        req = self._staged([1, 2])

        SchedulerDllmMixin.process_batch_result_dllm(
            self._scheduler(False),
            self._batch([req]),
            self._result([torch.tensor([20, 21])], None),
        )

        self.assertIsNone(req.dllm_algo_state)

    def test_graph_runner_refuses_forwards_marked_eager(self):
        """A causal forward replayed from a graph captured bidirectionally
        would write the wrong KV without any error."""
        forward_batch = SimpleNamespace(replace_embeds=None, dllm_eager=True)
        runner = SimpleNamespace(model_runner=SimpleNamespace(model=torch.nn.Module()))
        self.assertFalse(DecodeCudaGraphRunner.can_run_graph(runner, forward_batch))

    def test_worker_passes_inherited_tokens_into_sync_runs(self):
        def worker(inherits):
            algorithm = Mock(fdfo=False, inherits_next_token=inherits)
            algorithm.run.return_value = (None, [], None, None, False)
            return SimpleNamespace(dllm_algorithm=algorithm, model_runner=Mock())

        batch = SimpleNamespace(
            reqs=[
                SimpleNamespace(dllm_algo_state=5),
                SimpleNamespace(dllm_algo_state=None),
            ]
        )
        for inherits, expected in ((True, [5, None]), (False, None)):
            tp_worker = worker(inherits)
            TpModelWorker._forward_batch_generation_dllm(tp_worker, Mock(), batch)
            self.assertEqual(tp_worker.dllm_algorithm.run.call_args.args[2], expected)


if __name__ == "__main__":
    unittest.main()
