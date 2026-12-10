"""Tests for native MLX `/update_weights_from_disk` support.

Covers disk-based checkpoint replacement, cache invalidation, `weight_version`
publication, idle/MLX-overlap admission gating, non-disk transport rejection,
and pre-commit compatibility validation with atomic failure preservation.
"""

from __future__ import annotations

import importlib.util
import json
import platform
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=15, suite="extra-unit-test-mlx")

_IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
_HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
_SKIP_REASON = "requires Apple Silicon with mlx + mlx_lm"

if _IS_APPLE_SILICON and _HAS_MLX:
    import mlx.core as mx
    import torch
    from mlx.utils import tree_flatten
    from mlx_lm.models import llama, qwen3
    from sglang.srt.hardware_backend.mlx.kv_cache import MLXAttentionWrapper
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
    from sglang.srt.hardware_backend.mlx.model_runner_stub import (
        MlxModelRunnerStub,
        _DummyKVCache,
    )
    from sglang.srt.hardware_backend.mlx.sampling import MlxLogprobSpec
    from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker
    from sglang.srt.managers.io_struct import (
        BeginWeightUpdateReqInput,
        CheckWeightsReqInput,
        DestroyWeightsUpdateGroupReqInput,
        EndWeightUpdateReqInput,
        GetWeightsByNameReqInput,
        InitWeightsUpdateGroupReqInput,
        PluginWeightUpdateReqInput,
        UpdateWeightFromDiskReqInput,
        UpdateWeightsFromDistributedReqInput,
        UpdateWeightsFromIPCReqInput,
        UpdateWeightsFromTensorReqInput,
    )
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.pause_state import PauseState
    from sglang.srt.managers.scheduler_components.weight_updater import (
        SchedulerWeightUpdaterManager,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.runtime_context import get_context, get_serving
    from sglang.srt.utils.aio_rwlock import RWLock
    from sglang.test.test_utils import enter_scope, published_topology
    from sglang.test.tree_slots import tree_slots_of
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast


def _default_vocab() -> dict[str, int]:
    return {
        "<unk>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "alpha": 3,
        "beta": 4,
        "gamma": 5,
        "delta": 6,
        "epsilon": 7,
        "zeta": 8,
        "eta": 9,
        "theta": 10,
        "iota": 11,
        "kappa": 12,
        "lambda": 13,
        "mu": 14,
        "nu": 15,
    }


def _save_tokenizer(ckpt_dir: Path, vocab: dict[str, int]) -> None:
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    hf_tok.save_pretrained(str(ckpt_dir))


def _build_llama_checkpoint(
    ckpt_dir: Path,
    *,
    seed: int,
    vocab: dict[str, int] | None = None,
    lm_head_bias_token: int | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab = vocab or _default_vocab()
    _save_tokenizer(ckpt_dir, vocab)

    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "vocab_size": len(vocab),
        "tie_word_embeddings": False,
        "bos_token_id": vocab["<bos>"],
        "eos_token_id": vocab["<eos>"],
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))

    mx.random.seed(seed)
    args = llama.ModelArgs.from_dict(cfg)
    model = llama.Model(args)
    raw_weights = dict(tree_flatten(model.parameters()))
    # Scale weights and amplify distinct output token direction so A and B
    # produce unmistakably distinct tokens and selected-token logprobs.
    weights = {}
    for k, v in raw_weights.items():
        arr = mx.random.normal(shape=v.shape, dtype=mx.float32).astype(mx.float16) * 0.2
        if "norm" in k:
            arr = mx.ones(v.shape, dtype=mx.float16)
        weights[k] = arr
    if lm_head_bias_token is not None and "lm_head.weight" in weights:
        w = weights["lm_head.weight"].astype(mx.float32)
        boost = mx.zeros_like(w)
        boost[lm_head_bias_token, :] = 3.0
        weights["lm_head.weight"] = (w + boost).astype(mx.float16)
    mx.eval(list(weights.values()))
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), weights)
    return ckpt_dir


def _run_prompt_and_logprobs(
    runner: MlxModelRunner,
    prompt_ids: list[int],
    decode_steps: int = 2,
    req_id: str = "req-1",
) -> tuple[list[int], list[float]]:
    runner.clear()
    slot_ids = list(range(1, len(prompt_ids) + 1))
    spec = MlxLogprobSpec(top_ks=(0,), token_ids=(None,))
    pending_p = runner.prefill_start(
        req_id=req_id,
        new_token_ids=prompt_ids,
        full_token_ids=prompt_ids,
        prefix_slot_ids=[],
        new_slot_ids=slot_ids,
        req_pool_idx=0,
        needs_logits=True,
        logprob_spec=spec,
    )
    runner.eval_pending(pending_p)
    first_tok = runner.prefill_finalize(pending_p)
    p_lps = runner.collect_logprobs(pending_p.lazy_logprobs)
    tokens = [first_tok]
    chosen_lps = [float(p_lps.chosen[0])]

    for _ in range(decode_steps):
        pending_d = runner.decode_batch_start([req_id], logprob_spec=spec)
        runner.eval_pending(pending_d)
        next_tok = runner.decode_batch_finalize(pending_d)[0]
        d_lps = runner.collect_logprobs(pending_d.lazy_logprobs)
        tokens.append(next_tok)
        chosen_lps.append(float(d_lps.chosen[0]))

    runner.remove_request(req_id)
    return tokens, chosen_lps


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxUpdateWeightsFromDisk(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ckpt_a = _build_llama_checkpoint(
            self.root / "ckpt_a", seed=11, lm_head_bias_token=5
        )
        self.ckpt_b = _build_llama_checkpoint(
            self.root / "ckpt_b", seed=29, lm_head_bias_token=9
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _new_runner(self, ckpt: Path) -> MlxModelRunner:
        runner = MlxModelRunner(
            model_path=str(ckpt),
            pool_size=64,
            enable_sampling=True,
        )
        pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        runner.init_cache_pools(pool)
        return runner

    def test_round_trip_a_b_a_matches_fresh_loads_and_preserves_hooks(self):
        prompt = [1, 3, 4, 6]
        fresh_a = self._new_runner(self.ckpt_a)
        fresh_b = self._new_runner(self.ckpt_b)
        expected_a_tokens, expected_a_lps = _run_prompt_and_logprobs(fresh_a, prompt)
        expected_b_tokens, expected_b_lps = _run_prompt_and_logprobs(fresh_b, prompt)
        self.assertNotEqual(expected_a_tokens, expected_b_tokens)

        live = self._new_runner(self.ckpt_a)
        toks_0, lps_0 = _run_prompt_and_logprobs(live, prompt)
        self.assertEqual(toks_0, expected_a_tokens)
        self.assertEqual(len(lps_0), len(expected_a_lps))
        for got, exp in zip(lps_0, expected_a_lps):
            self.assertAlmostEqual(got, exp, places=4)

        # A -> B
        ok, msg = live.update_weights_from_disk(str(self.ckpt_b))
        self.assertTrue(ok, msg)
        self.assertIs(live._trunk, live.model.model)
        for layer in live.model.model.layers:
            self.assertIsInstance(layer.self_attn, MLXAttentionWrapper)

        toks_b, lps_b = _run_prompt_and_logprobs(live, prompt)
        self.assertEqual(toks_b, expected_b_tokens)
        for got, exp in zip(lps_b, expected_b_lps):
            self.assertAlmostEqual(got, exp, places=4)

        # B -> A round trip
        ok, msg = live.update_weights_from_disk(str(self.ckpt_a))
        self.assertTrue(ok, msg)
        toks_a2, lps_a2 = _run_prompt_and_logprobs(live, prompt)
        self.assertEqual(toks_a2, expected_a_tokens)
        for got, exp in zip(lps_a2, expected_a_lps):
            self.assertAlmostEqual(got, exp, places=4)

    def _build_scheduler_stack(self, ckpt: Path):
        from sglang.srt.runtime_context import get_parallel

        enter_scope(self, published_topology())
        enter_scope(
            self,
            get_context().override_server_args(weight_version="v0", load_format="auto"),
        )
        enter_scope(
            self, get_parallel().override(tp_group=SimpleNamespace(cpu_group=None))
        )

        env_ctx = patch.dict("os.environ", {"SGLANG_USE_MLX": "1"})
        env_ctx.__enter__()
        self.addCleanup(env_ctx.__exit__, None, None, None)

        from sglang.srt.hardware_backend.mlx.runtime import use_mlx

        use_mlx.cache_clear()
        self.addCleanup(use_mlx.cache_clear)

        pool_size = 64
        req_to_token_pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        dummy_kv = _DummyKVCache(size=pool_size, dtype=torch.float16, device="cpu")
        kv_allocator = TokenToKVPoolAllocator(
            size=pool_size,
            dtype=torch.float16,
            device="cpu",
            kvcache=dummy_kv,
            need_sort=False,
        )
        tree_cache = RadixCache(
            CacheInitParams(
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=kv_allocator,
                page_size=1,
                disable=False,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )

        mlx_runner = MlxModelRunner(
            model_path=str(ckpt),
            pool_size=pool_size,
            enable_sampling=True,
        )
        mlx_runner.init_cache_pools(req_to_token_pool)

        stub = object.__new__(MlxModelRunnerStub)
        stub.req_to_token_pool = req_to_token_pool
        stub.token_to_kv_pool = dummy_kv
        stub.token_to_kv_pool_allocator = kv_allocator
        stub.init_weight_updater()

        worker = MlxTpModelWorker.__new__(MlxTpModelWorker)
        worker._mlx_runner = mlx_runner
        worker._model_runner = stub
        worker.model_runner_list = [stub]
        worker._mlx_active_rids = set()
        worker._req_retraction_count = {}
        worker._mlx_pool_initialized = True

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.tp_worker = worker
        scheduler.draft_worker = None
        scheduler.tree_cache = tree_cache
        scheduler.req_to_token_pool = req_to_token_pool
        scheduler.token_to_kv_pool_allocator = kv_allocator
        scheduler.grammar_manager = SimpleNamespace(clear=lambda: None)
        scheduler.metrics_reporter = SimpleNamespace(
            reset_metrics=lambda: None, is_stats_logging_rank=False
        )
        scheduler.gc_controller = SimpleNamespace(on_cache_reset=lambda: None)
        scheduler.invariant_checker = SimpleNamespace(run=lambda *a, **k: None)
        scheduler.uocr_runtime = None
        scheduler.forward_stream = None
        scheduler.schedule_stream = None
        scheduler.pause_state = PauseState()
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: True, reqs=[])
        scheduler.last_batch = None
        scheduler.waiting_queue = []
        scheduler.result_queue = deque()
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_lmcache = False
        scheduler.enable_hicache_storage = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.enable_kv_cache_events = False
        scheduler.enable_custom_logit_processor = False
        scheduler.enable_dllm = False
        scheduler.dllm_manager = None
        scheduler.is_hybrid_swa = False
        scheduler.is_hybrid_gdn = False
        from sglang.srt.managers.scheduler_components.request_list import ListKind

        scheduler.request_lists = lambda: {ListKind.WAITING: scheduler.waiting_queue}
        scheduler.request_receiver = SimpleNamespace(has_pending=lambda: False)
        scheduler._pp_microbatches_drained = lambda: True

        manager = SchedulerWeightUpdaterManager(
            tp_worker=worker,
            draft_worker=None,
            memory_saver_adapter=None,
            flush_cache=scheduler.flush_cache,
            is_fully_idle=scheduler.is_fully_idle,
            scheduler=scheduler,
        )
        return scheduler, manager, worker, mlx_runner, tree_cache, kv_allocator

    def test_update_weights_flushes_radix_kv_and_runner_caches(self):
        prompt = [1, 3, 4, 6]
        fresh_b = self._new_runner(self.ckpt_b)
        expected_b_tokens, expected_b_lps = _run_prompt_and_logprobs(fresh_b, prompt)

        scheduler, manager, worker, mlx_runner, tree_cache, kv_allocator = (
            self._build_scheduler_stack(self.ckpt_a)
        )

        # Simulate prior request under weights A leaving cached prefix in RadixCache,
        # KV data in MlxAttentionKVPool, pooled cache object, and worker tracking.
        allocated_slots = kv_allocator.alloc(len(prompt)).tolist()
        pending = mlx_runner.prefill_start(
            req_id="req-old",
            new_token_ids=prompt,
            full_token_ids=prompt,
            prefix_slot_ids=[],
            new_slot_ids=allocated_slots,
            req_pool_idx=0,
            needs_logits=True,
        )
        mlx_runner.eval_pending(pending)
        mlx_runner.prefill_finalize(pending)
        worker._mlx_active_rids.add("req-old")
        worker._req_retraction_count["req-old"] = 0
        # Recycle one cache into _cache_pool too.
        mlx_runner.remove_request("req-old")
        self.assertTrue(mlx_runner._cache_pool)
        tree_cache.insert(
            InsertParams(
                key=RadixKey(prompt),
                value=torch.tensor(allocated_slots, dtype=torch.int64),
            )
        )
        self.assertGreater(tree_cache.evictable_size(), 0)
        self.assertEqual(
            tree_cache.match_prefix(
                MatchPrefixParams(key=RadixKey(prompt))
            ).device_prefix_len,
            len(prompt),
        )

        output = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(self.ckpt_b),
                weight_version="vB",
            )
        )
        self.assertTrue(output.success, output.message)
        self.assertEqual(tree_cache.evictable_size(), 0)
        self.assertEqual(
            tree_cache.match_prefix(
                MatchPrefixParams(key=RadixKey(prompt))
            ).device_prefix_len,
            0,
        )
        self.assertEqual(mlx_runner._cache_pool, [])
        self.assertEqual(mlx_runner._req_caches, {})
        self.assertEqual(worker._mlx_active_rids, set())
        self.assertEqual(worker._req_retraction_count, {})
        for k_buf, v_buf in zip(
            mlx_runner._attention_kv_pool.k_buffer,
            mlx_runner._attention_kv_pool.v_buffer,
        ):
            self.assertEqual(mx.abs(k_buf).max().item(), 0.0)
            self.assertEqual(mx.abs(v_buf).max().item(), 0.0)

        toks_b, lps_b = _run_prompt_and_logprobs(mlx_runner, prompt)
        self.assertEqual(toks_b, expected_b_tokens)
        for got, exp in zip(lps_b, expected_b_lps):
            self.assertAlmostEqual(got, exp, places=4)

    def test_non_disk_transports_rejected_without_side_effects(self):
        scheduler, manager, _, _, _, _ = self._build_scheduler_stack(self.ckpt_a)

        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
        ) as barrier_mock:
            calls = [
                (
                    "init_weights_update_group",
                    manager.init_weights_update_group(
                        InitWeightsUpdateGroupReqInput(
                            master_address="127.0.0.1",
                            master_port=29500,
                            rank_offset=0,
                            world_size=1,
                        )
                    ),
                ),
                (
                    "destroy_weights_update_group",
                    manager.destroy_weights_update_group(
                        DestroyWeightsUpdateGroupReqInput(group_name="g")
                    ),
                ),
                (
                    "begin_weight_update",
                    manager.begin_weight_update(BeginWeightUpdateReqInput()),
                ),
                (
                    "end_weight_update",
                    manager.end_weight_update(EndWeightUpdateReqInput()),
                ),
                (
                    "plugin_weight_update",
                    manager.plugin_weight_update(
                        PluginWeightUpdateReqInput(handler="ici")
                    ),
                ),
                (
                    "update_weights_from_distributed",
                    manager.update_weights_from_distributed(
                        UpdateWeightsFromDistributedReqInput(
                            names=["model.embed_tokens.weight"],
                            dtypes=["float16"],
                            shapes=[[16, 32]],
                        )
                    ),
                ),
                (
                    "update_weights_from_tensor",
                    manager.update_weights_from_tensor(
                        UpdateWeightsFromTensorReqInput(serialized_named_tensors=[])
                    ),
                ),
                (
                    "update_weights_from_ipc",
                    manager.update_weights_from_ipc(
                        UpdateWeightsFromIPCReqInput(
                            zmq_handles={"0": "ipc:///tmp/test"},
                        )
                    ),
                ),
                (
                    "check_weights",
                    manager.check_weights(CheckWeightsReqInput(action="check")),
                ),
            ]

            for name, out in calls:
                with self.subTest(op=name):
                    self.assertFalse(out.success, f"{name} should fail on MLX")
                    self.assertIn("update_weights_from_disk", out.message)
            barrier_mock.assert_not_called()
            self.assertIsNone(manager._session)
            self.assertEqual(get_serving().weight_version, "v0")

    def test_weight_version_and_model_path_propagated_across_round_trip(self):
        import asyncio

        scheduler, manager, _, mlx_runner, _, _ = self._build_scheduler_stack(
            self.ckpt_a
        )
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.is_pause = False
        tm.is_pause_cond = asyncio.Condition()
        tm.model_update_lock = RWLock()
        tm.elastic_worker_count = 1
        tm.model_path = str(self.ckpt_a)
        tm.served_model_name = str(self.ckpt_a)
        tm.mm_processor = None

        def _dispatch_to_scheduler(req):
            out = manager.update_weights_from_disk(req)
            tm.model_update_result.set_result(out)

        tm._dispatch_to_scheduler = _dispatch_to_scheduler

        async def _drive():
            tm.event_loop = asyncio.get_running_loop()
            ok1, _, _ = await tm.update_weights_from_disk(
                UpdateWeightFromDiskReqInput(
                    model_path=str(self.ckpt_b),
                    weight_version="v1-ckpt-b",
                ),
                request=None,
            )
            self.assertTrue(ok1)
            self.assertEqual(get_serving().weight_version, "v1-ckpt-b")
            self.assertEqual(tm.config_value("weight_version"), "v1-ckpt-b")
            self.assertEqual(tm.model_path, str(self.ckpt_b))

            ok2, _, _ = await tm.update_weights_from_disk(
                UpdateWeightFromDiskReqInput(
                    model_path=str(self.ckpt_a),
                    weight_version="v2-ckpt-a",
                ),
                request=None,
            )
            self.assertTrue(ok2)
            self.assertEqual(get_serving().weight_version, "v2-ckpt-a")
            self.assertEqual(tm.config_value("weight_version"), "v2-ckpt-a")
            self.assertEqual(tm.model_path, str(self.ckpt_a))

            ok_fail, _, _ = await tm.update_weights_from_disk(
                UpdateWeightFromDiskReqInput(
                    model_path=str(self.root / "does_not_exist"),
                    weight_version="v3-must-not-stick",
                ),
                request=None,
            )
            self.assertFalse(ok_fail)
            self.assertEqual(get_serving().weight_version, "v2-ckpt-a")
            self.assertEqual(tm.config_value("weight_version"), "v2-ckpt-a")
            self.assertEqual(tm.model_path, str(self.ckpt_a))

        asyncio.run(_drive())

    def test_update_rejected_when_busy_or_mlx_overlap_pending_and_retries_after_drain(
        self,
    ):
        from sglang.srt.hardware_backend.mlx.scheduler_mixin import MlxPendingJob

        prompt = [1, 3, 4, 6]
        fresh_a = self._new_runner(self.ckpt_a)
        fresh_b = self._new_runner(self.ckpt_b)
        expected_a_tokens, expected_a_lps = _run_prompt_and_logprobs(fresh_a, prompt)
        expected_b_tokens, expected_b_lps = _run_prompt_and_logprobs(fresh_b, prompt)

        scheduler, manager, worker, mlx_runner, tree_cache, kv_allocator = (
            self._build_scheduler_stack(self.ckpt_a)
        )
        # Seed a cached prefix entry to prove busy rejections do not flush caches.
        slots = kv_allocator.alloc(len(prompt)).tolist()
        tree_cache.insert(
            InsertParams(
                key=RadixKey(prompt),
                value=torch.tensor(slots, dtype=torch.int64),
            )
        )

        def _assert_rejected(reason: str):
            out = manager.update_weights_from_disk(
                UpdateWeightFromDiskReqInput(
                    model_path=str(self.ckpt_b),
                    weight_version="v-busy",
                )
            )
            self.assertFalse(out.success, f"expected rejection when {reason}")
            self.assertEqual(get_serving().weight_version, "v0")
            self.assertGreater(tree_cache.evictable_size(), 0)
            toks, lps = _run_prompt_and_logprobs(mlx_runner, prompt)
            self.assertEqual(toks, expected_a_tokens)
            for got, exp in zip(lps, expected_a_lps):
                self.assertAlmostEqual(got, exp, places=4)

        # 1. Running batch busy
        scheduler.running_batch = SimpleNamespace(
            is_empty=lambda: False, reqs=[object()]
        )
        _assert_rejected("running_batch non-empty")
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: True, reqs=[])

        # 2. Waiting queue busy (unpaused)
        scheduler.waiting_queue = [object()]
        _assert_rejected("waiting_queue non-empty")
        scheduler.waiting_queue = []

        # 3. MLX overlap queue non-empty while running_batch is empty
        pending_job = MlxPendingJob(
            batch_copy=SimpleNamespace(is_empty=lambda: False),
            schedule_batch=SimpleNamespace(),
            reqs=[],
            launch=MagicMock(),
            chain_safe=False,
        )
        scheduler.result_queue.append(pending_job)
        self.assertFalse(scheduler.is_fully_idle())
        _assert_rejected("mlx overlap result_queue non-empty")

        # 4. In-place pause with pending overlap job / running request
        scheduler.pause_state.pause()
        _assert_rejected("paused in_place with overlap pending")
        scheduler.pause_state = PauseState()

        # Drain overlap queue and verify retry succeeds cleanly.
        scheduler.result_queue.clear()
        self.assertTrue(scheduler.is_fully_idle())
        retry_out = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(self.ckpt_b),
                weight_version="vB",
            )
        )
        self.assertTrue(retry_out.success, retry_out.message)
        self.assertEqual(get_serving().weight_version, "vB")
        self.assertEqual(tree_cache.evictable_size(), 0)
        toks_b, lps_b = _run_prompt_and_logprobs(mlx_runner, prompt)
        self.assertEqual(toks_b, expected_b_tokens)
        for got, exp in zip(lps_b, expected_b_lps):
            self.assertAlmostEqual(got, exp, places=4)

    def test_single_runner_constraint_rejects_draft_worker(self):
        _, manager, _, _, _, _ = self._build_scheduler_stack(self.ckpt_a)
        manager.draft_worker = SimpleNamespace(
            weight_update_runners=lambda: [
                ("draft", SimpleNamespace(weight_updater=MagicMock()))
            ]
        )
        out = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(self.ckpt_b),
                weight_version="vB",
            )
        )
        self.assertFalse(out.success)
        self.assertIn("single", out.message.lower())
        self.assertEqual(get_serving().weight_version, "v0")

    def _copy_ckpt_with_config(
        self, dst: Path, cfg_patch: dict | None = None, *, keep_tokenizer: bool = True
    ) -> Path:
        import shutil

        dst.mkdir(parents=True, exist_ok=True)
        for item in self.ckpt_a.iterdir():
            if not keep_tokenizer and "token" in item.name:
                continue
            shutil.copy2(item, dst / item.name)
        if cfg_patch is not None:
            cfg = json.loads((dst / "config.json").read_text())
            cfg.update(cfg_patch)
            (dst / "config.json").write_text(json.dumps(cfg))
        return dst

    def test_incompatible_checkpoints_rejected_atomically_preserving_weights_and_version(
        self,
    ):
        prompt = [1, 3, 4, 6]
        fresh_a = self._new_runner(self.ckpt_a)
        fresh_b = self._new_runner(self.ckpt_b)
        expected_a_tokens, expected_a_lps = _run_prompt_and_logprobs(fresh_a, prompt)
        expected_b_tokens, expected_b_lps = _run_prompt_and_logprobs(fresh_b, prompt)

        scheduler, manager, worker, mlx_runner, tree_cache, kv_allocator = (
            self._build_scheduler_stack(self.ckpt_a)
        )

        # Build invalid candidate checkpoints.
        quant_dir = self._copy_ckpt_with_config(
            self.root / "bad_quant", {"quantization": {"bits": 4, "group_size": 64}}
        )
        vlm_dir = self._copy_ckpt_with_config(
            self.root / "bad_vlm", {"vision_config": {"hidden_size": 32}}
        )
        moe_dir = self._copy_ckpt_with_config(
            self.root / "bad_moe", {"num_local_experts": 4}
        )
        cfg_mismatch_dir = self._copy_ckpt_with_config(
            self.root / "bad_cfg", {"hidden_size": 64}
        )
        no_tok_dir = self._copy_ckpt_with_config(
            self.root / "bad_no_tok", keep_tokenizer=False
        )

        bad_tok_dir = self._copy_ckpt_with_config(self.root / "bad_tok")
        alt_vocab = dict(_default_vocab())
        alt_vocab["extra_tok"] = len(alt_vocab)
        _save_tokenizer(bad_tok_dir, alt_vocab)

        shape_dir = self._copy_ckpt_with_config(self.root / "bad_shape")
        w_shape = dict(mx.load(str(shape_dir / "model.safetensors")))
        w_shape["lm_head.weight"] = mx.zeros(
            (len(_default_vocab()), 16), dtype=mx.float16
        )
        mx.save_safetensors(str(shape_dir / "model.safetensors"), w_shape)

        dtype_dir = self._copy_ckpt_with_config(self.root / "bad_dtype")
        w_dtype = dict(mx.load(str(dtype_dir / "model.safetensors")))
        w_dtype["lm_head.weight"] = w_dtype["lm_head.weight"].astype(mx.float32)
        mx.save_safetensors(str(dtype_dir / "model.safetensors"), w_dtype)

        missing_dir = self._copy_ckpt_with_config(self.root / "bad_missing")
        w_missing = dict(mx.load(str(missing_dir / "model.safetensors")))
        w_missing.pop("lm_head.weight")
        mx.save_safetensors(str(missing_dir / "model.safetensors"), w_missing)

        evil_dir = self._copy_ckpt_with_config(
            self.root / "bad_evil", {"model_file": "evil.py"}
        )
        (evil_dir / "evil.py").write_text(
            "from pathlib import Path\n"
            "Path(__file__).with_name('marker.txt').write_text('pwned')\n"
        )

        cases = [
            ("unsupported_load_format", self.ckpt_b, "gguf"),
            ("quantized_checkpoint", quant_dir, None),
            ("vlm_checkpoint", vlm_dir, None),
            ("moe_checkpoint", moe_dir, None),
            ("config_mismatch", cfg_mismatch_dir, None),
            ("missing_tokenizer", no_tok_dir, None),
            ("tokenizer_mismatch", bad_tok_dir, None),
            ("shape_mismatch", shape_dir, None),
            ("dtype_mismatch", dtype_dir, None),
            ("missing_tensor", missing_dir, None),
            ("untrusted_model_file", evil_dir, None),
        ]

        for label, bad_path, load_fmt in cases:
            with self.subTest(case=label):
                out = manager.update_weights_from_disk(
                    UpdateWeightFromDiskReqInput(
                        model_path=str(bad_path),
                        load_format=load_fmt,
                        weight_version=f"v-{label}",
                    )
                )
                self.assertFalse(out.success, f"{label} should have been rejected")
                self.assertEqual(get_serving().weight_version, "v0")
                toks, lps = _run_prompt_and_logprobs(mlx_runner, prompt)
                self.assertEqual(toks, expected_a_tokens)
                for got, exp in zip(lps, expected_a_lps):
                    self.assertAlmostEqual(got, exp, places=4)

        self.assertFalse((evil_dir / "marker.txt").exists())

        # Valid update still succeeds after failed validations.
        ok_out = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(self.ckpt_b),
                weight_version="vB",
            )
        )
        self.assertTrue(ok_out.success, ok_out.message)
        self.assertEqual(get_serving().weight_version, "vB")
        toks_b, lps_b = _run_prompt_and_logprobs(mlx_runner, prompt)
        self.assertEqual(toks_b, expected_b_tokens)
        for got, exp in zip(lps_b, expected_b_lps):
            self.assertAlmostEqual(got, exp, places=4)

    def test_qwen3_tied_embeddings_sanitize_round_trip(self):
        vocab = _default_vocab()

        def _build_qwen3(ckpt_dir: Path, seed: int, bias_token: int) -> Path:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _save_tokenizer(ckpt_dir, vocab)
            cfg = {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "rms_norm_eps": 1e-6,
                "vocab_size": len(vocab),
                "max_position_embeddings": 128,
                "rope_theta": 10000.0,
                "tie_word_embeddings": True,
                "bos_token_id": vocab["<bos>"],
                "eos_token_id": vocab["<eos>"],
            }
            (ckpt_dir / "config.json").write_text(json.dumps(cfg))
            mx.random.seed(seed)
            model = qwen3.Model(qwen3.ModelArgs.from_dict(cfg))
            weights = {}
            for k, v in tree_flatten(model.parameters()):
                arr = (
                    mx.ones(v.shape, dtype=mx.float16)
                    if "norm" in k
                    else mx.random.normal(shape=v.shape, dtype=mx.float32).astype(
                        mx.float16
                    )
                    * 0.2
                )
                weights[k] = arr
            emb = weights["model.embed_tokens.weight"].astype(mx.float32)
            boost = mx.zeros_like(emb)
            boost[bias_token, :] = 3.0
            weights["model.embed_tokens.weight"] = (emb + boost).astype(mx.float16)
            # Include redundant lm_head.weight as HF checkpoints do; sanitize() must drop it.
            weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
            mx.eval(list(weights.values()))
            mx.save_safetensors(str(ckpt_dir / "model.safetensors"), weights)
            return ckpt_dir

        q_a = _build_qwen3(self.root / "qwen3_a", seed=7, bias_token=4)
        q_b = _build_qwen3(self.root / "qwen3_b", seed=19, bias_token=10)
        prompt = [1, 3, 5, 6]
        exp_a_toks, exp_a_lps = _run_prompt_and_logprobs(self._new_runner(q_a), prompt)
        exp_b_toks, exp_b_lps = _run_prompt_and_logprobs(self._new_runner(q_b), prompt)
        self.assertNotEqual(exp_a_toks, exp_b_toks)

        live = self._new_runner(q_a)
        ok, msg = live.update_weights_from_disk(str(q_b))
        self.assertTrue(ok, msg)
        toks_b, lps_b = _run_prompt_and_logprobs(live, prompt)
        self.assertEqual(toks_b, exp_b_toks)
        for got, exp in zip(lps_b, exp_b_lps):
            self.assertAlmostEqual(got, exp, places=4)

        ok, msg = live.update_weights_from_disk(str(q_a))
        self.assertTrue(ok, msg)
        toks_a, lps_a = _run_prompt_and_logprobs(live, prompt)
        self.assertEqual(toks_a, exp_a_toks)
        for got, exp in zip(lps_a, exp_a_lps):
            self.assertAlmostEqual(got, exp, places=4)

    def test_sharded_safetensors_and_nullable_config_and_get_weights_by_name(self):
        _, manager, _, mlx_runner, _, _ = self._build_scheduler_stack(self.ckpt_a)

        # Verify get_weights_by_name reads from native MLX weights without crashing on _DummyModel
        before = manager.get_weights_by_name(
            GetWeightsByNameReqInput(name="lm_head.weight", truncate_size=4)
        ).parameter
        self.assertEqual(len(before), 4)

        # Build sharded checkpoint B with explicit null quantization/vision keys (as HF exports do)
        sharded_b = self._copy_ckpt_with_config(
            self.root / "sharded_b",
            {"quantization_config": None, "vision_config": None},
        )
        (sharded_b / "model.safetensors").unlink()
        weights_b = dict(mx.load(str(self.ckpt_b / "model.safetensors")))
        items = list(weights_b.items())
        mid = len(items) // 2
        shard1 = dict(items[:mid])
        shard2 = dict(items[mid:])
        mx.save_safetensors(str(sharded_b / "model-00001-of-00002.safetensors"), shard1)
        mx.save_safetensors(str(sharded_b / "model-00002-of-00002.safetensors"), shard2)
        weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
        weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
        (sharded_b / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )

        # Reject shard traversal cleanly
        traversal_dir = self._copy_ckpt_with_config(self.root / "bad_traversal")
        (traversal_dir / "model.safetensors").unlink()
        (traversal_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {"weight_map": {"lm_head.weight": "../ckpt_b/model.safetensors"}}
            )
        )
        bad_out = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(traversal_dir),
                weight_version="v-bad-traversal",
            )
        )
        self.assertFalse(bad_out.success)
        self.assertEqual(get_serving().weight_version, "v0")

        # Valid sharded update succeeds and updates parameter returned by get_weights_by_name
        ok_out = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(sharded_b),
                weight_version="vB-sharded",
            )
        )
        self.assertTrue(ok_out.success, ok_out.message)
        after = manager.get_weights_by_name(
            GetWeightsByNameReqInput(name="lm_head.weight", truncate_size=4)
        ).parameter
        self.assertEqual(len(after), 4)
        self.assertNotEqual(before, after)

    def test_flush_cache_false_rejected_preserving_weights_version_and_cache(self):
        prompt = [1, 3, 4, 6]
        expected_a_tokens, expected_a_lps = _run_prompt_and_logprobs(
            self._new_runner(self.ckpt_a), prompt
        )
        _, manager, _, mlx_runner, tree_cache, kv_allocator = (
            self._build_scheduler_stack(self.ckpt_a)
        )
        slots = kv_allocator.alloc(len(prompt)).tolist()
        tree_cache.insert(
            InsertParams(
                key=RadixKey(prompt),
                value=torch.tensor(slots, dtype=torch.int64),
            )
        )

        out = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(self.ckpt_b),
                weight_version="vB-noflush",
                flush_cache=False,
            )
        )
        self.assertFalse(out.success)
        self.assertIn("flush_cache", out.message)
        self.assertEqual(get_serving().weight_version, "v0")
        self.assertGreater(tree_cache.evictable_size(), 0)
        toks, lps = _run_prompt_and_logprobs(mlx_runner, prompt)
        self.assertEqual(toks, expected_a_tokens)
        for got, exp in zip(lps, expected_a_lps):
            self.assertAlmostEqual(got, exp, places=4)

    def test_sharded_huggingface_symlink_snapshot_allowed(self):
        prompt = [1, 3, 4, 6]
        expected_b_tokens, expected_b_lps = _run_prompt_and_logprobs(
            self._new_runner(self.ckpt_b), prompt
        )
        _, manager, _, mlx_runner, _, _ = self._build_scheduler_stack(self.ckpt_a)

        blobs_dir = self.root / "hf_blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        snap_dir = self._copy_ckpt_with_config(self.root / "hf_snapshot")
        (snap_dir / "model.safetensors").unlink()

        weights_b = dict(mx.load(str(self.ckpt_b / "model.safetensors")))
        items = list(weights_b.items())
        mid = len(items) // 2
        shard1, shard2 = dict(items[:mid]), dict(items[mid:])
        blob1 = blobs_dir / "sha256_shard_1.safetensors"
        blob2 = blobs_dir / "sha256_shard_2.safetensors"
        mx.save_safetensors(str(blob1), shard1)
        mx.save_safetensors(str(blob2), shard2)

        link1 = snap_dir / "model-00001-of-00002.safetensors"
        link2 = snap_dir / "model-00002-of-00002.safetensors"
        link1.symlink_to(blob1)
        link2.symlink_to(blob2)

        weight_map = {k: link1.name for k in shard1}
        weight_map.update({k: link2.name for k in shard2})
        (snap_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )

        out = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(snap_dir),
                weight_version="vB-hf-symlink",
            )
        )
        self.assertTrue(out.success, out.message)
        self.assertEqual(get_serving().weight_version, "vB-hf-symlink")
        toks_b, lps_b = _run_prompt_and_logprobs(mlx_runner, prompt)
        self.assertEqual(toks_b, expected_b_tokens)
        for got, exp in zip(lps_b, expected_b_lps):
            self.assertAlmostEqual(got, exp, places=4)


if __name__ == "__main__":
    unittest.main()
