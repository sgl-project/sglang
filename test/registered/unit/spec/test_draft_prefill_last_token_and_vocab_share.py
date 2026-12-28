"""CPU unit tests for single-layer EAGLE/MTP draft prefill pruning and
pre-profiling draft vocabulary sharing."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel, get_spec
from sglang.srt.speculative.draft_utils import single_layer_draft_extend_last_index
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    MultiLayerEagleDraftWorker,
)
from sglang.srt.speculative.pp_draft_embedding import (
    can_defer_draft_vocab_allocation,
    defer_draft_vocab_module,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_DIST_OWNED_BY_MODULE = False
_MODULE_CTX_OVERRIDE = None
_ROPE_PATCH = None


def setUpModule():
    """Ensure single-rank TP/PP distributed environment is initialized on CPU."""
    global _DIST_OWNED_BY_MODULE, _MODULE_CTX_OVERRIDE, _ROPE_PATCH
    import socket

    import sglang.srt.layers.rotary_embedding.base as rope_base
    from sglang.srt.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.distributed.parallel_state import model_parallel_is_initialized

    # Use RotaryEmbedding's pure-PyTorch CPU path without requiring vllm._custom_ops.
    _ROPE_PATCH = mock.patch.multiple(
        rope_base, _is_cpu=True, _is_cpu_amx_available=False
    )
    _ROPE_PATCH.start()

    _MODULE_CTX_OVERRIDE = get_context().override_server_args(
        disable_shared_experts_fusion=True,
    )
    _MODULE_CTX_OVERRIDE.install()

    if not model_parallel_is_initialized():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=0,
            backend="gloo",
        )
        initialize_model_parallel(backend="gloo")
        _DIST_OWNED_BY_MODULE = True
    get_parallel().override_permanently(
        tp_rank=0,
        pp_rank=0,
        attn_dp_rank=0,
        attn_cp_rank=0,
        attn_tp_rank=0,
        moe_ep_rank=0,
        moe_dp_rank=0,
        moe_tp_rank=0,
    )


def tearDownModule():
    global _DIST_OWNED_BY_MODULE, _MODULE_CTX_OVERRIDE, _ROPE_PATCH
    try:
        if _DIST_OWNED_BY_MODULE:
            from sglang.srt.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
                model_parallel_is_initialized,
            )

            if model_parallel_is_initialized():
                destroy_model_parallel()
                destroy_distributed_environment()
            get_parallel().clear_stamp()
            _DIST_OWNED_BY_MODULE = False
    finally:
        if _MODULE_CTX_OVERRIDE is not None:
            _MODULE_CTX_OVERRIDE.restore()
            _MODULE_CTX_OVERRIDE = None
        if _ROPE_PATCH is not None:
            _ROPE_PATCH.stop()
            _ROPE_PATCH = None


class _SingleLayerDraftHarness(nn.Module):
    """Minimal single-layer Qwen3.5 attention draft stack for CPU equivalence tests."""

    def __init__(self, config):
        super().__init__()
        from sglang.srt.layers.utils.layer_list import make_layers
        from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

        layers = make_layers(
            1,
            lambda idx, prefix: Qwen3_5AttentionDecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=None,
                prefix=f"{prefix}.self_attn",
                is_nextn=True,
            ),
            prefix="mtp.layers",
        )
        self.layer = layers[0]
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            prefix="lm_head",
        )
        self.logits_processor = LogitsProcessor(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        backend: TorchNativeAttnBackend,
        *,
        disable_last_token_prune: bool = False,
    ):
        with forward_context(
            ForwardContext(attn_backend=backend), forward_batch=forward_batch
        ):
            residual_batch.start(forward_batch)
            out = self.layer(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                disable_last_token_prune=disable_last_token_prune,
            )
            out = residual_batch.final_norm(
                out,
                forward_batch,
                self.norm,
                skip_empty=True,
            )
            return self.logits_processor(input_ids, out, self.lm_head, forward_batch)


class TestSingleLayerDraftPrefillPruning(CustomTestCase):
    @staticmethod
    def _make_config(dtype=torch.float32, num_hidden_layers=1):
        return SimpleNamespace(
            model_type="qwen3_5_text",
            hidden_size=64,
            intermediate_size=128,
            hidden_act="silu",
            num_hidden_layers=num_hidden_layers,
            full_attention_interval=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            max_position_embeddings=512,
            attn_output_gate=True,
            is_causal=True,
            vocab_size=96,
            dtype=dtype,
        )

    @staticmethod
    def _make_backend_and_pools(
        *,
        max_reqs=8,
        max_context_len=256,
        pool_size=512,
        head_num=2,
        head_dim=16,
        dtype=torch.float32,
    ):
        req_pool = ReqToTokenPool(max_reqs, max_context_len, "cpu", False)
        kv_pool = MHATokenToKVPool(
            size=pool_size,
            page_size=1,
            dtype=dtype,
            head_num=head_num,
            head_dim=head_dim,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        runner = SimpleNamespace(
            device="cpu",
            req_to_token_pool=req_pool,
            token_to_kv_pool=kv_pool,
            runner_ids=None,
        )
        backend = TorchNativeAttnBackend(runner)
        return backend, req_pool, kv_pool

    @staticmethod
    def _build_ragged_extend_batch(
        *,
        backend,
        req_pool,
        kv_pool,
        prefix_lens_list,
        extend_lens_list,
        seed_kv: torch.Tensor,
    ):
        bs = len(extend_lens_list)
        seq_lens_list = [p + e for p, e in zip(prefix_lens_list, extend_lens_list)]
        total_extend = sum(extend_lens_list)

        req_pool_indices = torch.arange(bs, dtype=torch.int32)
        cursor = 1  # slot 0 stays reserved
        out_locs = []
        for req_idx, (p_len, e_len) in enumerate(
            zip(prefix_lens_list, extend_lens_list)
        ):
            if p_len > 0:
                prefix_slots = torch.arange(cursor, cursor + p_len, dtype=torch.int32)
                req_pool.req_to_token[req_idx, :p_len] = prefix_slots
                kv_pool.k_buffer[0][prefix_slots] = seed_kv[0, :p_len]
                kv_pool.v_buffer[0][prefix_slots] = seed_kv[1, :p_len]
                cursor += p_len
            ext_slots = torch.arange(cursor, cursor + e_len, dtype=torch.int32)
            req_pool.req_to_token[req_idx, p_len : p_len + e_len] = ext_slots
            out_locs.append(ext_slots)
            cursor += e_len

        out_cache_loc = torch.cat(out_locs, dim=0).to(torch.int64)
        extend_seq_lens = torch.tensor(extend_lens_list, dtype=torch.int32)
        extend_prefix_lens = torch.tensor(prefix_lens_list, dtype=torch.int32)
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
        extend_start_loc = torch.zeros(bs, dtype=torch.int32)
        if bs > 1:
            extend_start_loc[1:] = torch.cumsum(extend_seq_lens[:-1], dim=0)

        positions = torch.cat(
            [
                torch.arange(p_len, p_len + e_len, dtype=torch.int64)
                for p_len, e_len in zip(prefix_lens_list, extend_lens_list)
            ],
            dim=0,
        )
        input_ids = torch.randint(0, 96, (total_extend,), dtype=torch.int64)

        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=bs,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=sum(seq_lens_list),
            seq_lens_cpu=seq_lens.clone(),
            extend_num_tokens=total_extend,
            extend_seq_lens=extend_seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_start_loc=extend_start_loc,
            extend_prefix_lens_cpu=list(prefix_lens_list),
            extend_seq_lens_cpu=list(extend_lens_list),
            return_logprob=False,
            capture_hidden_mode=CaptureHiddenMode.LAST,
            positions=positions,
        )
        fb.attn_backend = backend
        backend.init_forward_metadata(fb)
        return fb

    def test_ragged_extend_with_cached_prefix_matches_full_extend_and_decode(self):
        torch.manual_seed(42)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        self.addCleanup(lambda: torch.set_default_dtype(prev_dtype))

        cfg = self._make_config(dtype=torch.float32, num_hidden_layers=1)
        harness_ref = _SingleLayerDraftHarness(cfg).eval()
        for p in harness_ref.parameters():
            nn.init.normal_(p, mean=0.0, std=0.05)
        harness_opt = _SingleLayerDraftHarness(cfg).eval()
        harness_opt.load_state_dict(harness_ref.state_dict())

        prefix_lens = [16, 0, 29]
        extend_lens = [11, 23, 7]
        total_extend = sum(extend_lens)
        bs = len(extend_lens)
        seed_kv = torch.randn(2, 32, cfg.num_key_value_heads, cfg.head_dim)
        init_hidden = torch.randn(total_extend, cfg.hidden_size)

        backend_ref, req_ref, kv_ref = self._make_backend_and_pools()
        fb_ref = self._build_ragged_extend_batch(
            backend=backend_ref,
            req_pool=req_ref,
            kv_pool=kv_ref,
            prefix_lens_list=prefix_lens,
            extend_lens_list=extend_lens,
            seed_kv=seed_kv,
        )

        backend_opt, req_opt, kv_opt = self._make_backend_and_pools()
        fb_opt = self._build_ragged_extend_batch(
            backend=backend_opt,
            req_pool=req_opt,
            kv_pool=kv_opt,
            prefix_lens_list=prefix_lens,
            extend_lens_list=extend_lens,
            seed_kv=seed_kv,
        )
        fb_opt.input_ids = fb_ref.input_ids.clone()

        o_proj_rows = []
        mlp_rows = []
        orig_o_proj = harness_opt.layer.o_proj.forward
        orig_mlp = harness_opt.layer.mlp.forward

        def wrapped_o_proj(x, *a, **kw):
            o_proj_rows.append(x.shape[0])
            return orig_o_proj(x, *a, **kw)

        def wrapped_mlp(x, *a, **kw):
            mlp_rows.append(x.shape[0])
            return orig_mlp(x, *a, **kw)

        harness_opt.layer.o_proj.forward = wrapped_o_proj
        harness_opt.layer.mlp.forward = wrapped_mlp

        with torch.no_grad():
            out_ref = harness_ref(
                fb_ref.input_ids,
                fb_ref.positions,
                init_hidden.clone(),
                fb_ref,
                backend_ref,
                disable_last_token_prune=True,
            )
            out_opt = harness_opt(
                fb_opt.input_ids,
                fb_opt.positions,
                init_hidden.clone(),
                fb_opt,
                backend_opt,
                disable_last_token_prune=False,
            )

        self.assertFalse(fb_ref.extend_hidden_states_pruned)
        self.assertTrue(fb_opt.extend_hidden_states_pruned)
        self.assertEqual(o_proj_rows, [bs])
        self.assertEqual(mlp_rows, [bs])

        # Every KV slot (cached prefix + all N extend tokens) must be bit-exact.
        self.assertEqual(
            (kv_ref.k_buffer[0] - kv_opt.k_buffer[0]).abs().max().item(), 0.0
        )
        self.assertEqual(
            (kv_ref.v_buffer[0] - kv_opt.v_buffer[0]).abs().max().item(), 0.0
        )
        torch.testing.assert_close(
            out_opt.hidden_states, out_ref.hidden_states, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            out_opt.next_token_logits,
            out_ref.next_token_logits,
            rtol=1e-5,
            atol=1e-6,
        )

        # Run a follow-up DECODE step reading back all N cached extend KV slots.
        decode_hidden = torch.randn(bs, cfg.hidden_size)
        decode_ids = torch.randint(0, cfg.vocab_size, (bs,), dtype=torch.int64)
        decode_seq_lens = torch.tensor(
            [p + e + 1 for p, e in zip(prefix_lens, extend_lens)], dtype=torch.int32
        )
        decode_positions = (decode_seq_lens - 1).to(torch.int64)
        decode_locs = torch.tensor([300, 301, 302], dtype=torch.int64)
        for req_idx in range(bs):
            pos = int(decode_positions[req_idx].item())
            req_ref.req_to_token[req_idx, pos] = int(decode_locs[req_idx].item())
            req_opt.req_to_token[req_idx, pos] = int(decode_locs[req_idx].item())

        def make_decode_fb(backend):
            fb = ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=bs,
                input_ids=decode_ids,
                req_pool_indices=torch.arange(bs, dtype=torch.int32),
                seq_lens=decode_seq_lens,
                out_cache_loc=decode_locs,
                seq_lens_sum=int(decode_seq_lens.sum().item()),
                seq_lens_cpu=decode_seq_lens.clone(),
                capture_hidden_mode=CaptureHiddenMode.LAST,
                positions=decode_positions,
            )
            fb.attn_backend = backend
            backend.init_forward_metadata(fb)
            return fb

        with torch.no_grad():
            dec_ref = harness_ref(
                decode_ids,
                decode_positions,
                decode_hidden.clone(),
                make_decode_fb(backend_ref),
                backend_ref,
            )
            dec_opt = harness_opt(
                decode_ids,
                decode_positions,
                decode_hidden.clone(),
                make_decode_fb(backend_opt),
                backend_opt,
            )

        torch.testing.assert_close(
            dec_opt.next_token_logits, dec_ref.next_token_logits, rtol=1e-6, atol=1e-6
        )

    def test_post_attention_fallback_prunes_o_proj_and_mlp_when_backend_declines(self):
        torch.manual_seed(7)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        self.addCleanup(lambda: torch.set_default_dtype(prev_dtype))

        cfg = self._make_config(dtype=torch.float32, num_hidden_layers=1)
        harness_ref = _SingleLayerDraftHarness(cfg).eval()
        for p in harness_ref.parameters():
            nn.init.normal_(p, mean=0.0, std=0.05)
        harness_opt = _SingleLayerDraftHarness(cfg).eval()
        harness_opt.load_state_dict(harness_ref.state_dict())

        prefix_lens = [8, 12]
        extend_lens = [15, 9]
        bs = len(extend_lens)
        seed_kv = torch.randn(2, 16, cfg.num_key_value_heads, cfg.head_dim)
        init_hidden = torch.randn(sum(extend_lens), cfg.hidden_size)

        backend_ref, req_ref, kv_ref = self._make_backend_and_pools()
        fb_ref = self._build_ragged_extend_batch(
            backend=backend_ref,
            req_pool=req_ref,
            kv_pool=kv_ref,
            prefix_lens_list=prefix_lens,
            extend_lens_list=extend_lens,
            seed_kv=seed_kv,
        )

        backend_opt, req_opt, kv_opt = self._make_backend_and_pools()
        backend_opt.supports_extend_last_token = lambda layer, fb: False
        fb_opt = self._build_ragged_extend_batch(
            backend=backend_opt,
            req_pool=req_opt,
            kv_pool=kv_opt,
            prefix_lens_list=prefix_lens,
            extend_lens_list=extend_lens,
            seed_kv=seed_kv,
        )
        fb_opt.input_ids = fb_ref.input_ids.clone()

        mlp_rows = []
        orig_mlp = harness_opt.layer.mlp.forward
        harness_opt.layer.mlp.forward = lambda x, *a, **kw: (
            mlp_rows.append(x.shape[0]) or orig_mlp(x, *a, **kw)
        )

        with torch.no_grad():
            out_ref = harness_ref(
                fb_ref.input_ids,
                fb_ref.positions,
                init_hidden.clone(),
                fb_ref,
                backend_ref,
                disable_last_token_prune=True,
            )
            out_opt = harness_opt(
                fb_opt.input_ids,
                fb_opt.positions,
                init_hidden.clone(),
                fb_opt,
                backend_opt,
            )

        self.assertTrue(fb_opt.extend_hidden_states_pruned)
        self.assertEqual(mlp_rows, [bs])
        torch.testing.assert_close(
            out_opt.next_token_logits, out_ref.next_token_logits, rtol=1e-5, atol=1e-6
        )

    def test_safety_guards_reject_ineligible_batches(self):
        backend, req_pool, kv_pool = self._make_backend_and_pools()
        seed_kv = torch.zeros(2, 8, 2, 16)

        def fresh_fb():
            fb = self._build_ragged_extend_batch(
                backend=backend,
                req_pool=req_pool,
                kv_pool=kv_pool,
                prefix_lens_list=[4, 4],
                extend_lens_list=[6, 5],
                seed_kv=seed_kv,
            )
            residual_batch.start(fb)
            fb.residual_stream.write(torch.zeros(11, 64))
            return fb

        fb_ok = fresh_fb()
        idx = single_layer_draft_extend_last_index(fb_ok, 11)
        self.assertIsNotNone(idx)
        self.assertEqual(idx.tolist(), [5, 10])

        # CaptureHiddenMode.FULL must never prune
        fb_full = fresh_fb()
        fb_full.capture_hidden_mode = CaptureHiddenMode.FULL
        self.assertIsNone(single_layer_draft_extend_last_index(fb_full, 11))

        # Input logprobs must never prune
        fb_lp = fresh_fb()
        fb_lp.return_logprob = True
        self.assertIsNone(single_layer_draft_extend_last_index(fb_lp, 11))

        # TARGET_VERIFY / DRAFT_EXTEND_V2 / DECODE must never prune
        for mode in (
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
            ForwardMode.DECODE,
        ):
            fb_m = fresh_fb()
            fb_m.forward_mode = mode
            self.assertIsNone(single_layer_draft_extend_last_index(fb_m, 11))

        # Auxiliary hidden-state capture must never prune
        self.assertIsNone(
            single_layer_draft_extend_last_index(fresh_fb(), 11, has_aux_capture=True)
        )

        # DSA seed top-k capture must never prune
        fb_dsa = fresh_fb()
        fb_dsa.spec_info = SimpleNamespace(dsa_seed_topk_capture=torch.zeros(2, 4))
        self.assertIsNone(single_layer_draft_extend_last_index(fb_dsa, 11))

        # Multi-layer draft (num_hidden_layers > 1) disables layer-level flag
        cfg_multi = self._make_config(num_hidden_layers=2)
        from sglang.srt.layers.utils.layer_list import make_layers
        from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

        layers_multi = make_layers(
            2,
            lambda idx, prefix: Qwen3_5AttentionDecoderLayer(
                config=cfg_multi,
                layer_id=idx,
                quant_config=None,
                prefix=f"{prefix}.self_attn",
                is_nextn=True,
            ),
            prefix="mtp.layers",
        )
        self.assertFalse(layers_multi[0].is_single_layer_nextn)


class TestPreProfilingVocabShareAndDeferredInit(CustomTestCase):
    def test_eagle_draft_worker_shares_vocab_during_init_before_memory_pool(self):
        shared_events = []
        shared_embed = nn.Parameter(torch.randn(32, 16), requires_grad=False)
        shared_head = nn.Parameter(torch.randn(32, 16), requires_grad=False)
        target_lm_head = SimpleNamespace(weight=shared_head)

        class FakeDraftModel:
            hot_token_id = None

            def set_embed_and_head(self, embed, head):
                shared_events.append(("set_embed_and_head", embed, head))

            def set_lm_head_from_target(self, lm_head):
                self.lm_head = lm_head
                shared_events.append(("set_lm_head_from_target", lm_head))

        fake_draft_model = FakeDraftModel()
        fake_draft_runner = SimpleNamespace(
            model=fake_draft_model,
            token_to_kv_pool=None,
            model_config=SimpleNamespace(
                vocab_size=32,
                hf_config=SimpleNamespace(
                    architectures=["Qwen3_5ForCausalLMMTP"],
                    index_share_for_mtp_iteration=False,
                ),
            ),
        )
        fake_draft_tp_worker = mock.MagicMock()
        fake_draft_tp_worker.model_runner = fake_draft_runner

        fake_target_model = SimpleNamespace(
            lm_head=target_lm_head,
            get_embed_and_head=lambda: (shared_embed, shared_head),
        )
        fake_target_worker = SimpleNamespace(
            random_seed=0,
            model_config=SimpleNamespace(vocab_size=32),
            model_runner=SimpleNamespace(
                model=fake_target_model,
                load_config=SimpleNamespace(load_format="dummy"),
                model_config=SimpleNamespace(
                    context_len=128,
                    model_path="dummy",
                    revision=None,
                ),
                spec_aux_config=SimpleNamespace(draft_model_config=SimpleNamespace()),
            ),
        )

        # Note: override only spec fields without replacing the initialized parallel groups
        spec_override = get_spec().override(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_token_map=None,
            speculative_use_rejection_sampling=False,
        )
        spec_override.__enter__()
        self.addCleanup(lambda: spec_override.__exit__(None, None, None))

        with (
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.TpModelWorker",
                return_value=fake_draft_tp_worker,
            ),
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.resolve_draft_parallel_layout",
                return_value=mock.MagicMock(),
            ),
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.model_draft_parallel_spec",
                return_value=mock.MagicMock(),
            ),
            mock.patch("sglang.srt.speculative.eagle_worker_v2.draft_tp_context"),
            mock.patch("sglang.srt.speculative.eagle_worker_v2.draft_pp_context"),
            mock.patch("sglang.srt.speculative.eagle_worker_v2.draft_model_scope"),
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.get_pp_stage_load_group",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.get_plan_stream",
                return_value=(None, mock.MagicMock()),
            ),
            mock.patch.object(
                EagleDraftWorker, "_can_split_prefill_draft_extend", return_value=False
            ),
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.check_draft_branch_tail_copy"
            ),
        ):
            worker = EagleDraftWorker(
                server_args=SimpleNamespace(),
                gpu_id=0,
                nccl_port=0,
                target_worker=fake_target_worker,
            )

            # Vocabulary sharing must already have completed BEFORE alloc_memory_pool()!
            self.assertTrue(worker.target_embed_and_head_shared)
            self.assertEqual(len(shared_events), 2)
            self.assertIs(shared_events[0][1], shared_embed)
            self.assertIs(shared_events[0][2], shared_head)
            self.assertIs(shared_events[1][1], target_lm_head)

            # alloc_memory_pool() must not repeat vocabulary sharing a second time.
            worker.alloc_memory_pool()
            self.assertEqual(len(shared_events), 2)

        # MultiLayerEagleDraftWorker._share_target_embed_and_head() is also idempotent.
        ml_worker = SimpleNamespace(target_embed_and_head_shared=False)
        ml_calls = []
        ml_worker.init_lm_head = lambda: ml_calls.append(1)
        MultiLayerEagleDraftWorker._share_target_embed_and_head(ml_worker)
        MultiLayerEagleDraftWorker._share_target_embed_and_head(ml_worker)
        self.assertTrue(ml_worker.target_embed_and_head_shared)
        self.assertEqual(len(ml_calls), 1)

    def test_deferred_draft_vocab_allocates_zero_rows_and_respects_guards(self):
        cfg = SimpleNamespace(mtp_use_dedicated_embeddings=False)

        spec_override = get_spec().override(
            speculative_algorithm="EAGLE",
            speculative_token_map=None,
        )
        spec_override.__enter__()
        self.addCleanup(lambda: spec_override.__exit__(None, None, None))

        # Outside draft model construction -> False (target model must allocate normally)
        self.assertFalse(can_defer_draft_vocab_allocation(cfg))

        with mock.patch(
            "sglang.srt.layers.moe.utils.is_draft_moe_model", return_value=True
        ):
            self.assertTrue(can_defer_draft_vocab_allocation(cfg))

            emb = defer_draft_vocab_module(
                lambda: VocabParallelEmbedding(
                    4096, 64, org_num_embeddings=4096, enable_tp=False
                )
            )
            self.assertEqual(emb.weight.numel(), 0)
            self.assertEqual(emb.weight.shape, (0, 64))
            self.assertTrue(getattr(emb.weight, "_deferred_draft_vocab", False))
            self.assertTrue(hasattr(emb.weight, "weight_loader"))
            # Dummy weight initialization (.uniform_) must be a safe no-op on 0-row placeholder
            emb.weight.data.uniform_(-0.1, 0.1)

            # EAGLE3 / token_map / dedicated_embeddings / PP>1 must disable deferral
            with get_spec().override(speculative_algorithm="EAGLE3"):
                self.assertFalse(can_defer_draft_vocab_allocation(cfg))
            with get_spec().override(speculative_token_map="/tmp/hot_map.bin"):
                self.assertFalse(can_defer_draft_vocab_allocation(cfg))
            self.assertFalse(
                can_defer_draft_vocab_allocation(
                    SimpleNamespace(mtp_use_dedicated_embeddings=True)
                )
            )
            fake_pp = SimpleNamespace(world_size=2)
            with get_parallel().override(pp_size=2, pp_group=fake_pp):
                self.assertFalse(can_defer_draft_vocab_allocation(cfg))


if __name__ == "__main__":
    unittest.main()
