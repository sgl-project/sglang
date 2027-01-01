"""A fused draft's window layers read their own window storage.

In the target window of its length or a band of its own, a draft window's
multi-step and draft-extend metadata read that storage's ids with the layer's
window mask, through eager and captured metadata gathers.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.attention import aiter_backend as ab
from sglang.srt.layers.attention import flashattention_backend as fa
from sglang.srt.layers.attention import flashinfer_backend as fb
from sglang.srt.layers.attention import triton_backend as tb
from sglang.srt.layers.attention import trtllm_mha_backend as tm
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FullLifetime,
    MHAGeometry,
    WindowLayers,
    WindowLifetime,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec, MHAView
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    LAYER_FULL,
    LAYER_WINDOW,
    DraftKVGeometry,
    DraftKVProfile,
    DraftLayerSet,
    PlacementContext,
    place_fused_draft,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_draft_pool import bind_fused_draft
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import is_cuda, is_sm100_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods import (
    dense_attention as _kit,
)
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    MockModelRunner,
    TinyModelConfig,
)
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import arena_of, plan_stand_in

# The kit enters a process-wide single-rank parallel override when imported;
# keep it to the tests that build a backend from its runner.
_kit._parallel_override.__exit__(None, None, None)

# Draft tokens per request in a target verify.
_VERIFY = 4

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")


class TestFusedDraftWindowMetadata(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.args = ServerArgs(model_path="dummy", page_size=1)
        publish(self.args, role="tokenizer")

    def _fixture(self, window, target_window, backend_kind="triton", full_layer=False):
        geometry = DraftKVGeometry(head_num=1, head_dim=8, v_head_dim=8)
        kinds = {
            LAYER_WINDOW: DraftLayerSet(
                layer_ids=(0,), geometry=geometry, window=window
            )
        }
        if full_layer:
            kinds[LAYER_FULL] = DraftLayerSet(layer_ids=(1,), geometry=geometry)
        decision = place_fused_draft(
            profile=DraftKVProfile(
                num_layers=2 if full_layer else 1, num_depths=1, kinds=kinds
            ),
            num_runners=1,
            ctx=PlacementContext(
                target_lifetimes=(FullLifetime(),)
                + ((WindowLifetime(window=target_window),) if target_window else ()),
            ),
            store_dtype=torch.bfloat16,
        )
        self.assertIsNotNone(decision.placement, decision.declined)
        placement = decision.placement
        # A draft window rides in the target window of its length; any other
        # draft window gets a band of its own, named by its length.
        host = f"window_{window}"
        self.assertEqual(placement.hosts(), ("full", host) if full_layer else (host,))
        self.assertEqual(
            placement.parts[host].lifetime.window != target_window,
            window != target_window,
        )
        # The target: a full layer and, when it has one, a window layer.
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=MHAGeometry(
                head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
            ),
            windows=(
                [
                    WindowLayers(
                        layer_ids=(1,),
                        geometry=MHAGeometry(
                            head_num=1,
                            head_dim=8,
                            v_head_dim=8,
                            kv_cache_dtype=torch.bfloat16,
                        ),
                        window=target_window,
                    )
                ]
                if target_window
                else []
            ),
        )
        storage_plan = plan_kv_storage(decls, page_size=1, fused_draft=placement)
        sized = size_plan(
            storage_plan,
            KVSizingInputs(
                full_tokens=1024,
                window_tokens=1024,
                state_slots=0,
                max_running_requests=2,
                context_len=1024,
                req_to_token_row_width=1024,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            storage_plan,
            sized,
            UnifiedBuildContext(
                device="cuda",
                start_layer=0,
                end_layer=2 if target_window else 1,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=2,
                lazy_compaction=True,
            ),
        )
        allocator = storage.allocator
        # Different full and window addresses make a wrong storage route
        # observable.
        old = allocator.alloc(7)
        allocator.free_window_segment(host, old, start_pos=0)
        virtual = allocator.alloc(512)
        req = SimpleNamespace(
            size=1, req_to_token=virtual.reshape(1, -1), row_width=512
        )
        layer = RadixAttention(
            num_heads=1,
            head_dim=8,
            scaling=0.5,
            num_kv_heads=1,
            layer_id=0,
            sliding_window_size=window,
        )
        layers = [layer]
        if full_layer:
            layers.append(
                RadixAttention(
                    num_heads=1, head_dim=8, scaling=0.5, num_kv_heads=1, layer_id=1
                )
            )
        bound = bind_fused_draft(
            placement=placement,
            runner=0,
            arena=allocator.arena,
            plan=storage_plan,
            owner=storage_plan.owner().name,
            target_state=None,
            model=SimpleNamespace(modules=lambda: layers),
            # Read only when the draft spans both kinds: layer 0 is its window.
            model_config=SimpleNamespace(
                is_hybrid_swa=True,
                is_compressed_kv_arch=False,
                swa_attention_layer_ids=(0,),
            ),
            req_to_token_pool=req,
            page_size=1,
        )
        reader = RunnerIds(
            req_to_token=req.req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=bound.token_to_kv_pool,
            page_size=1,
            device="cuda",
            is_draft_worker=True,
        )
        self.assertEqual(reader.window_storage, host)
        runner = SimpleNamespace(
            req_to_token_pool=req,
            device="cuda",
            model_config=SimpleNamespace(get_max_num_attention_heads=lambda: 1),
            server_args=self.args,
            sliding_window_size=window,
            runner_ids=reader,
            token_to_kv_pool=bound.token_to_kv_pool,
            page_size=1,
        )
        # The model's per-step attention is outside this metadata test. All
        # placement, allocation, translation and multi-step metadata are real.
        if backend_kind == "triton":
            inner = SimpleNamespace(max_kv_len=req.row_width)
            with patch.object(tb, "TritonAttnBackend", return_value=inner):
                backend = tb.TritonMultiStepDraftBackend(runner, 1, 3)
        else:
            # The step backend writes a window sub-pool, as
            # FlashInferAttnBackend resolves it for this runner.
            inner = SimpleNamespace(
                use_sliding_window_kv_pool=True, max_kv_len=req.row_width
            )
            with patch.object(fb, "FlashInferAttnBackend", return_value=inner):
                if backend_kind == "flashinfer":
                    backend = fb.FlashInferMultiStepDraftBackend(runner, 1, 3)
                else:
                    # The step backends the trtllm_mha draft builds in place
                    # of its parent's, with the arguments they get.
                    def step(*args, **kwargs):
                        return SimpleNamespace(kwargs=kwargs)

                    with patch.object(tm, "TRTLLMHAAttnBackend", side_effect=step):
                        backend = tm.TRTLLMHAAttnMultiStepDraftBackend(runner, 1, 3)
        self.bound_pool = bound.token_to_kv_pool
        self.runner, self.layer = runner, layer
        self.allocator, self.virtual, self.reader = allocator, virtual, reader
        self.host = host
        rows = torch.zeros(1, dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([300], dtype=torch.int32, device="cuda")
        plan = reader.plan(
            req_pool_indices=rows,
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            write_virtual=None,
            read_extent=3,
        )
        batch = SimpleNamespace(
            batch_size=1,
            seq_lens_sum=None if backend_kind == "triton" else 300,
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            req_pool_indices=rows,
            positions=seq_lens.to(torch.int64),
            iteration_ids=plan,
            spec_info=SimpleNamespace(
                window_kv_indices=None,
                window_kv_indptr=None,
                is_draft_input=lambda: True,
            ),
        )
        full = allocator.translate_kv_loc(virtual)
        draft_window = allocator.id_spaces()[host].ids(virtual)
        self.assertFalse(torch.equal(full, draft_window))
        if target_window and target_window != window:
            # A draft band of its own: reading the target's window would be a
            # wrong route, and observable.
            target = allocator.id_spaces()[f"window_{target_window}"].ids(virtual)
            self.assertFalse(torch.equal(target, draft_window))
        return backend, batch, draft_window, host

    def test_window_reads_follow_placement_in_eager_and_graph(self):
        for window, target_window in ((256, 128), (64, None), (64, 128), (128, 128)):
            with self.subTest(window=window, target_window=target_window):
                backend, batch, physical, _ = self._fixture(window, target_window)
                full_ids = torch.empty((3, 512), dtype=torch.int64, device="cuda")
                window_ids = torch.zeros((3, window), dtype=torch.int64, device="cuda")
                observed = []

                def collect(step, fb):
                    self.assertIsNotNone(fb.spec_info.window_kv_indices)
                    observed.append(
                        (
                            step,
                            fb.spec_info.window_kv_indptr.clone(),
                            fb.spec_info.window_kv_indices.clone(),
                        )
                    )

                def gather():
                    backend.common_template(batch, full_ids, collect, window_ids)

                def check(length):
                    for step, indptr, indices in observed:
                        end = length + step + 1
                        torch.testing.assert_close(
                            indptr,
                            torch.tensor([0, window], dtype=torch.int32, device="cuda"),
                        )
                        torch.testing.assert_close(
                            indices, physical[end - window : end]
                        )

                gather()
                check(300)
                observed.clear()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    gather()
                torch.cuda.current_stream().wait_stream(stream)
                batch.seq_lens.fill_(301)
                batch.positions.fill_(301)
                graph.replay()
                check(301)

    def _flashinfer_draft_extend_plans(self, window, seq_len, accept, *, graph):
        """How each FlashInfer prefill wrapper plans a window draft's draft
        extend, eagerly as a plain extend or as a graph replay plans it from
        the draft-extend input: the ids it reads, and its ``window_left`` (-1
        when planned without the per-query window mask)."""
        reader = self.reader
        rows = torch.zeros(1, dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
        plan = reader.plan(
            req_pool_indices=rows,
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            write_virtual=None,
            read_extent=0,
        )
        updater = object.__new__(fb.FlashInferIndicesUpdaterPrefill)
        updater.num_qo_heads = updater.num_kv_heads = 1
        updater.head_dim = 8
        updater.data_type = updater.q_data_type = torch.bfloat16
        updater.sliding_window_size = window
        updater.attn_backend = SimpleNamespace(
            runner_ids=reader, dq_paged_kernel_lens=None
        )
        updater.kv_indptr = [
            torch.zeros(2, dtype=torch.int32, device="cuda") for _ in range(2)
        ]
        updater.qo_indptr = [
            torch.zeros(2, dtype=torch.int32, device="cuda") for _ in range(2)
        ]
        updater.kv_last_page_len = torch.ones(1, dtype=torch.int32, device="cuda")
        updater._swa_kv_pool = self.bound_pool
        updater._swa_space = reader.space(IdSpaceKind.SLIDING_WINDOW)
        updater.prefill_wrappers_ragged = [None, None]
        planned = []

        def begin_forward(qo_indptr, kv_indptr, kv_indices, *args, **kwargs):
            planned.append(
                SimpleNamespace(
                    ids=kv_indices[: int(kv_indptr[-1])].to(torch.int64).clone(),
                    window_left=kwargs.get("window_left", -1),
                )
            )

        wrappers = [
            SimpleNamespace(
                begin_forward=begin_forward,
                is_cuda_graph_enabled=graph,
                _custom_mask_buf=None,
            )
            for _ in range(2)
        ]
        accepted = torch.tensor([accept], dtype=torch.int32, device="cuda")
        updater.update_sliding_window(
            rows,
            seq_lens,
            None,
            seq_len,
            prefix_lens=None if graph else seq_lens - accept,
            prefill_wrappers=wrappers,
            use_ragged=False,
            encoder_lens=None,
            spec_info=(
                EagleDraftExtendInput(
                    num_correct_drafts=accepted - 1,
                    num_accept_tokens=accepted,
                    num_tokens_per_req=accept,
                )
                if graph
                else None
            ),
            plan=plan,
        )
        return planned

    def test_flashinfer_window_draft_extend_plans(self):
        """BUG REGRESSION. A draft extend replayed from a CUDA graph plans
        FlashInfer from the draft-extend input, whose gather dropped the
        window's start: the window wrapper read the sequence's first
        ``window + accepted`` tokens, here evicted window pages, where the
        eager extend reads its last ones. Both now read the window.

        BUG REGRESSION. The graph replay planned its window wrapper without
        the layer's window, so its kernel had no per-query window mask; both
        now plan with it."""
        window, seq_len, accept = 64, 300, 2
        self._fixture(window, target_window=128)
        # The window side no longer holds the prefix before the window.
        self.allocator.free_window_segment(self.host, self.virtual[:200], start_pos=0)
        swa = self.allocator.id_spaces()[self.host].ids(self.virtual[:seq_len])
        span = window + accept
        live = swa[seq_len - span :]
        self.assertFalse(torch.equal(live, swa[:span]))
        self.assertFalse(
            torch.equal(
                live,
                self.allocator.translate_kv_loc(self.virtual[:seq_len])[-span:],
            )
        )
        eager = self._flashinfer_draft_extend_plans(
            window, seq_len, accept, graph=False
        )
        graph = self._flashinfer_draft_extend_plans(window, seq_len, accept, graph=True)
        torch.testing.assert_close(eager[0].ids, live.to(torch.int64))
        for eager_plan, graph_plan in zip(eager, graph):
            torch.testing.assert_close(graph_plan.ids, eager_plan.ids)
        # Window wrapper, then full wrapper.
        self.assertEqual([p.window_left for p in eager], [window, -1])
        self.assertEqual([p.window_left for p in graph], [window, -1])

    def test_flashinfer_window_reads_take_their_own_rail(self):
        """BUG REGRESSION. A flashinfer multi-step draft of a window model
        could not start (its step backends took one wrapper), and its window
        wrapper read the shared draft indices, FULL ids, with no translation
        when reads are translated. Each step now reads a rail of the last
        window + 1 tokens (the decode window wrapper's span) in the ids of
        the storage its window layers live in."""
        for window, target_window in ((256, 128), (64, None), (64, 128), (128, 128)):
            with self.subTest(window=window, target_window=target_window):
                backend, batch, physical, _ = self._fixture(
                    window, target_window, backend_kind="flashinfer"
                )
                self.assertTrue(backend.window_rail)
                full_ids = torch.empty((3, 512), dtype=torch.int32, device="cuda")
                window_ids = torch.zeros(
                    (3, window + 1), dtype=torch.int32, device="cuda"
                )
                observed = []

                def collect(step, fb_):
                    observed.append(
                        (
                            step,
                            fb_.spec_info.window_kv_indptr,
                            fb_.spec_info.window_kv_indices,
                            fb.global_override_window_indptr_cpu,
                        )
                    )

                for length in (300, 301):
                    batch.seq_lens.fill_(length)
                    batch.positions.fill_(length)
                    observed.clear()
                    backend.common_template(batch, full_ids, collect, window_ids)
                    self.assertEqual(len(observed), 2)
                    for step, indptr, indices, host_indptr in observed:
                        end = length + step + 1
                        span = window + 1
                        expected_indptr = torch.tensor(
                            [0, span], dtype=torch.int32, device="cuda"
                        )
                        torch.testing.assert_close(indptr, expected_indptr)
                        torch.testing.assert_close(
                            host_indptr, expected_indptr.cpu(), rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            indices.to(torch.int64), physical[end - span : end]
                        )
                    self.assertIsNone(fb.global_override_window_indptr_cpu)

    def test_trtllm_steps_take_the_window_rail(self):
        """BUG REGRESSION. The trtllm_mha multi-step draft replaced its
        parent's step backends without their window indptr, so a window draft's
        step backend planned one wrapper for a two-wrapper model and failed at
        construction. Each step backend now gets its step's window rail."""
        for window, target_window in ((64, 128), (256, 128)):
            with self.subTest(window=window, target_window=target_window):
                backend, *_ = self._fixture(
                    window, target_window, backend_kind="trtllm"
                )
                self.assertTrue(backend.window_rail)
                self.assertEqual(len(backend.attn_backends), 2)
                for i, step in enumerate(backend.attn_backends):
                    # The step's row of the rail buffer, the storage it plans on.
                    rail = step.kwargs["window_kv_indptr_buf"]
                    self.assertEqual(
                        rail.data_ptr(), backend.window_kv_indptr[i].data_ptr()
                    )
                    self.assertEqual(rail.shape, backend.window_kv_indptr[i].shape)
                    self.assertEqual(
                        step.kwargs["kv_indptr_buf"].data_ptr(),
                        backend.kv_indptr[i].data_ptr(),
                    )

    def test_trtllm_window_draft_extend_reads_the_window_ids(self):
        """A trtllm_mha draft extend on translated storage reads a window layer
        through the plan's window page table, refreshed on every replay, as its
        target verify does, and its spec-decode kernel masks each query to the
        layer's window. Checked on the replay prep: the window table's live
        window holds the window sub-pool's ids of the request's tokens, not the
        owner's."""
        from sglang.srt.model_executor.forward_mode import ForwardMode

        window, seq_len = 64, 300
        self._fixture(window, 128)
        reader, virtual = self.reader, self.virtual
        rows = torch.zeros(1, dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
        plan = reader.plan(
            req_pool_indices=rows,
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            write_virtual=None,
            read_extent=0,
        )
        backend = object.__new__(tm.TRTLLMHAAttnBackend)
        backend.runner_ids = reader
        backend.use_sliding_window_kv_pool = False
        backend.max_num_pages = 512
        metadata = SimpleNamespace(
            page_table=torch.full((1, 512), -1, dtype=torch.int32, device="cuda"),
            swa_page_table=torch.full((1, 512), -1, dtype=torch.int32, device="cuda"),
        )
        backend.max_num_pages = metadata.page_table.shape[1]
        backend.draft_extend_metadata = {1: metadata}
        batch = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=None,
            iteration_ids=plan,
            out_cache_loc=None,
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=False)
        self.assertIs(backend.forward_metadata, metadata)
        window_ids = reader.space(IdSpaceKind.SLIDING_WINDOW).ids(virtual)
        owner_ids = self.allocator.translate_kv_loc(virtual)
        live = slice(seq_len - window, seq_len)
        self.assertTrue(
            torch.equal(
                metadata.swa_page_table[0, live].to(torch.int64),
                window_ids[live].to(torch.int64),
            )
        )
        self.assertFalse(torch.equal(window_ids[live], owner_ids[live]))
        self.assertTrue(
            torch.equal(
                metadata.page_table[0, :seq_len].to(torch.int64),
                owner_ids[:seq_len].to(torch.int64),
            )
        )

    def _encoder_only_verify_backend(
        self,
        window,
        *,
        full_layer=False,
        window_attn_type=AttentionType.ENCODER_ONLY,
        backend="trtllm_mha",
    ):
        """A ``backend`` built by its own init for the fused window draft,
        whose layers run ENCODER_ONLY as a non-causal DFLASH draft's do;
        with ``full_layer``, a second ENCODER_ONLY layer lives on the full band."""
        override = get_parallel().override(attn_tp_size=1, attn_dcp_rank=0)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        self._fixture(window, 128, backend_kind="trtllm", full_layer=full_layer)
        case = DenseAttentionCase(
            name="fused_draft_encoder_only_verify",
            backend=backend,
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=1,
            num_kv_heads=1,
            page_size=1,
            prefix_lens=(0,),
            extend_lens=(_VERIFY,),
            sliding_window_size=window,
        )
        runner = MockModelRunner(
            case=case,
            model_config=TinyModelConfig(
                num_heads=1,
                num_kv_heads=1,
                head_dim=8,
                hidden_size=8,
                context_len=512,
                sliding_window_size=window,
            ),
            dtype=torch.bfloat16,
            device="cuda",
            max_context_len=512,
            head_dim=8,
        )
        self.addCleanup(runner._server_args_override.restore)
        runner.is_draft_worker = True
        runner.req_to_token_pool = self.runner.req_to_token_pool
        runner.token_to_kv_pool = self.bound_pool
        runner.token_to_kv_pool_allocator = self.allocator
        runner.runner_ids = self.reader
        runner.model = nn.ModuleList(
            RadixAttention(
                num_heads=1,
                head_dim=8,
                scaling=0.5,
                num_kv_heads=1,
                layer_id=layer_id,
                sliding_window_size=window if layer_id == 0 else -1,
                attn_type=(
                    window_attn_type if layer_id == 0 else AttentionType.ENCODER_ONLY
                ),
            )
            for layer_id in ((0, 1) if full_layer else (0,))
        )
        self.verify_layers = runner.model
        if backend == "fa4":
            # The kit marks any windowed config chunked-local; a DFLASH draft's
            # window layers are sliding-window.
            runner.model_config.is_local_attention_model = False
            # Sizes the verify width the graph tables cover: the draft block.
            runner.spec_algorithm = SpeculativeAlgorithm.DFLASH
            return fa.FlashAttentionBackend(runner, fa_impl_ver=4)
        return tm.TRTLLMHAAttnBackend(runner)

    def _verify_batch(self, seq_len, *, write=False):
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
        rows = torch.zeros(1, dtype=torch.int64, device="cuda")
        written = self.virtual[seq_len : seq_len + _VERIFY] if write else None
        plan = self.reader.plan(
            req_pool_indices=rows,
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            write_virtual=written,
            read_extent=_VERIFY,
        )
        batch = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=rows,
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            encoder_lens=None,
            input_ids=torch.zeros(_VERIFY, dtype=torch.int64, device="cuda"),
            positions=torch.arange(_VERIFY, dtype=torch.int64, device="cuda"),
            ragged_verify_layout=None,
            iteration_ids=plan,
            out_cache_loc=None,
            spec_info=None,
        )
        if write:
            plan.bind(batch, self.reader)
        return batch

    def _assert_encoder_rows_read(self, metadata, kind, seq_len, window):
        """Every expanded verify row reads ``kind``'s ids over the window that
        ends at the request's last draft token."""
        end = seq_len + _VERIFY
        live = slice(max(end - window, 0), end)
        expected = (
            self.reader.space(IdSpaceKind.SLIDING_WINDOW).ids(self.virtual)
            if kind == IdSpaceKind.SLIDING_WINDOW
            else self.allocator.translate_kv_loc(self.virtual)
        )
        rows = metadata.encoder_page_table[:_VERIFY, live].to(torch.int64)
        self.assertEqual(rows.shape[0], _VERIFY)
        self.assertTrue(torch.equal(rows, expected[live].expand_as(rows)))

    @unittest.skipUnless(is_cuda(), "trtllm_mha runs on CUDA only")
    def test_trtllm_expanded_encoder_only_verify_reads_the_window_table(self):
        """An all-sliding non-causal DFLASH draft on a window band verifies
        through expanded ENCODER_ONLY rows while its KV fits the window. The
        rows take one page table for every layer and must hold the window ids
        in eager metadata and on every graph replay; the full table holds other
        ids for the same tokens, so a draft reading it attends the wrong KV
        without failing. A longer KV takes one call per block position, which
        reads no expanded rows."""
        window, seq_len = 64, 20
        backend = self._encoder_only_verify_backend(window)
        if not backend.expand_encoder_only_verify:
            self.skipTest("expanded ENCODER_ONLY BF16 verify requires XQA")
        self.assertTrue(backend._encoder_only_reads_swa)

        batch = self._verify_batch(seq_len)
        batch.seq_lens_cpu = batch.seq_lens.cpu()
        backend.init_forward_metadata(batch)
        self._assert_encoder_rows_read(
            backend.forward_metadata, IdSpaceKind.SLIDING_WINDOW, seq_len, window
        )

        batch = self._verify_batch(300)
        batch.seq_lens_cpu = batch.seq_lens.cpu()
        backend.init_forward_metadata(batch)
        self.assertIsNone(backend.forward_metadata.encoder_page_table)

        backend.init_cuda_graph_state(max_bs=1, max_num_tokens=_VERIFY)
        batch = self._verify_batch(seq_len)
        with patch.object(
            tm, "get_capture_attention_variant", return_value=tm.VERIFY_SHARED_WINDOW
        ):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            backend.init_forward_metadata_in_graph(batch)
        torch.cuda.current_stream().wait_stream(stream)
        metadata = backend.forward_metadata
        for length in (seq_len + 1, seq_len + 40):
            replay = self._verify_batch(length)
            batch.seq_lens.copy_(replay.seq_lens)
            batch.iteration_ids = replay.iteration_ids
            backend.init_forward_metadata_out_graph(batch, in_capture=False)
            graph.replay()
            torch.cuda.synchronize()
            self._assert_encoder_rows_read(
                metadata, IdSpaceKind.SLIDING_WINDOW, length, window
            )

    @unittest.skipUnless(is_cuda(), "trtllm_mha runs on CUDA only")
    def test_trtllm_expanded_encoder_only_verify_across_both_bands_is_refused(self):
        """Expanded ENCODER_ONLY rows take one table for all their layers, so
        either table reads the wrong KV for the layers on the other band."""
        if not (get_platform().is_sm90 or get_platform().is_sm120):
            self.skipTest("expanded ENCODER_ONLY BF16 verify requires XQA")
        with self.assertRaisesRegex(ValueError, "both the window and full bands"):
            self._encoder_only_verify_backend(64, full_layer=True)

    @unittest.skipUnless(is_sm100_supported(), "BF16 GenMHA runs on SM100 only")
    def test_trtllm_nonexpanded_encoder_only_verify_uses_per_layer_tables(self):
        """Ordinary SM100/BF16 GenMHA folds verify into the GQA group, so each
        ENCODER_ONLY layer reads the table for its own band."""
        window, seq_len = 64, 300
        backend = self._encoder_only_verify_backend(window, full_layer=True)
        self.assertFalse(backend.expand_encoder_only_verify)
        self.assertFalse(backend._encoder_only_reads_swa)

        batch = self._verify_batch(seq_len)
        backend.init_forward_metadata(batch)
        metadata = backend.forward_metadata
        self.assertIsNone(metadata.encoder_page_table)
        self.assertIs(
            backend._get_layer_page_table(self.verify_layers[0], batch),
            metadata.swa_page_table,
        )
        self.assertIs(
            backend._get_layer_page_table(self.verify_layers[1], batch),
            metadata.page_table,
        )

    @unittest.skipUnless(is_cuda(), "trtllm_mha runs on CUDA only")
    def test_trtllm_causal_window_layer_keeps_the_full_table(self):
        """A causal-default DFLASH draft runs its window layers as DECODER, so
        only its full layer verifies ENCODER_ONLY; it must not be refused."""
        window, seq_len = 64, 300
        backend = self._encoder_only_verify_backend(
            window, full_layer=True, window_attn_type=AttentionType.DECODER
        )
        self.assertFalse(backend._encoder_only_reads_swa)
        batch = self._verify_batch(seq_len)
        backend.init_forward_metadata(batch)
        if backend.expand_encoder_only_verify:
            self._assert_encoder_rows_read(
                backend.forward_metadata, IdSpaceKind.FULL, seq_len, window
            )
        else:
            self.assertIsNone(backend.forward_metadata.encoder_page_table)
            self.assertIs(
                backend._get_layer_page_table(self.verify_layers[1], batch),
                backend.forward_metadata.page_table,
            )

    def _assert_fa4_verify_uses_window_ids(self, backend, batch, seq_len, window):
        layer = self.verify_layers[0]
        seen = {}

        def kernel(**kwargs):
            seen.update(kwargs)
            return torch.zeros_like(kwargs["q"])

        q = torch.zeros((_VERIFY, 1, 8), dtype=torch.bfloat16, device="cuda")
        k = (torch.arange(_VERIFY * 8, device="cuda") + seq_len % 64).view(-1, 1, 8)
        k = k.to(torch.bfloat16)
        with patch.object(backend, "flash_attn_with_kvcache", side_effect=kernel):
            backend.forward_extend(q, k, -k, layer, batch, save_kv_cache=True)
        window_ids = self.reader.space(IdSpaceKind.SLIDING_WINDOW).ids(self.virtual)
        written = window_ids[seq_len : seq_len + _VERIFY]
        key_cache, value_cache = backend.kv_layers.read(layer.layer_id).kv()
        self.assertTrue(torch.equal(key_cache.view(-1, 1, 8)[written], k))
        self.assertTrue(torch.equal(value_cache.view(-1, 1, 8)[written], -k))
        # The first draft token attends back to `window` tokens before it.
        reads = slice(seq_len - window, seq_len + _VERIFY)
        full_ids = self.allocator.translate_kv_loc(self.virtual)
        self.assertFalse(torch.equal(window_ids[reads], full_ids[reads]))
        self.assertTrue(
            torch.equal(seen["page_table"][0, reads].to(torch.int64), window_ids[reads])
        )

    @unittest.skipUnless(is_sm100_supported(), "fa4 runs on SM100 only")
    def test_fa4_encoder_only_verify_uses_the_window_ids(self):
        """An all-sliding non-causal DFLASH draft on a window band, verified by
        fa4: the window layer must use the window ids in eager metadata
        and on every graph replay, for its writes and its reads. The full
        table holds other ids for the same tokens, so using it attends the wrong
        KV without failing."""
        window, seq_len = 64, 300
        backend = self._encoder_only_verify_backend(window, backend="fa4")
        self.assertTrue(backend.use_sliding_window_kv_pool)

        batch = self._verify_batch(seq_len, write=True)
        backend.init_forward_metadata(batch)
        self._assert_fa4_verify_uses_window_ids(backend, batch, seq_len, window)

        backend.init_cuda_graph_state(max_bs=1, max_num_tokens=_VERIFY)
        batch = self._verify_batch(seq_len, write=True)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            backend.init_forward_metadata_in_graph(batch)
        torch.cuda.current_stream().wait_stream(stream)
        for length in (seq_len + 1, seq_len + 40):
            replay = self._verify_batch(length, write=True)
            batch.seq_lens.copy_(replay.seq_lens)
            replay.iteration_ids.bind(batch, self.reader)
            backend.init_forward_metadata_out_graph(batch, in_capture=False)
            graph.replay()
            torch.cuda.synchronize()
            self._assert_fa4_verify_uses_window_ids(backend, batch, length, window)

    def test_aiter_refuses_a_routed_window_view_at_init(self):
        """BUG REGRESSION. With the draft backend lists gone, an aiter draft
        fused into the window sub-pool failed at init asking its pool for a
        full view, and a mixed draft later read a static full -> window slot
        table its pool does not have. aiter now reads the layout of the views
        the pool routes to, and refuses at init a pool that takes physical
        write ids, which its window path cannot read."""
        self._fixture(64, 128)
        pool = self.bound_pool
        self.assertIsNone(pool.layer_router.sub_pool(IdSpaceKind.FULL))
        self.assertIsNotNone(pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW))
        self.assertFalse(ab._kv_cache_is_vectorized_5d(pool))
        with self.assertRaisesRegex(ValueError, "physical write ids"):
            ab._require_untranslated_storage(pool, None)

    def test_aiter_refuses_a_full_only_fused_draft(self):
        """BUG REGRESSION. An aiter draft fused into the full sub-pool has no
        window pool, so a guard on the window pool alone let it through; its
        normal prefill then gathered the cached prefix's ids straight from the
        request table, which hold virtual ids, for KV stored at physical ids.
        With a moved prefix the two differ and the draft read other rows. aiter
        now refuses at init any pool that takes physical write ids."""
        placement = place_fused_draft(
            profile=DraftKVProfile(
                num_layers=1,
                num_depths=1,
                kinds={
                    LAYER_FULL: DraftLayerSet(
                        layer_ids=(0,),
                        geometry=DraftKVGeometry(head_num=1, head_dim=8, v_head_dim=8),
                    )
                },
            ),
            num_runners=1,
            ctx=PlacementContext(
                target_lifetimes=(FullLifetime(), WindowLifetime(window=128))
            ),
            store_dtype=torch.bfloat16,
        ).placement
        self.assertEqual(placement.hosts(), ("full",))
        specs = [
            MHASubPoolSpec(
                name=name,
                layer_num=1,
                head_num=1,
                head_dim=8,
                store_dtype=torch.bfloat16,
                grow_direction=direction,
                draft_part=placement.parts.get(name),
            )
            for name, direction in (("full", "up"), ("swa", "down"))
        ]
        buffer = arena_of(
            total_bytes=1024 * sum(spec.entry_bytes() for spec in specs),
            sub_pool_specs=specs,
            device="cuda",
            enable_memory_saver=False,
            page_size=1,
            fused_draft=placement,
        )
        views = {
            name: MHAView(
                arena=buffer,
                spec=buffer.spec(name),
                page_size=1,
                model_layer_ids=(layer_id,),
            )
            for name, layer_id in (("full", 0), ("swa", 1))
        }
        target_pool = RoutedKVCache(
            arena=buffer,
            owner="full",
            layer_maps=[("full", views["full"], {0: 0}), ("swa", views["swa"], {1: 0})],
            page_size=1,
            start_layer=0,
            end_layer=None,
            size=buffer.num_entries("full") - 1,
            head_num=views["full"].head_num,
            head_dim=views["full"].head_dim,
        )
        allocator = ChainAllocator(
            roles=ChainRoles(owner="full", window="swa"),
            arena=buffer,
            kvcache=target_pool,
            views=views,
            device="cuda",
            full_max_total_num_tokens=1024,
            swa_max_total_num_tokens=1024,
        )
        prefix = allocator.alloc(4)
        req = SimpleNamespace(size=1, req_to_token=prefix.reshape(1, -1))
        layer = RadixAttention(
            num_heads=1, head_dim=8, scaling=0.5, num_kv_heads=1, layer_id=0
        )
        bound = bind_fused_draft(
            placement=placement,
            runner=0,
            arena=buffer,
            plan=plan_stand_in(buffer, placement),
            owner="full",
            target_state=None,
            model=SimpleNamespace(modules=lambda: [layer]),
            model_config=SimpleNamespace(),
            req_to_token_pool=req,
            page_size=1,
        )
        # Move the cached prefix: rebind its virtual ids to other physical
        # units, as compaction does.
        ids = allocator.full_attn_allocator.ids
        physical = ids.translate(prefix)
        ids.bind(prefix, physical.flip(0))
        moved = ids.translate(prefix)
        self.assertFalse(torch.equal(moved, req.req_to_token[0]))

        draft_pool = bound.token_to_kv_pool
        self.assertIsNone(draft_pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW))
        with self.assertRaisesRegex(ValueError, "physical write ids"):
            ab._require_untranslated_storage(draft_pool, None)

    def test_aiter_keeps_reading_a_static_window_pool(self):
        static = SWAKVPool(
            size=64,
            size_swa=64,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cuda",
        )
        ab._require_untranslated_storage(static, None)
        ab._require_untranslated_storage(None, None)
        self.assertFalse(ab._kv_cache_is_vectorized_5d(static))


@unittest.skipUnless(is_cuda(), "CUDA attention metadata")
class TestPreparedRows(CustomTestCase):
    def test_ragged_mla_has_no_paged_prefix(self):
        from sglang.srt.layers.attention import flashinfer_mla_backend as mla

        offsets = torch.zeros(5, dtype=torch.int32, device="cuda")
        backend = SimpleNamespace(
            kv_indptr=offsets,
            forward_metadata=mla.PrefillMetadata(object(), True),
        )
        rows = mla.FlashInferMLAAttnBackend.physical_rows(
            backend, SimpleNamespace(batch_size=2)
        )
        self.assertEqual(rows.ids.numel(), 0)
        self.assertEqual(rows.indptr.tolist(), [0, 0, 0])

    def test_full_prefill_rebinds_after_decode(self):
        ptr = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        ids = torch.tensor([15, 16], dtype=torch.int32, device="cuda")
        window_ids = ids.new_tensor([3, 4])

        class Backend(fb.FlashInferAttnBackend):
            def __init__(self):
                self.full_cg_prefill_wrappers = [
                    SimpleNamespace(_paged_kv_indices_buf=row, _paged_kv_indptr_buf=ptr)
                    for row in (window_ids, ids)
                ]
                self.use_sliding_window_kv_pool = True
                self.dispatch_reason = fb.WrapperDispatch.SLIDING_WINDOW
                self.full_cg_prefill_swa_out_cache_loc = ids.new_zeros(4)
                self.forward_metadata = fb.DecodeMetadata([], swa_out_cache_loc=ids[:1])
                self.runner_ids = SimpleNamespace(
                    write_ids=lambda batch, kind: {
                        IdSpaceKind.FULL: batch.out_cache_loc,
                        IdSpaceKind.SLIDING_WINDOW: window_ids,
                    }[kind]
                )
                self.indices_updater_prefill = SimpleNamespace(
                    update=lambda *a, **kw: None
                )

        backend = Backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            positions=ids,
            seq_lens=ptr[1:],
            seq_lens_cpu=None,
            seq_lens_sum=2,
            spec_info=None,
            encoder_lens=None,
            ragged_verify_layout=None,
            extend_prefix_lens=ptr[:1],
            req_pool_indices=ptr[:1],
            iteration_ids=None,
            out_cache_loc=ids,
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=False)
        self.assertIs(backend.physical_rows(batch).ids, ids)
        window = backend.physical_rows(batch, sub_pool=IdSpaceKind.SLIDING_WINDOW)
        self.assertIs(window.ids, window_ids)
        # The graph writes through the live slice of its own prefill buffer.
        torch.testing.assert_close(window.stores, window_ids)
        self.assertEqual(
            window.stores.data_ptr(),
            backend.full_cg_prefill_swa_out_cache_loc.data_ptr(),
        )

    def test_flashmla_capture_keeps_replay_width(self):
        from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend

        class Backend(FlashMLABackend):
            def __init__(self, translated):
                # Static token slots still feed FlashMLA's 64-token block table.
                self.page_size = 64 if translated else 1
                self.runner_ids = SimpleNamespace(
                    reads_are_translated=translated,
                    copy_page_table=lambda plan, out: out.copy_(plan),
                )
                self.speculative_step_id = None
                self.num_q_heads = 1
                self.is_fp8_kvcache = False
                self.cuda_graph_kv_indices = torch.zeros(
                    (1, 3), dtype=torch.int32, device="cuda"
                )
                self.cuda_graph_mla_metadata = self.cuda_graph_kv_indices.new_zeros(
                    (1, 8)
                )
                self.cuda_graph_mla_metadata_view = None
                self.cuda_graph_num_splits = self.cuda_graph_kv_indices.new_zeros(2)
                self._call_get_mla_metadata = lambda *a, **kw: (
                    self.cuda_graph_mla_metadata.clone(),
                    self.cuda_graph_num_splits.clone(),
                )

        for translated in (False, True):
            with self.subTest(translated=translated):
                backend = Backend(translated)
                plan = backend.cuda_graph_kv_indices.clone()
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=1,
                    iteration_ids=plan if translated else None,
                    seq_lens=plan.new_ones(1),
                    seq_lens_cpu=torch.ones(1),
                    req_pool_indices=plan.new_zeros(1),
                )
                if not translated:
                    backend.req_to_token = plan.new_zeros((1, 3 * 64))
                backend.init_forward_metadata_out_graph(batch, in_capture=True)
                captured = backend.physical_rows(batch)
                batch.seq_lens.fill_(130)
                batch.seq_lens_cpu.fill_(130)
                blocks = plan.new_tensor([[5, 8, 3]])
                if translated:
                    plan.copy_(blocks)
                else:
                    offsets = torch.arange(64, dtype=plan.dtype, device=plan.device)
                    backend.req_to_token.view(3, 64).copy_(blocks.T * 64 + offsets)
                backend.init_forward_metadata_out_graph(batch, in_capture=False)
                self.assertEqual(captured.page_size, 64)
                self.assertEqual(captured.ids.tolist(), [[5, 8, 3]])

    def test_triton_borrows_the_requested_window(self):
        def window(i, *, with_offsets=True):
            return SimpleNamespace(
                kv_indices=torch.tensor([i]),
                kv_indptr=torch.tensor([0, 1]),
                kv_offsets=torch.tensor([0]) if with_offsets else None,
                out_cache_loc=None,
            )

        windows = {
            "swa": window(2),
            "draft": window(9),
            "no_origin": window(5, with_offsets=False),
        }
        full_ids = torch.tensor([7, 8])
        full_ptr = torch.tensor([0, 2])
        backend = SimpleNamespace(
            draft_sink_tokens=0,
            draft_suffix_tokens=0,
            forward_metadata=SimpleNamespace(
                windows=windows, kv_indices=full_ids, kv_indptr=full_ptr
            ),
        )
        rows = tb.TritonAttnBackend.physical_rows(backend, None, sub_pool="draft")
        self.assertIs(rows.ids, windows["draft"].kv_indices)
        self.assertIsNone(
            tb.TritonAttnBackend.physical_rows(backend, None, sub_pool="no_origin")
        )
        self.assertIsNone(
            tb.TritonAttnBackend.physical_rows(backend, None, sub_pool="absent")
        )
        full_rows = tb.TritonAttnBackend.physical_rows(
            backend, None, sub_pool=IdSpaceKind.FULL
        )
        self.assertEqual(full_rows.flat().tolist(), [7, 8])

    def test_dsa_physical_rows_declines_sharded_cp_and_spec_modes(self):
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        table = torch.tensor([[3, 4]], dtype=torch.int32, device="cuda")

        def make_backend(
            *,
            draft_decode_len=0,
            prefill_cp_sharded=False,
            indexer_logical_page_table=None,
        ):
            return SimpleNamespace(
                dsa_index_kpool=1,
                draft_decode_len=draft_decode_len,
                real_page_span=64,
                forward_metadata=SimpleNamespace(
                    page_table_1=table,
                    real_page_table=table,
                    prefill_cp_sharded=prefill_cp_sharded,
                    indexer_logical_page_table=indexer_logical_page_table,
                ),
            )

        clean = DeepseekSparseAttnBackend.physical_rows(
            make_backend(), SimpleNamespace(forward_mode=ForwardMode.DECODE)
        )
        self.assertEqual(clean.flat().tolist(), [3, 4])
        for label, backend, mode in (
            ("cp_sharded", make_backend(prefill_cp_sharded=True), ForwardMode.EXTEND),
            (
                "sharded_scratch",
                make_backend(indexer_logical_page_table=table),
                ForwardMode.EXTEND,
            ),
            ("draft_chain", make_backend(draft_decode_len=2), ForwardMode.DECODE),
            ("target_verify", make_backend(), ForwardMode.TARGET_VERIFY),
            ("draft_extend_v2", make_backend(), ForwardMode.DRAFT_EXTEND_V2),
        ):
            with self.subTest(case=label):
                self.assertIsNone(
                    DeepseekSparseAttnBackend.physical_rows(
                        backend, SimpleNamespace(forward_mode=mode)
                    )
                )

    def test_flashinfer_physical_rows_rejects_cross_attention_and_missing_dispatch(
        self,
    ):
        ptr = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        ids = torch.tensor([11, 12], dtype=torch.int32, device="cuda")
        w0 = SimpleNamespace(_paged_kv_indices_buf=ids, _paged_kv_indptr_buf=ptr)
        w1 = SimpleNamespace(_paged_kv_indices_buf=ids, _paged_kv_indptr_buf=ptr)
        meta = fb.DecodeMetadata([w0, w1], swa_out_cache_loc=ids)

        for reason, sub_pool, expected in (
            (fb.WrapperDispatch.CROSS_ATTENTION, IdSpaceKind.FULL, False),
            (fb.WrapperDispatch.CROSS_ATTENTION, IdSpaceKind.SLIDING_WINDOW, False),
            (None, IdSpaceKind.SLIDING_WINDOW, False),
            (None, IdSpaceKind.FULL, True),
            (fb.WrapperDispatch.SLIDING_WINDOW, IdSpaceKind.SLIDING_WINDOW, True),
            (fb.WrapperDispatch.SLIDING_WINDOW, IdSpaceKind.FULL, True),
        ):
            with self.subTest(reason=reason, sub_pool=sub_pool):
                backend = SimpleNamespace(
                    dispatch_reason=reason,
                    draft_sink_tokens=0,
                    draft_suffix_tokens=0,
                    forward_metadata=meta,
                )
                rows = fb.FlashInferAttnBackend.physical_rows(
                    backend, None, sub_pool=sub_pool
                )
                self.assertEqual(rows is not None, expected)

    def test_trtllm_mla_physical_rows_guards_missing_prefill_metadata(self):
        from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

        backend = SimpleNamespace(page_size=64)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        self.assertIsNone(TRTLLMMLABackend.physical_rows(backend, batch))
        backend.forward_prefill_metadata = SimpleNamespace(
            fallback_to_flashinfer_impl=False
        )
        self.assertIsNone(TRTLLMMLABackend.physical_rows(backend, batch))


if __name__ == "__main__":
    unittest.main()
