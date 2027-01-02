"""Late readers of a forward use the slots it resolved, not the slots of requests
that reused its rows after its shared reads ended."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import torch
from test_declared_parts import _build

from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    GDNReplaySSMDispatcher,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.utils import (
    request_scratch_rows,
    select_verify_intermediate_state_indices,
    verify_scratch_source_rows,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import (
    ForwardMetadata,
    ForwardStateSlots,
    Mamba2Metadata,
)
from sglang.srt.mem_cache.kv.alloc.forward_steps import forward_steps_of
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.track_slots import StateTrackMetadata
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen4_exp import _commit_ple_batch, _prepare_ple_batch
from sglang.srt.runtime_context import reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_post_verify_graphs, spec_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_HLA = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
_LINEAR_UTILS = "sglang.srt.layers.attention.linear.utils"
_SCATTER = "sglang.kernels.ops.mamba.mamba_state_scatter_triton"
_DRAFT_TOKENS = 2


class _Forward:
    """A forward over request rows 1 and 2 of a unified pool, slots resolved by a
    real Mamba backend (eager or graph replay), counted in flight by the pool."""

    def __init__(self, *, mode, graph, ple=False):
        # Unified PLE pools support decode, but cannot allocate per-request verify scratch.
        storage, _, _ = _build(
            state=True, ple=ple, gamma=None if ple else _DRAFT_TOKENS
        )
        self.storage = storage
        alloc = self.alloc = storage.allocator
        pool = self.pool = alloc.get_kvcache()
        alloc.state.bind_routes(pool.layer_router)
        self.band = alloc.mamba_allocator
        # Free the first slots and compact, so virtual and physical ids differ.
        slots = alloc.state_slots.alloc(7)
        alloc.state_slots.free(slots[:2])
        self.band.flush_for_allocation()
        self.spare = slots[2:3].clone()
        self.working, self.track = slots[3:5].clone(), slots[5:7].clone()
        # Holes for the new owners: their slots do not wait on this forward.
        alloc.state_slots.free(alloc.state_slots.alloc(4))
        self.req = storage.requests
        self.rows = torch.tensor([1, 2])
        self.req.req_index_to_mamba_index_mapping[self.rows] = self.working.to(
            self.req.req_index_to_mamba_index_mapping.dtype
        )
        self.reader = RunnerIds(
            req_to_token=self.req.req_to_token,
            token_to_kv_pool_allocator=alloc,
            token_to_kv_pool=pool,
            page_size=4,
            device="cpu",
        )
        backend = self.backend = object.__new__(MambaAttnBackendBase)
        backend.device = "cpu"
        backend.topk = 1
        backend.pad_slot_id = -1
        backend.req_to_token_pool = self.req
        backend.token_to_kv_pool = pool
        backend.state_pool = alloc.state.pool
        backend.accept_count = None
        backend.replayssm_dispatcher = GDNReplaySSMDispatcher
        backend.commit_replayssm_after_verify = (
            KDAAttnBackend.commit_replayssm_after_verify
        )
        backend._state_ids = self.reader.state_ids(self.req.state_sub_pool)
        backend._request_ids = self.reader.request_ids()
        backend._fused_state_indices_ok = False
        backend._graph_seq_len_fill_value = 1
        for name in (
            "state_indices_list",
            "query_start_loc_list",
            "retrieve_next_token_list",
            "retrieve_next_sibling_list",
            "retrieve_parent_token_list",
        ):
            setattr(backend, name, [])
        self.hybrid = object.__new__(HybridLinearAttnBackend)
        self.hybrid.linear_attn_backend = backend

        self.working_physical = self.translate(self.working)
        self.track_physical = self.translate(self.track)

        steps = forward_steps_of(alloc)
        self.launch = steps.forward_launched()
        steps.forward_recorded(None)

        verify = mode.is_target_verify()
        tokens = _DRAFT_TOKENS if verify else 1
        self.fb = ForwardBatch(
            forward_mode=mode,
            batch_size=2,
            input_ids=torch.arange(2 * tokens) + 90,
            req_pool_indices=self.rows.clone(),
            seq_lens=torch.tensor([9, 9]),
            seq_lens_sum=18,
            seq_lens_cpu=torch.tensor([9, 9]),
            out_cache_loc=torch.arange(2 * tokens) + 1,
            mamba_track_indices=self.track.clone(),
            mamba_track_mask=torch.tensor([True, True]),
            spec_info=(
                SimpleNamespace(draft_token_num=_DRAFT_TOKENS, topk=1)
                if verify
                else None
            ),
        )
        if graph:
            backend.init_cuda_graph_state(2, 2 * _DRAFT_TOKENS)
            backend.forward_metadata = backend._capture_metadata(
                2, self.fb.req_pool_indices, mode, self.fb.spec_info
            )
            backend.forward_metadata = backend._replay_metadata(
                2,
                self.fb.req_pool_indices,
                mode,
                self.fb.spec_info,
                self.fb.seq_lens_cpu,
                num_padding=0,
                mamba_track_indices=self.fb.mamba_track_indices,
            )
        else:
            backend.init_forward_metadata(self.fb)

    def translate(self, virtual):
        return self.backend._translate_mamba_indices(virtual).to(torch.int64)

    def live_working(self):
        return self.translate(self.req.get_mamba_indices(self.rows))

    def reuse_rows(self):
        """The forward's requests finish while it still runs: their slots are
        freed, and their rows go to new requests with slots of their own."""
        self.alloc.state_slots.free(torch.cat([self.working, self.track]))
        fresh = self.alloc.state_slots.alloc(4)
        # Not one of the forward's pages: those stay pending until it is processed.
        assert not set(self.translate(fresh).tolist()) & set(
            torch.cat([self.working_physical, self.track_physical]).tolist()
        )
        self.req.req_index_to_mamba_index_mapping[self.rows] = fresh[:2].to(
            self.req.req_index_to_mamba_index_mapping.dtype
        )
        # The request table and the state map now name the new owners: a late
        # lookup would find none of the forward's slots.
        assert not set(self.live_working().tolist()) & set(
            self.working_physical.tolist()
        )
        assert not set(self.translate(self.track).tolist()) & set(
            self.track_physical.tolist()
        )
        return fresh


def _post_verify_slot(graphs, batch, verify_input):
    with patch.object(eagle_post_verify_graphs, "mambaish_config", return_value=True):
        inputs = eagle_post_verify_graphs._post_verify_inputs(
            batch, verify_input, graphs._verify_state_slots(batch)
        )
    slot = SimpleNamespace(
        staged={name: t.clone() for name, t in inputs.items()},
        forward_mode=batch.forward_mode,
        tree_cache=batch.tree_cache,
        tokens_per_request=_DRAFT_TOKENS,
    )
    return slot


def _update_mamba_state(f, slots):
    f.hybrid.update_mamba_state_after_mtp_verify(
        last_correct_step_indices=torch.tensor([1, 0, -1]),
        mamba_track_indices=None,
        mamba_steps_to_track=None,
        model=None,
        req_pool_indices=torch.tensor([1, 2, 0]),
        state_slots=slots,
    )


class TestLateReadsUseTheForwardSlots(CustomTestCase):
    def tearDown(self):
        reset_context()

    def _cases(self):
        for graph in (False, True):
            with self.subTest(graph=graph):
                yield graph

    def test_backend_verify_commit(self):
        """`HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`, with and
        without pipeline-stable request rows."""
        for graph in self._cases():
            for stable_rows in (False, True):
                with self.subTest(stable_rows=stable_rows):
                    f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=graph)
                    f.reuse_rows()
                    steps = torch.tensor([1, 0])
                    with (
                        patch(
                            _LINEAR_UTILS + ".pp_spec_stable_rows_enabled",
                            return_value=stable_rows,
                        ),
                        patch(_HLA + ".scatter_mamba_states_after_mtp_verify") as sc,
                        patch.object(
                            HybridLinearAttnBackend,
                            "_update_ple_state_after_mtp_verify",
                        ),
                    ):
                        f.hybrid.update_mamba_state_after_mtp_verify(
                            last_correct_step_indices=steps,
                            mamba_track_indices=f.track,
                            mamba_steps_to_track=steps,
                            model=None,
                            req_pool_indices=f.rows,
                        )
                    args = sc.call_args.args
                    self.assertEqual(args[1].tolist(), f.working_physical.tolist())
                    self.assertEqual(args[3].tolist(), f.track_physical.tolist())
                    rows = sc.call_args.kwargs["src_indices_raw"]
                    if f.backend.state_pool.verify_scratch_by_request_unit:
                        # Unified scratch is read at the forward's request
                        # units, a padded one at the padding unit.
                        units = f.hybrid.forward_state_slots(2, None).request_units
                        expected = request_scratch_rows(units, f.backend._request_ids)
                        self.assertEqual(rows.tolist(), expected.tolist())
                    elif stable_rows:
                        self.assertEqual(rows.tolist(), f.rows.tolist())
                    else:
                        self.assertIsNone(rows)

    def test_verify_graph_replay_resolves_checkpoint_slots(self):
        """A verify graph replay resolves the batch's checkpoint slots through the
        runner's staging buffer, padded rows on the reserved slot 0."""
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        for bs in (2, 3):
            with self.subTest(bs=bs):
                f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=False)
                # A replayed batch carries virtual ids (the eager prep above
                # translated this one's in place).
                f.fb.mamba_track_indices = f.track.clone()
                backend = f.backend
                backend.init_cuda_graph_state(3, 3 * _DRAFT_TOKENS)
                rows = torch.cat([f.rows, f.rows.new_zeros(bs - 2)])
                backend._capture_metadata(
                    bs, rows, ForwardMode.TARGET_VERIFY, f.fb.spec_info
                )
                runner = object.__new__(DecodeCudaGraphRunner)
                runner.__dict__.update(
                    _verify_checkpoint_ids=torch.full((3,), 9, dtype=torch.int64),
                    _metadata_glue=None,
                    verify_metadata_runner=None,
                    enable_two_batch_overlap=False,
                    require_mlp_tp_gather=False,
                    require_attn_tp_gather=False,
                    model_runner=SimpleNamespace(lora_manager=None),
                    attn_backend=backend,
                    seq_len_fill_value=1,
                    capture_forward_mode=ForwardMode.TARGET_VERIFY,
                    is_encoder_decoder=False,
                    buffers=SimpleNamespace(
                        input_ids=torch.zeros(bs * _DRAFT_TOKENS, dtype=torch.int64),
                        positions=torch.zeros(bs * _DRAFT_TOKENS, dtype=torch.int64),
                        req_pool_indices=rows.clone(),
                        seq_lens=torch.full((bs,), 9),
                        seq_lens_cpu=torch.full((bs,), 9),
                        encoder_lens=None,
                        mamba_track_indices=None,
                    ),
                )
                runner._init_replay_attn_metadata(
                    f.fb,
                    raw_bs=2,
                    bs=bs,
                    num_tokens=bs * _DRAFT_TOKENS,
                    glue_key=None,
                    attention_variant=None,
                )
                f.reuse_rows()
                slots = f.hybrid.forward_state_slots(bs, f.track)
                self.assertEqual(
                    slots.working[:2].tolist(), f.working_physical.tolist()
                )
                self.assertEqual(slots.track[:2].tolist(), f.track_physical.tolist())
                self.assertEqual(slots.track[2:].tolist(), [0] * (bs - 2))
                # The batch's own ids stay virtual.
                self.assertEqual(f.fb.mamba_track_indices.tolist(), f.track.tolist())

    def _target_worker(self, f, mamba_pool):
        return SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=None,
                model=torch.nn.Module(),
                attn_backend=f.hybrid,
                req_to_token_pool=f.req,
                runner_ids=f.reader,
                token_to_kv_pool=SimpleNamespace(
                    layer_router=SimpleNamespace(part_view=lambda part: mamba_pool)
                ),
            )
        )

    def _verify_batch(self, f):
        return SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=f.rows.clone(),
            mamba_track_indices=f.track.clone(),
            seq_lens=torch.tensor([7, 9]),
            tree_cache=SimpleNamespace(page_size=4),
        )

    def test_replayssm_spec_commit(self):
        """`commit_mamba_states_after_verify`'s ReplaySSM branches: circular, fold
        and KDA fold."""
        accept_lens = torch.tensor([2, 1])
        accept_index = torch.tensor([[0, 1], [2, -1]])
        ring = torch.zeros((1, 8, 4, 2))
        spec_state = SimpleNamespace(
            temporal=ring,
            conv=[ring],
            intermediate_conv_window=[ring],
            **{
                f"replayssm_{name}": ring
                for name in ("d", "k", "g", "rawv", "rawk", "beta")
            },
        )
        branches = {
            "circular": (
                dict(
                    replayssm_spec_fold=False,
                    replayssm_is_kda=False,
                    replayssm_is_mamba2=False,
                    verify_scratch_by_request_unit=False,
                ),
                "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode."
                "commit_gdn_replayssm_circular",
            ),
            "fold": (
                dict(
                    replayssm_spec_fold=True,
                    replayssm_is_kda=False,
                    replayssm_is_mamba2=False,
                    verify_scratch_by_request_unit=False,
                ),
                "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold."
                "commit_gdn_replayssm_fold_after_verify",
            ),
            "kda": (
                dict(
                    replayssm_spec_fold=True,
                    replayssm_is_kda=True,
                    replayssm_is_mamba2=False,
                    verify_scratch_by_request_unit=False,
                ),
                "sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode."
                "commit_kda_replayssm_after_verify",
            ),
        }
        for graph in self._cases():
            for name, (flags, kernel) in branches.items():
                with self.subTest(branch=name):
                    f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=graph)
                    # The ring rows the forward resolved: what a request-scoped
                    # ring is indexed by, never the live request table.
                    ring_rows = torch.tensor([5, 6], dtype=torch.int32)
                    f.backend.forward_metadata.request_units = ring_rows
                    mamba_pool = SimpleNamespace(
                        replayssm_cache_base=torch.zeros(8, dtype=torch.int32),
                        replayssm_spec_write_pos=torch.zeros(8, dtype=torch.int32),
                        replayssm_is_flush=torch.zeros(8, dtype=torch.int32),
                        replayssm_request_ring=False,
                        get_speculative_mamba2_params_all_layers=lambda: spec_state,
                        **flags,
                    )
                    f.reuse_rows()
                    with (
                        patch.object(spec_utils, "mambaish_config", return_value=True),
                        patch.object(spec_utils, "mamba_track_grid", return_value=8),
                        patch(kernel) as commit,
                        patch(
                            "sglang.kernels.ops.attention.linear."
                            "gdn_replayssm_spec_decode.commit_gdn_replayssm_spec"
                        ),
                        patch(
                            "sglang.kernels.ops.mamba.mamba_state_scatter_triton."
                            "fused_conv_window_scatter_with_mask"
                        ) as conv_scatter,
                        patch(_HLA + ".commit_ple_states_after_verify"),
                    ):
                        spec_utils.commit_mamba_states_after_verify(
                            self._target_worker(f, mamba_pool),
                            self._verify_batch(f),
                            accept_lens,
                            accept_index,
                            _DRAFT_TOKENS,
                        )
                    kwargs = commit.call_args.kwargs
                    self.assertEqual(
                        kwargs["state_batch_indices"].tolist(),
                        f.working_physical.tolist(),
                    )
                    if name == "circular":
                        self.assertEqual(
                            kwargs["replay_indices"].tolist(), ring_rows.tolist()
                        )
                    self.assertEqual(
                        kwargs["mamba_track_indices"].tolist(),
                        f.track_physical.tolist(),
                    )
                    for call in conv_scatter.call_args_list:
                        self.assertIn(
                            call.args[2].tolist(),
                            (f.working_physical.tolist(), f.track_physical.tolist()),
                        )

    def test_checkpoint_hook_sees_the_compact_commit_tensors(self):
        """A provider's checkpoint view borrows the slots, ring rows and cursors
        the stock compact commit would write, not the live request table."""
        accept_lens = torch.tensor([2, 1])
        accept_index = torch.tensor([[0, 1], [2, -1]])
        ring = torch.zeros((1, 8, 4, 2))
        spec_state = SimpleNamespace(
            temporal=ring,
            conv=[ring],
            intermediate_conv_window=[ring],
            **{
                f"replayssm_{name}": ring
                for name in ("d", "k", "g", "rawv", "rawk", "beta")
            },
        )
        for graph in self._cases():
            f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=graph)
            ring_rows = torch.tensor([5, 6], dtype=torch.int32)
            f.backend.forward_metadata.request_units = ring_rows
            mamba_pool = SimpleNamespace(
                replayssm_cache_base=torch.zeros(8, dtype=torch.int32),
                replayssm_spec_write_pos=torch.zeros(8, dtype=torch.int32),
                replayssm_is_flush=torch.zeros(8, dtype=torch.int8),
                replayssm_request_ring=False,
                replayssm_spec_fold=False,
                replayssm_is_kda=False,
                replayssm_is_mamba2=False,
                verify_scratch_by_request_unit=False,
                get_speculative_mamba2_params_all_layers=lambda: spec_state,
            )
            f.reuse_rows()
            views = []
            with (
                patch.object(spec_utils, "mambaish_config", return_value=True),
                patch.object(spec_utils, "mamba_track_grid", return_value=8),
                patch(
                    "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode."
                    "commit_gdn_replayssm_circular"
                ) as commit,
                patch(
                    "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode."
                    "commit_gdn_replayssm_spec"
                ),
                patch(
                    "sglang.kernels.ops.mamba.mamba_state_scatter_triton."
                    "fused_conv_window_scatter_with_mask"
                ),
                patch(_HLA + ".commit_ple_states_after_verify"),
            ):
                spec_utils.commit_mamba_states_after_verify(
                    self._target_worker(f, mamba_pool),
                    self._verify_batch(f),
                    accept_lens,
                    accept_index,
                    _DRAFT_TOKENS,
                    checkpoint_commit=lambda view: views.append(view) or True,
                )
            kwargs = commit.call_args.kwargs
            self.assertTrue(kwargs["compact_commit"]())
            (view,) = views
            for field, arg in (
                ("checkpoint", "checkpoint_state"),
                ("state_indices", "state_batch_indices"),
                ("history_indices", "replay_indices"),
                ("history_lengths", "write_pos"),
                ("history_offsets", "cache_base"),
                ("fold_mask", "is_flush"),
                ("accepted_lengths", "accept_lens"),
                ("track_state_indices", "mamba_track_indices"),
                ("track_steps", "mamba_steps_to_track"),
            ):
                self.assertIs(getattr(view, field), kwargs[arg], field)
            self.assertEqual(view.state_indices.tolist(), f.working_physical.tolist())
            self.assertEqual(view.history_indices.tolist(), ring_rows.tolist())
            self.assertEqual(
                view.track_state_indices.tolist(), f.track_physical.tolist()
            )

    def test_megakernel_recurrent_commit(self):
        accept_lens = torch.tensor([2, 1])
        accept_index = torch.tensor([[0, 1], [2, -1]])
        for graph in self._cases():
            for taken in (True, False):
                with self.subTest(taken=taken):
                    f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=graph)
                    commit = MagicMock(return_value=taken)
                    built = SimpleNamespace(commit_recurrent_state=commit)
                    f.reuse_rows()
                    with (
                        patch.object(spec_utils, "mambaish_config", return_value=True),
                        patch.object(spec_utils, "mamba_track_grid", return_value=8),
                        patch.object(
                            spec_utils, "built_megakernel", return_value=built
                        ),
                        patch.object(
                            HybridLinearAttnBackend,
                            "update_mamba_state_after_mtp_verify",
                        ) as stock,
                        patch(_HLA + ".commit_ple_states_after_verify") as ple,
                    ):
                        spec_utils.commit_mamba_states_after_verify(
                            self._target_worker(f, None),
                            self._verify_batch(f),
                            accept_lens,
                            accept_index,
                            _DRAFT_TOKENS,
                        )
                    (io,) = commit.call_args.args
                    # the verify's resolved slots, not what the reused rows name now
                    self.assertEqual(
                        io.state_slots.tolist(), f.working_physical.tolist()
                    )
                    self.assertEqual(io.track_slots.tolist(), f.track_physical.tolist())
                    self.assertEqual(stock.called, not taken)
                    self.assertEqual(ple.called, taken)

    def test_post_verify_graph_commit(self):
        """The post-verify graphs' side-stream commit writes the slots staged
        with the round's inputs, not what the request table names at replay."""
        for graph in self._cases():
            f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=graph)
            target_worker = self._target_worker(
                f,
                SimpleNamespace(
                    replayssm_spec_fold=False,
                    replayssm_is_mamba2=False,
                    verify_scratch_by_request_unit=False,
                    replayssm_cache_base=None,
                ),
            )
            graphs = eagle_post_verify_graphs.EaglePostVerifyGraphs(
                target_worker=target_worker,
                simulated_acc_len_rng=torch.Generator(),
            )
            batch = self._verify_batch(f)
            batch.sampling_info = SimpleNamespace(facts=SamplingFacts(all_greedy=True))
            verify_input = SimpleNamespace(
                draft_token=torch.zeros(4, dtype=torch.int64),
                retrieve_index=torch.zeros((2, 2), dtype=torch.int64),
                retrieve_next_token=torch.zeros((2, 2), dtype=torch.int64),
                retrieve_next_sibling=torch.zeros((2, 2), dtype=torch.int64),
            )
            slot = _post_verify_slot(graphs, batch, verify_input)
            f.reuse_rows()
            steps = (torch.tensor([1, 0]), torch.tensor([0, -1]))
            outputs = (None, torch.tensor([2, 1]), torch.tensor([[0, 1], [2, -1]]))
            outputs += (None, None, None, steps)
            with (
                patch.object(spec_utils, "mambaish_config", return_value=True),
                patch(_HLA + ".scatter_mamba_states_after_mtp_verify") as sc,
                patch.object(
                    HybridLinearAttnBackend, "_update_ple_state_after_mtp_verify"
                ),
            ):
                graphs._commit(slot, outputs)
            args = sc.call_args.args
            self.assertEqual(args[1].tolist(), f.working_physical.tolist())
            self.assertEqual(args[3].tolist(), f.track_physical.tolist())

    def test_ple_commit_after_request_reuse(self):
        for graph in self._cases():
            for fast in (False, True):
                with self.subTest(fast=fast):
                    self._check_ple(graph, fast)

    def _check_ple(self, graph, fast):
        f = _Forward(mode=ForwardMode.DECODE, graph=graph, ple=True)
        ngram = f.alloc.state.ngram_pool
        ngram.context.copy_(
            torch.arange(ngram.context.shape[0])[:, None] * 100
            + torch.tensor([11, 12, 13])
        )
        history = ngram.get_context(f.working_physical).clone()
        fresh = f.reuse_rows()
        fresh_physical = f.translate(fresh)
        before = ngram.context.clone()
        with (
            forward_context(
                ForwardContext(
                    attn_backend=SimpleNamespace(
                        req_to_token_pool=f.req,
                        token_to_kv_pool=f.pool,
                        runner_ids=f.reader,
                        linear_attn_backend=f.backend,
                        forward_state_slots=f.backend.forward_state_slots,
                    )
                )
            ),
        ):
            batch = _prepare_ple_batch(
                f.fb.input_ids, f.fb, ngram_size=4, ngram_eos_token_id=17
            )
            self.assertTrue(batch.use_decode_fast_path)
            if not fast:
                # Exercise the general state update with the same one-token rows.
                batch = msgspec.structs.replace(batch, use_decode_fast_path=False)
            self.assertEqual(batch.state_indices.tolist(), f.working_physical.tolist())
            torch.testing.assert_close(
                batch.ngram_context, torch.cat((history, f.fb.input_ids[:, None]), 1)
            )
            _commit_ple_batch(batch, f.fb)
        # The commit wrote the forward's working and checkpoint rows only.
        expected = torch.cat((history[:, 1:], f.fb.input_ids[:, None]), dim=1)
        for rows in (f.working_physical, f.track_physical):
            torch.testing.assert_close(ngram.get_context(rows), expected)
        written = set(f.working_physical.tolist()) | set(f.track_physical.tolist())
        for row in fresh_physical.tolist():
            self.assertNotIn(row, written)
            torch.testing.assert_close(ngram.context[row], before[row])


def _unit_space(table):
    """Request rows as request-scoped payload indexes them: ``table[row]``."""
    return IdSpace(key=("request", id(table)), write=lambda rows: table[rows.long()])


# Row -> request unit: every live row's unit differs from the row and from the
# batch position it takes below; row 0 (padding) names the request sub-pool's
# padding unit, here 2, not the sink's unit 0.
_PADDING_UNIT = 2
_UNITS = (_PADDING_UNIT, 7, 4, 9, 3, 5, 6, 8)
_SOURCE_FIELDS = ("request_rows", "request_units", "verify_scratch_rows")


def _capture_verify_graph(f, table, bs=3):
    """A verify graph's metadata, captured on rows no replay below uses."""
    backend = f.backend
    backend._request_ids = _unit_space(table)
    backend.init_cuda_graph_state(bs, bs * _DRAFT_TOKENS)
    return backend._capture_metadata(
        bs, torch.full((bs,), 3), ForwardMode.TARGET_VERIFY, f.fb.spec_info
    )


def _replay_verify_graph(f, rows, bs=3):
    """Prepare a replay of that graph for ``rows``, padded to ``bs``."""
    pad = bs - len(rows)
    f.backend.forward_metadata = f.backend._replay_metadata(
        bs,
        torch.tensor([*rows] + [0] * pad),
        ForwardMode.TARGET_VERIFY,
        f.fb.spec_info,
        torch.tensor([9] * len(rows) + [1] * pad),
        num_padding=pad,
    )
    return f.backend.forward_metadata


@contextmanager
def _scatter_sources():
    """The scratch source rows each SSM and conv-window scatter reads."""
    seen = []

    def single(kind):
        def scatter(dst, src, dst_indices, steps, src_indices=None, raw_indices=False):
            seen.append((kind, src_indices))

        return scatter

    def conv_multi(pairs, dst_indices, steps, *args):
        seen.append(("conv", None))

    with (
        patch(_SCATTER + ".fused_mamba_state_scatter_with_mask", single("ssm")),
        patch(_SCATTER + ".fused_conv_window_scatter_with_mask", single("conv")),
        patch(_SCATTER + ".fused_conv_window_scatter_multi", conv_multi),
    ):
        yield seen


class TestRequestSource(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_graph_replay_refills_the_captured_request_source(self):
        """A verify graph captured on some rows reads, on replay, the replay's
        rows, units and scratch rows from the buffers it captured; padded rows
        hold row 0, unit -1 (skipped by ring kernels) and the request sub-pool's
        padding unit as scratch row, and Mamba2's metadata conversion keeps all
        three."""
        f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=False)
        f.backend.state_pool.verify_scratch_by_request_unit = True
        table = torch.tensor(_UNITS)
        self.assertTrue(f.backend._holds_verify_scratch())
        captured = _capture_verify_graph(f, table)
        md = _replay_verify_graph(f, (1, 2))
        for name in _SOURCE_FIELDS:
            self.assertIs(getattr(md, name), getattr(captured, name))
        self.assertEqual(md.request_rows.tolist(), [1, 2, 0])
        self.assertEqual(md.request_units.tolist(), [7, 4, -1])
        self.assertEqual(md.verify_scratch_rows.tolist(), [7, 4, _PADDING_UNIT])
        self.assertEqual(
            f.backend.forward_state_slots(2, None).request_units.tolist(), [7, 4]
        )
        # The next replay, after a unit moved, refills the same buffers.
        table[2] = 6
        _replay_verify_graph(f, (2,))
        self.assertEqual(md.request_units.tolist(), [6, -1, -1])
        self.assertEqual(
            md.verify_scratch_rows.tolist(), [6, _PADDING_UNIT, _PADDING_UNIT]
        )
        mamba2 = Mamba2Metadata.prepare_decode(
            md, torch.full((3,), 9), is_target_verify=True, draft_token_num=2
        )
        for name in _SOURCE_FIELDS:
            self.assertIs(getattr(mamba2, name), getattr(md, name))

    def test_eager_request_source(self):
        """An eager verify resolves the request source a graph replay does."""
        f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=False)
        backend = f.backend
        backend.state_pool.verify_scratch_by_request_unit = True
        backend._request_ids = _unit_space(torch.tensor(_UNITS))
        backend.init_forward_metadata(f.fb)
        md = backend.forward_metadata
        self.assertEqual(md.request_rows.tolist(), [1, 2])
        self.assertEqual(md.request_units.tolist(), [7, 4])
        self.assertEqual(md.verify_scratch_rows.tolist(), [7, 4])


class TestRequestPaddingUnit(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_padded_scratch_stays_off_every_other_units_0(self):
        """Padded and dummy rows put their verify scratch in the request
        sub-pool's padding unit, inside the sink but past every other sub-pool's
        unit 0, which those sub-pools' padded rows read. Request row 0 names it,
        and it holds no live request."""
        f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=False)
        arena = f.alloc.arena
        (name,) = f.alloc.request_allocators
        request = arena.band(name)
        request_ids = f.reader.request_ids()
        padding = int(request_ids.ids(torch.zeros(1, dtype=torch.int64))[0])
        self.assertEqual(padding, arena.first_entry(name) - 1)
        others = max(b.unit_bytes for b in arena.bands if b.name != name)
        self.assertGreaterEqual(padding * request.entry_bytes, others)
        self.assertLessEqual((padding + 1) * request.entry_bytes, arena.sink_bytes)
        units = torch.tensor([padding + 3, padding + 1, -1], dtype=torch.int32)
        rows = request_scratch_rows(units, request_ids)
        self.assertEqual(rows.tolist(), [padding + 3, padding + 1, padding])
        commit = verify_scratch_source_rows(
            by_request_unit=True,
            state_slots=ForwardStateSlots(f.working, None, units),
            request_rows=None,
            num_requests=3,
            request_ids=request_ids,
        )
        self.assertEqual(commit.tolist(), rows.tolist())
        # A reset (a cache flush) keeps the padding unit where it is.
        f.alloc.clear()
        self.assertEqual(
            int(request_ids.ids(torch.zeros(1, dtype=torch.int64))[0]), padding
        )


class TestWriterScratchSource(CustomTestCase):
    """A verify writer and its commit address the same scratch rows: request units
    only when the pool keeps verify scratch per request unit, else fixed scratch's
    batch positions (stable request rows under PP spec), on static and unified
    pools, eager and on graph replay. Rows, units and positions all differ."""

    def tearDown(self):
        reset_context()

    @staticmethod
    def _static(f):
        # A static pool: the identity request ids, and no request-unit scratch.
        static = object.__new__(MambaPool)
        static.mamba_cache = f.backend.state_pool.mamba_cache
        static.enable_linear_replayssm = False
        f.backend.state_pool = static
        f.backend._request_ids = SimpleNamespace(ids=lambda rows: rows)

    def _metadata(self, f, graph):
        if graph:
            _capture_verify_graph(f, f.table)
            return _replay_verify_graph(f, (1, 2))
        f.fb.req_pool_indices = torch.tensor([1, 2, 0])
        f.fb.batch_size = 3
        f.fb.seq_lens = f.fb.seq_lens_cpu = torch.tensor([9, 9, 1])
        f.fb.mamba_track_indices = None
        f.backend._request_ids = _unit_space(f.table)
        f.backend.init_forward_metadata(f.fb)
        return f.backend.forward_metadata

    def test_writer_and_commit_rows_agree(self):
        positions = torch.arange(3, dtype=torch.int32)
        for pool in ("static", "unified"):
            # A unified pool with verify scratch keeps it per request unit; a
            # static pool keeps batch positions.
            for by_request_unit in (pool == "unified",):
                for graph in (False, True):
                    for stable_rows in (False, True):
                        with self.subTest(
                            pool=pool,
                            by_request_unit=by_request_unit,
                            graph=graph,
                            pp=stable_rows,
                        ):
                            f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=False)
                            f.table = torch.tensor(_UNITS)
                            f.backend.state_pool.verify_scratch_by_request_unit = (
                                by_request_unit
                            )
                            if pool == "static":
                                self._static(f)
                            md = self._metadata(f, graph)
                            rows = torch.tensor([1, 2, 0])
                            with patch(
                                _LINEAR_UTILS + ".pp_spec_stable_rows_enabled",
                                return_value=stable_rows,
                            ):
                                writer = select_verify_intermediate_state_indices(
                                    positions,
                                    rows,
                                    lambda: rows > 0,
                                    8,
                                    md.verify_scratch_rows,
                                )
                                commit = verify_scratch_source_rows(
                                    by_request_unit=f.backend.state_pool.verify_scratch_by_request_unit,
                                    state_slots=ForwardStateSlots(
                                        md.mamba_cache_indices, None, md.request_units
                                    ),
                                    request_rows=rows,
                                    num_requests=3,
                                    request_ids=f.backend._request_ids,
                                )
                            if commit is None:
                                commit = positions
                            self.assertEqual(writer.tolist(), commit.tolist())
                            if by_request_unit:
                                expected = [7, 4, _PADDING_UNIT]
                            elif stable_rows:
                                expected = [1, 2, 0]
                            else:
                                expected = [0, 1, 2]
                            self.assertEqual(writer.tolist(), expected)
                            if not by_request_unit:
                                self.assertIsNone(md.verify_scratch_rows)

    def test_mamba2_mixed_conversion_keeps_the_request_source(self):
        source = dict(
            request_rows=torch.tensor([1, 2]),
            request_units=torch.tensor([7, 4], dtype=torch.int32),
            verify_scratch_rows=torch.tensor([7, 4], dtype=torch.int32),
        )
        md = ForwardMetadata(
            query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
            mamba_cache_indices=torch.tensor([5, 6], dtype=torch.int32),
            **source,
        )
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode):
                fb = SimpleNamespace(
                    extend_num_tokens=5,
                    logical_forward_mode=mode,
                    forward_mode=mode,
                    spec_info=None,
                    extend_seq_lens_cpu=[3, 2],
                    extend_seq_lens=torch.tensor([3, 2]),
                    extend_prefix_lens=torch.tensor([0, 0]),
                    seq_lens=torch.tensor([3, 2]),
                )
                mamba2 = Mamba2Metadata.prepare_mixed(md, 8, fb)
                for name, value in source.items():
                    self.assertIs(getattr(mamba2, name), value)


class TestVerifyScratchSource(CustomTestCase):
    """Which verify scratch rows each commit reads. Request-unit scratch is read at
    the units the commit's slots carry, padding on the sink unit 0, in the SSM and
    conv-window scatters alike; fixed scratch keeps batch positions, or stable
    request rows under PP spec. Rows, units and batch positions all differ."""

    def tearDown(self):
        reset_context()

    def _forward(self, by_request_unit):
        f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=False)
        f.table = torch.tensor(_UNITS)
        _capture_verify_graph(f, f.table)
        _replay_verify_graph(f, (1, 2))
        f.backend.state_pool.verify_scratch_by_request_unit = by_request_unit
        return f

    def _target_worker(self, f, table):
        runner_ids = SimpleNamespace(
            state_ids=f.reader.state_ids, request_ids=lambda: _unit_space(table)
        )
        return SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=None,
                model=torch.nn.Module(),
                attn_backend=f.hybrid,
                req_to_token_pool=f.req,
                runner_ids=runner_ids,
                token_to_kv_pool=SimpleNamespace(
                    layer_router=SimpleNamespace(
                        part_view=lambda part: f.backend.state_pool
                    )
                ),
            )
        )

    @staticmethod
    def _batch(rows):
        return SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor(rows),
            mamba_track_indices=None,
            seq_lens=torch.full((len(rows),), 9),
            tree_cache=SimpleNamespace(page_size=4),
            sampling_info=SimpleNamespace(facts=SamplingFacts(all_greedy=True)),
        )

    def _commit(self, f, batch, state_slots=None):
        n = len(batch.req_pool_indices)
        steps = torch.tensor([1, 0, -1][:n])
        with (
            patch.object(spec_utils, "mambaish_config", return_value=True),
            patch.object(HybridLinearAttnBackend, "_update_ple_state_after_mtp_verify"),
            _scatter_sources() as seen,
        ):
            spec_utils.commit_mamba_states_after_verify(
                self._target_worker(f, f.table),
                batch,
                steps + 1,
                torch.zeros((n, _DRAFT_TOKENS), dtype=torch.int64),
                _DRAFT_TOKENS,
                prepared_step_indices=(steps, None),
                state_slots=state_slots,
            )
        return seen

    def _assert_sources(self, seen, expected):
        self.assertEqual({kind for kind, _ in seen}, {"ssm", "conv"})
        for kind, rows in seen:
            with self.subTest(scatter=kind):
                if expected is None:
                    self.assertIsNone(rows)
                else:
                    self.assertEqual(rows.tolist(), expected)

    def _move_after_the_forward(self, f):
        """The scheduler reuses the forward's rows and the band moves a unit."""
        f.reuse_rows()
        f.table[1] = 5

    def test_ordinary_commit(self):
        for by_request_unit in (False, True):
            for stable_rows in (False, True):
                with self.subTest(by_request_unit=by_request_unit, pp=stable_rows):
                    f = self._forward(by_request_unit)
                    self._move_after_the_forward(f)
                    with patch(
                        _LINEAR_UTILS + ".pp_spec_stable_rows_enabled",
                        return_value=stable_rows,
                    ):
                        seen = self._commit(f, self._batch([1, 2, 0]))
                    if by_request_unit:
                        expected = [7, 4, _PADDING_UNIT]
                    else:
                        expected = [1, 2, 0] if stable_rows else None
                    self._assert_sources(seen, expected)

    def test_direct_commit(self):
        """DFlash/DSpark commit the slots their verify resolved, right after it."""
        f = self._forward(by_request_unit=True)
        slots = f.hybrid.forward_state_slots(3, None)
        self._move_after_the_forward(f)
        with (
            patch.object(HybridLinearAttnBackend, "_update_ple_state_after_mtp_verify"),
            _scatter_sources() as seen,
        ):
            _update_mamba_state(f, slots)
        self._assert_sources(seen, [7, 4, _PADDING_UNIT])

    def test_post_verify_commit(self):
        """The post-verify graphs' commit reads the units staged with the round's
        inputs, after the next forward refilled the metadata."""
        f = self._forward(by_request_unit=True)
        graphs = eagle_post_verify_graphs.EaglePostVerifyGraphs(
            target_worker=self._target_worker(f, f.table),
            simulated_acc_len_rng=torch.Generator(),
        )
        batch = self._batch([1, 2, 0])
        verify_input = SimpleNamespace(
            draft_token=torch.zeros(6, dtype=torch.int64),
            retrieve_index=torch.zeros((3, 2), dtype=torch.int64),
            retrieve_next_token=torch.zeros((3, 2), dtype=torch.int64),
            retrieve_next_sibling=torch.zeros((3, 2), dtype=torch.int64),
        )
        slot = _post_verify_slot(graphs, batch, verify_input)
        self._move_after_the_forward(f)
        _replay_verify_graph(f, (2,))
        self.assertEqual(f.backend.forward_metadata.request_units[0].item(), 4)
        steps = torch.tensor([1, 0, -1])
        outputs = (None, steps + 1, torch.zeros((3, _DRAFT_TOKENS)), None, None)
        outputs += (None, (steps, None))
        with (
            patch.object(spec_utils, "mambaish_config", return_value=True),
            patch.object(HybridLinearAttnBackend, "_update_ple_state_after_mtp_verify"),
            _scatter_sources() as seen,
        ):
            graphs._commit(slot, outputs)
        self._assert_sources(seen, [7, 4, _PADDING_UNIT])

    def test_replayssm_commit(self):
        """ReplaySSM commits index their rings by the forward's units, -1 kept for
        padding, and roll back conv windows from the sink-mapped units."""
        kernels = "sglang.kernels.ops.attention.linear."
        branches = {
            "circular": (
                dict(replayssm_spec_fold=False, replayssm_is_kda=False),
                kernels
                + "gdn_replayssm_spec_decode.GDNReplaySSMDispatcher.commit_after_verify",
                "replay_indices",
            ),
            "fold": (
                dict(replayssm_spec_fold=True, replayssm_is_kda=False),
                kernels
                + "gdn_replayssm_spec_fold.commit_gdn_replayssm_fold_after_verify",
                None,
            ),
            "kda": (
                dict(replayssm_spec_fold=True, replayssm_is_kda=True),
                kernels + "kda_replayssm_spec_decode.commit_kda_replayssm_after_verify",
                "ring_indices",
            ),
        }
        for name, (flags, kernel, ring_keyword) in branches.items():
            with self.subTest(branch=name):
                f = self._forward(by_request_unit=True)
                pool = f.backend.state_pool
                for flag, value in flags.items():
                    setattr(pool, flag, value)
                pool.replayssm_request_ring = True
                pool.replayssm_cache_base = torch.zeros(8, dtype=torch.int32)
                self._move_after_the_forward(f)
                with (
                    patch(kernel) as commit,
                    patch(_HLA + ".commit_ple_states_after_verify"),
                ):
                    self._commit(f, self._batch([1, 2, 0]))
                kwargs = commit.call_args.kwargs
                self.assertEqual(
                    kwargs["src_indices_raw"].tolist(), [7, 4, _PADDING_UNIT]
                )
                if ring_keyword is not None:
                    self.assertEqual(kwargs[ring_keyword].tolist(), [7, 4, -1])

    def test_direct_replayssm_commit(self):
        kernels = "sglang.kernels.ops.attention.linear."
        branches = {
            "gdn": (
                False,
                kernels
                + "gdn_replayssm_spec_decode.GDNReplaySSMDispatcher.commit_after_verify",
                "replay_indices",
            ),
            "kda": (
                True,
                kernels + "kda_replayssm_spec_decode.commit_kda_replayssm_after_verify",
                "ring_indices",
            ),
        }
        for name, (is_kda, kernel, ring_keyword) in branches.items():
            with self.subTest(branch=name):
                f = self._forward(by_request_unit=True)
                pool = f.backend.state_pool
                pool.replayssm_is_kda = is_kda
                pool.replayssm_request_ring = True
                pool.replayssm_cache_base = torch.zeros(8, dtype=torch.int32)
                slots = f.hybrid.forward_state_slots(3, None)
                self._move_after_the_forward(f)
                with (
                    patch(kernel) as commit,
                    patch.object(
                        HybridLinearAttnBackend, "_update_ple_state_after_mtp_verify"
                    ),
                ):
                    _update_mamba_state(f, slots)
                kwargs = commit.call_args.kwargs
                self.assertEqual(
                    kwargs["src_indices_raw"].tolist(), [7, 4, _PADDING_UNIT]
                )
                self.assertEqual(kwargs[ring_keyword].tolist(), [7, 4, -1])

    def test_relayed_commit(self):
        """A PP stage's relayed commit reads the units the batch's rows hold when
        it runs, not those its forward resolved."""
        f = self._forward(by_request_unit=True)
        f.table[1] = 5
        batch = self._batch([1, 2])
        with patch.object(spec_utils, "mambaish_config", return_value=True):
            slots = spec_utils.relayed_commit_state_slots(
                self._target_worker(f, f.table), batch
            )
        self.assertEqual(slots.request_units.tolist(), [5, 4])
        with patch(_LINEAR_UTILS + ".pp_spec_stable_rows_enabled", return_value=True):
            seen = self._commit(f, batch, state_slots=slots)
        self._assert_sources(seen, [5, 4])


class TestRelayedCommitSlots(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_relayed_commit_follows_a_move(self):
        """A PP stage's relayed commit resolves the batch's slots when it runs, so
        it follows a compaction that moved them after the forward."""
        f = _Forward(mode=ForwardMode.TARGET_VERIFY, graph=False)
        forward_steps_of(f.alloc).forward_processed(f.launch)
        slots = torch.cat([f.working, f.track])
        before = f.translate(slots)
        # Free a slot below the batch's and compact: one of the batch's moves.
        f.alloc.state_slots.free(f.spare)
        f.band._flush(urgent=True)
        self.assertNotEqual(f.translate(slots).tolist(), before.tolist())
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=None, req_to_token_pool=f.req, runner_ids=f.reader
            )
        )
        batch = SimpleNamespace(
            req_pool_indices=f.rows, mamba_track_indices=f.track.clone()
        )
        with patch.object(spec_utils, "mambaish_config", return_value=True):
            slots = spec_utils.relayed_commit_state_slots(target_worker, batch)
        self.assertIsInstance(slots, ForwardStateSlots)
        self.assertEqual(slots.working.tolist(), f.live_working().tolist())
        self.assertEqual(slots.track.tolist(), f.translate(f.track).tolist())


class TestMegakernelOwnState(CustomTestCase):
    def tearDown(self):
        reset_context()

    @staticmethod
    def _own(**capabilities):
        flags = {"tracks_decode_state": True, "backs_up_state": True, **capabilities}
        return SimpleNamespace(reset_state_slots=MagicMock(), **flags)

    def test_it_restarts_where_a_checkpoint_is_written_or_bound(self):
        from sglang.srt.mem_cache.kv.state_storage import StateStorage
        from sglang.srt.model_executor.model_runner import ModelRunner

        f = _Forward(mode=ForwardMode.DECODE, graph=False)
        own = f.alloc.state.own_state = self._own()
        runner = SimpleNamespace(
            req_to_token_pool=f.req,
            is_draft_worker=False,
            token_to_kv_pool_allocator=f.alloc,
            runner_ids=f.reader,
        )
        extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=f.rows,
            mamba_clear_indices=None,
            mamba_cow_src_indices=None,
            mamba_cow_dst_indices=None,
        )
        ModelRunner._maybe_execute_deferred_mamba_cow_and_clear(runner, extend)
        slots, rows = own.reset_state_slots.call_args.args
        self.assertEqual(slots.tolist(), f.working_physical.tolist())
        self.assertIs(rows, f.rows)
        # a newly bound slot (a PD decode slot runs no extend first)
        storage = StateStorage(
            sub_pool="state",
            pool=SimpleNamespace(replayssm_write_pos=None, size=8),
            slots=SimpleNamespace(
                alloc=lambda n: torch.tensor([3, 4][:n]), translate=lambda m: m + 10
            ),
            layer_map={},
            short_conv_pool=None,
            ngram_pool=None,
        )
        own = storage.own_state = self._own()
        table = SimpleNamespace(
            enable_mamba_extra_buffer=False,
            device="cpu",
            req_index_to_mamba_index_mapping=torch.zeros(8, dtype=torch.int32),
        )
        holding = SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=torch.tensor(5)))
        fresh = SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=None))
        for req in (holding, fresh):
            req.kv.holds_mamba = req.kv.mamba_pool_idx is not None
        storage.acquire(table, [holding, fresh], [1, 2])
        slots, rows = own.reset_state_slots.call_args.args
        self.assertEqual((slots.tolist(), rows.tolist()), ([13], [2]))

    def test_its_capabilities_limit_tracking_and_backups(self):
        from sglang.srt.mem_cache.common import backup_kv_cache
        from sglang.srt.mem_cache.kv.state_storage import StateStorage

        state = StateStorage.empty("state")
        state.own_state = self._own(tracks_decode_state=False, backs_up_state=False)
        allocator = SimpleNamespace(state=state)
        batch = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            state_track_metadata=StateTrackMetadata(
                indices=torch.tensor([7]), mask=torch.tensor([True])
            ),
        )
        mamba = SimpleNamespace(enable_mamba_extra_buffer=True)
        with patch.object(
            spec_utils, "get_exec", return_value=SimpleNamespace(mamba=mamba)
        ):
            spec_utils.prepare_mamba_track_for_verify(batch)
        self.assertEqual(batch.state_track_metadata, StateTrackMetadata())
        self.assertFalse(backup_kv_cache(MagicMock(), None, None, allocator, "cpu"))


if __name__ == "__main__":
    unittest.main()
