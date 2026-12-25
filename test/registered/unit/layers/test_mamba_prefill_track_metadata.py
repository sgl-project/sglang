import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.batch_overlap.two_batch_overlap import TboForwardBatchPreparer
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    Mamba2AttnBackend,
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import (
    ForwardMetadata,
    Mamba2Metadata,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.decode_tracking import DecodeTracking, prepare_verify_tracking
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.mem_cache.kv.track_slots import (
    StateTrackMetadata,
    resolve_request_track_slots,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import spec_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMamba2ConvLayout(unittest.TestCase):
    def test_tracking_uses_window_length_on_each_platform(self):
        """NPU channels must not become the checkpoint's convolution window."""
        settings = SimpleNamespace(
            mamba=SimpleNamespace(
                enable_mamba_extra_buffer=True, mamba_track_interval=128
            )
        )
        module = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
        for npu_layout in (False, True):
            with self.subTest(npu_layout=npu_layout):
                shape = (1, 2, 3, 768) if npu_layout else (1, 2, 768, 3)

                def init_base(backend, model_runner):
                    backend.device = "cpu"
                    backend._mamba_chunk_size = 128
                    backend.state_pool = SimpleNamespace(
                        mamba_cache=SimpleNamespace(conv=[torch.empty(shape)])
                    )

                with (
                    patch.object(MambaAttnBackendBase, "__init__", init_base),
                    patch(
                        "sglang.srt.layers.attention.mamba.mamba.is_npu",
                        return_value=npu_layout,
                    ),
                    patch(f"{module}.get_exec", return_value=settings),
                ):
                    backend = Mamba2AttnBackend(None)
                batch = SimpleNamespace(
                    mamba_track_aligned_lens=lambda: torch.tensor([128]),
                    mamba_track_mask=torch.tensor([True]),
                )
                indices = backend._init_track_conv_indices(
                    torch.tensor([0, 128]), 128, batch
                )
                torch.testing.assert_close(indices, torch.tensor([[125, 126, 127]]))

    def test_npu_autotune_prunes_oversized_2d_tiles(self):
        """NPU autotune pruning caps 2D M*N tile area to fit Ascend UB."""
        try:
            import triton
        except ImportError:
            self.skipTest("triton is not installed")

        import sglang.kernels.ops.mamba.triton_ops.autotune as mamba_autotune

        configs = [
            triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}),
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32}
            ),
        ]
        pruner = mamba_autotune.prune_oversized_tiles(
            {
                "BLOCK_SIZE_M": ("hdim",),
                "BLOCK_SIZE_N": ("dstate",),
                "BLOCK_SIZE_K": ("chunk_size",),
            }
        )
        named = {"hdim": 80, "dstate": 128, "chunk_size": 128}
        with patch.object(mamba_autotune, "_is_npu", True):
            kept_npu = pruner(configs, named)
        self.assertEqual(len(kept_npu), 1)
        self.assertEqual(kept_npu[0].kwargs["BLOCK_SIZE_M"], 64)

        with patch.object(mamba_autotune, "_is_npu", False):
            kept_gpu = pruner(configs, named)
        self.assertEqual(len(kept_gpu), 2)

    def test_native_causal_conv_only_routing_and_guards(self):
        """Backends with _native_causal_conv_only force native conv and reject unsupported modes."""
        module = "sglang.srt.layers.attention.hybrid_linear_attn_backend"

        class NativeOnlyMamba2(Mamba2AttnBackend):
            _native_causal_conv_only = True

        backend = object.__new__(NativeOnlyMamba2)
        captured = {}

        class FakeMixer:
            def forward(self, **kwargs):
                captured.update(kwargs)
                return kwargs["hidden_states"], None, None

        backend.state_layer_cache = lambda layer_id: "cache"
        mem = SimpleNamespace(enable_page_major_kv_layout=False)
        batch = SimpleNamespace(mamba_track_mask=None)
        backend.forward_metadata = Mamba2Metadata(
            query_start_loc=torch.tensor([0, 1]),
            mamba_cache_indices=torch.tensor([0]),
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=1,
            is_target_verify=False,
        )
        with patch(f"{module}.get_memory", return_value=mem):
            backend.forward(
                mixer=FakeMixer(),
                hidden_states=torch.zeros(1, 4),
                output=None,
                layer_id=0,
                forward_batch=batch,
                use_triton_causal_conv=True,
            )
        self.assertFalse(captured["use_triton_causal_conv"])

        backend.forward_metadata.is_target_verify = True
        with patch(f"{module}.get_memory", return_value=mem):
            with self.assertRaises(NotImplementedError):
                backend.forward(
                    mixer=FakeMixer(),
                    hidden_states=torch.zeros(1, 4),
                    output=None,
                    layer_id=0,
                    forward_batch=batch,
                    use_triton_causal_conv=True,
                )

        backend.forward_metadata.is_target_verify = False
        mem.enable_page_major_kv_layout = True
        with patch(f"{module}.get_memory", return_value=mem):
            with self.assertRaises(NotImplementedError):
                backend.forward(
                    mixer=FakeMixer(),
                    hidden_states=torch.zeros(1, 4),
                    output=None,
                    layer_id=0,
                    forward_batch=batch,
                    use_triton_causal_conv=True,
                )


class NoHostRead(torch.Tensor):
    def cpu(self, *args, **kwargs):
        raise AssertionError("CPU tracking must not copy device metadata to the host")


def make_batch(lengths, prefix, track_lens, mask, mirrored):
    def tensor(values):
        return torch.tensor(values).as_subclass(
            NoHostRead if mirrored else torch.Tensor
        )

    return SimpleNamespace(
        batch_size=len(lengths),
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens=tensor(lengths),
        extend_prefix_lens=tensor(prefix),
        mamba_track_seqlens=tensor(track_lens),
        mamba_track_mask=tensor(mask),
        mamba_track_indices=tensor([37 + i * 17 for i in range(len(lengths))]),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=prefix,
        mamba_track_seqlens_cpu=track_lens if mirrored else None,
        mamba_prefill_track_mask_cpu=mask if mirrored else None,
    )


def make_forward_batch(lengths, starts, cpu_lengths, mode=ForwardMode.EXTEND):
    return ForwardBatch(
        forward_mode=mode,
        batch_size=len(lengths),
        input_ids=torch.zeros(sum(lengths), dtype=torch.int64),
        req_pool_indices=torch.arange(len(lengths)),
        seq_lens=torch.tensor(lengths),
        seq_lens_sum=sum(lengths),
        out_cache_loc=torch.zeros(sum(lengths), dtype=torch.int64),
        extend_start_loc=torch.tensor(starts, dtype=torch.int32),
        extend_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        extend_seq_lens_cpu=cpu_lengths,
    )


def make_metadata_backend():
    backend = object.__new__(MambaAttnBackendBase)
    backend.device = "cpu"
    backend.topk = 1
    backend.req_to_token_pool = SimpleNamespace(get_mamba_indices=lambda rows: rows)
    backend.state_pool = None
    backend._state_ids = IdSpace(key=("mamba", None))
    return backend


def make_relabeled_decode_batch(seq_lens, num_tokens, track_mask=None):
    """A decoding DP rank after MAX_LEN padding: EXTEND, one token per decode row.

    ``num_tokens`` pads the token-indexed inputs to the cross-rank max, as
    ``_pad_inputs_to_size`` does; the per-row extend lists stay at one token.
    """
    bs = len(seq_lens)
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=bs,
        input_ids=torch.zeros(num_tokens, dtype=torch.int64),
        req_pool_indices=torch.arange(bs),
        seq_lens=torch.tensor(seq_lens),
        seq_lens_sum=sum(seq_lens),
        out_cache_loc=torch.zeros(num_tokens, dtype=torch.int64),
        extend_num_tokens=bs,
        extend_start_loc=torch.arange(bs, dtype=torch.int32),
        extend_seq_lens=torch.ones(bs, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(seq_lens) - 1,
        extend_seq_lens_cpu=[1] * bs,
        extend_prefix_lens_cpu=[n - 1 for n in seq_lens],
        # Decode sets the mask on track boundaries but never mamba_track_seqlens.
        mamba_track_mask=None if track_mask is None else torch.tensor(track_mask),
        mamba_track_indices=None if track_mask is None else torch.arange(bs) + 10,
    )
    batch._original_forward_mode = ForwardMode.DECODE
    return batch


class TestMambaPrefillTrackMetadata(unittest.TestCase):
    def test_torch_short_conv_graph_padding_uses_private_sink(self):
        from sglang.srt.layers.attention.linear.short_conv_backend import (
            ShortConvAttnBackend,
        )

        backend = object.__new__(ShortConvAttnBackend)
        backend._torch_indexing = True
        backend._cache_indices_buf = torch.empty(4, dtype=torch.long)
        indices = torch.tensor([3, 2, 1, -1], dtype=torch.int32)
        backend.forward_metadata = SimpleNamespace(mamba_cache_indices=indices)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with patch.object(MambaAttnBackendBase, "init_forward_metadata_out_graph"):
            backend.init_forward_metadata_out_graph(batch)
            self.assertEqual(backend._cache_indices.tolist(), [3, 2, 1, 0])
            self.assertEqual(indices.tolist(), [3, 2, 1, -1])
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            backend.init_forward_metadata_out_graph(batch)
            self.assertEqual(backend._cache_indices.tolist(), [3, 2, 1, -1])

    def test_short_conv_cpu_capture_without_cuda_tracking_buffer(self):
        """CPU capture must initialize conv metadata without CUDA-only tracking."""
        from sglang.srt.layers.attention.linear.short_conv_backend import (
            ShortConvAttnBackend,
        )

        backend = object.__new__(ShortConvAttnBackend)
        backend.device = "cpu"
        backend.pad_slot_id = -1
        backend.topk = 1
        backend.state_indices_list = []
        backend.query_start_loc_list = []
        backend.mamba_track_indices_buf = None
        backend.replayssm_write_pos_list = None
        backend.replayssm_force_flush_list = None
        backend._cache_indices_buf = None
        backend.state_pool = None
        backend._state_ids = SimpleNamespace(ids=lambda ids: ids)
        mapping = torch.tensor([0, 7, 3], dtype=torch.int32)
        backend.req_to_token_pool = SimpleNamespace(
            get_mamba_indices=lambda rows: mapping[rows]
        )
        backend.init_cpu_graph_state(2, 2)
        backend.init_forward_metadata_capture_cpu_graph(
            bs=2,
            num_tokens=2,
            req_pool_indices=torch.tensor([1, 2]),
            seq_lens=torch.tensor([8, 9]),
            out_cache_loc=torch.tensor([4, 5]),
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
        )
        torch.testing.assert_close(
            backend._cache_indices, torch.tensor([7, 3], dtype=torch.int64)
        )
        torch.testing.assert_close(
            backend.forward_metadata.query_start_loc,
            torch.tensor([0, 1, 2], dtype=torch.int32),
        )
        self.assertIsNone(backend.state_tracking_indices)

    def test_cpu_plan_matches_existing_tensor_planner(self):
        rng = random.Random(2026)
        for backend_type in (MambaAttnBackendBase, Mamba2AttnBackend):
            for chunk in (16, 64, 128):
                backend = object.__new__(backend_type)
                backend.device = "cpu"
                backend._mamba_chunk_size = chunk
                cases = [
                    (
                        [chunk + 6, 2 * chunk + 1, chunk],
                        [0, 2 * chunk, 0],
                        [chunk + 1, 3 * chunk + 1, chunk],
                        [True, True, True],
                    ),
                    (
                        [2 * chunk + 1, 1, 1],
                        [chunk, 0, 0],
                        [2 * chunk + 1, 0, 0],
                        [True, False, False],
                    ),
                    ([1, chunk], [0, 0], [0, 0], [False, False]),
                ]
                for _ in range(10):
                    lengths = [rng.randrange(1, chunk * 6) for _ in range(5)]
                    prefix = [rng.randrange(4) * chunk for _ in lengths]
                    cases.append(
                        (
                            lengths,
                            prefix,
                            [
                                p + rng.randrange(1, n + 1)
                                for p, n in zip(prefix, lengths)
                            ],
                            [bool(rng.randrange(2)) for _ in lengths],
                        )
                    )
                for lengths, prefix, track, mask in cases:
                    slots = torch.tensor([111 - i * 5 for i in range(len(lengths))])
                    with self.subTest(
                        backend=backend_type.__name__, chunk=chunk, mask=mask
                    ):
                        expected = backend._init_track_ssm_indices(
                            slots, make_batch(lengths, prefix, track, mask, False)
                        )
                        actual = backend._init_track_ssm_indices(
                            slots.as_subclass(NoHostRead),
                            make_batch(lengths, prefix, track, mask, True),
                        )
                        for result, reference in zip(actual, expected):
                            if reference is None:
                                self.assertIsNone(result)
                            else:
                                torch.testing.assert_close(result, reference)

    def test_verify_decode_and_idle_ignore_stale_cpu_token_lengths(self):
        backend = make_metadata_backend()
        for mode, lengths, expected_starts in (
            (ForwardMode.TARGET_VERIFY, [3, 3], [0, 3, 6]),
            (ForwardMode.DECODE, [1, 1], [0, 1, 2]),
            (ForwardMode.IDLE, [], [0]),
        ):
            with self.subTest(mode=mode):
                batch = make_forward_batch(
                    lengths, [0, 3][: len(lengths)], [100, 200], mode
                )
                if mode == ForwardMode.TARGET_VERIFY:
                    batch.spec_info = SimpleNamespace(draft_token_num=3)
                with patch.object(
                    torch.Tensor,
                    "__int__",
                    side_effect=AssertionError("This mode must not read token scalars"),
                ):
                    metadata = backend._forward_metadata(batch)
                self.assertIsNone(metadata.logical_num_tokens)
                torch.testing.assert_close(
                    metadata.query_start_loc,
                    torch.tensor(expected_starts, dtype=torch.int32),
                )

    def test_forward_snapshot_and_padding_do_not_mutate_scheduler_lists(self):
        override = get_context().override_server_args(device="cpu")
        override.install()
        self.addCleanup(override.restore)
        batch = ScheduleBatch(
            reqs=[
                SimpleNamespace(
                    rid="one",
                    lora_id=None,
                    token_type_ids=None,
                    bidir_prefix_len=-1,
                    kv=SimpleNamespace(kv_committed_len=64),
                    extend_is_final=True,
                    eviction_request=None,
                )
            ],
            device="cpu",
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.tensor([3]),
            req_pool_indices=torch.tensor([2]),
            seq_lens=torch.tensor([65]),
            seq_lens_cpu=torch.tensor([65]),
            seq_lens_sum=65,
            out_cache_loc=torch.tensor([1]),
            extend_lens=[1],
            prefix_lens=[64],
            extend_num_tokens=1,
            state_track_metadata=StateTrackMetadata(
                indices=torch.tensor([11]),
                mask=torch.tensor([True]),
                seqlens=torch.tensor([65]),
                mask_cpu=[True],
                seqlens_cpu=[65],
            ),
        )
        runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=SimpleNamespace(
                requires_mm_token_modalities=False, model_is_mrope=False
            ),
            # A pass-through runner: its plan hands the batch its ids untouched.
            runner_ids=SimpleNamespace(
                own_plan=lambda batch: SimpleNamespace(
                    bind=lambda batch, reader, cols=None: None
                )
            ),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=SimpleNamespace(
                get_cpu_graph_seq_len_fill_value=lambda: 1,
                get_cuda_graph_seq_len_fill_value=lambda: 1,
            ),
        )
        forward = ForwardBatch.init_new(
            batch,
            runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        for target, source in (
            ("mamba_prefill_track_mask_cpu", "mamba_prefill_track_mask_cpu"),
            ("mamba_track_seqlens_cpu", "mamba_track_seqlens_cpu"),
            ("extend_seq_lens_cpu", "extend_lens"),
            ("extend_prefix_lens_cpu", "prefix_lens"),
        ):
            self.assertEqual(getattr(forward, target), getattr(batch, source))
            self.assertIsNot(getattr(forward, target), getattr(batch, source))
        forward._pad_inputs_to_size(runner, num_tokens=3, bs=3)
        self.assertEqual(batch.mamba_prefill_track_mask_cpu, [True])
        self.assertEqual(batch.mamba_track_seqlens_cpu, [65])
        self.assertEqual(batch.extend_lens, [1])
        self.assertEqual(batch.prefix_lens, [64])
        for host, device, expected in (
            ("mamba_prefill_track_mask_cpu", "mamba_track_mask", [True, False, False]),
            ("mamba_track_seqlens_cpu", "mamba_track_seqlens", [65, 0, 0]),
            ("extend_seq_lens_cpu", "extend_seq_lens", [1, 0, 0]),
            ("extend_prefix_lens_cpu", "extend_prefix_lens", [64, 0, 0]),
        ):
            self.assertEqual(getattr(forward, host), expected)
            self.assertEqual(getattr(forward, device).tolist(), expected)

    def test_bidir_normalize_skips_none_and_forward_batch_collects_bidir_blocks(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        inp = GenerateReqInput(text=["a"] * 4)
        inp._normalize_bidir_prefix_len(4)
        self.assertIsNone(inp.bidir_prefix_len)
        inp_val = GenerateReqInput(text=["a"] * 2, bidir_prefix_len=3)
        inp_val._normalize_bidir_prefix_len(2)
        self.assertEqual(inp_val.bidir_prefix_len, [3, 3])

        override = get_context().override_server_args(device="cpu")
        override.install()
        self.addCleanup(override.restore)
        reqs = [
            SimpleNamespace(
                rid="c",
                lora_id=None,
                token_type_ids=None,
                bidir_prefix_len=-1,
                origin_input_ids=[1, 2, 3],
                kv=SimpleNamespace(kv_committed_len=3),
                extend_is_final=True,
                eviction_request=None,
            ),
            SimpleNamespace(
                rid="b",
                lora_id="l1",
                token_type_ids=None,
                bidir_prefix_len=2,
                origin_input_ids=[4, 5, 6, 7],
                kv=SimpleNamespace(kv_committed_len=4),
                extend_is_final=True,
                eviction_request=None,
            ),
        ]
        runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=SimpleNamespace(
                requires_mm_token_modalities=False, model_is_mrope=False
            ),
            runner_ids=SimpleNamespace(
                own_plan=lambda _b: SimpleNamespace(bind=lambda _b, _r, cols=None: None)
            ),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=SimpleNamespace(
                get_cpu_graph_seq_len_fill_value=lambda: 1,
                get_cuda_graph_seq_len_fill_value=lambda: 1,
            ),
        )
        ext_batch = ScheduleBatch(
            reqs=reqs,
            has_bidir_reqs=True,
            device="cpu",
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7]),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([3, 4]),
            seq_lens_cpu=torch.tensor([3, 4]),
            seq_lens_sum=7,
            out_cache_loc=torch.arange(7),
            extend_lens=[3, 4],
            prefix_lens=[0, 0],
            extend_num_tokens=7,
        )
        fwd_ext = ForwardBatch.init_new(
            batch=ext_batch,
            model_runner=runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        self.assertEqual(fwd_ext.lora_ids, [None, "l1"])
        self.assertEqual(fwd_ext.rids, ["c", "b"])
        self.assertEqual(fwd_ext.bidir_blocks, [(-1, -1), (2, 4)])

        ver_batch = ScheduleBatch(
            reqs=reqs,
            has_bidir_reqs=True,
            device="cpu",
            forward_mode=ForwardMode.TARGET_VERIFY,
            input_ids=torch.tensor([1, 2]),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 5]),
            seq_lens_cpu=torch.tensor([4, 5]),
            seq_lens_sum=9,
            out_cache_loc=torch.arange(2),
            spec_info=SimpleNamespace(
                draft_token_num=1, positions=torch.tensor([3, 4])
            ),
        )
        fwd_ver = ForwardBatch.init_new(
            batch=ver_batch,
            model_runner=runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        self.assertIsNone(fwd_ver.bidir_blocks)


class TestDpDecodeRelabel(unittest.TestCase):
    """Decode rows relabeled as 1-token extends for DP MAX_LEN padding must keep
    decode semantics on the mamba side."""

    def test_two_batch_overlap_rejects_relabeled_batches(self):
        with self.assertRaisesRegex(AssertionError, "Two-batch overlap"):
            TboForwardBatchPreparer.filter_batch(
                make_relabeled_decode_batch([8, 8], num_tokens=4),
                start_token_index=0,
                end_token_index=1,
                start_seq_index=0,
                end_seq_index=1,
                out_num_token_non_padded=torch.zeros(1, dtype=torch.int32),
            )

    def test_prepare_mixed_keeps_real_extends_as_prefills(self):
        batch = make_forward_batch([4, 3], [0, 4], [4, 3])
        batch.extend_num_tokens = 7
        batch.extend_prefix_lens = torch.zeros(2, dtype=torch.int64)
        metadata = Mamba2Metadata.prepare_mixed(
            ForwardMetadata(
                query_start_loc=torch.tensor([0, 4, 7], dtype=torch.int32),
                mamba_cache_indices=torch.arange(2, dtype=torch.int32),
            ),
            64,
            batch,
        )
        self.assertEqual(metadata.num_prefills, 2)
        self.assertEqual(metadata.num_decodes, 0)
        self.assertIsNotNone(metadata.mixed_metadata)


def track_mapping(batch):
    return batch.req_to_token_pool.req_index_to_mamba_ping_pong_track_buffer_mapping


def make_verify_batch():
    mapping = torch.tensor([[10, 11], [20, 21], [30, 31]])
    return ScheduleBatch(
        reqs=[
            SimpleNamespace(kv=ReqKvInfo(mamba_next_track_idx=p)) for p in (0, None, 1)
        ],
        has_bidir_reqs=False,
        tree_cache=SimpleNamespace(page_size=1),
        req_pool_indices=torch.tensor([2, 0, 1]),
        req_to_token_pool=SimpleNamespace(
            req_index_to_mamba_ping_pong_track_buffer_mapping=mapping
        ),
        decode_tracking=None,
        token_to_kv_pool_allocator=SimpleNamespace(
            state=SimpleNamespace(tracks_decode_state=True)
        ),
    )


class TestRequestTrackSlots(unittest.TestCase):
    def test_explicit_plan_with_bidirectional_and_released_rows(self):
        batch = make_verify_batch()
        slots = resolve_request_track_slots(
            batch.req_to_token_pool,
            batch.req_pool_indices,
            batch.reqs,
            track_positions=[-1, None, 1],
        )
        self.assertEqual(slots.positions, [-1, 0, 1])
        self.assertEqual(slots.indices.tolist(), [0, 0, 21])


class TestVerifyTrackIndexReuse(unittest.TestCase):
    """Verify track indices reused from the last round must equal freshly built ones
    after any change to what they are built from."""

    def setUp(self):
        self.builds = 0
        build, tensor = spec_utils.resolve_verify_track_indices, torch.tensor

        def build_unpinned(batch, track_positions=None):
            self.builds += 1
            # no pinned host memory on CPU-only machines
            with patch.object(
                torch, "tensor", lambda *a, pin_memory=False, **k: tensor(*a, **k)
            ):
                return build(batch, track_positions)

        patcher = patch.object(
            spec_utils, "resolve_verify_track_indices", build_unpinned
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _prepare(self, batch, reuse, lazy=False, *, plan=None):
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer_lazy"
                if lazy
                else "extra_buffer",
                _mamba_cache_chunk_size=4,
                mamba_track_interval=8,
            ),
            patch.object(spec_utils, "_VERIFY_TRACK_INDICES", reuse),
        ):
            if plan is None:
                batch.decode_tracking = prepare_verify_tracking(batch, max_span=4)
            else:
                batch.decode_tracking = plan
            spec_utils.prepare_mamba_track_for_verify(batch)
        return batch.mamba_track_indices.tolist(), list(batch.decode_tracking.positions)

    def test_reuse_matches_a_fresh_build(self):
        changes = {
            "nothing": lambda b: None,
            "slots replaced": lambda b: setattr(
                b, "req_pool_indices", torch.tensor([0, 2, 1])
            ),
            "slots written": lambda b: b.req_pool_indices.copy_(
                torch.tensor([1, 2, 0])
            ),
            "mapping replaced": lambda b: setattr(
                b.req_to_token_pool,
                "req_index_to_mamba_ping_pong_track_buffer_mapping",
                torch.tensor([[40, 41], [50, 51], [60, 61]]),
            ),
            "mapping written": lambda b: track_mapping(b)[0, 1].fill_(19),
            "position moved": lambda b: setattr(
                b.reqs[2].kv, "mamba_next_track_idx", 0
            ),
            "request freed": lambda b: setattr(
                b.reqs[0].kv, "mamba_next_track_idx", None
            ),
            "indices written": lambda b: b.mamba_track_indices.fill_(0),
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                batch, reuse = make_verify_batch(), spec_utils.VerifyTrackIndices()
                self._prepare(batch, reuse)
                last_indices, builds = batch.mamba_track_indices, self.builds
                change(batch)
                got = self._prepare(batch, reuse)
                # reused, the very same tensor, exactly when nothing changed
                self.assertEqual(self.builds == builds, name == "nothing")
                self.assertEqual(
                    batch.mamba_track_indices is last_indices, name == "nothing"
                )
                self.assertEqual(got, self._prepare(batch, None))

    def test_inference_tensors_are_rebuilt_every_round(self):
        # SGLANG_ENABLE_TORCH_INFERENCE_MODE: inference tensors keep no version
        with torch.inference_mode():
            batch, reuse = make_verify_batch(), spec_utils.VerifyTrackIndices()
            want = self._prepare(batch, None)
            for _ in range(2):
                builds = self.builds
                self.assertEqual(self._prepare(batch, reuse), want)
                self.assertEqual(self.builds, builds + 1)

    def test_idle_verify_padding_has_no_checkpoint_destinations(self):
        # A compact DP verify can participate with device rows but no requests.
        for strategy in ("extra_buffer", "extra_buffer_lazy"):
            for rows in (1, 2):
                with (
                    self.subTest(strategy=strategy, rows=rows),
                    get_context().override_server_args(
                        mamba_radix_cache_strategy=strategy,
                        disable_overlap_schedule=False,
                    ),
                ):
                    batch = make_verify_batch()
                    batch.reqs = []
                    batch.req_pool_indices = torch.zeros(rows, dtype=torch.int64)
                    batch.state_track_metadata = StateTrackMetadata(
                        indices=torch.tensor([11]),
                        mask=torch.tensor([True]),
                        seqlens=torch.tensor([64]),
                        mask_cpu=[True],
                        seqlens_cpu=[64],
                    )
                    spec_utils.prepare_mamba_track_for_verify(batch)
                    self.assertIsNone(batch.mamba_track_indices)
                    self.assertIsNone(batch.mamba_track_mask)
                    self.assertIsNone(batch.mamba_track_seqlens)
                    self.assertIsNone(batch.mamba_prefill_track_mask_cpu)
                    self.assertIsNone(batch.mamba_track_seqlens_cpu)

    def test_verify_uses_the_launched_positions_while_still_owned(self):
        for reuse in (None, spec_utils.VerifyTrackIndices()):
            batch = make_verify_batch()
            self._prepare(batch, reuse)
            plan = batch.decode_tracking
            batch.reqs[0].kv.mamba_next_track_idx = 1
            self.assertEqual(self._prepare(batch, reuse, plan=plan)[0], [30, 0, 21])
            batch.reqs[0].kv.mamba_next_track_idx = None
            self.assertEqual(self._prepare(batch, reuse, plan=plan)[0], [0, 0, 21])
            self.assertIs(batch.decode_tracking, plan)

    def test_lazy_plan_is_never_reused_over(self):
        batch, reuse = make_verify_batch(), spec_utils.VerifyTrackIndices()
        self._prepare(batch, reuse)
        # The scheduler installs this launch's plan before verify.
        plan = DecodeTracking((1, 0, 0))
        self.assertEqual(
            self._prepare(batch, reuse, lazy=True, plan=plan), ([31, 0, 20], [1, 0, 0])
        )


if __name__ == "__main__":
    unittest.main()
