import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
    _validate_gdn_linear_attn_backends,
    validate_gdn_mis_backend,
)
from sglang.srt.layers.attention.linear.kernels import gdn_flydsl
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
    maybe_build_flashinfer_checkpoint_plan,
)
from sglang.srt.layers.attention.linear.kernels.gdn_flydsl import (
    FlyDSLFusedGDNKernel,
    FlyDSLGDNKernel,
    create_flydsl_gdn_kernel,
)
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.selection import (
    GdnPrefillGraphCapture,
    LinearAttnFamily,
    LinearAttnLaunch,
    LinearAttnModelFacts,
    LinearAttnPlatformFacts,
    select_linear_attn_backends,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _publish(testcase, **fields):
    """Install a published config for one case and restore on its cleanup --
    a failed case must not leave a partial publish for a later file in a
    monolithic local run."""
    from sglang.srt.runtime_context import get_context, get_server_args

    override = get_context().override_server_args(**fields)
    override.install()
    testcase.addCleanup(override.restore)
    return get_server_args()


def make_runner(
    testcase,
    *,
    state_dtype=torch.bfloat16,
    key_dim=128,
    value_dim=128,
    **arg_overrides,
):
    # The policy reads the published bags, so the fixture publishes the
    # configuration under test.
    fields = dict(
        linear_attn_backend="triton",
        linear_attn_prefill_backend=None,
        uses_mamba_radix_cache=False,
        enable_page_major_kv_layout=False,
        mamba_radix_cache_strategy="no_buffer",
        enable_dynamic_chunking=False,
        chunked_prefill_size=8192,
        enable_mis=False,
    )
    fields.update(arg_overrides)
    args = _publish(testcase, **fields)

    return SimpleNamespace(
        server_args=args,
        facts=LinearAttnModelFacts(
            family=LinearAttnFamily.GDN,
            linear_key_head_dim=key_dim,
            linear_value_head_dim=value_dim,
            state_dtype=state_dtype,
        ),
    )


def configured_backends():
    """The published flags' kernels, without a model's auto-default."""
    return select_linear_attn_backends(
        launch=LinearAttnLaunch.from_published(),
        model=LinearAttnModelFacts(family=LinearAttnFamily.OTHER),
        platform=LinearAttnPlatformFacts.probe(),
    )


class TestFlashInferGDNPrefillBackendPolicy(CustomTestCase):
    def test_prefill_conv_table_covers_only_nonempty_chunks(self):
        backend = object.__new__(GDNAttnBackend)
        backend.device = "cpu"
        backend.mis_metadata = None
        # Nine blocks for the long request, one for each short one.
        long_len = 8 * gdn_backend.CAUSAL_CONV1D_FWD_BLOCK_M + 1
        seq_lens = [long_len, 1, 0, 1, 1, 1, 1, 1]
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0] + seq_lens).cumsum(0),
            mamba_cache_indices=torch.arange(8),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.MIXED,
            tbo_parent_token_range=None,
            extend_seq_lens_cpu=seq_lens,
        )
        with (
            patch.object(gdn_backend, "is_cuda", return_value=True),
            patch.object(gdn_backend, "is_pin_memory_available", return_value=False),
        ):
            backend._init_prefill_conv_block_table(batch)
        torch.testing.assert_close(
            backend.forward_metadata.conv_block_table,
            torch.tensor(
                [[0, i] for i in range(9)] + [[i, 0] for i in (1, 3, 4, 5, 6, 7)],
                dtype=torch.int32,
            ),
        )

    def test_prefill_conv_table_falls_back_and_clears_previous_batch(self):
        cases = (
            ("uniform", {"extend_seq_lens_cpu": [7, 8]}, {}),
            ("mildly_ragged", {}, {}),
            ("no_cpu_lengths", {"extend_seq_lens_cpu": None}, {}),
            ("different_batch", {"extend_seq_lens_cpu": [17, 1, 1]}, {}),
            ("tbo", {"tbo_parent_token_range": (0, 18)}, {}),
            ("decode", {"forward_mode": ForwardMode.DECODE}, {}),
            ("verify", {"forward_mode": ForwardMode.TARGET_VERIFY}, {}),
            ("multi_item_scoring", {}, {"mis_metadata": sentinel.metadata}),
            ("non_cuda", {}, {"cuda": False}),
        )
        for name, batch_fields, options in cases:
            with self.subTest(name=name):
                backend = object.__new__(GDNAttnBackend)
                backend.device = "cpu"
                backend.mis_metadata = options.get("mis_metadata")
                backend.forward_metadata = ForwardMetadata(
                    query_start_loc=torch.tensor([0, 17, 18]),
                    mamba_cache_indices=torch.arange(2),
                    conv_block_table=sentinel.previous_batch,
                )
                fields = dict(
                    forward_mode=ForwardMode.EXTEND,
                    tbo_parent_token_range=None,
                    extend_seq_lens_cpu=[17, 1],
                )
                fields.update(batch_fields)
                with patch.object(
                    gdn_backend, "is_cuda", return_value=options.get("cuda", True)
                ):
                    backend._init_prefill_conv_block_table(SimpleNamespace(**fields))
                self.assertIsNone(backend.forward_metadata.conv_block_table)

    @staticmethod
    def make_target_verify_routing_backend():
        backend = object.__new__(GDNAttnBackend)
        nominal_capability = MagicMock(return_value=False)
        backend.kernel_dispatcher = SimpleNamespace(
            verify_kernel_is_flashinfer=True,
            target_verify_supports_strided_qkv=nominal_capability,
        )
        return backend, nominal_capability

    def test_mis_requires_triton_prefill_backend(self):
        runner = make_runner(self, enable_mis=True)
        with self.assertRaisesRegex(ValueError, "Triton linear-attention prefill"):
            validate_gdn_mis_backend(LinearAttnKernelBackend.FLASHINFER)

    def test_mis_rejects_page_major_layout(self):
        make_runner(self, enable_mis=True, enable_page_major_kv_layout=True)
        with self.assertRaisesRegex(ValueError, "page-major"):
            validate_gdn_mis_backend(LinearAttnKernelBackend.TRITON)

    def test_non_gdn_linear_backend_rejects_mis(self):
        with self.assertRaisesRegex(ValueError, "does not support multi-item scoring"):
            MambaAttnBackendBase.validate_mis_support(SimpleNamespace(enable_mis=True))

        GDNAttnBackend.validate_mis_support(SimpleNamespace(enable_mis=True))

    def apply_policy(
        self,
        runner,
        *,
        cuda=True,
        capability=(10, 0),
        cuda_version="13.0",
        flashinfer_available=True,
    ):
        backends = select_linear_attn_backends(
            launch=LinearAttnLaunch.from_published(),
            model=runner.facts,
            platform=LinearAttnPlatformFacts(
                is_cuda=cuda,
                is_npu=False,
                device_capability=capability if cuda else None,
                cuda_version=cuda_version,
                flashinfer_gdn_prefill_available=lambda: flashinfer_available,
            ),
        )
        return "flashinfer" if backends.prefill.is_flashinfer() else None

    def test_declines_when_deterministic_inference_is_enabled(self):
        """Batch-sensitive GDN prefill must not bypass deterministic inference."""
        runner = make_runner(
            self,
            state_dtype=torch.float32,
            enable_deterministic_inference=True,
        )

        self.assertIsNone(
            self.apply_policy(
                runner,
                capability=(9, 0),
                cuda_version="12.9",
            )
        )

    def test_rejects_explicit_flashinfer_prefill_in_deterministic_mode(self):
        """Explicit backend precedence must not bypass deterministic GDN startup."""
        cases = (
            {"linear_attn_prefill_backend": "flashinfer"},
            {"linear_attn_backend": "flashinfer"},
        )
        for fields in cases:
            with self.subTest(fields=fields):
                make_runner(
                    self,
                    enable_deterministic_inference=True,
                    **fields,
                )
                backends = configured_backends()

                with self.assertRaisesRegex(
                    ValueError,
                    "FlashInfer GDN prefill is not supported with "
                    "--enable-deterministic-inference",
                ):
                    _validate_gdn_linear_attn_backends(backends)

    def test_rejects_explicit_flydsl_prefill_in_deterministic_mode(self):
        make_runner(
            self,
            enable_deterministic_inference=True,
            linear_attn_prefill_backend="flydsl",
        )
        backends = configured_backends()

        with self.assertRaisesRegex(
            ValueError,
            "FlyDSL GDN prefill is not supported with --enable-deterministic-inference",
        ):
            _validate_gdn_linear_attn_backends(backends)

    def test_selects_flashinfer_for_a_page_major_pool(self):
        """The unified pool runs page-major. FlashInfer prefill gathers and
        scatters each request's state by pool index, whatever the pool's slot
        pitch, so it qualifies there exactly as on the contiguous pool."""
        cases = (
            ("sm100", {}, {}),
            (
                "sm90",
                {"state_dtype": torch.float32},
                {"capability": (9, 0), "cuda_version": "12.9"},
            ),
        )
        for name, runner_args, hardware in cases:
            with self.subTest(name=name):
                runner = make_runner(
                    self, enable_page_major_kv_layout=True, **runner_args
                )
                self.assertEqual(self.apply_policy(runner, **hardware), "flashinfer")

    def graph_capture_runner(
        self,
        *,
        buckets=(16, 32, 64, 8192),
        max_context_size=None,
        context_len=262144,
        mamba_chunk_size=64,
        prefill_backend="breakable",
        **arg_overrides,
    ):
        """An SM90 GDN launch set up to capture the extend: the fp32-state
        domain the FlashInfer default applies to, a ``prefill_backend`` prefill
        CUDA graph with ``buckets`` (no CUDA graph configuration at all when
        ``prefill_backend`` is None), and a model of ``context_len`` tokens."""
        from sglang.srt.model_executor.cuda_graph_config import (
            CudaGraphConfig,
            PhaseConfig,
        )

        graph_config = (
            None
            if prefill_backend is None
            else CudaGraphConfig(
                prefill=PhaseConfig(
                    backend=prefill_backend,
                    bs=list(buckets),
                    max_context_size=max_context_size,
                )
            )
        )
        runner = make_runner(
            self,
            state_dtype=torch.float32,
            cuda_graph_config=graph_config,
            **arg_overrides,
        )
        runner.facts = msgspec.structs.replace(
            runner.facts, mamba_chunk_size=mamba_chunk_size, context_len=context_len
        )
        return runner

    def apply_sm90_policy(self, runner, **hardware):
        """The SM90 prefill default for the published launch."""
        # The CPU-engine image imports gdn_backend without FLA_CHUNK_SIZE.
        with patch.object(gdn_backend, "FLA_CHUNK_SIZE", 64, create=True):
            return self.apply_policy(
                runner, capability=(9, 0), cuda_version="12.9", **hardware
            )

    def test_sm90_prefers_triton_when_the_capture_is_eligible(self):
        """A breakable prefill CUDA graph captures Triton's GDN extend and runs
        FlashInfer's in its breaks, so a launch that captures the extend keeps
        Triton instead of taking the FlashInfer default."""
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            runner = self.graph_capture_runner()
            self.assertEqual(
                LinearAttnLaunch.from_published().gdn_prefill_graph_capture,
                GdnPrefillGraphCapture(
                    buckets=(16, 32, 64, 8192), max_context_size=None, max_seqs=128
                ),
            )
            self.assertIsNone(self.apply_sm90_policy(runner))

    def test_sm90_keeps_flashinfer_when_the_extend_is_not_captured(self):
        """Each launch fact that makes the GDN layers break out of the prefill
        CUDA graph, or leaves no graph to capture, keeps FlashInfer: its extend
        is the faster one when neither is captured."""
        cases = (
            ("capture_off", {}, False),
            ("multi_item_scoring", {"enable_mis": True}, True),
            ("speculative_draft", {"speculative_algorithm": "EAGLE"}, True),
            ("page_major_state", {"enable_page_major_kv_layout": True}, True),
            ("no_prefill_graph", {"prefill_backend": "disabled"}, True),
            ("full_prefill_graph", {"prefill_backend": "full"}, True),
            ("no_capture_bucket", {"buckets": ()}, True),
            (
                "lora_without_prefill_graph",
                {"enable_lora": True, "lora_backend": "torch_native"},
                True,
            ),
            (
                "pipeline_with_prefill_cp",
                {"enable_prefill_cp": True, "pp_size": 2},
                True,
            ),
        )
        for name, runner_args, capture_on in cases:
            with (
                self.subTest(name=name),
                envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(capture_on),
            ):
                runner = self.graph_capture_runner(**runner_args)
                self.assertIsNone(
                    LinearAttnLaunch.from_published().gdn_prefill_graph_capture
                )
                self.assertEqual(self.apply_sm90_policy(runner), "flashinfer")

    def test_sm90_keeps_flashinfer_without_a_published_graph_config(self):
        """A config published without CUDA graph resolution carries None where
        the resolved one has the graph settings. With the capture flag on, the
        SM90 default must still resolve, to FlashInfer."""
        from sglang.srt.runtime_context import get_exec

        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            runner = self.graph_capture_runner(prefill_backend=None)
            self.assertIsNone(get_exec().graph.cuda_graph_config)
            self.assertIsNone(
                LinearAttnLaunch.from_published().gdn_prefill_graph_capture
            )
            self.assertEqual(self.apply_sm90_policy(runner), "flashinfer")

    def test_sm90_captures_under_a_lora_the_prefill_graph_supports(self):
        """The LoRA kernels capture with the prefill graph for some backends
        only; the others make capture_prefill_graph() return the eager runner.
        """
        for lora_backend, expected in (
            ("triton", None),
            ("torch_native", "flashinfer"),
        ):
            with (
                self.subTest(lora_backend=lora_backend),
                envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
            ):
                runner = self.graph_capture_runner(
                    enable_lora=True, lora_backend=lora_backend
                )
                self.assertEqual(self.apply_sm90_policy(runner), expected)

    def test_sm90_capture_needs_few_enough_requests_per_bucket(self):
        """The runner captures a bucket as ceil(bucket / context) synthetic
        requests, and drops a bucket the request pool has fewer rows than
        that. The GDN tables of a bucket hold at most
        SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS rows. The pool size is not a launch
        fact, so Triton is chosen only where every bucket needs no more
        requests than that cap."""
        launch = LinearAttnLaunch(
            backend="triton",
            decode_backend=None,
            prefill_backend=None,
            verify_backend=None,
            deterministic_inference=False,
            chunked_prefill_size=8192,
            dynamic_chunking=False,
            two_batch_overlap=False,
            full_prefill_cuda_graph=False,
        )

        def capture(buckets, max_context_size=None, max_seqs=128):
            return GdnPrefillGraphCapture(
                buckets=tuple(buckets),
                max_context_size=max_context_size,
                max_seqs=max_seqs,
            )

        def resolve(capture_plan, *, context_len=262144, mamba_chunk_size=64):
            backends = select_linear_attn_backends(
                launch=msgspec.structs.replace(
                    launch, gdn_prefill_graph_capture=capture_plan
                ),
                model=LinearAttnModelFacts(
                    family=LinearAttnFamily.GDN,
                    linear_key_head_dim=128,
                    linear_value_head_dim=128,
                    state_dtype=torch.float32,
                    mamba_chunk_size=mamba_chunk_size,
                    context_len=context_len,
                ),
                platform=LinearAttnPlatformFacts(
                    is_cuda=True,
                    is_npu=False,
                    device_capability=(9, 0),
                    cuda_version="12.9",
                    flashinfer_gdn_prefill_available=lambda: True,
                ),
            )
            return "flashinfer" if backends.prefill.is_flashinfer() else None

        cases = (
            ("no_capture_launch", None, {}, "flashinfer"),
            ("buckets_within_the_context", capture((16, 32, 64, 8192)), {}, None),
            (
                "bucket_at_the_context",
                capture((16, 32, 64, 2048)),
                {"context_len": 2048},
                None,
            ),
            (
                # 8192 / 2048 = 4 requests, below the default cap of 128
                "bucket_beyond_the_context_within_the_cap",
                capture((16, 32, 64, 8192)),
                {"context_len": 2048},
                None,
            ),
            (
                "bucket_beyond_the_capture_context_within_the_cap",
                capture((16, 32, 64, 8192), max_context_size=64),
                {},
                None,
            ),
            (
                "requests_at_the_cap",
                capture((16, 32, 64, 8192), max_seqs=4),
                {"context_len": 2048},
                None,
            ),
            (
                "requests_beyond_the_cap",
                capture((16, 32, 64, 8192), max_seqs=3),
                {"context_len": 2048},
                "flashinfer",
            ),
            (
                "other_chunk_size",
                capture((16, 32, 64)),
                {"mamba_chunk_size": 32},
                "flashinfer",
            ),
            ("bucket_moves_chunk_o_block", capture((20,)), {}, "flashinfer"),
        )
        with patch.object(gdn_backend, "FLA_CHUNK_SIZE", 64, create=True):
            for name, capture_plan, model_args, expected in cases:
                with self.subTest(name=name):
                    self.assertEqual(resolve(capture_plan, **model_args), expected)

    def test_sm90_reads_the_sequence_cap_from_the_launch(self):
        """A short context keeps Triton under the default cap and keeps
        FlashInfer under a cap below the requests its largest bucket needs."""
        with (
            envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
            envs.SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS.override(2),
        ):
            runner = self.graph_capture_runner(context_len=2048)
            self.assertEqual(
                LinearAttnLaunch.from_published().gdn_prefill_graph_capture.max_seqs,
                2,
            )
            self.assertEqual(self.apply_sm90_policy(runner), "flashinfer")
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            runner = self.graph_capture_runner(context_len=2048)
            self.assertEqual(
                LinearAttnLaunch.from_published().gdn_prefill_graph_capture.max_seqs,
                128,
            )
            self.assertIsNone(self.apply_sm90_policy(runner))

    def test_sm100_keeps_flashinfer_when_the_capture_is_eligible(self):
        """The capture was benchmarked on SM90 only."""
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            runner = self.graph_capture_runner()
            runner.facts = msgspec.structs.replace(
                runner.facts, state_dtype=torch.bfloat16
            )
            self.assertIsNotNone(
                LinearAttnLaunch.from_published().gdn_prefill_graph_capture
            )
            self.assertEqual(
                self.apply_policy(runner, capability=(10, 0), cuda_version="13.0"),
                "flashinfer",
            )

    def test_sm90_default_runs_without_the_kernel_chunk_size(self):
        """The CPU-engine image imports gdn_backend without FLA_CHUNK_SIZE."""
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            runner = self.graph_capture_runner()
            saved = vars(gdn_backend).get("FLA_CHUNK_SIZE", sentinel.absent)
            vars(gdn_backend).pop("FLA_CHUNK_SIZE", None)
            try:
                self.assertEqual(
                    self.apply_policy(runner, capability=(9, 0), cuda_version="12.9"),
                    "flashinfer",
                )
            finally:
                if saved is not sentinel.absent:
                    gdn_backend.FLA_CHUNK_SIZE = saved

    def test_builds_compact_checkpoint_plan_for_packed_sequences(self):
        extend_seq_lens = [63, 64, 65, 127, 128, 129]
        track_mask = [False, True, True, True, True, True]
        # 65 on the 128-token sequence represents an interior S64
        # boundary encoded as S64 + 1 by the scheduler.
        track_seqlens = [63, 64, 65, 127, 65, 129]
        prefix_lens = [0] * 6
        forward_batch = SimpleNamespace(
            extend_seq_lens=torch.tensor(extend_seq_lens),
            mamba_track_mask=torch.tensor(track_mask),
            mamba_track_seqlens=torch.tensor(track_seqlens),
            extend_prefix_lens=torch.tensor(prefix_lens),
            extend_seq_lens_cpu=extend_seq_lens,
            mamba_prefill_track_mask_cpu=track_mask,
            mamba_track_seqlens_cpu=track_seqlens,
            extend_prefix_lens_cpu=prefix_lens,
        )

        # The chunk size is a derived config member; seed its private cache on a
        # published config rather than patching an import binding.
        override = get_context().override_server_args(_mamba_cache_chunk_size=64)
        override.install()
        self.addCleanup(override.restore)
        # The scheduler's host copies and the device tensors must plan alike.
        for use_host_metadata in (False, True):
            with self.subTest(use_host_metadata=use_host_metadata):
                metadata = SimpleNamespace(
                    track_ssm_h_src=torch.empty(4),
                    track_ssm_h_dst=torch.empty(4),
                )
                maybe_build_flashinfer_checkpoint_plan(
                    forward_batch,
                    metadata,
                    "cpu",
                    use_host_metadata=use_host_metadata,
                )

                torch.testing.assert_close(
                    metadata.state_checkpoint_cu_starts,
                    torch.tensor([0, 0, 1, 2, 3, 5, 7]),
                )
                torch.testing.assert_close(
                    metadata.track_ssm_h_src, torch.tensor([1, 2, 3, 6])
                )
                self.assertEqual(metadata.num_state_checkpoints, 7)
                self.assertEqual(metadata.state_checkpoint_every_n_tokens, 64)

    def test_decode_tracking_without_h_source_skips_checkpoint_plan(self):
        backend = object.__new__(GDNAttnBackend)
        backend.device = "cpu"
        backend.kernel_dispatcher = SimpleNamespace(
            extend_uses_state_checkpoints=True, extend_kernel=None
        )
        metadata = SimpleNamespace(has_mamba_track_mask=True, track_ssm_h_src=None)
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_target_verify=lambda: False, is_extend=lambda: False
            ),
            multi_item_delimiter_indices=None,
            mamba_track_mask=torch.tensor([True]),
            mamba_track_indices=torch.tensor([7]),
        )

        def init_base(instance, _forward_batch):
            instance.forward_metadata = metadata

        with patch.object(MambaAttnBackendBase, "init_forward_metadata", init_base):
            backend.init_forward_metadata(forward_batch)

        torch.testing.assert_close(metadata.conv_states_mask_indices, torch.tensor([7]))

    def test_flydsl_uses_the_fused_kernel_for_a_bf16_pool_on_a_capable_aiter(self):
        fused_ops = (sentinel.fused_fn, sentinel.fused_supported)
        cases = (
            # (state dtype, fused kernel in AITER, expected kernel)
            (torch.bfloat16, True, FlyDSLFusedGDNKernel),
            (torch.float32, True, FlyDSLGDNKernel),
            (torch.bfloat16, False, FlyDSLGDNKernel),
            (None, True, FlyDSLGDNKernel),
        )
        for dtype, has_fused, expected in cases:
            with (
                self.subTest(dtype=dtype, has_fused=has_fused),
                patch.object(
                    gdn_flydsl,
                    "_load_aiter_flydsl_gdn",
                    return_value=(sentinel.prefill, sentinel.prepare, sentinel.meta),
                ),
                patch.object(
                    gdn_flydsl,
                    "_load_aiter_fused_gdn",
                    return_value=fused_ops if has_fused else None,
                ),
            ):
                kernel = create_flydsl_gdn_kernel(dtype)
                self.assertIs(type(kernel), expected)
                if expected is FlyDSLFusedGDNKernel:
                    self.assertIs(kernel._fused_fn, sentinel.fused_fn)
                    self.assertIs(kernel._fused_supported, sentinel.fused_supported)

    def _run_flydsl_extend(self, *, eager_mixed_as_extend):
        extend_kernel = MagicMock(spec=FlyDSLGDNKernel)
        extend_kernel.extend.return_value = (sentinel.output, None, None)
        extend_kernel.build_prefill_metadata.return_value = sentinel.schedule
        dispatcher = object.__new__(GDNKernelDispatcher)
        dispatcher.extend_kernel = extend_kernel
        backend = object.__new__(GDNAttnBackend)
        backend.kernel_dispatcher = dispatcher
        backend._convolve_prefill = lambda layer, batch, qkv, *_: qkv
        backend._prefill_gates = lambda layer, a, b: (a, b)
        state = torch.zeros(2, 1, 2, 2)
        backend.state_layer_cache = lambda _: SimpleNamespace(
            conv=[state], temporal=state
        )
        metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 2, 4]),
            mamba_cache_indices=torch.tensor([1, 0]),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            eager_mixed_as_extend=eager_mixed_as_extend,
            extend_seq_lens_cpu=[2, 2],
            extend_prefix_lens=None,
            multi_item_delimiter_indices=None,
        )
        layer = SimpleNamespace(
            layer_id=0,
            q_dim=2,
            k_dim=2,
            v_dim=2,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=2,
            head_k_dim=2,
            head_v_dim=2,
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )

        def init_base(instance, _batch):
            instance.forward_metadata = metadata

        with (
            patch.object(MambaAttnBackendBase, "init_forward_metadata", init_base),
            patch.object(gdn_backend, "is_cuda", return_value=False),
            patch.object(gdn_backend, "is_hip", return_value=False),
            patch.object(gdn_backend, "is_xpu", return_value=False),
        ):
            backend.init_forward_metadata(batch)
            backend.forward_extend(layer, batch, torch.zeros(4, 6), None, None)

        prefill_metadata = extend_kernel.extend.call_args.kwargs["prefill_metadata"]
        if eager_mixed_as_extend:
            extend_kernel.build_prefill_metadata.assert_not_called()
            self.assertIsNone(prefill_metadata)
            return
        extend_kernel.build_prefill_metadata.assert_called_once_with(
            [2, 2], cu_seqlens=metadata.query_start_loc
        )
        self.assertIs(prefill_metadata, sentinel.schedule)

    def test_gdn_backend_hands_the_pool_dtype_to_the_dispatcher(self):
        backend = object.__new__(GDNAttnBackend)
        backend._model_runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace())
        )
        backend.state_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=torch.empty(1, dtype=torch.bfloat16))
        )
        flydsl = LinearAttnKernelBackend.FLYDSL
        triton = LinearAttnKernelBackend.TRITON
        backends = SimpleNamespace(decode=triton, prefill=flydsl, verify=None)
        with patch.object(gdn_backend, "GDNKernelDispatcher") as dispatcher:
            backend._create_kernel_dispatcher(backends)
        self.assertIs(dispatcher.call_args.kwargs["ssm_state_dtype"], torch.bfloat16)

    def test_flydsl_fused_writes_the_track_snapshot_in_kernel(self):
        """The backend reads the radix track snapshot only from track_state for
        this kernel, so the fused call must receive it and return no h."""
        kernel = object.__new__(FlyDSLFusedGDNKernel)
        kernel._fused_supported = MagicMock(return_value=True)
        kernel._fused_fn = MagicMock(return_value=sentinel.output)
        q = torch.empty(1, 10, 1, 128, dtype=torch.bfloat16)
        indices = torch.tensor([1, -1], dtype=torch.int32)
        metadata = SimpleNamespace(layout=SimpleNamespace(seq_lens_cpu=(3, 7)))

        result = kernel.extend(
            q,
            q,
            q,
            sentinel.g,
            sentinel.beta,
            ssm_states=sentinel.state,
            cache_indices=indices,
            query_start_loc=sentinel.cu_seqlens,
            prefill_metadata=metadata,
            track_state=sentinel.track_state,
            track_chunk_idx=sentinel.track_chunk_idx,
        )

        self.assertEqual(result, (sentinel.output, None, None))
        self.assertEqual(kernel._fused_supported.call_args.kwargs["max_seqlen"], 7)
        call = kernel._fused_fn.call_args.kwargs
        self.assertIs(call["track_state"], sentinel.track_state)
        self.assertIs(call["track_chunk_idx"], sentinel.track_chunk_idx)
        # The fused kernel skips negative indices itself; no sink remap.
        self.assertIs(call["cache_indices"], indices)

    def test_flydsl_fused_fallback_fills_the_track_snapshot_from_h(self):
        """A batch the fused kernel declines runs the staged path, which returns
        per-chunk h instead of a snapshot; each sequence's tracked chunk must be
        copied from its own chunk range of h into track_state."""
        kernel = object.__new__(FlyDSLFusedGDNKernel)
        kernel._fused_supported = MagicMock(return_value=False)
        kernel._prepare_supported = MagicMock(return_value=True)
        # Sequences of 130 and 64 tokens own 64-token chunks 0..2 and 3.
        h = (
            torch.arange(4, dtype=torch.float32)
            .view(1, 4, 1, 1, 1)
            .expand(1, 4, 1, 2, 2)
        )
        kernel._prefill_fn = MagicMock(return_value=(sentinel.output, h))
        q = torch.empty(1, 194, 1, 128, dtype=torch.bfloat16)
        track_state = torch.full((2, 1, 2, 2), -1.0)

        output, _, chunk_states = kernel.extend(
            q,
            q,
            q,
            torch.empty(1, 194, 1),
            torch.empty(1, 194, 1),
            ssm_states=torch.empty(3, 1, 2, 2, dtype=torch.bfloat16),
            cache_indices=torch.tensor([1, 2], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 130, 194], dtype=torch.int32),
            prefill_metadata=SimpleNamespace(
                layout=SimpleNamespace(seq_lens_cpu=(130, 64))
            ),
            track_state=track_state,
            track_chunk_idx=torch.tensor([2, 0]),
        )

        self.assertIs(output, sentinel.output)
        self.assertIs(chunk_states, h)
        # Chunk 2 of sequence 0 is h[2]; chunk 0 of sequence 1 is h[3].
        torch.testing.assert_close(track_state[:, 0, 0, 0], torch.tensor([2.0, 3.0]))

    def test_flydsl_fused_tracking_without_a_snapshot_buffer_returns_h(self):
        """Outside batch-invariant mode the backend tracks from h and passes no
        track_state, so the fused kernel must not run and drop h."""
        kernel = object.__new__(FlyDSLFusedGDNKernel)
        kernel._fused_supported = MagicMock(return_value=True)
        kernel._fused_fn = MagicMock()
        kernel._prepare_supported = MagicMock(return_value=True)
        kernel._prefill_fn = MagicMock(return_value=(sentinel.output, sentinel.h))
        q = torch.empty(1, 1, 1, 128, dtype=torch.bfloat16)

        result = kernel.extend(
            q,
            q,
            q,
            torch.empty(1, 1, 1),
            torch.empty(1, 1, 1),
            ssm_states=torch.empty(2, 1, 128, 128, dtype=torch.bfloat16),
            cache_indices=torch.tensor([1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            prefill_metadata=SimpleNamespace(layout=SimpleNamespace(seq_lens_cpu=(1,))),
            track_state=None,
            needs_track_state=True,
        )

        self.assertEqual(result, (sentinel.output, None, sentinel.h))
        kernel._fused_fn.assert_not_called()

    def test_flydsl_fused_sends_a_mixed_batch_to_triton(self):
        """Mixed prefill/decode batches carry no prefill metadata. They must take
        the Triton fallback of #39595 even when AITER accepts the fused kernel
        (it cannot apply its max_seqlen heuristic without the metadata)."""
        kernel = object.__new__(FlyDSLFusedGDNKernel)
        kernel._fused_supported = MagicMock(return_value=True)
        kernel._fused_fn = MagicMock()
        kernel._prefill_fn = MagicMock()
        q = torch.empty(1, 3, 1, 128, dtype=torch.bfloat16)

        with patch.object(
            TritonGDNKernel,
            "extend",
            return_value=(sentinel.output, None, sentinel.h),
        ) as triton_extend:
            result = kernel.extend(
                q,
                q,
                q,
                torch.empty(1, 3, 1),
                torch.empty(1, 3, 1),
                ssm_states=torch.empty(2, 1, 128, 128, dtype=torch.bfloat16),
                cache_indices=torch.tensor([1, 0], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
                prefill_metadata=None,
            )

        self.assertEqual(result, (sentinel.output, None, sentinel.h))
        triton_extend.assert_called_once()
        kernel._fused_fn.assert_not_called()
        kernel._prefill_fn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
