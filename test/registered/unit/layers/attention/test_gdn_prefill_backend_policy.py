import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
    _validate_gdn_linear_attn_backends,
    flashinfer_gdn_prefill_default,
    validate_gdn_mis_backend,
)
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
    maybe_build_flashinfer_checkpoint_plan,
)
from sglang.srt.layers.attention.linear.kernels.gdn_flydsl import FlyDSLGDNKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    resolve_linear_attn_backends,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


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
        model_config=SimpleNamespace(),
        hybrid_gdn_config=SimpleNamespace(
            linear_key_head_dim=key_dim,
            linear_value_head_dim=value_dim,
        ),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(
                part_view=lambda part: SimpleNamespace(
                    mamba_cache=SimpleNamespace(
                        temporal=SimpleNamespace(dtype=state_dtype)
                    )
                )
            )
        ),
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
        with (
            patch.object(
                gdn_backend,
                "hybrid_gdn_config",
                return_value=runner.hybrid_gdn_config,
            ),
            patch.object(gdn_backend, "is_cuda", return_value=cuda),
            patch.object(torch.cuda, "get_device_capability", return_value=capability),
            patch.object(torch.version, "cuda", cuda_version),
            patch(
                "sglang.srt.layers.attention.linear.kernels.gdn_flashinfer."
                "is_flashinfer_gdn_prefill_available",
                return_value=flashinfer_available,
            ),
        ):
            return flashinfer_gdn_prefill_default(runner)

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
                backends = resolve_linear_attn_backends()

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
        backends = resolve_linear_attn_backends()

        with self.assertRaisesRegex(
            ValueError,
            "FlyDSL GDN prefill is not supported with --enable-deterministic-inference",
        ):
            GDNAttnBackend(SimpleNamespace(linear_attn_backends=backends))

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

    def capture_probe_runner(
        self,
        *,
        buckets=(16, 32, 64, 8192),
        context_len=262144,
        pool_size=64,
        max_context_size=None,
        lora_manager=None,
    ):
        """An SM90 runner carrying everything the graph-capture probe reads, so
        a case exercises the probe's own conditions instead of tripping its
        AttributeError fallback."""
        from sglang.srt.model_executor.cuda_graph_config import (
            CudaGraphConfig,
            PhaseConfig,
        )

        runner = make_runner(
            self,
            state_dtype=torch.float32,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(
                    backend="breakable",
                    bs=list(buckets),
                    max_context_size=max_context_size,
                )
            ),
        )
        cache = SimpleNamespace(conv=[torch.zeros(2, 3)], temporal=torch.zeros(2, 3))
        runner.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                part_view=lambda part: SimpleNamespace(mamba_cache=cache)
            )
        )
        runner.model_config.hf_text_config = SimpleNamespace(mamba_chunk_size=64)
        runner.model_config.context_len = context_len
        runner.req_to_token_pool = SimpleNamespace(size=pool_size)
        runner.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        runner.lora_manager = lora_manager
        return runner

    def apply_sm90_policy(self, runner):
        # Stand in for the TP/CP alignment with identity so a case observes the
        # probe's own bucket filtering rather than a fixed list.
        with patch(
            "sglang.srt.model_executor.runner.prefill_cuda_graph_runner."
            "get_prefill_num_tokens_to_capture",
            side_effect=lambda tokens: sorted(set(tokens)),
        ):
            return self.apply_policy(runner, capability=(9, 0), cuda_version="12.9")

    def test_sm90_prefers_triton_when_the_capture_is_eligible(self):
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            self.assertIsNone(self.apply_sm90_policy(self.capture_probe_runner()))

    def test_sm90_keeps_flashinfer_when_a_bucket_needs_more_rows_than_captured(self):
        """A bucket is captured as ceil(bucket / context) synthetic requests, so
        a short context splits a large bucket past the GDN row cap and the
        capture would assert in GDNPrefillGraphMetadata.fill()."""
        cases = (
            # 8192 / 2048 = 4 requests against the 2 rows the env flag allows
            ("env_cap_below_the_split", {"context_len": 2048}, 2),
            # the pool filter measures buckets against the model context while
            # capture splits them by max_context_size: 8192 / 64 = 128 requests
            # against 64 rows
            ("fixed_context_below_the_split", {"max_context_size": 64}, 128),
        )
        for name, runner_args, env_max_seqs in cases:
            with (
                self.subTest(name=name),
                envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
                envs.SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS.override(env_max_seqs),
            ):
                runner = self.capture_probe_runner(**runner_args)
                self.assertEqual(self.apply_sm90_policy(runner), "flashinfer")

    def test_sm90_judges_only_the_buckets_capture_keeps(self):
        """capture_prefill_graph() drops buckets a dummy batch cannot represent
        (pool rows x context tokens), so a bucket beyond that capacity must not
        decide the backend -- and when nothing survives there is no graph to
        capture at all."""
        cases = (
            # pool 2 x context 2048 = 4096 drops the 8192 bucket; the 16/32/64
            # buckets that remain are one request each and fit 2 rows
            ("oversized_bucket_dropped", {"pool_size": 2, "context_len": 2048}, None),
            # pool 1 x context 8 = 8 drops everything -> no prefill graph
            ("no_bucket_survives", {"pool_size": 1, "context_len": 8}, "flashinfer"),
        )
        for name, runner_args, expected in cases:
            with (
                self.subTest(name=name),
                envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
            ):
                runner = self.capture_probe_runner(**runner_args)
                self.assertEqual(self.apply_sm90_policy(runner), expected)

    def test_sm90_keeps_flashinfer_when_lora_disables_prefill_graphs(self):
        """capture_prefill_graph() hands an uncapturable LoRA setup to the eager
        runner, so Triton would lose its reason to be selected."""
        for supported, expected in ((True, None), (False, "flashinfer")):
            with (
                self.subTest(supports_prefill_cuda_graph=supported),
                envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
            ):
                runner = self.capture_probe_runner(
                    lora_manager=SimpleNamespace(supports_prefill_cuda_graph=supported)
                )
                self.assertEqual(self.apply_sm90_policy(runner), expected)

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


if __name__ == "__main__":
    unittest.main()
