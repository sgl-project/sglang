"""Unit tests for the Foundry adapter, against a fake Foundry api, and its call sites;
Foundry's archive is valid only while the call sites keep their order."""

import io
import sys
import types
import unittest
from contextlib import contextmanager, nullcontext, redirect_stderr
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.utils import foundry_adapter
from sglang.srt.utils.foundry_adapter import (
    FOUNDRY_INTEGRATION_API_MAJOR,
    FOUNDRY_INTEGRATION_API_MIN_MINOR,
    FoundryAdapter,
    activate_foundry,
    get_foundry_adapter,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_API_MODULE = "foundry.integration.sglang.api"


class _Unsupported(Exception):
    def __init__(self, step, reason, *, inherited=False, quiet=False):
        super().__init__(f"unsupported at {step}: {reason}")
        self.step = step
        self.reason = reason
        self.inherited = inherited
        self.quiet = quiet


def _fake_api(
    version=(FOUNDRY_INTEGRATION_API_MAJOR, FOUNDRY_INTEGRATION_API_MIN_MINOR),
    unsupported_at=None,
):
    # ``unsupported_at``: the api function that raises ``Unsupported``.
    api = types.ModuleType(_API_MODULE)
    api.INTEGRATION_API_VERSION = version
    api.Unsupported = _Unsupported
    api.calls = []

    def record(name, result=None):
        def fn(*args, **kwargs):
            api.calls.append((name, args, kwargs))
            if name == unsupported_at:
                raise _Unsupported(name, "fake reason")
            return result

        return fn

    for name in (
        "activate",
        "deactivate",
        "pin_server_args",
        "validate_resolved_server_args",
        "before_parallel_init",
        "record_memory_pool_config",
        "log_init_summary",
    ):
        setattr(api, name, record(name))
    api.capture_one = record("capture_one", ("graph", "out"))
    api.capture_one_breakable = record("capture_one_breakable", ("graph", "out"))
    api.replay_saved_memory_pool_config = record(
        "replay_saved_memory_pool_config", "cfg"
    )

    @contextmanager
    def scope(name, *args):
        api.calls.append((name, args, {}))
        if name == unsupported_at:
            raise _Unsupported(name, "fake reason")
        yield

    api.configure_subprocess = lambda server_args=None: scope(
        "configure_subprocess", server_args
    )
    api.capture_scope = (
        lambda phase, *, model, req_slots=None, kind=None, flashinfer_tactics=None: (
            scope("capture_scope", phase, model, req_slots, kind, flashinfer_tactics)
        )
    )
    return api


def _sa(mode=None, config=None):
    return SimpleNamespace(
        cuda_graph_persistence=mode, cuda_graph_persistence_config=config
    )


def _graph_sa(**fields):
    # The graph fields Foundry pins, at SGLang's defaults unless given.
    defaults = dict(
        cuda_graph_backend_decode=None,
        cuda_graph_backend_prefill=None,
        enable_profile_cuda_graph=False,
        disable_flashinfer_autotune=False,
    )
    return SimpleNamespace(**{**defaults, **fields})


def _hook_sa(**fields):
    # What the persistence hooks read of a record, at SGLang's defaults unless given.
    defaults = dict(
        vars(_graph_sa()),
        cuda_graph_persistence="save",
        cuda_graph_persistence_config=None,
        disable_cuda_graph=False,
        disable_decode_cuda_graph=False,
        enable_unified_memory=False,
        is_embedding=False,
        enable_hierarchical_cache=False,
        enable_unified_cache_external_linker=False,
        debug_cuda_graph=False,
        enable_decoder_swa_bounded_replay=None,
    )
    return SimpleNamespace(**{**defaults, **fields})


def _pin_lines(api, server_args):
    # The ``[Foundry] pin:`` lines the adapter prints while pinning ``server_args``.
    with _installed(api), redirect_stderr(io.StringIO()) as err:
        activate_foundry(_sa("save")).pin_server_args(server_args)
    return [
        line
        for line in err.getvalue().splitlines()
        if line.startswith("[Foundry] pin:")
    ]


@contextmanager
def _installed(api):
    # Makes ``api`` importable as foundry.integration.sglang.api; fresh adapter.
    parents = {
        "foundry": types.ModuleType("foundry"),
        "foundry.integration": types.ModuleType("foundry.integration"),
        "foundry.integration.sglang": types.ModuleType("foundry.integration.sglang"),
    }
    parents["foundry.integration.sglang"].api = api
    with (
        mock.patch.dict(sys.modules, {**parents, _API_MODULE: api}),
        mock.patch.object(foundry_adapter, "_active", foundry_adapter._NOOP),
    ):
        yield


def _drive(adapter, body=lambda: None):
    # Every adapter method in process order, ``body`` inside the capture scope;
    # returns what the pool-config replay and capture_one gave.
    sa = _graph_sa()
    adapter.pin_server_args(sa)
    adapter.validate_resolved_server_args(sa)
    with adapter.configure_subprocess(sa):
        pass
    adapter.before_parallel_init("cuda")
    replayed = adapter.replay_saved_memory_pool_config()
    adapter.record_memory_pool_config(object())
    with adapter.capture_scope(phase="decode", model=object()):
        body()
        captured = adapter.capture_one(
            shape_key="key", forward_fn=None, pool="pool", stream="stream"
        )
        adapter.capture_one_breakable(shape_key="key", capture=None)
    adapter.log_init_summary()
    return replayed, captured


def _lm_head_model(*, gatherer_pending):
    # One LogitsProcessor and one unpadded 8 x 4 lm_head of a single rank.
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    with published_topology():
        head = ParallelLMHead(8, 4, padding_size=1, enable_tp=False)
        processor = LogitsProcessor(SimpleNamespace(vocab_size=8))
    processor._logits_gatherer = mock.Mock(
        prebuild_pending=gatherer_pending, prebuild=mock.Mock(return_value=True)
    )
    model = nn.Module()
    model.lm_head = head
    model.logits_processor = processor
    return model


class TestFoundryAdapter(CustomTestCase):
    def test_modules_build_their_own_capture_state_only_with_the_flag(self):
        """What a module's first forward builds lazily is that module's own method; each
        runs before capture under persistence, and never without the flag."""
        from sglang.srt.layers import logits_processor
        from sglang.srt.model_executor.model_runner_components import capture_state

        for mode in (None, "save"):
            with self.subTest(mode=mode):
                model, layer = nn.Module(), nn.Module()
                model.layer = layer
                for module in (model, layer):
                    module.prebuild_capture_state = mock.Mock(
                        return_value={"weight caches": 2}
                    )
                with (
                    _installed(_fake_api()),
                    mock.patch.object(
                        logits_processor, "lm_head_vp_group", return_value=None
                    ),
                    # Opens CUDA where FlashInfer is installed.
                    mock.patch.object(
                        capture_state, "_probe_flashinfer_norm_cluster_size"
                    ),
                ):
                    activate_foundry(_sa(mode))
                    capture_state.prepare_capture_state(
                        model=model,
                        dtype=torch.bfloat16,
                        is_draft_worker=True,
                        is_ep_scale_joiner=True,
                    )
                for module in (model, layer):
                    self.assertEqual(
                        module.prebuild_capture_state.call_count,
                        0 if mode is None else 1,
                    )

    def test_noop_without_the_flag(self):
        with mock.patch.object(foundry_adapter, "_active", foundry_adapter._NOOP):
            adapter = activate_foundry(_sa())
            self.assertIs(adapter, get_foundry_adapter())
            self.assertFalse(adapter.enabled)
            self.assertEqual(_drive(adapter), (None, None))

    def test_flag_without_foundry_raises_with_install_hint(self):
        with (
            mock.patch.dict(sys.modules, {"foundry": None}),
            mock.patch.object(foundry_adapter, "_active", foundry_adapter._NOOP),
            self.assertRaisesRegex(ImportError, r"sglang\[foundry\]"),
        ):
            activate_foundry(_sa("save"))

    def test_api_version_mismatch_is_refused(self):
        for major in (
            FOUNDRY_INTEGRATION_API_MAJOR + 1,
            FOUNDRY_INTEGRATION_API_MAJOR - 1,
        ):
            with self.subTest(major=major):
                api = _fake_api(version=(major, FOUNDRY_INTEGRATION_API_MIN_MINOR))
                with (
                    _installed(api),
                    self.assertRaisesRegex(RuntimeError, "is not supported"),
                ):
                    activate_foundry(_sa("save"))
                self.assertEqual(api.calls, [])

    def test_record_without_the_flag_in_an_enabled_process_is_refused(self):
        """Foundry's hook, region and env pins cannot be undone in a live process;
        a later record without the flag must not run there."""
        from sglang.srt.arg_groups.cuda_graph_hook import (
            validate_cuda_graph_persistence,
        )

        api = _fake_api()
        with _installed(api):
            enabled = activate_foundry(_sa("save"))
            validate_cuda_graph_persistence(_sa())
            self.assertNotIn(
                "validate_resolved_server_args", [name for name, *_ in api.calls]
            )
            with self.assertRaisesRegex(RuntimeError, "cannot be undone"):
                activate_foundry(_sa())
            self.assertIs(get_foundry_adapter(), enabled)
            self.assertIs(activate_foundry(_sa("save")), enabled)

    def test_every_adapter_method_reaches_the_api(self):
        """A method without a real override would silently no-op with the flag set."""
        api = _fake_api()
        with _installed(api):
            adapter = activate_foundry(_sa("save"))
            api.calls.clear()
            _drive(adapter)
            adapter.deactivate(step="step", reason="reason")
        methods = {
            name
            for name, value in vars(FoundryAdapter).items()
            if callable(value) and not name.startswith("_")
        }
        self.assertEqual({name for name, _, _ in api.calls}, methods)

    def test_unsupported_config_falls_back_natively(self):
        """A config resolution rejects never activates Foundry, whose pins stay for good;
        after Foundry's ``Unsupported`` at any step, later calls no-op, capture is native."""
        from sglang.srt.arg_groups.cuda_graph_hook import (
            handle_cuda_graph_persistence,
            validate_cuda_graph_persistence,
        )
        from sglang.srt.arg_groups.model_override_base import resolving_view

        for field, value in (
            ("disable_cuda_graph", True),
            ("disable_decode_cuda_graph", True),
            ("cuda_graph_backend_decode", "disabled"),
            ("enable_unified_memory", True),
            ("is_embedding", True),
            ("enable_hierarchical_cache", True),
            ("enable_unified_cache_external_linker", True),
            ("debug_cuda_graph", True),
            (envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP, True),
            (envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE, True),
        ):
            with self.subTest(rejected_at_resolution=field):
                api = _fake_api()
                if isinstance(field, str):
                    server_args, env = _hook_sa(**{field: value}), nullcontext()
                else:
                    server_args, env = _hook_sa(), field.override(value)
                with _installed(api), env:
                    handle_cuda_graph_persistence(server_args)
                    validate_cuda_graph_persistence(server_args)
                    # A spawned process activates from the same record.
                    self.assertFalse(activate_foundry(server_args).enabled)
                self.assertEqual(api.calls, [])
                self.assertIsNone(resolving_view(server_args).cuda_graph_persistence)
        api = _fake_api()
        with _installed(api):
            handle_cuda_graph_persistence(_hook_sa())
        self.assertIn("activate", [name for name, *_ in api.calls])

        # Resolved only after Foundry is active: declined at the validation step.
        api = _fake_api()
        server_args = _hook_sa(enable_decoder_swa_bounded_replay=True)
        with _installed(api):
            handle_cuda_graph_persistence(server_args)
            validate_cuda_graph_persistence(server_args)
            self.assertFalse(get_foundry_adapter().enabled)
        names = [name for name, *_ in api.calls]
        self.assertIn("deactivate", names)
        self.assertNotIn("validate_resolved_server_args", names)

        before_spawn = ("activate", "pin_server_args", "validate_resolved_server_args")
        in_scope = ("capture_scope", "capture_one")
        for step in (
            *before_spawn,
            "before_parallel_init",
            "replay_saved_memory_pool_config",
            *in_scope,
        ):
            with self.subTest(step=step):
                api = _fake_api(unsupported_at=step)
                loops = []
                with _installed(api):
                    adapter = activate_foundry(_sa("save"))
                    replayed, captured = _drive(
                        adapter=adapter, body=lambda: loops.append(1)
                    )
                    self.assertFalse(adapter.enabled)
                    self.assertIs(activate_foundry(_sa("save")), adapter)
                self.assertEqual(loops, [1])
                self.assertIsNone(captured)
                self.assertEqual(replayed, "cfg" if step in in_scope else None)
                # Foundry is told once; spawns still pass its wrapper to tell the children.
                self.assertEqual(
                    [kw for name, _, kw in api.calls if name == "deactivate"],
                    [{"step": step, "reason": "fake reason", "quiet": False}],
                )
                names = [name for name, _, _ in api.calls]
                after = names[names.index("deactivate") + 1 :]
                self.assertEqual(
                    after, ["configure_subprocess"] if step in before_spawn else []
                )

    def test_save_with_autotune_cache_reuse_off_falls_back_natively(self):
        """SAVE captures with stored FlashInfer tactics, and with reuse off no earlier
        start left any: SGLang declines before Foundry's generic empty-store hint,
        naming the setting that fixes it. LOAD and reuse on are unchanged."""
        from sglang.srt.model_executor.runner import flashinfer_autotune as autotune

        root = "/cache/flashinfer/autotune/managed/key"
        for mode, reuse, declined in (
            ("save", False, True),
            ("load", False, False),
            ("save", True, False),
        ):
            with self.subTest(mode=mode, reuse=reuse):
                api = _fake_api()
                loops = []
                with (
                    _installed(api),
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(reuse),
                    mock.patch.object(
                        autotune, "should_run_flashinfer_autotune", return_value=True
                    ),
                    mock.patch.object(
                        autotune, "_process_managed_cache_root", return_value=root
                    ),
                ):
                    adapter = activate_foundry(_sa(mode))
                    tactics = autotune.flashinfer_tactics_cache_for_persistence(
                        SimpleNamespace(is_draft_worker=False)
                    )
                    with adapter.capture_scope(
                        phase="decode", model=object(), flashinfer_tactics=tactics
                    ):
                        loops.append(1)
                    # A second runner (the draft's, prefill's) finds persistence off.
                    again = autotune.flashinfer_tactics_cache_for_persistence(
                        SimpleNamespace(is_draft_worker=True)
                    )
                self.assertEqual(loops, [1])
                self.assertEqual(adapter.enabled, not declined)
                names = [name for name, _, _ in api.calls]
                deactivations = [
                    kw for name, _, kw in api.calls if name == "deactivate"
                ]
                if declined:
                    self.assertEqual((tactics, again), (None, None))
                    self.assertNotIn("capture_scope", names)
                    self.assertEqual(len(deactivations), 1)
                    self.assertIn(
                        "SGLANG_FLASHINFER_AUTOTUNE_CACHE=1",
                        deactivations[0]["reason"],
                    )
                else:
                    self.assertEqual((tactics, again), (root, root))
                    self.assertIn("capture_scope", names)
                    self.assertEqual(deactivations, [])

    def test_pin_line_per_field_foundry_changed(self):
        """Foundry declares the graph pins without a log line of its own."""
        from sglang.srt.arg_groups.overrides import declare_resolution

        api = _fake_api()
        api.pin_server_args = lambda server_args: declare_resolution(
            server_args,
            "foundry_test",
            cuda_graph_backend_decode="full",
            enable_profile_cuda_graph=False,
            disable_flashinfer_autotune=True,
        )
        self.assertEqual(
            _pin_lines(api=api, server_args=_graph_sa()),
            [
                "[Foundry] pin: cuda_graph_backend_decode='full' (was None)",
                "[Foundry] pin: disable_flashinfer_autotune=True (was False)",
            ],
        )

    def test_other_foundry_errors_propagate(self):
        """Only ``Unsupported`` falls back; a Foundry bug must stay an error."""
        api = _fake_api()
        api.capture_one = mock.Mock(side_effect=RuntimeError("restore failed"))
        with _installed(api):
            adapter = activate_foundry(_sa("load"))
            with self.assertRaisesRegex(RuntimeError, "restore failed"):
                adapter.capture_one(
                    shape_key="key", forward_fn=None, pool="pool", stream="stream"
                )
            self.assertTrue(adapter.enabled)

    def test_first_request_state_is_built_only_with_the_flag(self):
        """LOAD runs no forward before the first request: the draft's lazy logits
        all-gather, the lm_head GEMM and what the model's own method builds come after
        the graphs; without the flag, nothing."""
        from sglang.srt.layers import logits_processor
        from sglang.srt.model_executor.model_runner_components.capture_state import (
            prepare_first_request_state,
        )

        for mode in (None, "load"):
            with self.subTest(mode=mode):
                target = _lm_head_model(gatherer_pending=False)
                target.prebuild_first_request_state = mock.Mock(
                    return_value={"eager prefill kernels": 3}
                )
                draft = _lm_head_model(gatherer_pending=True)
                with (
                    _installed(_fake_api()),
                    mock.patch.object(
                        logits_processor, "lm_head_vp_group", return_value=None
                    ),
                    mock.patch.object(
                        logits_processor.LogitsProcessor, "_compute_lm_head"
                    ) as lm_head_gemm,
                ):
                    activate_foundry(_sa(mode))
                    prepare_first_request_state(
                        model=target,
                        dtype=torch.bfloat16,
                        draft_runners=(
                            SimpleNamespace(model=draft, dtype=torch.bfloat16),
                        ),
                        draft_parallel_layout=None,
                    )
                draft_prebuild = draft.logits_processor._logits_gatherer.prebuild
                target.logits_processor._logits_gatherer.prebuild.assert_not_called()
                if mode is None:
                    draft_prebuild.assert_not_called()
                    lm_head_gemm.assert_not_called()
                    target.prebuild_first_request_state.assert_not_called()
                else:
                    draft_prebuild.assert_called_once_with(
                        hidden_size=8, dtype=torch.bfloat16
                    )
                    self.assertEqual(lm_head_gemm.call_count, 2)
                    target.prebuild_first_request_state.assert_called_once_with()

    def test_muse_spark_sp_workspace_is_torch_size_for_the_largest_shape(self):
        """SAVE captures the largest prefill shape without an eager pass, so the
        Hopper SP symmetric-memory workspace is grown first, to what torch's fused
        ops request for that shape (two output chunks of a row linear, one input
        shard of a column one); linears whose fused path starts above it are skipped."""
        import torch.distributed._symmetric_memory as symm_mem

        from sglang.srt.layers import layernorm_sp
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.models import muse_spark

        layer = nn.Module()
        with published_topology():
            layer.o_proj = RowParallelLinear(
                512, 6144, bias=False, params_dtype=torch.bfloat16
            )
        layer.o_proj._sp_fused_min_tokens = 4096
        # A column participant: weight [out, in].
        layer.qkv_proj = nn.Module()
        layer.qkv_proj.weight = nn.Parameter(
            torch.empty(1280, 6144, dtype=torch.bfloat16, device="meta"),
            requires_grad=False,
        )
        layer.qkv_proj._sp_fused_min_tokens = 0
        layers = nn.ModuleList([layer])
        tp = SimpleNamespace(
            world_size=8, device_group=SimpleNamespace(group_name="tp")
        )
        parallel = SimpleNamespace(tp_group=tp)
        for hopper, tokens, expected in (
            (True, 8192, 2 * 1024 * 6144 * 2),  # rows = 8192 / 8; the row linear wins
            (True, 2048, 256 * 6144 * 2),  # below o_proj's fused minimum
            (False, 8192, 0),
        ):
            with self.subTest(hopper=hopper, tokens=tokens):
                with (
                    mock.patch.object(
                        layernorm_sp, "layernorm_sp_enabled", return_value=True
                    ),
                    mock.patch.object(layernorm_sp, "runs_sp", return_value=True),
                    mock.patch.object(layernorm_sp, "_HAS_TORCH_SYMM_MEM_FUSED", True),
                    mock.patch.object(
                        layernorm_sp, "sp_fused_matmul_eligible", return_value=True
                    ),
                    mock.patch.object(
                        layernorm_sp, "get_parallel", return_value=parallel
                    ),
                    mock.patch.object(symm_mem, "get_symm_mem_workspace") as workspace,
                ):
                    self.assertEqual(
                        muse_spark.prebuild_sp_workspace(
                            layers=layers, hopper_kernels=hopper, max_tokens=tokens
                        ),
                        expected,
                    )
                if expected:
                    workspace.assert_called_once_with("tp", min_size=expected)
                else:
                    workspace.assert_not_called()

    def test_muse_spark_fused_gather_norm_quant_is_prebuilt_where_used(self):
        """A layer whose gathered pre-expert projection takes FlashInfer's fused
        gather + norm + NVFP4 quant builds that op (collective, compiled) before
        capture; layers that keep the plain gather, or no gather, build nothing."""
        from sglang.srt.models import muse_spark

        def moe(fused=True, tp_size=8, proj=True):
            return SimpleNamespace(
                tp_size=tp_size,
                pre_expert_proj=(
                    SimpleNamespace(
                        weight=torch.empty(4096, 8, dtype=torch.bfloat16, device="meta")
                    )
                    if proj
                    else None
                ),
                pre_expert_norm=SimpleNamespace(eps=1e-5),
                _fuse_ag_norm_quant=lambda hidden_states: fused,
            )

        comm = SimpleNamespace(has_multicast=True, world_size=8)
        for layer, multicast, expected in (
            (moe(), True, True),
            (moe(fused=False), True, False),
            (moe(tp_size=2), True, False),
            (moe(proj=False), True, False),
            (moe(), False, False),
        ):
            with self.subTest(expected=expected, multicast=multicast):
                comm.has_multicast = multicast
                with (
                    mock.patch.object(muse_spark, "muse_workspace", return_value=comm),
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=(10, 0)
                    ),
                    mock.patch.object(
                        muse_spark.glue, "sliced_projection_gpu", return_value=False
                    ),
                    mock.patch.object(
                        muse_spark,
                        "gemm_ag_supported",
                        side_effect=lambda comm, x, weight, pooler: comm.has_multicast,
                    ) as supported,
                    mock.patch.object(
                        muse_spark, "prebuild_gemm_ag_norm_fp4_quant"
                    ) as build,
                ):
                    self.assertEqual(muse_spark.prebuild_ag_norm_quant(layer), expected)
                if expected:
                    build.assert_called_once_with(comm, n=4096, eps=1e-5)
                    # The forward's own rule, asked for one row.
                    self.assertEqual(supported.call_args.args[1].shape, (1, 8))
                    self.assertTrue(supported.call_args.kwargs["pooler"])
                else:
                    build.assert_not_called()

    def test_muse_spark_verify_attention_is_prebuilt_only_for_dflash(self):
        """The fused verify attention builds its module and per-theta frequency rows
        (a device-to-host read) before capture, for DFlash only; afterwards the
        frequency row of a sliding layer is a cache hit."""
        from sglang.kernels.ops.attention import muse_spark_verify_sm90 as verify_sm90
        from sglang.srt.models import muse_spark

        def attention(fused, sliding, theta):
            return SimpleNamespace(
                _fused_attn=fused,
                _fused_sliding=sliding,
                _fused_cfg={"rope_theta": theta},
            )

        layers = [
            SimpleNamespace(self_attn=attention(True, True, 10000.0)),
            SimpleNamespace(self_attn=attention(True, False, 5e6)),
            SimpleNamespace(self_attn=attention(True, True, 10000.0)),
            SimpleNamespace(self_attn=attention(False, True, 1234.0)),
        ]
        for algorithm, expected in ((None, 0), ("EAGLE", 0), ("DFLASH", 3)):
            with self.subTest(algorithm=algorithm):
                with (
                    mock.patch(
                        "sglang.srt.runtime_context.get_spec",
                        return_value=SimpleNamespace(speculative_algorithm=algorithm),
                    ),
                    mock.patch.object(torch.cuda, "current_device", return_value=0),
                    mock.patch.object(verify_sm90, "prebuild") as prebuild,
                ):
                    self.assertEqual(
                        muse_spark.prebuild_verify_attention(layers), expected
                    )
                if expected:
                    prebuild.assert_called_once_with(torch.device("cuda", 0), [10000.0])
                else:
                    prebuild.assert_not_called()

        theta = 123456.0
        with mock.patch.object(verify_sm90, "_mod") as build_module:
            verify_sm90.prebuild(torch.device("cpu"), [theta])
        build_module.assert_called_once_with(torch.device("cpu"))
        try:
            rebuilt = AssertionError("frequency row rebuilt")
            with mock.patch.object(torch, "arange", side_effect=rebuilt):
                row = verify_sm90._freq(torch.device("cpu"), theta)
            self.assertEqual(len(row), 128)
        finally:
            verify_sm90._FREQ.pop(theta, None)

    def test_muse_spark_eager_prefill_kernels_are_built_before_serving(self):
        """A restored start runs no eager prefill before its first request: the
        extend attention module and the embedding norm's kernel are built in the
        first-request step, on the Hopper path only."""
        from sglang.kernels.ops.attention import muse_spark_extend_sm90 as extend_sm90
        from sglang.srt.models import muse_spark

        layers = [
            SimpleNamespace(self_attn=SimpleNamespace(_fused_attn=fused))
            for fused in (True, True, False)
        ]
        embed_tokens = SimpleNamespace(weight=torch.zeros(2, 8))
        embed_norm = mock.Mock(hidden_size=8)
        for hopper, expected in ((False, 0), (True, 2)):
            with self.subTest(hopper=hopper):
                embed_norm.reset_mock()
                with (
                    mock.patch.object(torch.cuda, "current_device", return_value=0),
                    mock.patch.object(extend_sm90, "prebuild") as prebuild,
                ):
                    built = muse_spark.prebuild_eager_prefill(
                        layers=layers,
                        embed_tokens=embed_tokens,
                        embed_norm=embed_norm,
                        hopper_kernels=hopper,
                    )
                self.assertEqual(built, expected)
                if expected:
                    prebuild.assert_called_once_with(torch.device("cuda", 0))
                    (row,), _ = embed_norm.call_args
                    self.assertEqual(tuple(row.shape), (1, 8))
                else:
                    prebuild.assert_not_called()
                    embed_norm.assert_not_called()


# (file, function, first, then): in the function's source, ``then`` follows ``first``.


if __name__ == "__main__":
    unittest.main()
