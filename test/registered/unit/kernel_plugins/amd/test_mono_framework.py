"""CPU contracts of the monokernel registry, checks, routing, coverage and copies."""

import inspect
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from msgspec.structs import replace

from sglang.kernels.plugin_kernels.amd import spec as registry
from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
    ShapeKey,
    StepMetadata,
)
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.amd import binding
from sglang.srt.kernel_plugins.amd.binding import (
    MAX_DEADLINE_S,
    covered_capture_sizes,
    deadline_s,
    features_in_use,
    monokernel_disable_reasons,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

ARCH = "FakeMonoForCausalLM"
BACKEND = registry.BACKEND
WIDTHS = (1, 2, 4, 6, 12)


class FakeBuilt:
    """Record routed steps to test state isolation."""

    def __init__(self):
        self.steps = []

    def forward(self, plan, input_ids, positions, forward_batch, input_embeds=None):
        plan.state["layers"] = plan.state.get("layers", 0) + 1
        self.steps.append((plan.key.rows, dict(plan.state)))
        return "mono"


def _load_tensor(copies, model, name, tensor):
    if name.endswith("shared.weight"):
        copies["shared expert", name] = tensor.clone()


SPEC = MonoSpec(
    name="fake",
    devices={
        "gfx950": DeviceLimits(widths=WIDTHS, tp_sizes=(2, 4), resident_blocks=256)
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        server_args={"kv_cache_dtype": frozenset({"fp8_e4m3"})},
        hf_config={"model_type": "fake"},
        env={"SGLANG_DSPARK_EMBED_IN_GRAPH": True},
    ),
    numerics=Numerics(kind=NumericsKind.BITWISE),
    config_disable_reasons=lambda cfg, hf: (
        ["context_length too long"] if cfg.context_length == 7 else []
    ),
    model_disable_reasons=lambda model, hf, copies: [],
    build=lambda model, hf, ctx: FakeBuilt(),
    api_version=registry.MONOKERNEL_API_VERSION,
    load_tensor=_load_tensor,
)
OLD_SPEC = replace(SPEC, api_version=registry.MONOKERNEL_API_VERSION - 1)


def _refuse_unchecked(model, hf, copies):
    raise AssertionError("the model checks ran on another model")


# a spec whose model checks fail on any model they should never see
UNCHECKED = replace(
    SPEC,
    model_disable_reasons=lambda model, hf, copies: (
        _refuse_unchecked(model, hf, copies) if hf.model_type != "fake" else []
    ),
)
# a DSpark draft at 2 draft tokens with anchor sampling: 1-token blocks
ONE_TOKEN_DRAFT = replace(SPEC, tokens_per_request=lambda model: 1)


def server_args(**kw):
    defaults = {
        "model_path": "dummy",
        "tp_size": 4,
        "kv_cache_dtype": "fp8_e4m3",
        "enable_amd_monokernel": True,
    }
    return ServerArgs(**{**defaults, **kw})


def reasons_for(cfg, arch=ARCH, isa="gfx950", model_type="fake"):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[arch], model_type=model_type),
        dtype="bfloat16",
    )
    return monokernel_disable_reasons(
        cfg=cfg, backend=BACKEND, model_config=model_config, isa=isa
    )


def batch(mode, bs, rows):
    return SimpleNamespace(
        forward_mode=ForwardMode[mode.upper()],
        batch_size=bs,
        input_ids=torch.zeros(rows, dtype=torch.int64),
    )


def install(
    *, archs, lookups=None, is_load_observed=False, model_type="fake", backend=BACKEND
):
    """install_monokernel_forward on an Lm, as rank 0 of two whose gathered lookups
    are lookups, or as the only rank."""
    lm = Lm()
    if is_load_observed:
        lm._mono_copies = {}  # what monokernel_weights_iterator leaves on the model
    gather = {"return_value": lookups} if lookups else {"side_effect": lambda x: [x]}
    gpu = SimpleNamespace(multi_processor_count=256, gpu_subslice_count=256)
    with (
        patch.object(binding, "_backend", return_value=backend),
        patch.object(binding, "_device_module", return_value=torch.cuda),
        patch.object(binding, "device_isa", return_value="gfx950"),
        patch.object(binding, "_gather_tp", **gather),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "get_device_properties", return_value=gpu),
        patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        binding.install_monokernel_forward(
            model=lm,
            hf_config=SimpleNamespace(architectures=archs, model_type=model_type),
            capture_tail_hooks=[],
        )
    return lm


def runner(*, capture_bs, is_draft_worker=False):
    """A decode CUDA graph runner, as the capture tail hook sees it."""
    return SimpleNamespace(
        capture_bs=capture_bs,
        model_runner=SimpleNamespace(is_draft_worker=is_draft_worker),
    )


class Lm(torch.nn.Module):
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return "normal"


def switched(mode="decode", tokens=1, spec=SPEC):
    """Build a fake model whose steps of this mode and tokens per request route."""
    lm, built = Lm(), FakeBuilt()
    served = binding._served_keys(mode=mode, widths=WIDTHS, tokens=tokens)
    binding._install_forward(model=lm, built=built, served=served, spec=spec)
    return lm, built


class TestMonokernelFramework(CustomTestCase):
    def setUp(self):
        registry_patch = patch.dict(registry._REGISTRY, clear=True)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)
        # the tests stub torch.cuda: keep the binding on it on hosts with an XPU
        device_patch = patch.object(binding, "_device_module", return_value=torch.cuda)
        device_patch.start()
        self.addCleanup(device_patch.stop)
        registry.register(backend=BACKEND, architecture=ARCH, path=f"{__name__}:SPEC")
        registry.register(
            backend=BACKEND, architecture="Unchecked", path=f"{__name__}:UNCHECKED"
        )

    def test_find_spec_refuses_with_a_reason(self):
        register = partial(registry.register, backend=BACKEND)
        register(architecture="Broken", path="no_such_module:SPEC")
        register(architecture="Old", path=f"{__name__}:OLD_SPEC")
        find = partial(registry.find_spec, backend=BACKEND)
        self.assertIs(find(architectures=[ARCH], isa="gfx950")[0], SPEC)
        version = registry.MONOKERNEL_API_VERSION
        api = f"API version {version - 1}; this SGLang requires version {version}"
        for archs, isa, why in (
            ([ARCH], "gfx942", "has no spec"),
            (["Other"], "gfx950", "has no spec"),
            (["Broken"], "gfx950", "does not import: ModuleNotFoundError"),
            (["Old"], "gfx950", api),
        ):
            with self.subTest(archs=archs, isa=isa):
                spec, reason = find(architectures=archs, isa=isa)
                self.assertIsNone(spec)
                self.assertIn(why, reason)
        spec, reason = registry.find_spec(
            backend="nope", architectures=[ARCH], isa="gfx950"
        )
        self.assertIsNone(spec)
        self.assertIn("no monokernel backend 'nope' is registered", reason)
        self.assertIn(repr(BACKEND), reason)  # the registered ones are listed

    def test_a_backend_has_one_spec_an_architecture(self):
        # Repeated registration must not silently replace another plugin's spec.
        registry.register(backend=BACKEND, architecture=ARCH, path=f"{__name__}:SPEC")
        with self.assertRaises(ValueError):
            registry.register(backend=BACKEND, architecture=ARCH, path="other:SPEC")
        self.assertIs(
            registry.find_spec(backend=BACKEND, architectures=[ARCH], isa="gfx950")[0],
            SPEC,
        )

    def test_features_in_use_are_refused_unless_accepted(self):
        # every probe is off at SGLang's defaults: one stuck on refuses every server
        self.assertEqual(features_in_use(ServerArgs(model_path="dummy")), set())
        _, reasons = reasons_for(server_args(pp_size=2, speculative_algorithm="DSPARK"))
        self.assertEqual(len(reasons), 1, reasons)  # SPEC accepts speculative decoding
        self.assertIn(Feature.PIPELINE_PARALLEL.value, reasons[0])

    def test_every_refusal_reason_is_listed(self):
        with envs.SGLANG_DSPARK_EMBED_IN_GRAPH.override(False):
            spec, reasons = reasons_for(
                server_args(
                    tp_size=8,
                    kv_cache_dtype="auto",
                    enable_eplb=True,
                    context_length=7,
                    watchdog_timeout=6,
                ),
                model_type="other",
            )
        self.assertIs(spec, SPEC)
        for want in (
            "tp_size 8",
            "kv_cache_dtype 'auto'",
            "config.model_type 'other'",
            "SGLANG_DSPARK_EMBED_IN_GRAPH False",
            "EPLB",
            "context_length",
            "--watchdog-timeout",
        ):
            self.assertTrue(any(want in r for r in reasons), (want, reasons))
        self.assertEqual(reasons_for(server_args())[1], [])
        # a spec whose requirements state every check it needs has no config hook
        bare = replace(SPEC, config_disable_reasons=None)
        with patch.object(binding, "find_spec", return_value=(bare, "")):
            self.assertEqual(reasons_for(server_args(context_length=7))[1], [])
        self.assertIsNone(reasons_for(server_args(), arch="Other")[0])
        self.assertEqual(
            reasons_for(server_args(), isa=None), (None, ["no GPU is visible"])
        )

    def test_exact_modes_take_only_bitwise_specs(self):
        modes = {"enable_deterministic_inference": True, "rl_on_policy_target": "fsdp"}
        self.assertEqual(reasons_for(server_args(**modes))[1], [])  # SPEC is BITWISE
        tolerance = replace(
            SPEC,
            numerics=Numerics(kind=NumericsKind.TOLERANCE, bounds={"k1.q.rel": 5e-3}),
        )
        with patch.object(binding, "find_spec", return_value=(tolerance, "")):
            _, reasons = reasons_for(server_args(**modes))
        for flag in ("--enable-deterministic-inference", "--rl-on-policy-target"):
            self.assertTrue(any(flag in r for r in reasons), (flag, reasons))

    def test_capture_sizes_are_the_widths_up_to_the_largest(self):
        # decode: rows are requests
        sizes = covered_capture_sizes(
            widths=WIDTHS, tokens_per_request=1, sizes=[1, 2, 3, 4, 8, 16, 32]
        )
        self.assertEqual(sizes, [1, 2, 4, 6, 12, 16, 32])
        # verify at 6 tokens a request: widths 6 and 12 are 1 and 2 requests
        sizes = covered_capture_sizes(
            widths=WIDTHS, tokens_per_request=6, sizes=[1, 2, 3, 4, 8]
        )
        self.assertEqual(sizes, [1, 2, 3, 4, 8])

    def test_handle_monokernel_preserves_exact_decode_sizes_when_padding_disabled(self):
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[ARCH], model_type="fake"),
            dtype="bfloat16",
        )
        exact_graph = with_phase(
            default_cuda_graph_config(),
            Phase.DECODE,
            backend=Backend.FULL,
            bs=list(range(1, 13)),
            max_bs=12,
        )
        for disable_padding, want_bs in (
            (True, list(range(1, 13))),
            (False, [1, 2, 4, 6, 12]),
        ):
            with self.subTest(disable_cuda_graph_padding=disable_padding):
                sa = server_args(disable_cuda_graph_padding=disable_padding)
                declare_resolution(sa, "cuda_graph_hook", cuda_graph_config=exact_graph)
                with (
                    patch.object(binding, "model_config_of", return_value=model_config),
                    patch.object(binding, "device_isa", return_value="gfx950"),
                ):
                    binding.handle_monokernel(sa)
                self.assertEqual(
                    resolving_view(sa).cuda_graph_config.decode.bs, want_bs
                )

    def test_the_switch_routes_by_graph_key(self):
        lm, _ = switched()
        # SGLang's graph runners choose what to pass from the forward's parameters
        self.assertEqual(inspect.signature(lm.forward), inspect.signature(Lm().forward))
        x = torch.zeros(1)
        self.assertEqual(lm(x, None, batch("decode", 2, 2)), "mono")
        verify, _ = switched(mode="target_verify", tokens=6)
        self.assertEqual(
            verify(x, None, forward_batch=batch("target_verify", 2, 12)), "mono"
        )
        # a speculative server's target runs verify steps only
        self.assertEqual(verify(x, None, batch("decode", 6, 6)), "normal")
        for normal in (
            batch("decode", 3, 3),  # a width not built
            batch("decode", 64, 64),  # over the largest width
            batch("target_verify", 2, 7),  # uneven rows a request
            batch("extend", 2, 9),
        ):
            self.assertEqual(lm(x, None, normal), "normal")

    def test_each_forward_has_its_own_plan_state(self):
        # Reusing a plan would leak layer state into the next forward.
        lm, built = switched()
        for _ in range(2):
            lm(torch.zeros(1), None, batch("decode", 2, 2))
        self.assertEqual(built.steps, [(2, {"layers": 1}), (2, {"layers": 1})])

    def test_only_routed_steps_skip_the_metadata_a_spec_never_reads(self):
        schedule = StepMetadata.LOW_RATIO_DECODE_SCHEDULE
        lm, _ = switched(spec=replace(SPEC, unread_metadata=frozenset({schedule})))
        self.assertTrue(binding.is_metadata_unread(lm, batch("decode", 2, 2), schedule))
        # a width not built runs the standard forward, which reads it
        self.assertFalse(
            binding.is_metadata_unread(lm, batch("decode", 3, 3), schedule)
        )
        reads_all, _ = switched()
        without_monokernels = Lm()
        for model in (reads_all, without_monokernels):
            self.assertFalse(
                binding.is_metadata_unread(model, batch("decode", 2, 2), schedule)
            )

    def test_the_weights_iterator_passes_weights_through_and_keeps_copies(self):
        iterator = binding.monokernel_weights_iterator
        model, other = torch.nn.Module(), torch.nn.Module()
        model.config = SimpleNamespace(architectures=[ARCH])
        other.config = SimpleNamespace(architectures=["Other"])
        weights = [
            ("layers.0.shared.weight", torch.ones(16, dtype=torch.uint8)),
            ("layers.0.other.weight", torch.ones(16)),
        ]
        with (
            patch.object(binding, "_backend", return_value=BACKEND),
            patch.object(binding, "device_isa", return_value="gfx950"),
        ):
            watched = list(iterator(model=model, weights=iter(weights)))
            self.assertIs(iterator(model=other, weights=weights), weights)
        # Observing a weight must preserve its identity and checkpoint order.
        self.assertEqual(
            [(n, id(t)) for n, t in watched], [(n, id(t)) for n, t in weights]
        )
        self.assertEqual(
            list(model.__dict__["_mono_copies"]),
            [("shared expert", "layers.0.shared.weight")],
        )
        with patch.object(binding, "_backend", return_value=None):
            self.assertIs(iterator(model=model, weights=weights), weights)

    def test_a_load_path_that_skips_the_observer_is_refused(self):
        # the layered, dummy and remote loaders never call monokernel_weights_iterator:
        # the spec would build without its weight copies
        with self.assertRaisesRegex(ValueError, "monokernel_weights_iterator"):
            install(archs=[ARCH])

    def test_a_one_token_draft_block_is_a_verify_step(self):
        # the step mode follows speculation: a mode guessed from 1 token a request
        # served decode keys, and the draft's verify steps never routed
        registry.register(
            backend=BACKEND, architecture="Draft", path=f"{__name__}:ONE_TOKEN_DRAFT"
        )
        publish(
            ServerArgs(
                model_path="dummy",
                enable_amd_monokernel=True,
                speculative_algorithm="DSPARK",
                speculative_num_draft_tokens=2,
                disable_cuda_graph=True,
            ),
            role="test",
        )
        self.addCleanup(reset_context)
        lm = install(archs=["Draft"], is_load_observed=True)
        self.assertEqual(lm(torch.zeros(1), None, batch("target_verify", 2, 2)), "mono")

    def test_another_models_draft_keeps_its_forward(self):
        # another target's draft shares the architecture but not the spec's
        # hf_config: it keeps its forward instead of reaching the model checks
        lm = install(archs=["Unchecked"], is_load_observed=True, model_type="other")
        self.assertNotIn("forward", vars(lm))

    def test_an_eagle_chain_draft_runs_decode_steps_on_xpu_only(self):
        # an EAGLE / NEXTN drafter's loop runs decode steps of one token a request: the
        # XPU plugin serves them; the other backends keep the verify keys, as before
        publish(
            ServerArgs(
                model_path="dummy",
                enable_amd_monokernel=True,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
                disable_cuda_graph=True,
            ),
            role="test",
        )
        self.addCleanup(reset_context)
        for backend, decode, verify in (
            (BACKEND, "normal", "mono"),
            ("xpu", "mono", "normal"),
        ):
            with self.subTest(backend=backend):
                registry.register(
                    backend=backend,
                    architecture="Draft",
                    path=f"{__name__}:ONE_TOKEN_DRAFT",
                )
                lm = install(archs=["Draft"], is_load_observed=True, backend=backend)
                self.assertEqual(
                    lm(torch.zeros(1), None, batch("decode", 2, 2)), decode
                )
                self.assertEqual(
                    lm(torch.zeros(1), None, batch("target_verify", 2, 2)), verify
                )

    def test_a_chain_draft_serves_draft_extend_steps_on_xpu_only(self):
        # the draft extend step (the verified positions, draft-width rows a request)
        # routes on a backend whose plugin runs it; elsewhere it keeps the model's
        # forward, as before
        publish(
            ServerArgs(
                model_path="dummy",
                enable_amd_monokernel=True,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
                disable_cuda_graph=True,
            ),
            role="test",
        )
        self.addCleanup(reset_context)
        for backend, want in ((BACKEND, "normal"), ("xpu", "mono")):
            with self.subTest(backend=backend):
                registry.register(
                    backend=backend,
                    architecture="Draft",
                    path=f"{__name__}:ONE_TOKEN_DRAFT",
                )
                lm = install(archs=["Draft"], is_load_observed=True, backend=backend)
                # widths (1, 2, 4, 6, 12): 4 rows is 1 request, 12 rows is 3
                for bs, rows, route in ((1, 4, want), (3, 12, want), (2, 8, "normal")):
                    step = batch("draft_extend_v2", bs, rows)
                    self.assertEqual(lm(torch.zeros(1), None, step), route, (bs, rows))
                self.assertEqual(lm(torch.zeros(1), None, batch("decode", 2, 2)), want)
        # the draft's keys: a verify width other than the extend's is no key
        keys = binding._draft_extend_keys(backend="xpu", widths=WIDTHS, sizes={1, 2})
        self.assertEqual(
            sorted((k.forward_mode, k.batch_size, k.tokens_per_request) for k in keys),
            [("draft_extend", 1, 4)],
        )

    def test_every_rank_takes_the_same_lookup_branch(self):
        # every rank refuses together: one returning alone would hang its peers
        ours = (True, True, "", (SPEC.name, SPEC.api_version))
        with self.assertRaisesRegex(ValueError, "rank 1: broken"):
            install(archs=[ARCH], lookups=[ours, (False, True, "broken", None)])
        # ranks that load different specs (another plugin version) must not pair up
        other = (True, True, "", ("fake_v2", SPEC.api_version))
        with self.assertRaisesRegex(ValueError, "the ranks load different specs"):
            install(archs=[ARCH], lookups=[ours, other])
        # a model the backend registers no spec for keeps its forward on every rank
        lm = install(archs=["Other"], lookups=[(False, False, "none", None)] * 2)
        self.assertNotIn("forward", vars(lm))

    def test_the_decode_attention_backend_is_checked(self):
        # the steps a spec serves run on the decode backend, not the base one
        dsv4 = replace(
            SPEC,
            requires=replace(SPEC.requires, attention_backends=frozenset({"dsv4"})),
        )
        with patch.object(binding, "find_spec", return_value=(dsv4, "")):
            _, refused = reasons_for(
                server_args(attention_backend="dsv4", decode_attention_backend="triton")
            )
            _, accepted = reasons_for(
                server_args(attention_backend="triton", decode_attention_backend="dsv4")
            )
        self.assertTrue(any("decode attention backend 'triton'" in r for r in refused))
        self.assertEqual(accepted, [])
        # a draft runner may override it: the switch reads the backend each step runs
        # on before the plugin's first forward, with or without CUDA graphs
        # (the runner's stamp, the configured decode backend, accepted)
        for stamped, configured, ok in (
            ("triton", "dsv4", False),  # the runner's own backend wins
            (None, "dsv4", True),  # an unstamped runner runs the configured one
            ("dsv4", "triton", True),
        ):
            lm, built = switched(spec=dsv4)
            backend = SimpleNamespace(decode_attention_backend_str=stamped)
            with (
                self.subTest(stamped=stamped, configured=configured),
                patch.object(binding, "get_attn_backend", return_value=backend),
                patch.object(
                    binding, "attention_backends", return_value=("x", configured)
                ),
            ):
                step = batch("decode", 2, 2)
                if ok:
                    self.assertEqual(lm(torch.zeros(1), None, step), "mono")
                else:
                    with self.assertRaisesRegex(ValueError, "this runner's is"):
                        lm(torch.zeros(1), None, step)
                    self.assertEqual(built.steps, [])  # the plugin never ran

    def test_the_captured_graphs_decide_coverage(self):
        # the runner may capture fewer sizes than configured (alignment, the request
        # pool): configured 4 and 8 became a captured 2, which the spec does not serve
        served = frozenset(
            ShapeKey(forward_mode="decode", batch_size=bs, tokens_per_request=1)
            for bs in (4, 8)
        )
        check = binding._CaptureCheck(spec=SPEC, isa="gfx950", served=served)
        capturing = patch.object(torch.cuda, "is_current_stream_capturing")
        with capturing as is_capturing:
            is_capturing.return_value = False  # a warmup run is not a capture
            check(runner(capture_bs=[2]), None, batch("decode", 2, 2), 2)
            is_capturing.return_value = True
            with self.assertRaisesRegex(ValueError, "none of the 1 captured decode"):
                check(runner(capture_bs=[2]), None, batch("decode", 2, 2), 2)
        check = binding._CaptureCheck(spec=SPEC, isa="gfx950", served=served)
        with capturing:
            for bs in (2, 4):  # the check waits for every captured size
                check(runner(capture_bs=[2, 4]), None, batch("decode", bs, bs), bs)
        self.assertTrue(check.is_done)
        # a step pads up to a captured graph that holds it: only a served key past
        # the largest graph of its mode runs eagerly
        eager = binding._eager_keys(served=served, captured=check.captured.values())
        self.assertEqual([k.batch_size for k in eager], [8])

    def test_a_draft_runners_captures_are_not_checked(self):
        # the draft decode and draft extend runners run the model runner's capture tail
        # hooks too; their steps (1 token, or an extend) are not the served verify keys
        served = frozenset(
            ShapeKey(forward_mode="target_verify", batch_size=bs, tokens_per_request=4)
            for bs in (1, 2)
        )
        check = binding._CaptureCheck(spec=SPEC, isa="gfx950", served=served)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            for draft_step in (batch("decode", 1, 1), batch("draft_extend_v2", 1, 4)):
                check(runner(capture_bs=[1], is_draft_worker=True), None, draft_step, 1)
            self.assertFalse(check.is_done)
            self.assertEqual(check.captured, {})
            # the target's own runner is still checked
            with self.assertRaisesRegex(ValueError, "none of the 1 captured decode"):
                check(runner(capture_bs=[1]), None, batch("decode", 1, 1), 1)

    def test_the_runtime_reads_the_published_config(self):
        graphs = with_phase(default_cuda_graph_config(), Phase.DECODE, bs=[1, 2, 8])
        publish(
            ServerArgs(
                model_path="dummy",
                enable_amd_monokernel=True,
                speculative_algorithm="DSPARK",
                speculative_num_draft_tokens=6,
                cuda_graph_config=graphs,
            ),
            role="test",
        )
        self.addCleanup(reset_context)
        self.assertEqual(binding._backend(), BACKEND)
        mode, tokens = binding._server_step()
        self.assertEqual((mode, tokens), ("target_verify", 6))
        self.assertEqual(
            [
                (k.forward_mode, k.batch_size, k.rows)
                for k in binding._capture_keys(mode=mode, tokens=tokens)
            ],
            [
                ("target_verify", 1, 6),
                ("target_verify", 2, 12),
                ("target_verify", 8, 48),
            ],
        )

    def test_the_nvidia_megakernel_flag_selects_the_msa_backend(self):
        self.enterContext(
            patch.object(
                binding, "current_platform", SimpleNamespace(is_cuda=lambda: True)
            )
        )
        for field, backend in (
            ("enable_amd_monokernel", BACKEND),
            ("enable_megakernel", binding.MSA_BACKEND),
        ):
            with self.subTest(field=field):
                publish(ServerArgs(model_path="dummy", **{field: True}), role="test")
                self.assertEqual(binding._backend(), backend)
                reset_context()
        with patch.dict(
            registry._REGISTRY, {binding.MSA_BACKEND: {(ARCH, None): "x:y"}}
        ):
            self.assertTrue(binding.msa_serves([ARCH]))
            self.assertFalse(binding.msa_serves(["OtherForCausalLM"]))

    def test_the_legacy_spec_module_registers_into_the_same_registry(self):
        """The MSA plugin pinned in docker/Dockerfile imports
        sglang.srt.monokernels.spec; its specs must reach the registry the binding reads."""
        from sglang.srt.monokernels import spec as legacy

        self.assertIs(legacy.register, registry.register)
        self.assertIs(legacy.MonoSpec, MonoSpec)
        self.assertEqual(legacy.MONOKERNEL_API_VERSION, registry.MONOKERNEL_API_VERSION)

    def test_deadlines_stay_below_the_watchdog(self):
        self.assertEqual(deadline_s(None), MAX_DEADLINE_S)
        self.assertEqual(deadline_s(3600), MAX_DEADLINE_S)
        self.assertEqual(deadline_s(30), 15.0)


class _Scale:
    """A standalone provider that the registry can import without a GPU."""

    def __init__(self, weight):
        self.weight = weight

    def blocker(self, x):
        return None if x.dtype == self.weight.dtype else "dtype mismatch"

    def warm_up(self):
        self.factor = self.weight.item()

    def __call__(self, x):
        return x * self.factor


def _pack(weight, *, supported):
    if not supported:
        return "unsupported layout"
    weight.zero_()
    raise OSError("packing failed")


_NOT_A_FACTORY = 123


def _blank_refusal():
    return "   "


def _incomplete_handle():
    return lambda x: x


class TestStandaloneOperators(CustomTestCase):
    def setUp(self):
        from sglang.kernels.plugin_kernels.amd import operators

        self.ops = operators
        self.enterContext(patch.dict(operators._REGISTRY, clear=True))
        self.arch = SimpleNamespace(hip=SimpleNamespace(gcn_arch="test_isa"))
        self.enterContext(
            patch.object(operators, "current_arch", return_value=self.arch)
        )
        self.register = partial(
            operators.register, devices=frozenset({"test_isa"}), api_version=(1, 0)
        )

    def test_only_compatible_factories_can_load(self):
        """Require the same major API version and at least SGLang's minor version before import."""
        self.assertIn("registered", self.ops.unavailable("absent"))
        self.assertIn("registered", self.ops.prepare("absent"))
        path = "missing_provider:prepare_scale"
        self.register(name="scale", path=path)
        self.register(name="scale", path=path)
        with self.assertRaisesRegex(ValueError, "scale"):
            self.register(name="scale", path="other:prepare_scale")
        self.register(name="older", path=path, api_version=(0, 1))
        self.register(name="newer", path=path, api_version=(2, 1))
        with patch.object(self.ops, "OPERATOR_API_VERSION", (1, 1)):
            for name in ("older", "newer", "scale"):
                self.assertIn("API", self.ops.unavailable(name))
                self.assertIn("API", self.ops.prepare(name))
        self.assertIn("missing_provider", self.ops.unavailable("scale"))
        self.assertIn("missing_provider", self.ops.prepare("scale"))
        self.arch.hip = None
        self.assertIn("HIP", self.ops.unavailable("scale"))
        self.assertIn("HIP", self.ops.prepare("scale"))

    def test_register_rejects_malformed_metadata(self):
        """Reject malformed names, module paths, device sets, and API versions upfront."""
        for bad_name in ("", "  "):
            with self.assertRaises(ValueError):
                self.register(name=bad_name, path=f"{__name__}:_Scale")
        for bad_path in ("no_colon", "..rel:fn", "a..b:fn", "mod:not-an-id"):
            with self.assertRaises(ValueError):
                self.register(name="bad_path", path=bad_path)
        for bad_devices in ("test_isa", frozenset(), frozenset({""})):
            with self.assertRaises(ValueError):
                self.ops.register(
                    name="bad_devices",
                    path=f"{__name__}:_Scale",
                    devices=bad_devices,
                    api_version=(1, 0),
                )
        for bad_api in ((1,), (1, -1), (True, 0), "1.0"):
            with self.assertRaises(ValueError):
                self.ops.register(
                    name="bad_api",
                    path=f"{__name__}:_Scale",
                    devices=frozenset({"test_isa"}),
                    api_version=bad_api,
                )

    def test_prepared_calls_keep_their_own_weights(self):
        """The registry shares factory paths, never bound weights or device state."""
        self.register(name="scale", path=f"{__name__}:_Scale", api_version=(1, 1))
        self.assertIsNone(self.ops.unavailable("scale"))
        first = self.ops.prepare("scale", torch.tensor(2))
        second = self.ops.prepare("scale", torch.tensor(-3))
        self.arch.hip.gcn_arch = "other_isa"
        self.assertIn("other_isa", self.ops.unavailable("scale"))
        self.assertIn("other_isa", self.ops.prepare("scale", torch.tensor(5)))
        first.warm_up()
        second.warm_up()
        self.assertIsNone(first.blocker(torch.tensor(1)))
        self.assertEqual(first.blocker(torch.tensor(1.0)), "dtype mismatch")
        self.assertEqual(second(first(torch.tensor(7))).item(), -42)

    def test_only_refusal_allows_fallback(self):
        """An OSError from packing is fatal even if the same error at import is safe."""
        self.register(name="pack", path=f"{__name__}:_pack")
        weight = torch.ones(1)
        with self.assertLogs(self.ops.logger, level="WARNING"):
            refusal = self.ops.prepare("pack", weight, supported=False)
        self.assertEqual(refusal, "unsupported layout")
        self.assertEqual(weight.item(), 1)
        with self.assertRaisesRegex(OSError, "packing failed"):
            self.ops.prepare("pack", weight, supported=True)
        self.assertEqual(weight.item(), 0)

        self.register(name="non_callable", path=f"{__name__}:_NOT_A_FACTORY")
        with self.assertRaises(TypeError):
            self.ops.unavailable("non_callable")
        with self.assertRaises(TypeError):
            self.ops.prepare("non_callable")

        self.register(name="blank", path=f"{__name__}:_blank_refusal")
        with self.assertRaisesRegex(ValueError, "without a reason"):
            self.ops.prepare("blank")

        self.register(name="incomplete", path=f"{__name__}:_incomplete_handle")
        with self.assertRaisesRegex(TypeError, "Prepared"):
            self.ops.prepare("incomplete")


if __name__ == "__main__":
    unittest.main()
