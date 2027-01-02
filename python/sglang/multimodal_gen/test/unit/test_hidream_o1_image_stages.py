"""Derived properties of the HiDream-O1-Image stages.

The mrope grid, the hybrid attention mask and the clean-image -> velocity
reordering are closed forms derived from the reference implementation rather
than direct ports, so each one is pinned here against the property it was
derived from.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from einops import rearrange

from sglang.multimodal_gen.configs.cfg_policy import CFGBranch, CFGPolicy
from sglang.multimodal_gen.configs.models.dits.hidream_o1_image import (
    HiDreamO1ImageDitConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.hidream_o1_image import (
    HiDreamO1ImagePipelineConfig,
)
from sglang.multimodal_gen.configs.sample.hidream_o1_image import (
    _VARIANT_DEFAULTS,
    HiDreamO1ImageSamplingParams,
)
from sglang.multimodal_gen.registry import _get_config_info, get_model_info
from sglang.multimodal_gen.runtime.layers.attention.layer import LocalAttention
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import hidream_o1_image as hidream_dit
from sglang.multimodal_gen.runtime.models.dits.hidream_o1_image import _mixed_attention
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.hidream_o1_image import (
    HIDREAM_O1_MROPE_FIX_POINT,
    HIDREAM_O1_T_EPS,
    HiDreamO1ImageDenoisingStage,
    _attention_schedule,
    _maybe_attach_attention_schedule,
    _resolve_single_prompt,
    build_hidream_o1_attention_mask,
    build_hidream_o1_position_ids,
    patchify_pixels,
    unpatchify_pixels,
)

PATCH_SIZE = 32
CPU = torch.device("cpu")

# Flow shift the reference implementation trains and samples with; a named
# constant because the tests pin the UniPC contract against it.
HIDREAM_O1_FLOW_SHIFT = 3.0

noise_scale = _VARIANT_DEFAULTS["full"]["noise_scale_start"]


class TestHiDreamO1PositionIds(unittest.TestCase):
    def test_text_axes_count_up_from_zero(self) -> None:
        position_ids = build_hidream_o1_position_ids(
            text_len=7, h_patches=2, w_patches=3, device=CPU
        )
        expected = torch.arange(7).view(1, 1, -1).expand(3, 1, -1)
        self.assertTrue(torch.equal(position_ids[:, :, :7], expected))

    def test_image_grid_is_fix_point_plus_row_col(self) -> None:
        """Image tokens restart at the fix point as (t, row, col), row-major."""
        h_patches, w_patches = 2, 3
        position_ids = build_hidream_o1_position_ids(
            text_len=7, h_patches=h_patches, w_patches=w_patches, device=CPU
        )
        image = position_ids[:, 0, 7:] - HIDREAM_O1_MROPE_FIX_POINT
        rows = torch.arange(h_patches).repeat_interleave(w_patches)
        cols = torch.arange(w_patches).repeat(h_patches)

        self.assertTrue(torch.equal(image[0], torch.zeros(h_patches * w_patches)))
        self.assertTrue(torch.equal(image[1], rows))
        self.assertTrue(torch.equal(image[2], cols))

    def test_image_grid_is_prompt_length_invariant(self) -> None:
        """The "fix point" is what keeps the grid from shifting with prompt length.

        A regression that continued the text positions instead would still have
        the right shape and monotonic order, so only this comparison catches it.
        """
        short = build_hidream_o1_position_ids(
            text_len=5, h_patches=4, w_patches=4, device=CPU
        )
        long = build_hidream_o1_position_ids(
            text_len=61, h_patches=4, w_patches=4, device=CPU
        )
        self.assertTrue(torch.equal(short[:, 0, 5:], long[:, 0, 61:]))


class TestHiDreamO1AttentionMask(unittest.TestCase):
    def _visible(self, text_len: int, image_len: int) -> torch.Tensor:
        mask = build_hidream_o1_attention_mask(
            text_len=text_len, image_len=image_len, dtype=torch.float32, device=CPU
        )
        self.assertEqual(mask.shape, (1, 1, text_len + image_len, text_len + image_len))
        return mask[0, 0] == 0

    def test_prompt_rows_stay_causal(self) -> None:
        visible = self._visible(text_len=6, image_len=4)
        for row in range(5):
            self.assertTrue(bool(visible[row, : row + 1].all()), row)
            self.assertFalse(bool(visible[row, row + 1 :].any()), row)

    def test_last_prompt_row_and_image_rows_see_everything(self) -> None:
        """The timestep token is the last prompt token and joins the image span."""
        text_len, image_len = 6, 4
        visible = self._visible(text_len=text_len, image_len=image_len)
        self.assertTrue(bool(visible[text_len - 1 :].all()))

    def test_row_before_the_timestep_token_is_still_causal(self) -> None:
        """Guards the off-by-one in the full-attention span start."""
        text_len = 6
        visible = self._visible(text_len=text_len, image_len=4)
        self.assertFalse(bool(visible[text_len - 2, text_len - 1 :].any()))

    def test_mask_values_and_storage_layout(self) -> None:
        devices = [CPU]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            for dtype in (torch.bfloat16, torch.float32):
                for text_len, image_len in ((1, 8), (4, 4), (4, 7)):
                    with self.subTest(
                        device=device,
                        dtype=dtype,
                        text_len=text_len,
                        image_len=image_len,
                    ):
                        n = text_len + image_len
                        mask = build_hidream_o1_attention_mask(
                            text_len=text_len,
                            image_len=image_len,
                            device=device,
                            dtype=dtype,
                        )
                        rows = torch.arange(n, device=device)
                        hidden = (rows[:, None] < text_len - 1) & (
                            rows[None, :] > rows[:, None]
                        )
                        expected = torch.zeros_like(hidden, dtype=dtype).masked_fill_(
                            hidden, torch.finfo(dtype).min
                        )
                        self.assertTrue(torch.equal(mask[0, 0], expected))
                        pitch = n + (
                            -n % 8
                            if device.type == "cuda" and dtype == torch.bfloat16
                            else 0
                        )
                        self.assertEqual(mask.shape, (1, 1, n, n))
                        self.assertEqual(
                            mask.stride(), (n * pitch, n * pitch, pitch, 1)
                        )
                        self.assertEqual(
                            mask.untyped_storage().nbytes(),
                            n * pitch * mask.element_size(),
                        )


class TestHiDreamO1GraphInputs(unittest.TestCase):
    def test_exact_length_warmup_matches_mixed_attention(self) -> None:
        inputs = {
            "input_ids": torch.tensor([[8, 3, 42]]),
            "image_grid": (2, 3),
            "attention_mask": torch.empty(0, dtype=torch.bfloat16),
        }
        for text_len in (2, 7):
            with self.subTest(text_len=text_len):
                warm = HiDreamO1ImageDenoisingStage._graph_inputs_for_length(
                    inputs, text_len
                )
                self.assertEqual(
                    warm["input_ids"].tolist(), [[0] * (text_len - 1) + [42]]
                )
                self.assertTrue(
                    torch.equal(
                        warm["position_ids"],
                        build_hidream_o1_position_ids(
                            text_len=text_len, h_patches=2, w_patches=3, device=CPU
                        ),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        warm["attention_mask"],
                        build_hidream_o1_attention_mask(
                            text_len=text_len,
                            image_len=6,
                            dtype=torch.bfloat16,
                            device=CPU,
                        ),
                    )
                )

    def test_replay_keeps_layout_but_updates_prompt(self) -> None:
        from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
            _signature_kwargs,
        )

        batch = SimpleNamespace(
            height=64,
            width=96,
            is_warmup=False,
            sampling_params=SimpleNamespace(quality="lossless"),
        )
        model = Mock(patch_size=32)
        stage = HiDreamO1ImageDenoisingStage.__new__(HiDreamO1ImageDenoisingStage)
        runner = Mock(_signature=_signature_kwargs, entries={})
        call = dict(
            hidden_states=torch.zeros(1, 6, 4),
            timestep=torch.zeros(1),
            input_ids=torch.tensor([[2, 42]]),
            attention_mask=build_hidream_o1_attention_mask(
                text_len=2, image_len=6, dtype=torch.bfloat16, device=CPU
            ),
            position_ids=build_hidream_o1_position_ids(
                text_len=2, h_patches=2, w_patches=3, device=CPU
            ),
        )
        static = {
            name: call[name].clone() for name in ("position_ids", "attention_mask")
        }
        key = _signature_kwargs(dict(call, image_grid=(2, 3)))
        runner.entries[key] = SimpleNamespace(static_kwargs=static)
        with patch(
            f"{HiDreamO1ImageDenoisingStage.__module__}.get_forward_context",
            return_value=SimpleNamespace(forward_batch=batch),
        ):
            for token in (4, 8):
                call["input_ids"] = torch.tensor([[token, 42]])
                stage._bcg_run(runner, call, model)
                live = runner.call_args.kwargs
                self.assertIs(live["input_ids"], call["input_ids"])
                self.assertIs(live["position_ids"], static["position_ids"])
                self.assertIs(live["attention_mask"], static["attention_mask"])

            self.assertEqual(live["image_grid"], (2, 3))

            # A transposed grid has the same tensor shapes but different mRoPE.
            batch.height, batch.width = batch.width, batch.height
            call["position_ids"] = build_hidream_o1_position_ids(
                text_len=2, h_patches=3, w_patches=2, device=CPU
            )
            stage._bcg_run(runner, call, model)
            self.assertIs(runner.call_args.kwargs["position_ids"], call["position_ids"])
            self.assertEqual(runner.call_args.kwargs["image_grid"], (3, 2))

            batch.height, batch.width = 64, 96
            call["position_ids"] = build_hidream_o1_position_ids(
                text_len=2, h_patches=2, w_patches=3, device=CPU
            )
            batch.sampling_params.quality = "high"
            for compact in (False, True):
                with self.subTest(compact=compact):
                    inputs = dict(call, attention_mask=None) if compact else call
                    runner.reset_mock()
                    model.reset_mock()
                    stage._bcg_run(runner, inputs, model)
                    runner.assert_called_once()
                    model.assert_not_called()
                    mask = runner.call_args.kwargs["attention_mask"]
                    if compact:
                        self.assertIsNone(mask)
                    else:
                        self.assertIs(mask, static["attention_mask"])

            for quality, batch_size in (("exact", 1), ("lossless", 2), ("high", 2)):
                with self.subTest(quality=quality, batch_size=batch_size):
                    batch.sampling_params.quality = quality
                    call["input_ids"] = call["input_ids"].expand(batch_size, -1)
                    runner.reset_mock()
                    model.reset_mock()
                    stage._bcg_run(runner, call, model)
                    model.assert_called_once_with(**call)
                    runner.assert_not_called()
        runner.capture.assert_not_called()

    def test_warmup_at_capacity_preserves_existing_graph(self) -> None:
        stage = HiDreamO1ImageDenoisingStage.__new__(HiDreamO1ImageDenoisingStage)
        stage.server_args = Mock(bcg_text_buckets=(3, 5))
        stage.server_args.resolved_bcg_text_buckets.return_value = (3, 5)
        batch = SimpleNamespace(
            height=64,
            width=64,
            is_warmup=True,
            extra={},
            sampling_params=SimpleNamespace(quality="lossless"),
        )
        model = Mock(patch_size=32)
        runner = Mock(max_entries=1, entries={"resident": object()})
        runner._signature.return_value = "uncaptured"
        inputs = dict(
            hidden_states=torch.zeros(1, 4, 4),
            timestep=torch.zeros(1),
            input_ids=torch.tensor([[2, 42]]),
            position_ids=torch.zeros(3, 1, 6),
            attention_mask=torch.zeros(1, 1, 6, 6),
        )
        with patch(
            f"{HiDreamO1ImageDenoisingStage.__module__}.get_forward_context",
            return_value=SimpleNamespace(forward_batch=batch),
        ):
            self.assertIs(stage._bcg_run(runner, inputs, model), model.return_value)
        model.assert_called_once_with(**inputs)
        runner.assert_not_called()
        runner.capture.assert_not_called()


class TestHiDreamO1MaskedGQA(unittest.TestCase):
    def test_native_sdpa_keeps_kv_heads_and_mask(self):
        attention = LocalAttention.__new__(LocalAttention)
        torch.nn.Module.__init__(attention)
        attention.is_cross_attention = False
        attention.allow_cudnn_sdp = False
        attention.softmax_scale = 8**-0.5

        q = torch.randn(1, 9, 8, 8, dtype=torch.float64)
        k = torch.randn(1, 9, 2, 8, dtype=q.dtype)
        v = torch.randn_like(k)
        mask = build_hidream_o1_attention_mask(
            text_len=4,
            image_len=5,
            dtype=q.dtype,
            device=q.device,
        )
        real_sdpa = torch.nn.functional.scaled_dot_product_attention
        with (
            set_forward_context(0, None),
            patch(
                "torch.nn.functional.scaled_dot_product_attention", wraps=real_sdpa
            ) as sdpa,
        ):
            reference = attention(q, k, v, attn_mask=mask)
            legacy = sdpa.call_args
            actual = attention(q, k, v, attn_mask=mask, native_masked_gqa=True)
            native = sdpa.call_args
        self.assertEqual(legacy.args[1].shape[1], 8)
        self.assertEqual(native.args[1].shape[1], 2)
        self.assertEqual(native.args[2].shape[1], 2)
        self.assertTrue(native.kwargs["enable_gqa"])
        self.assertIs(native.kwargs["attn_mask"], mask)
        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-12)
        static = attention._new_bcg_output(
            q, k, v, attn_mask=mask, native_masked_gqa=True
        )
        self.assertEqual(static.shape, actual.shape)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3)),
        "requires SM90, SM100 or SM103",
    )
    def test_explicit_backend_and_other_requests_keep_the_original_path(self):
        module = hidream_dit.HiDreamO1Attention.__new__(hidream_dit.HiDreamO1Attention)
        torch.nn.Module.__init__(module)
        module._native_masked_gqa_heads = True
        module.attn = Mock(side_effect=lambda q, k, v, **unused: q)
        module.attn.allow_cudnn_sdp = False
        q = torch.zeros(1, 64, 32, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.empty(1, 64, 8, 128, device="cuda", dtype=q.dtype)
        mask = torch.zeros(1, 1, 64, 64, device="cuda", dtype=q.dtype)
        gate = hidream_dit.BitExactFusionGate("test grouped SDPA", per_signature=True)
        for quality, override, skip, batch, native in [
            ("lossless", None, None, 1, True),
            ("exact", None, None, 1, False),
            ("high", None, None, 1, True),
            ("lossless", "torch_sdpa", None, 1, False),
            ("lossless", None, object(), 1, False),
            ("lossless", None, None, 2, False),
        ]:
            with self.subTest(
                quality=quality, override=override, skip=skip, batch=batch
            ):
                module.attn.reset_mock()
                params = SimpleNamespace(
                    quality=quality,
                    attention_backend_override=override,
                    skip_softmax_params=skip,
                )
                with (
                    set_forward_context(
                        0, None, SimpleNamespace(sampling_params=params)
                    ),
                    patch.object(hidream_dit, "_HIDREAM_MASKED_GQA", gate),
                    torch.nn.attention.sdpa_kernel(
                        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION
                    ),
                ):
                    x = q.expand(batch, -1, -1, -1)
                    kv = k.expand(batch, -1, -1, -1)
                    module._masked_attention(x, kv, kv, mask)
                self.assertEqual(
                    any(
                        call.kwargs.get("native_masked_gqa", False)
                        for call in module.attn.call_args_list
                    ),
                    native,
                )


class TestHiDreamO1Patchify(unittest.TestCase):
    def test_patchify_matches_the_reference_rearrangement(self) -> None:
        """Patch order is row-major over (H W) with (C p1 p2) inside."""
        pixels = torch.arange(2 * 3 * 64 * 96, dtype=torch.float32).reshape(
            2, 3, 64, 96
        )
        expected = rearrange(
            pixels,
            "B C (H p1) (W p2) -> B (H W) (C p1 p2)",
            p1=PATCH_SIZE,
            p2=PATCH_SIZE,
        )
        self.assertTrue(torch.equal(patchify_pixels(pixels, PATCH_SIZE), expected))

    def test_unpatchify_inverts_patchify(self) -> None:
        pixels = torch.randn(2, 3, 64, 96)
        patches = patchify_pixels(pixels, PATCH_SIZE)
        restored = unpatchify_pixels(
            patches, channels=3, patch_size=PATCH_SIZE, h_patches=2, w_patches=3
        )
        self.assertTrue(torch.equal(restored, pixels))


class TestHiDreamO1Noise(unittest.TestCase):
    def test_seed_offset_is_one(self) -> None:
        """The reference draws noise from ``seed + 1`` on a CPU generator.

        The scale itself comes from the per-variant recipe table now, so the
        test passes the Dev variant's noise_scale_start explicitly. Dropping
        the offset would still produce a valid image, just a different one
        than every published sample, so nothing else would flag it.
        """
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.hidream_o1_image import (
            HiDreamO1ImageBeforeDenoisingStage,
        )

        stage = HiDreamO1ImageBeforeDenoisingStage.__new__(
            HiDreamO1ImageBeforeDenoisingStage
        )
        latents = stage._prepare_latents(
            seeds=[41],
            height=64,
            width=64,
            patch_size=PATCH_SIZE,
            channels=3,
            dtype=torch.float32,
            device=CPU,
            noise_scale=noise_scale,
        )

        def reference(seed: int) -> torch.Tensor:
            generator = torch.Generator("cpu").manual_seed(seed)
            noise = noise_scale * torch.randn((1, 3, 64, 64), generator=generator)
            return patchify_pixels(noise, PATCH_SIZE)

        self.assertTrue(torch.equal(latents, reference(42)))
        self.assertFalse(torch.equal(latents, reference(41)))


class TestHiDreamO1VelocityReorder(unittest.TestCase):
    """The denoising override guides ``x_pred`` and converts to velocity after.

    The reference guides the velocity of each branch instead. The two agree only
    because ``v = (x_pred - sample) / sigma`` is affine and both branches share
    ``sample`` and ``sigma``; if a future CFG formula stops being affine in the
    predictions, these cases go red.
    """

    def _combine(self, pos, neg, *, scale: float, cfg_parallel: bool):
        policy = CFGPolicy(
            branches=[
                CFGBranch("conditional", True, {}),
                CFGBranch("unconditional", False, {}),
            ]
        )
        batch = SimpleNamespace(cfg_normalization=0, guidance_rescale=0.0)
        return policy.combine(
            [pos, neg],
            batch,
            scale,
            HiDreamO1ImagePipelineConfig(),
            cfg_parallel=cfg_parallel,
        )

    def _assert_equivalent(self, *, cfg_parallel: bool) -> None:
        torch.manual_seed(0)
        sample = torch.randn(2, 8, 12, dtype=torch.float64)
        x_pos = torch.randn(2, 8, 12, dtype=torch.float64)
        x_neg = torch.randn(2, 8, 12, dtype=torch.float64)
        sigma = torch.tensor(0.37, dtype=torch.float64)
        scale = 5.0

        v_pos = (x_pos - sample) / sigma
        v_neg = (x_neg - sample) / sigma
        reference = -self._combine(v_pos, v_neg, scale=scale, cfg_parallel=cfg_parallel)

        x_guided = self._combine(x_pos, x_neg, scale=scale, cfg_parallel=cfg_parallel)
        ours = (sample - x_guided) / sigma

        torch.testing.assert_close(ours, reference)

    def test_serial_cfg_is_equivalent(self) -> None:
        self._assert_equivalent(cfg_parallel=False)

    def test_cfg_parallel_is_equivalent(self) -> None:
        self._assert_equivalent(cfg_parallel=True)


class TestHiDreamO1SchedulerContract(unittest.TestCase):
    """Pins the scheduler-side half of the clean-image -> velocity conversion.

    ``_run_denoising_step`` hands the scheduler ``(sample - x_pred) / sigma`` on
    the premise that ``convert_model_output`` is its exact inverse. That premise
    lives in FlowUniPCMultistepScheduler, so a diffusers-side change to the
    flow_prediction branch is what this guards -- not the stage itself.
    """

    def test_x_pred_survives_the_velocity_round_trip(self) -> None:
        scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=1000,
            shift=HIDREAM_O1_FLOW_SHIFT,
            prediction_type="flow_prediction",
            predict_x0=True,
            use_dynamic_shifting=False,
        )
        scheduler.set_timesteps(50, device=CPU)

        torch.manual_seed(0)
        sample = torch.randn(1, 4, 12)
        x_pred = torch.randn(1, 4, 12)

        for step_index in range(len(scheduler.timesteps)):
            with self.subTest(step_index=step_index):
                scheduler._step_index = step_index
                sigma = scheduler.sigmas[step_index].float()
                model_output = (sample - x_pred) / sigma.clamp_min(HIDREAM_O1_T_EPS)
                recovered = scheduler.convert_model_output(model_output, sample=sample)
                torch.testing.assert_close(recovered, x_pred)


class TestHiDreamO1Config(unittest.TestCase):
    def test_mrope_section_must_fit_the_interleaved_layout(self) -> None:
        """An h/w section too wide for its stride would be silently truncated."""
        arch_config = HiDreamO1ImageDitConfig().arch_config
        arch_config.__post_init__()  # the shipped (24, 20, 20) is accepted

        arch_config.mrope_section = (20, 24, 20)  # same sum, h runs off the end
        with self.assertRaises(ValueError):
            arch_config.__post_init__()

    def test_sequence_parallelism_is_refused(self) -> None:
        config = HiDreamO1ImagePipelineConfig()
        with self.assertRaisesRegex(ValueError, "cannot be sharded"):
            config.validate_server_args(SimpleNamespace(sp_degree=2))

    def test_multigpu_breakable_cuda_graph_is_refused(self) -> None:
        config = HiDreamO1ImagePipelineConfig()
        with self.assertRaisesRegex(ValueError, "require one GPU"):
            config.validate_server_args(
                SimpleNamespace(
                    sp_degree=1, enable_breakable_cuda_graph=True, num_gpus=2
                )
            )

    def test_weight_and_quantization_overrides_are_refused(self) -> None:
        """The loader reads only the base checkpoint, so overrides must not be dropped."""
        config = HiDreamO1ImagePipelineConfig()
        no_overrides = dict(
            sp_degree=1,
            enable_breakable_cuda_graph=False,
            transformer_weights_path=None,
            quantization=None,
            quantization_ignored_layers=None,
            component_paths={},
            component_weights_paths={},
            component_quantizations={},
        )
        for option, value, flag in (
            ("transformer_weights_path", "/ckpt/fp8", "--transformer-weights-path"),
            ("quantization", "fp8", "--quantization"),
            ("component_weights_paths", {"transformer": "/ckpt"}, "--component"),
            ("component_quantizations", {"transformer": "fp8"}, "--component"),
        ):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, flag):
                config.validate_server_args(
                    SimpleNamespace(**{**no_overrides, option: value})
                )

    def test_scheduler_overrides_are_refused(self) -> None:
        """The pipeline builds its own scheduler, so overrides must not be dropped."""
        for option, value, flag in (
            ("flow_shift", 5.0, "--flow-shift"),
            ("scheduler_class_override", "UniPCMultistepScheduler", "--scheduler"),
        ):
            config = HiDreamO1ImagePipelineConfig(**{option: value})
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, flag):
                config.validate_server_args(SimpleNamespace(sp_degree=1))

    def test_dynamic_batching_is_enabled(self) -> None:
        self.assertTrue(HiDreamO1ImagePipelineConfig().supports_dynamic_batching())

    def test_multi_prompt_is_refused(self) -> None:
        self.assertEqual(_resolve_single_prompt("a cat", field_name="prompt"), "a cat")
        self.assertEqual(
            _resolve_single_prompt(["a cat"], field_name="prompt"), "a cat"
        )
        with self.assertRaises(ValueError):
            _resolve_single_prompt(["a cat", "a dog"], field_name="prompt")


class TestHiDreamO1Registry(unittest.TestCase):
    """The checkpoint has no model_index.json, so resolution is registry-only.

    A typo in either registry entry falls through to the diffusers loader
    instead of raising, and the pattern key must be lowercase because the
    lookup lowercases the path before comparing.
    """

    def _assert_resolves(self, model_path: str) -> None:
        get_model_info.cache_clear()
        _get_config_info.cache_clear()

        info = get_model_info(model_path, backend="sglang")

        self.assertEqual(info.pipeline_cls.__name__, "HiDreamO1ImagePipeline")
        self.assertIs(info.pipeline_config_cls, HiDreamO1ImagePipelineConfig)
        self.assertIs(info.sampling_param_cls, HiDreamO1ImageSamplingParams)

    def test_registry_resolves_the_hf_model_id(self) -> None:
        self._assert_resolves("HiDream-ai/HiDream-O1-Image")

    def test_registry_resolves_a_local_directory(self) -> None:
        self._assert_resolves("/data/models/HiDream-O1-Image")

    def test_registry_resolves_an_hf_cache_snapshot(self) -> None:
        self._assert_resolves(
            "/root/.cache/huggingface/hub/"
            "models--HiDream-ai--HiDream-O1-Image/snapshots/abc123"
        )


class TestHiDreamO1MixedAttention(unittest.TestCase):
    def test_schedule_preserves_the_dense_cfg_branches(self) -> None:
        mask = torch.ones(1, 1, 4, 4)
        ids = torch.arange(4)
        policy = CFGPolicy(
            branches=[
                CFGBranch("positive", True, {"input_ids": ids, "attention_mask": mask}),
                CFGBranch(
                    "negative", False, {"input_ids": ids + 1, "attention_mask": mask}
                ),
            ]
        )
        early, boundary, late = _attention_schedule(policy, [1.0, 0.5, 0.25])
        self.assertIs(early, policy)
        self.assertIs(boundary, late)
        for original, compact in zip(early.branches, late.branches):
            self.assertIs(original.kwargs["attention_mask"], mask)
            self.assertIsNone(compact.kwargs["attention_mask"])
            self.assertIs(compact.kwargs["input_ids"], original.kwargs["input_ids"])
            self.assertEqual(compact.is_conditional, original.is_conditional)

    def test_split_grouped_attention_matches_the_dense_mask(self) -> None:
        generator = torch.Generator().manual_seed(7)
        for text_len in (1, 2, 11, 25):
            for kv_heads in (1, 4):
                with self.subTest(text_len=text_len, kv_heads=kv_heads):
                    image_len = 13
                    q, k, v = (
                        torch.randn(
                            2,
                            text_len + image_len,
                            heads,
                            16,
                            generator=generator,
                            dtype=torch.float64,
                        )
                        for heads in (4, kv_heads, kv_heads)
                    )
                    mask = build_hidream_o1_attention_mask(
                        text_len=text_len,
                        image_len=image_len,
                        dtype=q.dtype,
                        device=CPU,
                    )
                    expected = torch.nn.functional.scaled_dot_product_attention(
                        q.transpose(1, 2),
                        k.transpose(1, 2),
                        v.transpose(1, 2),
                        attn_mask=mask,
                        enable_gqa=kv_heads != 4,
                    ).transpose(1, 2)
                    actual = _mixed_attention(q, k, v, text_len - 1, 0.25)
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_attention_schedule_on_supported_cuda_devices(self) -> None:
        mask = torch.ones(1, 1, 4, 4)
        ids = torch.arange(4)
        policy = CFGPolicy(
            branches=[
                CFGBranch("positive", True, {"input_ids": ids, "attention_mask": mask}),
            ]
        )
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(
                quality="high",
                attention_backend_override=None,
                skip_softmax_params=None,
            ),
            sigmas=[1.0, 0.5, 0.25],
        )
        for hip, cap, expected in (
            (None, (10, 0), True),
            (None, (10, 3), True),
            (None, (9, 0), True),
            (None, (8, 0), False),
            ("6.3.0", (10, 3), False),
        ):
            with self.subTest(hip=hip, capability=cap):
                ctx = SimpleNamespace(
                    target_dtype=torch.bfloat16,
                    latents=SimpleNamespace(device=torch.device("cuda", 0)),
                    cfg_policy=policy,
                    timesteps=[0, 1, 2],
                    extra={},
                )
                with (
                    patch.object(torch.version, "hip", hip),
                    patch.object(torch.cuda, "get_device_capability", return_value=cap),
                ):
                    _maybe_attach_attention_schedule(batch, ctx)
                self.assertEqual("attention_schedule" in ctx.extra, expected)


class TestHiDreamO1HopperSM90Optimizations(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_qkv_qknorm_rope_bitexact_matches_reference(self) -> None:
        from sglang.kernels.ops.diffusion import (
            fused_qkv_qknorm_rope_bitexact,
            fused_rope_rotate_half_bitexact,
        )
        from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm

        torch.manual_seed(0)
        hq, hkv, head_dim, eps = 32, 8, 128, 1e-6
        q_norm = RMSNorm(head_dim, eps=eps).cuda().to(torch.bfloat16)
        k_norm = RMSNorm(head_dim, eps=eps).cuda().to(torch.bfloat16)
        q_weight = q_norm.weight.data.normal_(1.0, 0.2)
        k_weight = k_norm.weight.data.normal_(1.0, 0.2)

        for seq_len in (1049, 4121):
            with self.subTest(seq_len=seq_len):
                qkv = torch.randn(
                    1,
                    seq_len,
                    (hq + 2 * hkv) * head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                cos = torch.randn(
                    1, seq_len, head_dim, device="cuda", dtype=torch.bfloat16
                )
                sin = torch.randn(
                    1, seq_len, head_dim, device="cuda", dtype=torch.bfloat16
                )

                q_in, k_in, _ = qkv.split(
                    [hq * head_dim, hkv * head_dim, hkv * head_dim], dim=-1
                )
                q = q_norm(q_in.reshape(1, seq_len, hq, head_dim))
                k = k_norm(k_in.reshape(1, seq_len, hkv, head_dim))
                cos_b, sin_b = cos.unsqueeze(2), sin.unsqueeze(2)
                q_ref = fused_rope_rotate_half_bitexact(q, cos_b, sin_b)
                k_ref = fused_rope_rotate_half_bitexact(k, cos_b, sin_b)
                if torch.version.hip is None:
                    q_act, k_act = fused_qkv_qknorm_rope_bitexact(
                        qkv, q_weight, k_weight, cos, sin, hq, hkv, eps
                    )
                else:
                    # ROCm applies RoPE after the platform RMSNorm.
                    q_act, k_act = hidream_dit.qwen3_apply_rotary_pos_emb(
                        q, k, cos_b, sin_b
                    )
                self.assertTrue(torch.equal(q_act, q_ref))
                self.assertTrue(torch.equal(k_act, k_ref))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
        "requires Hopper SM90",
    )
    def test_sm90_fa3_mixed_attention_matches_fp64_reference_and_cuda_graph(
        self,
    ) -> None:
        torch.manual_seed(1)
        seq_len, hq, hkv, head_dim = 512, 32, 8, 128
        scale = head_dim**-0.5
        q = torch.randn(1, seq_len, hq, head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, seq_len, hkv, head_dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, seq_len, hkv, head_dim, device="cuda", dtype=torch.bfloat16)

        for num_causal in (0, 24):
            with self.subTest(num_causal=num_causal):
                out_fa3 = _mixed_attention(q, k, v, num_causal, scale)
                mask = build_hidream_o1_attention_mask(
                    text_len=num_causal + 1,
                    image_len=seq_len - (num_causal + 1),
                    dtype=torch.float64,
                    device=q.device,
                )
                ref64 = torch.nn.functional.scaled_dot_product_attention(
                    q.double().transpose(1, 2),
                    k.double().transpose(1, 2),
                    v.double().transpose(1, 2),
                    attn_mask=mask,
                    scale=scale,
                    enable_gqa=True,
                ).transpose(1, 2)
                rmse = ((out_fa3.double() - ref64) ** 2).mean().sqrt().item()
                self.assertLess(rmse, 2e-3)

        # Verify CUDA Graph capture and replay safety
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager = _mixed_attention(q, k, v, 24, scale)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _mixed_attention(q, k, v, 24, scale)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(captured, eager))


if __name__ == "__main__":
    unittest.main()
