import pickle
import subprocess
import sys
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestParentLazyImports(unittest.TestCase):
    """Guard startup import boundaries and lazy registry contracts."""

    def test_server_args_and_engine_defer_heavy_modules(self):
        code = (
            "import json, sys; "
            "from sglang.srt.server_args import ServerArgs; "
            "from sglang.srt.entrypoints import engine; "
            "bad = [m for m in ("
            "'transformers', 'torch._inductor', 'flashinfer', 'fastapi', "
            "'uvicorn', 'redis', 'botocore'"
            ") if m in sys.modules]; "
            "print(json.dumps({'bad': bad, 'has_engine': engine.Engine is not None}))"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        self.assertIn('"bad": []', out)
        self.assertIn('"has_engine": true', out)

    def test_engine_spawn_trampolines_are_picklable(self):
        from sglang.srt.entrypoints import engine

        for fn in (
            engine._lazy_run_scheduler_process,
            engine._lazy_run_scheduler_process_with_init_pipe,
            engine._lazy_run_detokenizer_process,
            engine._lazy_run_data_parallel_controller_process,
        ):
            self.assertIs(pickle.loads(pickle.dumps(fn)), fn)

    def test_lazy_config_and_quantization_registries_preserve_keys(self):
        from sglang.srt.hf_transformers.common import (
            _AUTOCONFIG_ONLY_SPECS,
            _CONFIG_REGISTRY,
            _LAZY_CONFIG_SPECS,
            ensure_config_registered,
        )
        from sglang.srt.layers.quantization import QUANTIZATION_METHODS

        for key in (
            "qwen3_next",
            "deepseek_v4",
            "hy_v4_vl",
            "qwen3_5_moe",
            "gemma4_unified",
            "clover_moe",
        ):
            self.assertIn(key, _CONFIG_REGISTRY)
        # Cross-platform quantization methods (avoid platform-gated keys like gptq/mxfp4).
        for key in ("fp8", "modelopt_fp4", "awq", "w8a8_int8"):
            self.assertIn(key, QUANTIZATION_METHODS)

        # Every top-level config exported by all_configs must remain registered lazily.
        from transformers import PretrainedConfig

        from sglang.srt.configs import all_configs

        # Nested sub-configs exported by all_configs that are not top-level AutoConfig keys.
        subconfig_only_model_types = {
            "hy_v4_vl_vision",
            "moonvit",
            "step3_text",
            "step3_vision_encoder",
        }
        for attr_name in dir(all_configs):
            val = getattr(all_configs, attr_name)
            if (
                isinstance(val, type)
                and issubclass(val, PretrainedConfig)
                and val is not PretrainedConfig
                and getattr(val, "model_type", None)
                and val.model_type not in subconfig_only_model_types
            ):
                self.assertTrue(
                    val.model_type in _CONFIG_REGISTRY
                    or val.model_type in _AUTOCONFIG_ONLY_SPECS,
                    f"Missing lazy config registration for {attr_name} (model_type={val.model_type!r})",
                )

        # Every lazy config spec key matches its resolved config class's model_type.
        for key in _LAZY_CONFIG_SPECS:
            cls = _CONFIG_REGISTRY[key]
            self.assertEqual(cls.model_type, key)

        # Self-registering model_types that previously ran at import time via
        # AutoConfig.register must still be resolved on demand by ensure_config_registered.
        for model_type in (
            "cohere2_moe",
            "lfm2",
            "lfm2_moe",
            "lfm2_vl",
            "muse_spark",
            "qwen3_asr",
            "unlimited_ocr",
            "unlimited-ocr",
            "zaya",
        ):
            self.assertIn(model_type, _AUTOCONFIG_ONLY_SPECS)
            ensure_config_registered(model_type)

    def test_lazy_quantization_registry_supports_patch_dict(self):
        from sglang.srt.layers.quantization import QUANTIZATION_METHODS

        sentinel = object()
        with mock.patch.dict(QUANTIZATION_METHODS, {"_test_dummy_quant": sentinel}):
            self.assertIs(QUANTIZATION_METHODS["_test_dummy_quant"], sentinel)
        self.assertNotIn("_test_dummy_quant", QUANTIZATION_METHODS)

    def test_explicit_autoconfig_registration_is_not_overwritten(self):
        from transformers import AutoConfig, PretrainedConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        from sglang.srt.hf_transformers.common import (
            _CONFIG_REGISTRY,
            ensure_config_registered,
        )

        class _CustomOverrideConfig(PretrainedConfig):
            model_type = "kimi_k2"

        key = "kimi_k2"
        had_extra = key in CONFIG_MAPPING._extra_content
        prev_extra = CONFIG_MAPPING._extra_content.get(key)
        was_registered = key in _CONFIG_REGISTRY._registered
        try:
            _CONFIG_REGISTRY._registered.discard(key)
            AutoConfig.register(key, _CustomOverrideConfig, exist_ok=True)
            self.assertIs(CONFIG_MAPPING[key], _CustomOverrideConfig)
            ensure_config_registered(key)
            self.assertIs(CONFIG_MAPPING[key], _CustomOverrideConfig)
        finally:
            if had_extra:
                CONFIG_MAPPING._extra_content[key] = prev_extra
            else:
                CONFIG_MAPPING._extra_content.pop(key, None)
            if was_registered:
                _CONFIG_REGISTRY._registered.add(key)
            else:
                _CONFIG_REGISTRY._registered.discard(key)

    def test_video_decoder_backend_patch_overrides_lazy_cache(self):
        from sglang.srt.utils import video_decoder

        with mock.patch.object(video_decoder, "_BACKEND", "decord"):
            self.assertEqual(video_decoder._get_backend(), "decord")
        with mock.patch.multiple(
            video_decoder,
            _BACKEND="torchcodec",
            VideoDecoder=object,
            create=True,
        ):
            self.assertEqual(video_decoder._get_backend(), "torchcodec")
            self.assertIs(video_decoder._get_video_decoder_cls(), object)

    def test_cp_tp_group_sharing_hook_mambaish_config_patchable(self):
        from sglang.srt.arg_groups import cp_tp_group_sharing_hook as hook

        with mock.patch.object(hook, "mambaish_config", return_value=None) as patched:
            self.assertIs(hook.mambaish_config, patched)


if __name__ == "__main__":
    unittest.main()
