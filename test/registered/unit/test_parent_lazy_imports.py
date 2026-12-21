import pickle
import subprocess
import sys
import unittest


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
            "print(json.dumps({'bad': bad, 'has_engine': hasattr(engine, 'Engine')}))"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        self.assertIn('"bad": []', out)
        self.assertIn('"has_engine": true', out)

    def test_engine_spawn_trampolines_are_picklable(self):
        from sglang.srt.entrypoints import engine

        for name in (
            "_lazy_run_scheduler_process",
            "_lazy_run_scheduler_process_with_init_pipe",
            "_lazy_run_detokenizer_process",
            "_lazy_run_data_parallel_controller_process",
        ):
            fn = getattr(engine, name)
            self.assertIs(pickle.loads(pickle.dumps(fn)), fn)

    def test_lazy_config_and_quantization_registries_preserve_keys(self):
        from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
        from sglang.srt.layers.quantization import QUANTIZATION_METHODS

        for key in ("qwen3_next", "deepseek_v4", "hy_v4_vl", "qwen3_5_moe", "gemma4_unified"):
            self.assertIn(key, _CONFIG_REGISTRY)
        for key in ("fp8", "mxfp4", "modelopt_fp4", "awq", "gptq"):
            self.assertIn(key, QUANTIZATION_METHODS)


if __name__ == "__main__":
    unittest.main()
