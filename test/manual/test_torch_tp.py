import unittest

from sglang.benchmark.one_batch_server import BenchArgs as OneBatchBenchArgs
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_ci,
    run_bench_one_batch_server,
)


class TestTorchTP(CustomTestCase):
    def test_torch_native_llama(self):
        model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        results, _ = run_bench_one_batch_server(
            model,
            DEFAULT_URL_FOR_TEST,
            server_args=ServerArgs(model_path=model),
            bench_args=OneBatchBenchArgs(
                batch_size=(1,),
                input_len=(256,),
                output_len=(256,),
                base_url=DEFAULT_URL_FOR_TEST,
            ),
            other_server_args=[
                "--tp",
                "2",
                # This cannot run anymore with the new torch version.
                # "--json-model-override-args",
                # '{"architectures": ["TorchNativeLlamaForCausalLM"]}',
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
            ],
        )

        if is_in_ci():
            self.assertGreater(results[0].last_gen_throughput, 0)


if __name__ == "__main__":
    unittest.main()
