# SPDX-License-Identifier: Apache-2.0

import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import nullcontext
from importlib.metadata import EntryPoints
from unittest.mock import Mock, patch

import pynvml

from sglang.cli import utils as cli_utils
from sglang.multimodal_gen.runtime.entrypoints import launch_server
from sglang.multimodal_gen.runtime.managers import early_workers
from sglang.multimodal_gen.runtime.managers.worker_bootstrap import ServerArgsPayload

# What the launch sends to the worker that _early_worker replaces
_sent_setup = None


def _new_worker(spec):
    spec.pipe_writer.send({"status": "ready"})
    time.sleep(60)


def _early_worker(spec_reader, pipe_writer, _report_early_imports):
    name, spec = spec_reader.recv()
    as_sent = (name, spec.rank, spec.environ, spec.gpu_setup) == (
        f"worker-{spec.rank}",
        spec.rank,
        {"NCCL_NVLS_ENABLE": "1", "PYTORCH_CUDA_ALLOC_CONF": "backend:native"},
        _sent_setup,
    )
    pipe_writer.send({"status": "ready" if as_sent else "error"})
    time.sleep(60)


@unittest.skipUnless(sys.platform == "linux", "uses CPU-only fork")
class TestEarlyWorkers(unittest.TestCase):
    def _launch(self, environ, second_gpu=4):
        # Starts workers for GPUs 3 and 5, then launches on GPU 3 and another one.
        context = mp.get_context("fork")
        with (
            patch.dict(os.environ),
            patch.object(mp, "get_context", return_value=context),
            patch.object(early_workers, "entry_points", return_value=EntryPoints()),
            patch.object(
                early_workers, "bootstrap_early_scheduler_process", _early_worker
            ),
            patch.object(launch_server, "bootstrap_scheduler_process", _new_worker),
            patch(
                "sglang.srt.utils.numa_utils.spawn_on_gpu_numa_node",
                return_value=nullcontext(True),
            ),
            patch.object(
                launch_server, "spawn_on_gpu_numa_node", return_value=nullcontext()
            ),
        ):
            early_workers.start_early_workers([3, 5])
            early = [w.process for w in early_workers._workers.values()]
            os.environ.update(environ)
            workers = launch_server._start_scheduler_processes(
                ServerArgsPayload(b"", ()),
                [(3, 0), (second_gpu, 1)],
                "worker-",
                gpu_setup="setup",
            )
        for process in {*early, *workers}:
            self.addCleanup(process.join)
            self.addCleanup(process.kill)
        self.assertEqual([w.name for w in workers], ["worker-0", "worker-1"])
        self.assertTrue(all(w.is_alive() for w in workers))
        return early, workers

    def test_a_launch_takes_the_workers_of_its_gpus_and_stops_the_others(self):
        early, workers = self._launch(
            {"NCCL_NVLS_ENABLE": "1", "PYTORCH_CUDA_ALLOC_CONF": "backend:native"}
        )
        self.assertIs(workers[0], early[0])
        self.assertNotIn(workers[1], early)
        early[1].join(10)
        self.assertFalse(early[1].is_alive())

    def test_gpus_are_set_up_early_only_if_every_rank_does_it(self):
        # The launch above sends no setup, since one worker starts after it.
        with patch(f"{__name__}._sent_setup", "setup"):
            early, workers = self._launch(
                {"NCCL_NVLS_ENABLE": "1", "PYTORCH_CUDA_ALLOC_CONF": "backend:native"},
                second_gpu=5,
            )
        self.assertEqual(workers, early)

    def test_a_changed_environment_needs_new_workers(self):
        early, workers = self._launch({"MIMALLOC_PURGE_DELAY": "0"})
        early[0].join(10)
        self.assertFalse(early[0].is_alive())
        self.assertNotIn(early[0], workers)

    def test_a_gpu_without_its_own_memory_gets_its_worker_from_the_launch(self):
        with (
            patch.object(early_workers, "entry_points", return_value=EntryPoints()),
            patch.multiple(
                pynvml,
                nvmlInit=Mock(),
                nvmlDeviceGetHandleByIndex=Mock(),
                nvmlDeviceGetMemoryInfo=Mock(side_effect=pynvml.NVMLError_NotSupported),
            ),
        ):
            early_workers.start_early_workers([0])
        self.assertFalse(early_workers._workers)

    def test_only_a_plugin_that_changes_what_workers_inherit_stops_them(self):
        with patch.dict(early_workers._workers, {0: Mock()}):
            with early_workers.stop_early_workers_on_change():
                pass
            self.assertTrue(early_workers._workers)
            self.addCleanup(os.umask, os.umask(0o022))
            with early_workers.stop_early_workers_on_change():
                os.umask(0o027)
            self.assertFalse(early_workers._workers)


class TestWhatStartsEarly(unittest.TestCase):
    def test_serve_starts_workers_before_it_imports_torch(self):
        """It starts them again if a plugin changes what they inherit."""
        script = """
import multiprocessing as mp
import os
import sys
from importlib.metadata import EntryPoints
from unittest.mock import Mock, patch

import pynvml

import sglang.srt.plugins
from sglang.cli import serve
from sglang.multimodal_gen.runtime.managers import early_workers

steps = []


def load_plugins():
    steps.append("plugins")
    os.environ["SET_BY_A_PLUGIN"] = "1"


process = Mock()
process.start = lambda: steps.append("torch" in sys.modules)
with (
    patch("sglang.srt.debug_utils.rocprofiler_register.torch_built_with", lambda _: True),
    patch.object(early_workers, "entry_points", return_value=EntryPoints()),
    patch.object(mp, "get_context", return_value=Mock(Pipe=mp.Pipe, Process=Mock(return_value=process))),
    patch.object(serve, "_create_backend_registry"),
    patch.object(sglang.srt.plugins, "load_plugins", load_plugins),
    patch.multiple(
        pynvml,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 2,
    ),
):
    serve.serve(
        None,
        ["--model-type", "diffusion", "--model-path", "x", "--num-gpus", "2", "--numa-node", "0", "0"],
    )
print(steps)
"""
        output = subprocess.check_output(
            [sys.executable, "-c", script],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "1,0"},
            text=True,
        )
        self.assertIn("[False, False, 'plugins', True, True]", output)

    def test_gpus_follow_the_options_of_the_launch(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as config:
            json.dump({"num_gpus": 4, "gpu_ids": "10,11"}, config)
            config.flush()
            for argv, expected in (
                ("", [0]),
                ("--num-gpus 8 --nnodes=2", [0, 1, 2, 3]),
                ("--gpu-ids 6,7 --num-gpus 2", [6, 7]),
                (f"--config {config.name}", [10, 11]),
                ("--num-gpus two", None),
                ("--disagg-role server", None),
            ):
                with (
                    self.subTest(argv=argv),
                    patch.object(early_workers, "start_early_workers") as start,
                ):
                    cli_utils.start_diffusion_workers(argv.split())
                    started = [list(call.args[0]) for call in start.call_args_list]
                    self.assertEqual(started, [] if expected is None else [expected])

    def test_only_a_diffusers_index_is_certain(self):
        with tempfile.TemporaryDirectory() as tmp:
            (pathlib.Path(tmp) / "config.json").write_text("{}")
            self.assertFalse(cli_utils.is_diffusers_model_on_disk(tmp))
            index = pathlib.Path(tmp) / "model_index.json"
            index.write_text('{"_diffusers_version": "0.37.0"}')
            self.assertTrue(cli_utils.is_diffusers_model_on_disk(tmp))


if __name__ == "__main__":
    unittest.main()
