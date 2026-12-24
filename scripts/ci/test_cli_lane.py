"""Scoped CPU lanes run only when base-a-test-cpu does not cover their files."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compute_partitions = _load(
    "compute_partitions", ROOT / "scripts" / "ci" / "utils" / "compute_partitions.py"
)
path_routing = _load(
    "path_routing", ROOT / "python" / "sglang" / "test" / "ci" / "path_routing.py"
)

LANES = {"cli-test-cpu", "diffusion-test-cpu", "vlm-test-cpu"}
COMMAND_FILE = "python/sglang/cli/_commands/Cloudflare--clef.json"


class TestCpuLanes(unittest.TestCase):
    def test_command_files_gate_the_lane_alone(self):
        filters = path_routing.load_filters()
        routes = [
            name
            for name, globs in filters.items()
            if name != "all_paths" and path_routing.matcher(globs)(COMMAND_FILE)
        ]
        self.assertEqual(routes, ["cookbook_commands"])

    def test_diffusion_cpu_files_do_not_trigger_gpu_jobs(self):
        filters = path_routing.load_filters()
        amd_filters = path_routing.load_filters(".github/workflows/pr-test-amd.yml")
        cpu_files = sorted((ROOT / "test/registered/unit/diffusion").rglob("test_*.py"))
        self.assertTrue(cpu_files)
        for path in cpu_files:
            rel = path.relative_to(ROOT).as_posix()
            routes = {
                name
                for name, globs in filters.items()
                if path_routing.matcher(globs)(rel)
            }
            self.assertEqual(routes, {"all_paths", "multimodal_gen"})
            amd_routes = {
                name
                for name, globs in amd_filters.items()
                if path_routing.matcher(globs)(rel)
            }
            self.assertEqual(amd_routes, set())
        amd_main = path_routing.matcher(amd_filters["main_package"])
        self.assertTrue(
            amd_main("test/registered/e2e/diffusion/test_diffusion_unit.py")
        )
        self.assertTrue(
            amd_main("test/registered/unit/sampling/test_sampling_params.py")
        )
        self.assertTrue(
            amd_main("test/registered/unit/multimodal_gen/test_flux3_swiglu_fp8.py")
        )
        self.assertFalse(amd_main("test/registered/unit/README.md"))

    def test_lane_runs_only_when_base_a_test_cpu_does_not(self):
        tests = compute_partitions.collect_tests(
            compute_partitions.discover_files(str(ROOT)), sanity_check=False
        )
        lanes = [
            lane
            for lane in compute_partitions.load_lanes(WORKFLOWS / "pr-test.yml")
            if lane["name"] in LANES
        ]
        partitions = compute_partitions.compute_lane_partitions(
            tests, str(ROOT), lanes, main_package=False
        )
        self.assertEqual(set(partitions), LANES)
        for lane in LANES:
            self.assertEqual(partitions[lane]["suites"], "base-a-test-cpu")
            self.assertEqual(partitions[lane]["size"], 1)
        self.assertFalse(
            compute_partitions.compute_lane_partitions(
                tests, str(ROOT), lanes, main_package=True
            ),
        )


if __name__ == "__main__":
    unittest.main()
