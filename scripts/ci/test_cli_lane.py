"""The cli lane runs for a PR that only regenerates python/sglang/cli/_commands/,
and not beside base-a-test-cpu, which already runs the same files."""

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

LANE = "cli-test-cpu"
COMMAND_FILE = "python/sglang/cli/_commands/Cloudflare--clef.json"


class TestCliLane(unittest.TestCase):
    def test_command_files_gate_the_lane_alone(self):
        filters = path_routing.load_filters()
        routes = [
            name
            for name, globs in filters.items()
            if name != "all_paths" and path_routing.matcher(globs)(COMMAND_FILE)
        ]
        self.assertEqual(routes, ["cookbook_commands"])

    def test_lane_runs_only_when_base_a_test_cpu_does_not(self):
        tests = compute_partitions.collect_tests(
            compute_partitions.discover_files(str(ROOT)), sanity_check=False
        )
        lanes = [
            lane
            for lane in compute_partitions.load_lanes(WORKFLOWS / "pr-test.yml")
            if lane["name"] == LANE
        ]
        self.assertEqual([lane["suites"] for lane in lanes], [["base-a-test-cpu"]])
        partitions = compute_partitions.compute_lane_partitions(
            tests, str(ROOT), lanes, main_package=False
        )
        self.assertEqual(partitions[LANE]["suites"], "base-a-test-cpu")
        self.assertEqual(partitions[LANE]["size"], 1)
        self.assertNotIn(
            LANE,
            compute_partitions.compute_lane_partitions(
                tests, str(ROOT), lanes, main_package=True
            ),
        )


if __name__ == "__main__":
    unittest.main()
