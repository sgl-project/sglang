"""Host launcher protocol tests; Docker/git boundaries need no PPU or daemon."""

import hashlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

import yaml

from prepare_runtime import PUBLIC_HF_MODELS

if sys.platform == "linux":
    import fcntl

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/ci/ppu/run_test.sh"
WORKFLOW = REPO / ".github/workflows/pr-test-ppu.yml"
# Finish before GitHub's ~7.5s SIGINT + 2.5s SIGTERM force-kill window.
CANCELLATION_BUDGET = 7.5
SHA = "a" * 40
IMAGE_ID = "sha256:" + "b" * 64

# Stub Git to avoid modifying the checkout under test.
GIT = r"""
import os
import sys
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ["FIXTURE_SOURCE"])
assert args[0] == "-C" and Path(args[1]).resolve() in (root, root / "scripts/ci/ppu"), args
args = args[2:]
if args == ["rev-parse", "--show-toplevel"]:
    print(root)
elif args == ["rev-parse", "HEAD"]:
    print("a" * 40)
elif args[0] == "status":
    assert any(arg.startswith("--porcelain") for arg in args), args
    if (root / "dirty-tracked").exists():
        print(" M tracked.py")
    if (root / "dirty-untracked").exists():
        print("?? untracked.py")
    if (root / "dirty-ignored").exists() and any(arg.startswith("--ignored") for arg in args):
        print("!! ignored.whl")
else:
    raise AssertionError(args)
"""

DOCKER = r"""
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ["FIXTURE_ROOT"])
locks = os.environ["FIXTURE_LOCK"].split(",")
def held(path):
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False
assert not any(os.path.realpath(fd) in locks for fd in Path("/proc/self/fd").iterdir())
with (root / "docker.jsonl").open("a") as log:
    log.write(json.dumps({"args": args, "lock_held": all(map(held, locks))}) + "\n")
states = root / "containers"
states.mkdir(exist_ok=True)
name = args[args.index("--name") + 1] if "--name" in args else args[-1]
state = states / (name + ".json")
if args[:2] == ["image", "inspect"]:
    print("Inspecting " + args[2], file=sys.stderr)
    if os.environ.get("MISSING_IMAGE") and not (root / "pulled").exists():
        sys.exit(1)
    if os.environ.get("INSPECT_EXIT"):
        sys.exit(int(os.environ["INSPECT_EXIT"]))
    print("sha256:" + "b" * 64)
elif args[0] == "pull":
    print("Pulling " + args[1])
    print("Registry: " + args[1].split("/")[0], file=sys.stderr)
    print("Repository: " + args[1], file=sys.stderr)
    if os.environ.get("PULL_EXIT"):
        sys.exit(int(os.environ["PULL_EXIT"]))
    if os.environ.get("BLOCK_PULL"):
        (root / "pull.pid").write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        with (root / "ready.fifo").open("w") as ready:
            ready.write("started\n")
        signal.pause()
    (root / "pulled").touch()
elif args[0] == "create":
    assert not state.exists(), "another container was overwritten"
    mount = next(arg for arg in args if arg.endswith(",target=/artifacts"))
    shard = next((arg.split("=")[1] for arg in args if arg.startswith("PPU_CI_PARTITION_ID=")), "0")
    state.write_text(json.dumps({"name": name, "shard": int(shard), "dir": mount.split("source=")[1].split(",")[0]}))
    print("fixture-container-id")
elif args[0] == "start":
    data = json.loads(state.read_text())
    assert args[-1] == data["name"]
    data["pid"] = os.getpid()
    state.write_text(json.dumps(data))
    if os.environ.get("BLOCK_TEST"):
        # Model PID 1 deferring TERM while its foreground inference is running.
        if os.environ.get("DELAY_CONTAINER_TERM"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        else:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        with (root / "ready.fifo").open("w") as ready:
            ready.write("started\n")
        signal.pause()
    codes = os.environ.get("SHARD_EXITS")
    exit_code = int(
        codes.split(",")[data["shard"]] if codes else os.environ.get("TEST_EXIT", "0")
    )
    if "FIXTURE_COUNTS" in os.environ:
        counts = os.environ["FIXTURE_COUNTS"].split(",")[data["shard"]]
        if counts:
            (Path(data["dir"]) / "summary-counts.txt").write_text(counts + "\n")
    elif exit_code == 0:
        (Path(data["dir"]) / "summary-counts.txt").write_text("1/1\n")
    sys.exit(exit_code)
elif args[0] == "stop":
    data = json.loads(state.read_text())
    assert args[-1] == data["name"], "stopped someone else's container"
    if "pid" in data:
        try:
            os.kill(data["pid"], signal.SIGTERM)
            if os.environ.get("DELAY_CONTAINER_TERM"):
                # Simulate Docker's daemon waiting the requested grace, then KILL.
                grace = 10.0
                for index, arg in enumerate(args):
                    if arg.startswith(("--time=", "--timeout=")):
                        grace = float(arg.split("=", 1)[1])
                    elif arg in ("--time", "--timeout", "-t"):
                        grace = float(args[index + 1])
                started = time.monotonic()
                time.sleep(grace)
                os.kill(data["pid"], signal.SIGKILL)
                (root / f"stop-delay-{data['shard']}.json").write_text(json.dumps({
                    "grace": grace, "started": started, "elapsed": time.monotonic() - started,
                }))
        except ProcessLookupError:
            pass
elif args[0] == "rm":
    if state.exists():
        data = json.loads(state.read_text())
        assert args[-1] == data["name"]
        if os.environ.get("DELAY_RM_SHARD0") and data.get("shard") == 0:
            time.sleep(float(os.environ["DELAY_RM_SHARD0"]))
        if "pid" in data:
            try:
                os.kill(data["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
        state.unlink()
    elif "--force" not in args:
        raise AssertionError(f"missing container {args[-1]}")
elif args[0] == "run":
    assert not any(states.iterdir()), "ownership recovery ran before container removal"
    assert "chown" in args, args
    mounts = [args[i + 1] for i, arg in enumerate(args) if arg == "--mount"]
    mounts = [dict(item.split("=", 1) for item in mount.split(",")) for mount in mounts]
    targets = ["/artifacts", "/jit-cache"] if os.environ.get("PPU_CI_JIT_CACHE_ROOT") else ["/artifacts"]
    assert [m["target"] for m in mounts] == args[args.index("--") + 2:] == targets
    assert args[args.index("--") + 1] == f"{os.getuid()}:{os.getgid()}"
    if os.environ.get("DELAY_OWNERSHIP"):
        state.write_text(json.dumps({"name": name, "pid": os.getpid()}))
        time.sleep(float(os.environ["DELAY_OWNERSHIP"]))
        state.unlink(missing_ok=True)
    for mount in mounts:
        (Path(mount["source"]) / "ownership-recovered").touch()
else:
    raise AssertionError(args)
"""


@unittest.skipUnless(
    sys.platform == "linux" and shutil.which("flock"),
    "The Docker host launcher requires Linux and util-linux flock",
)
class TestPPUCIDocker(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ppu-docker-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source with spaces"
        script_dir = self.source / "scripts/ci/ppu"
        script_dir.mkdir(parents=True)
        self.launcher = script_dir / "run_test.sh"
        for name in ("run_test.sh", "prepare_runtime.py", "host_runtime.py"):
            shutil.copyfile(SCRIPT.with_name(name), script_dir / name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, body in (("docker", DOCKER), ("git", GIT)):
            path = self.bin / name
            path.write_text(f"#!{sys.executable}\n" + body)
            path.chmod(0o700)
        self.wheels = self.root / "wheel house"
        (self.wheels / "runtime-deps").mkdir(parents=True)
        (self.wheels / "source-sha.txt").write_text(SHA + "\n")
        (self.wheels / "sglang-1-py3-none-any.whl").write_bytes(b"main wheel")
        (self.wheels / "runtime-deps/sailify-1-py3-none-any.whl").write_bytes(
            b"dependency"
        )
        self.manifest()
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.home = self.root / "runner home"
        self.home.mkdir()
        self.runner_temp = self.root / "runner temp"
        self.runner_temp.mkdir()
        self.models = [
            self.root / name for name in ("target", "eagle3", "dflash", "mla", "small")
        ]
        for model in self.models:
            model.mkdir()
            (model / "config.json").write_text("{}")
        self.cache = self.root / "eval-cache"
        (self.cache / "mmlu").mkdir(parents=True)
        data = b'{"question": "fixture"}\n'
        (self.cache / "mmlu/test.jsonl").write_bytes(data)
        (self.cache / "mmlu/test.jsonl.sha256").write_text(
            hashlib.sha256(data).hexdigest() + "\n"
        )
        self.device = str(uuid.uuid4().int)
        self.lock = Path(f"/tmp/sglang-ppu-ci-device-{self.device}.lock")
        # LIFO cleanup keeps the fixture lock until launcher processes exit.
        self.addCleanup(self.lock.unlink, missing_ok=True)
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("PPU_CI_", "CONFIG_PPU_CI_"))
            and key != "NVIDIA_VISIBLE_DEVICES"
        }
        self.env.update(
            PATH=f"{self.bin}:{os.environ['PATH']}",
            HOME=str(self.home),
            RUNNER_TEMP=str(self.runner_temp),
            GITHUB_WORKSPACE=str(self.source),
            FIXTURE_ROOT=str(self.root),
            FIXTURE_SOURCE=str(self.source),
            FIXTURE_LOCK=str(self.lock),
            PPU_CI_RUNTIME_IMAGE="example.invalid/ppu/runtime:fixture",
            PPU_CI_SOURCE_SHA=SHA,
            PPU_CI_DEVICE=self.device,
            PPU_CI_WHEEL_DIR=str(self.wheels),
            PPU_CI_ARTIFACT_DIR=str(self.artifacts),
            PPU_CI_TARGET_MODEL_PATH=str(self.models[0]),
            PPU_CI_EAGLE3_MODEL_PATH=str(self.models[1]),
            PPU_CI_DFLASH_MODEL_PATH=str(self.models[2]),
            PPU_CI_MLA_MODEL_PATH=str(self.models[3]),
            PPU_CI_SMALL_MODEL_PATH=str(self.models[4]),
            PPU_CI_EVAL_CACHE=str(self.cache),
        )
        os.mkfifo(self.root / "ready.fifo")
        self.ready = os.open(self.root / "ready.fifo", os.O_RDWR | os.O_NONBLOCK)
        self.addCleanup(os.close, self.ready)

    def manifest(self):
        names = ["source-sha.txt"] + [
            "./" + str(path.relative_to(self.wheels))
            for path in sorted(self.wheels.rglob("*.whl"))
        ]
        (self.wheels / "SHA256SUMS").write_text(
            "".join(
                f"{hashlib.sha256((self.wheels / name).read_bytes()).hexdigest()}  {name}\n"
                for name in names
            )
        )

    def run_launcher(self, **updates):
        result = subprocess.run(
            ["bash", str(self.launcher)],
            cwd=self.root,
            env={**self.env, **updates},
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assert_image_reference_is_private(result)
        return result

    def events(self):
        path = self.root / "docker.jsonl"
        return (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.exists()
            else []
        )

    def rejected(self, message, **updates):
        result = self.run_launcher(**updates)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(message, result.stderr)
        self.assertEqual(self.events(), [], "validation must precede Docker")

    def test_runtime_image_requires_runner_configuration(self):
        self.env.pop("PPU_CI_RUNTIME_IMAGE")
        self.rejected("Set PPU_CI_RUNTIME_IMAGE explicitly")

    def test_image_acquisition_errors_are_private_and_preserve_status(self):
        logs = set()
        for variable, code in (("PULL_EXIT", 23), ("INSPECT_EXIT", 24)):
            with self.subTest(failure=variable):
                result = self.run_launcher(MISSING_IMAGE="1", **{variable: str(code)})
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                self.assertIn("PPU CI:", result.stderr)
                self.assert_image_reference_is_private(result)
                log = self.assert_private_pull_log(result.stdout)
                logs.add(log)
                if variable == "INSPECT_EXIT":
                    self.assertIn("Inspecting ", log.read_text())
                self.assertFalse(
                    any(event["args"][0] == "create" for event in self.events())
                )
                with self.lock.open("a") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertEqual(len(logs), 2)

    def test_private_log_rejects_temporary_or_exposed_home(self):
        alias = self.root / "home alias"
        for home in (
            self.runner_temp,
            self.artifacts,
            self.source,
            self.wheels,
            *self.models,
            self.cache,
        ):
            with self.subTest(home=home.name):
                alias.symlink_to(home, target_is_directory=True)
                try:
                    result = self.run_launcher(HOME=str(alias), MISSING_IMAGE="1")
                finally:
                    alias.unlink()
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("Private image logs", result.stderr)
                self.assertFalse(
                    any(event["args"][0] == "pull" for event in self.events())
                )
                self.assertEqual(list(home.glob(".sglang-ppu-ci-pull.*")), [])
                self.assert_image_reference_is_private(result)

    def assert_private_pull_log(self, output):
        prefix = "PPU CI: Private image pull log: "
        paths = [
            line[len(prefix) :]
            for line in output.splitlines()
            if line.startswith(prefix)
        ]
        self.assertEqual(len(paths), 1, output)
        self.assertTrue(paths[0].startswith("~/"))
        path = self.home / paths[0][2:]
        self.assertTrue(path.is_relative_to(self.home))
        self.assertFalse(path.is_relative_to(self.runner_temp))
        self.assertFalse(path.is_relative_to(self.artifacts))
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        content = path.read_text()
        self.assertIn("Pulling " + self.env["PPU_CI_RUNTIME_IMAGE"], content)
        self.assertIn("Repository: " + self.env["PPU_CI_RUNTIME_IMAGE"], content)
        return path

    def assert_image_reference_is_private(self, result):
        privates = [
            str(self.root),
            str(self.home),
            str(self.artifacts),
            str(self.models[0]),
            str(self.cache),
        ]
        image = self.env.get("PPU_CI_RUNTIME_IMAGE")
        if image:
            privates.insert(0, image.split("/")[0])
        for private in privates:
            self.assertNotIn(private, result.stdout + result.stderr)
            for path in self.artifacts.rglob("*"):
                if path.is_file():
                    self.assertNotIn(private.encode(), path.read_bytes(), path.name)

    def test_device_is_explicit_and_single_numeric(self):
        """Never turn absent, invalid or multi-card runner assignments into card 0."""
        for device in ("", "all", "void", "1,2", "-1", "1x"):
            with self.subTest(device=device):
                self.rejected("numeric device", PPU_CI_DEVICE=device)
        self.rejected("numeric device", PPU_CI_DEVICE="bad", NVIDIA_VISIBLE_DEVICES="2")

    def test_source_identity_includes_untracked_and_ignored_inputs(self):
        """A clean tracked diff alone is insufficient provenance for wheel builds."""
        self.rejected("HEAD", PPU_CI_SOURCE_SHA="c" * 40)
        for kind in ("tracked", "untracked", "ignored"):
            with self.subTest(kind=kind):
                marker = self.source / f"dirty-{kind}"
                marker.touch()
                self.rejected("pristine")
                marker.unlink()
        (self.wheels / "source-sha.txt").write_text("c" * 40 + "\n")
        self.manifest()
        self.rejected("source-sha.txt")

    def test_checksum_covers_content_and_exact_installable_inventory(self):
        """Checking listed hashes alone permits unlisted packages to be installed."""
        for name in ("injected.whl", ".hidden.whl", "runtime-deps/injected.whl"):
            with self.subTest(name=name):
                injected = self.wheels / name
                injected.write_bytes(b"injected")
                self.rejected("inventory")
                injected.unlink()
        for wheel in self.wheels.rglob("*.whl"):
            with self.subTest(wheel=wheel.name):
                original = wheel.read_bytes()
                wheel.write_bytes(b"tampered")
                self.rejected("checksum")
                wheel.write_bytes(original)
        manifest = self.wheels / "SHA256SUMS"
        original = manifest.read_text()
        manifest.write_text(original + original.splitlines(keepends=True)[0])
        self.rejected("inventory")
        manifest.write_text(original.replace("source-sha.txt", "../source-sha.txt"))
        self.rejected("inventory")

    def test_mounts_require_valid_inputs_and_no_source_overlap(self):
        """Canonicalize before containment checks; no writable mount hides source."""
        for path in (
            self.models[0] / "config.json",
            self.cache / "mmlu/test.jsonl.sha256",
        ):
            original = path.read_bytes()
            path.unlink()
            self.rejected(path.name)
            path.write_bytes(original)
        self.rejected("absolute", PPU_CI_WHEEL_DIR="wheel house")
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        self.rejected("outside source", PPU_CI_ARTIFACT_DIR=str(alias))
        self.rejected("outside source", PPU_CI_WHEEL_DIR=str(alias))
        comma = self.root / "bad,mount"
        comma.mkdir()
        self.rejected("commas", PPU_CI_ARTIFACT_DIR=str(comma))

    def test_model_and_cache_symlinks_stay_within_each_mount(self):
        """Docker remaps each root, so host-valid links can still break mounts."""
        for root in [*self.models, self.cache]:
            nested = root / "nested"
            nested.mkdir()
            (root / "weights.bin").write_bytes(b"internal")
            outside = root.with_name(root.name + "-outside")
            outside.mkdir()
            (outside / "weights.bin").write_bytes(b"external")
            other_mount = self.cache if root != self.cache else self.models[0]
            cases = (
                ("file-escape", os.path.relpath(outside / "weights.bin", nested)),
                ("absolute-file", str(root / "weights.bin")),
                ("absolute-directory", str(root)),
                ("directory-escape", os.path.relpath(other_mount, nested)),
                ("dangling", "../missing.bin"),
            )
            for kind, destination in cases:
                with self.subTest(root=root.name, link=kind):
                    link = nested / kind
                    link.symlink_to(destination)
                    try:
                        self.rejected("symlink")
                    finally:
                        link.unlink()
            (nested / "internal-file").symlink_to("../weights.bin")
            (nested / "internal-directory").symlink_to("..", target_is_directory=True)
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_lifecycle()

    def assert_lifecycle(self):
        events = self.events()
        self.assertTrue(events)
        self.assertTrue(all(event["lock_held"] for event in events), events)
        commands = [event["args"][0] for event in events]
        self.assertLess(commands.index("stop"), commands.index("rm"))
        self.assertLess(commands.index("rm"), commands.index("run"))
        create = next(event["args"] for event in events if event["args"][0] == "create")
        name = create[create.index("--name") + 1]
        for event in events:
            if event["args"][0] in ("stop", "rm"):
                self.assertEqual(event["args"][-1], name)
        ownership = events[-1]["args"]
        self.assertEqual(ownership[0], "run")
        self.assertIn(f"{os.getuid()}:{os.getgid()}", ownership)
        self.assertIn("--runtime=runc", ownership)
        self.assertIn("NVIDIA_VISIBLE_DEVICES=void", ownership)
        self.assertIn(IMAGE_ID, ownership)
        self.assertFalse(list((self.root / "containers").iterdir()))
        self.assertEqual(len(list(self.artifacts.glob("*/ownership-recovered"))), 1)
        with self.lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return create

    def test_nonzero_device_uses_readonly_inputs_and_pinned_image_id(self):
        """A tag may move after inspect; an NVIDIA default runtime must not add GPUs."""
        result = self.run_launcher(MISSING_IMAGE="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_image_reference_is_private(result)
        self.assert_private_pull_log(result.stdout)
        create = self.assert_lifecycle()
        self.assertIn("--runtime=runc", create)
        self.assertIn("NVIDIA_VISIBLE_DEVICES=void", create)
        self.assertIn("CUDA_VISIBLE_DEVICES=0", create)
        self.assertEqual(
            {arg for arg in create if arg.startswith("--device=")},
            {
                f"--device=/dev/{name}"
                for name in (
                    "alixpu",
                    "alixpu_ctl",
                    "alixpu_sep",
                    f"alixpu_ppu{self.device}",
                )
            },
        )
        self.assertEqual(
            create[-3:], [IMAGE_ID, "/source/scripts/ci/ppu/build_and_test.sh", "test"]
        )
        self.assertNotIn(self.env["PPU_CI_RUNTIME_IMAGE"], create)
        mounts = [create[i + 1] for i, arg in enumerate(create) if arg == "--mount"]
        expected = {
            "/source": self.source,
            "/wheels": self.wheels,
            "/models/target": self.models[0],
            "/models/eagle3": self.models[1],
            "/models/dflash": self.models[2],
            "/models/mla": self.models[3],
            "/models/small": self.models[4],
            "/eval-cache": self.cache,
        }
        self.assertEqual(len(mounts), 9)
        for target, source in expected.items():
            self.assertIn(f"type=bind,source={source},target={target},readonly", mounts)
        private = next(mount for mount in mounts if "target=/artifacts" in mount)
        self.assertNotIn("readonly", private)
        self.assertIn(f"source={self.artifacts}/", private)
        for forbidden in (
            "--privileged",
            "--ipc=host",
            "--network=host",
            "docker.sock",
        ):
            self.assertNotIn(forbidden, " ".join(create))
        records = list(self.artifacts.glob("*/runtime-image-id.txt"))
        self.assertEqual([path.read_text().strip() for path in records], [IMAGE_ID])
        self.assertEqual(sum(event["args"][0] == "pull" for event in self.events()), 1)

    def test_numeric_runner_fallback_and_failure_status(self):
        """Cleanup and ownership recovery must not turn failed tests green."""
        result = self.run_launcher(
            PPU_CI_DEVICE="", NVIDIA_VISIBLE_DEVICES=self.device, TEST_EXIT="29"
        )
        self.assertEqual(result.returncode, 29, result.stdout + result.stderr)
        create = self.assert_lifecycle()
        self.assertIn(f"--device=/dev/alixpu_ppu{self.device}", create)
        self.assertFalse(any(event["args"][0] == "pull" for event in self.events()))
        self.assertEqual(list(self.home.iterdir()), [])

    def start_blocked(self, count=1, **updates):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        step = next(
            step
            for step in workflow["jobs"]["ppu-sanity"]["steps"]
            if step.get("name") == "Run the PPU model sanity suite in isolated Docker"
        )
        env = {
            **self.env,
            "BLOCK_TEST": "1",
            "RUNNER_TEMP": str(self.root / "runner-a"),
            **updates,
        }
        for key in step["env"]:
            env[key] = env.pop(key.removeprefix("CONFIG_"), "")
        # Sourcing prevents bash -c's implicit exec from masking the wrapper bug.
        step_script = self.root / "workflow-step.sh"
        step_script.write_text(step["run"])
        process = subprocess.Popen(
            [
                "bash",
                "-e",
                "-o",
                "pipefail",
                "-c",
                'source "$1"',
                "workflow-step",
                str(step_script),
            ],
            cwd=self.source,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        def cleanup():
            # A broken wrapper may exit before its children release pipes and locks.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate(timeout=5)

        self.addCleanup(cleanup)
        for _ in range(count):
            readable, _, _ = select.select([self.ready], [], [], 10)
            if not readable and process.poll() is not None:
                output, errors = process.communicate(timeout=1)
                self.fail(f"workflow exited before container start: {output}{errors}")
            self.assertTrue(readable, "launcher did not reach attached container start")
            self.assertEqual(os.read(self.ready, 8), b"started\n")
        return process

    def test_contention_does_not_touch_other_container(self):
        """Different RUNNER_TEMP values must still serialize the same physical card."""
        first = self.start_blocked()
        before = self.events()
        result = self.run_launcher(RUNNER_TEMP=str(self.root / "runner-b"))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("busy", result.stderr)
        self.assertEqual(self.events(), before)
        self.assertIsNone(first.poll())
        first.terminate()
        first.communicate(timeout=10)
        self.assertEqual(first.returncode, 143)
        self.assert_lifecycle()

    def assert_workflow_cancellation(self, sig, code, **updates):
        process = self.start_blocked(**updates)
        started = time.monotonic()
        process.send_signal(sig)
        try:
            output, errors = process.communicate(timeout=CANCELLATION_BUDGET)
        except subprocess.TimeoutExpired:
            self.fail(
                "workflow cancellation did not finish cleanup before the "
                f"{CANCELLATION_BUDGET}s budget; status={process.poll()}, "
                f"Docker events={self.events()}"
            )
        elapsed = time.monotonic() - started
        self.assertEqual(process.returncode, code, output + errors)
        self.assertLess(elapsed, CANCELLATION_BUDGET)
        self.assert_lifecycle()
        return elapsed

    def test_pull_cancellation_preserves_private_diagnostics(self):
        for sig, code in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(signal=sig):
                process = self.start_blocked(MISSING_IMAGE="1", BLOCK_PULL="1")
                process.send_signal(sig)
                output, errors = process.communicate(timeout=CANCELLATION_BUDGET)
                self.assertEqual(process.returncode, code, output + errors)
                self.assert_private_pull_log(output)
                self.assert_image_reference_is_private(
                    subprocess.CompletedProcess([], code, output, errors)
                )
                self.assertFalse(
                    any(event["args"][0] == "create" for event in self.events())
                )
                with self.assertRaises(ProcessLookupError):
                    os.kill(int((self.root / "pull.pid").read_text()), 0)
                with self.lock.open("a") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_workflow_sigterm_cleans_up_before_unlocking(self):
        """Signalling the step PID must not orphan its attached child launcher."""
        self.assert_workflow_cancellation(signal.SIGTERM, 143)

    def test_workflow_sigint_cleans_up_before_unlocking(self):
        """GitHub's initial INT must reach cleanup without waiting for inference."""
        self.assert_workflow_cancellation(signal.SIGINT, 130)

    def test_workflow_cancellation_with_delayed_container_term(self):
        """A PID 1 deferring TERM must not consume the runner's force-kill budget."""
        elapsed = self.assert_workflow_cancellation(
            signal.SIGINT, 130, DELAY_CONTAINER_TERM="1"
        )
        delay = json.loads((self.root / "stop-delay-0.json").read_text())
        self.assertGreater(delay["grace"], 0)
        self.assertGreaterEqual(delay["elapsed"], delay["grace"])
        self.assertGreaterEqual(elapsed, delay["elapsed"])

    def test_workflow_cancellation_with_slow_ownership_recovery(self):
        """Slow ownership recovery must still honor the 7.5s budget and unlock."""
        for sig, code in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
            with self.subTest(signal=sig):
                process = self.start_blocked(
                    DELAY_CONTAINER_TERM="1", DELAY_OWNERSHIP="8"
                )
                started = time.monotonic()
                process.send_signal(sig)
                output, errors = process.communicate(timeout=CANCELLATION_BUDGET)
                elapsed = time.monotonic() - started
                self.assertEqual(process.returncode, code, output + errors)
                self.assertLess(elapsed, CANCELLATION_BUDGET)
                self.assertIn("ownership recovery failed", errors)
                self.assertFalse(list((self.root / "containers").iterdir()))
                with self.lock.open("a") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = self.run_launcher(DELAY_OWNERSHIP="8")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("ownership recovery failed", result.stderr)
        self.assertFalse(list((self.root / "containers").iterdir()))
        with self.lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def configure_pool(self):
        other = str(int(self.device) + 1)
        lock = Path(f"/tmp/sglang-ppu-ci-device-{other}.lock")
        self.addCleanup(lock.unlink, missing_ok=True)
        self.env.update(
            PPU_CI_DEVICES=f"{other},0{self.device}", FIXTURE_LOCK=f"{self.lock},{lock}"
        )
        return other, lock

    def test_invalid_pool_or_shard_count(self):
        for pool in (",1", "1,,2", "1,", "-1", "1,01", "1, 2"):
            self.rejected("device", PPU_CI_DEVICES=pool)
        for pool, count in (("", "2"), ("1,2", "0"), ("1,2", "3"), ("1,2", "NaN")):
            self.rejected(
                "PPU_CI_NUM_SHARDS", PPU_CI_DEVICES=pool, PPU_CI_NUM_SHARDS=count
            )
        self.rejected("PPU_CI_LOCK_TIMEOUT_SEC", PPU_CI_LOCK_TIMEOUT_SEC="-1")

    def test_two_shards_and_summary(self):
        other, _ = self.configure_pool()
        result = self.run_launcher(FIXTURE_COUNTS="3/3,4/4")
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.events()
        self.assertTrue(all(e["lock_held"] for e in events))
        creates = [e["args"] for e in events if e["args"][0] == "create"]
        self.assertEqual(len(creates), 2)
        private = next(self.artifacts.iterdir())
        for i, (args, device) in enumerate(zip(creates, [self.device, other])):
            self.assertIn(f"--device=/dev/alixpu_ppu{device}", args)
            self.assertIn(f"PPU_CI_PARTITION_ID={i}", args)
            self.assertIn("PPU_CI_PARTITION_SIZE=2", args)
            self.assertIn(
                f"type=bind,source={private}/shard-{i},target=/artifacts", args
            )
            for name in ("container-id.txt", "docker.log"):
                self.assertTrue((private / f"shard-{i}" / name).exists())
        summary = json.loads((private / "shards-summary.json").read_text())
        self.assertEqual(summary["passed"], 7)
        for counts in (",", "1/1,", "0/0,1/1", "2/3,1/1"):
            self.assertNotEqual(self.run_launcher(FIXTURE_COUNTS=counts).returncode, 0)
        single = subprocess.run(
            ["bash", str(self.launcher)],
            cwd=self.root,
            env={
                **self.env,
                "PPU_CI_DEVICES": "",
                "PPU_CI_DEVICE": self.device,
                "FIXTURE_COUNTS": "",
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(single.returncode, 0)
        self.assertIn("Missing or invalid summary", single.stderr)
        direct_dir = self.root / "empty-shards"
        (direct_dir / "shard-0").mkdir(parents=True)
        (direct_dir / "shard-1").mkdir(parents=True)
        direct = subprocess.run(
            [
                sys.executable,
                str(self.source / "scripts/ci/ppu/host_runtime.py"),
                "summarize",
                str(direct_dir),
                "2",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertNotEqual(direct.returncode, 0)
        for exits, expected in (("31,0", 31), ("0,32", 32), ("31,32", 31)):
            self.assertEqual(self.run_launcher(SHARD_EXITS=exits).returncode, expected)

    def test_two_shard_cancellation_stops_in_parallel(self):
        self.configure_pool()
        for sig, code in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            process = self.start_blocked(count=2, DELAY_CONTAINER_TERM="1")
            process.send_signal(sig)
            output, errors = process.communicate(timeout=CANCELLATION_BUDGET)
            self.assertEqual(process.returncode, code, output + errors)
            delays = [
                json.loads(p.read_text()) for p in self.root.glob("stop-delay-*.json")
            ]
            self.assertEqual(len(delays), 2)
            self.assertLess(
                max(d["started"] for d in delays),
                min(d["started"] + d["elapsed"] for d in delays),
            )
            self.assertFalse(list((self.root / "containers").iterdir()))
            self.assertTrue(all(e["lock_held"] for e in self.events()))
            self.assertEqual(self.events()[-1]["args"][0], "run")

    def test_two_shard_cancellation_removes_every_shard_under_slow_rm(self):
        _, other_lock = self.configure_pool()
        states = self.root / "containers"
        for delay, times_out in (("5.3", False), ("10", True)):
            with self.subTest(delay=delay):
                before = len(self.events())
                process = self.start_blocked(count=2, DELAY_RM_SHARD0=delay)
                started = time.monotonic()
                process.send_signal(signal.SIGTERM)
                output, errors = process.communicate(timeout=CANCELLATION_BUDGET)
                self.assertLess(time.monotonic() - started, CANCELLATION_BUDGET)
                self.assertEqual(process.returncode, 143, output + errors)

                events = self.events()[before:]
                self.assertTrue(all(e["lock_held"] for e in events))
                removed = [
                    e["args"][-1] for e in events if e["args"][:2] == ["rm", "--force"]
                ]
                for shard in (0, 1):
                    self.assertTrue(
                        any(n.endswith(f"-shard{shard}-test") for n in removed), removed
                    )
                if times_out:
                    self.assertIn("ownership recovery failed", errors)
                    self.assertFalse(list(states.glob("*-shard1-test.json")))
                else:
                    self.assertNotIn("ownership recovery failed", errors)
                    self.assertFalse(list(states.iterdir()))
                for lock in (self.lock, other_lock):
                    with lock.open("a") as handle:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_bounded_queue_releases_partial_sweep(self):
        _, other = self.configure_pool()
        # Observe the retry sleep rather than racing the launcher's first open.
        sleeper = self.bin / "sleep"
        sleeper.write_text(
            '#!/bin/sh\n: > "$FIXTURE_ROOT/queued"\nexec /bin/sleep "$@"\n'
        )
        sleeper.chmod(0o700)
        with other.open("a") as busy:
            fcntl.flock(busy, fcntl.LOCK_EX)
            with subprocess.Popen(
                ["bash", str(self.launcher)],
                env={**self.env, "PPU_CI_LOCK_TIMEOUT_SEC": "5"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as job:
                deadline = time.monotonic() + 3
                queued = self.root / "queued"
                while not queued.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(queued.exists())
                with self.lock.open("a") as free:
                    while True:
                        try:
                            fcntl.flock(free, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            self.assertLess(
                                time.monotonic(),
                                deadline,
                                "held partial allocation while queued",
                            )
                            time.sleep(0.02)
                fcntl.flock(busy, fcntl.LOCK_UN)
                out, err = job.communicate(timeout=10)
                self.assertEqual(job.returncode, 0, out + err)
            fcntl.flock(busy, fcntl.LOCK_EX)
            completed = self.events()
            result = self.run_launcher(PPU_CI_LOCK_TIMEOUT_SEC="1")
            self.assertEqual(result.returncode, 2)
            self.assertIn("busy", result.stderr)
            self.assertEqual(self.events(), completed)
        self.assertTrue(all(e["lock_held"] for e in self.events()))

    def test_hub_mounts_exclude_sibling_checkpoints(self):
        hub = self.root / "hub"
        sibling = self.root / "not-allowlisted"
        sibling.mkdir()
        for model, checkpoint in zip(PUBLIC_HF_MODELS, self.models):
            repo = hub / ("models--" + model.replace("/", "--"))
            (repo / "refs").mkdir(parents=True)
            (repo / "refs/main").write_text("current")
            snaps = repo / "snapshots"
            snaps.mkdir()
            (snaps / "current").symlink_to(os.path.relpath(checkpoint, snaps))
        blobs_model = PUBLIC_HF_MODELS[0]
        blobs_slug = blobs_model.replace("/", "--")
        blobs_repo = hub / ("models--" + blobs_slug)
        shutil.rmtree(blobs_repo)
        (blobs_repo / "refs").mkdir(parents=True)
        (blobs_repo / "refs/main").write_text("rev-a")
        (blobs_repo / "blobs").mkdir()
        (blobs_repo / "blobs/good-cfg").write_text("{}")
        (blobs_repo / "blobs/unreferenced-secret").write_text("secret")
        (blobs_repo / "snapshots/rev-a").mkdir(parents=True)
        (blobs_repo / "snapshots/rev-a/config.json").symlink_to("../../blobs/good-cfg")
        (blobs_repo / "snapshots/rev-b").mkdir(parents=True)
        (blobs_repo / "snapshots/rev-b/config.json").symlink_to(
            "../../blobs/unreferenced-secret"
        )
        result = self.run_launcher(PPU_CI_HF_HUB_DIR=str(hub))
        self.assertEqual(result.returncode, 0, result.stderr)
        create = self.assert_lifecycle()
        model_mounts = [arg for arg in create if ",target=/models/" in arg]
        expected_mounts = [
            f"type=bind,source={blobs_repo / 'snapshots/rev-a'},target=/models/{blobs_slug}/snapshots/rev-a,readonly",
            f"type=bind,source={blobs_repo / 'blobs/good-cfg'},target=/models/{blobs_slug}/blobs/good-cfg,readonly",
            *[
                f"type=bind,source={path},target=/models/{model.replace('/', '--')},readonly"
                for model, path in zip(PUBLIC_HF_MODELS[1:], self.models[1:])
            ],
        ]
        self.assertCountEqual(model_mounts, expected_mounts)
        joined = " ".join(create)
        self.assertNotIn(f"source={self.root},", joined)
        self.assertNotIn(str(sibling), joined)
        self.assertNotIn(f"source={hub},", joined)
        self.assertNotIn(f"source={blobs_repo},", joined)
        self.assertNotIn("rev-b", joined)
        self.assertNotIn("unreferenced-secret", joined)

    def test_jit_cache_key_ownership_and_pruning(self):
        root = self.root / "jit"

        def run():
            result = self.run_launcher(PPU_CI_JIT_CACHE_ROOT=str(root))
            self.assertEqual(result.returncode, 0, result.stderr)
            args = self.events()[-1]["args"]
            mount = next(v for v in args if v.endswith(",target=/jit-cache"))
            path = Path(mount.split("source=")[1].split(",")[0])
            self.assertEqual(path.parent, root)
            self.assertRegex(path.name, r"^[0-9a-f]{32}$")
            self.assertEqual(path.stat().st_mode & 0o777, 0o700)
            self.assertTrue((path / "ownership-recovered").exists())
            create = next(
                e["args"] for e in reversed(self.events()) if e["args"][0] == "create"
            )
            self.assertIn(mount, create)
            self.assertIn("PPU_CI_JIT_CACHE_CONTAINER_DIR=/jit-cache", create)
            return path

        for overlap in (
            self.source,
            self.wheels,
            self.artifacts,
            self.models[0],
            self.root,
            self.cache,
            self.runner_temp / "new",
        ):
            self.rejected("overlaps", PPU_CI_JIT_CACHE_ROOT=str(overlap))
        initial = run()
        (self.source / "unrelated").touch()
        self.assertEqual(run(), initial)
        previous = initial
        for rel in (
            "python/sglang/srt/hardware_backend/sail/fixture.py",
            "python/sglang/srt/layers/deep_gemm_wrapper/fixture.py",
            "python/sglang/kernels/ops/quantization/sail_mxfp4.py",
            "python/sglang/kernels/ops/quantization/per_token_quant_fp8.py",
        ):
            file = self.source / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("changed")
            current = run()
            self.assertNotEqual(current, previous)
            previous = current
        expired, active = [root / (char * 32) for char in "ef"]
        for path in (expired, active):
            path.mkdir()
            marker = path / ".last_used"
            marker.touch()
            os.utime(marker, (1, 1))
        with (active / ".in_use").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            run()
            self.assertTrue(active.is_dir())
            self.assertFalse(expired.exists())
        self.env["PPU_CI_JIT_CACHE_MAX_ENTRIES"] = "1"
        run()
        self.assertEqual([d for d in root.iterdir() if d.is_dir()], [current])


if __name__ == "__main__":
    unittest.main()
