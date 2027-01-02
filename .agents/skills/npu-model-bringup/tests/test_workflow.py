"""CPU-only bootstrap and example checks. Run with python3 -I tests/test_workflow.py."""

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ASSETS = SCRIPTS.parent / "assets"
BOOTSTRAP = SCRIPTS / "e0/e0_bootstrap.py"
BASH = runpy.run_path(str(BOOTSTRAP))["coordinator_bash"]()
SERVE = ASSETS / "serve/serve.sh"
PREFILL = ASSETS / "bench/bench_16k_0k_r0_p0_cc32_rr0_n64.sh"
DECODE = ASSETS / "bench/bench_16k_1k_r100_p1_cc32_rr0_n64.sh"


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def shell_env(self, **settings):
        env = dict(PATH=os.environ["PATH"], HOME=str(self.root), **settings)
        if os.name == "nt":
            env["SystemRoot"] = os.environ["SystemRoot"]
            env["OS"] = "Windows_NT"
            env["TEMP"] = str(self.root)
            # Git Bash prepends its own tools before user PATH, including a real curl.
            setup = self.root / "shell-env"
            setup.write_text(
                'export PATH="$HOME:$PATH"\n'
                'export MSYS2_ARG_CONV_EXCL="*"\n'
                'if [[ ! -f $HOME/python3 ]]; then python3() { "$TEST_PYTHON" "$@"; }; fi\n'
                'flock() { [[ $1 == -n ]] && : >&"$2"; }\n',
                newline="\n",
            )
            env["TEST_PYTHON"] = Path(sys.executable).as_posix()
            env["BASH_ENV"] = setup.as_posix()
        else:
            env["PATH"] = f"{self.root}:{env['PATH']}"
        return env

    def argv(self, script, *changes, **extra_env):
        # Run a private copy with a fake Python entry point, not the actual server/client.
        fake = self.root / "python3"
        fake.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\"\n", newline="\n")
        fake.chmod(0o755)
        (self.root / "repos/sglang").mkdir(parents=True, exist_ok=True)
        (self.root / "aisbench/tools").mkdir(parents=True, exist_ok=True)
        source = script.read_text(encoding="utf8").replace(
            "/workspace/bringup", self.root.as_posix()
        )
        source = source.replace(
            "/usr/local/Ascend/ascend-toolkit/latest/set_env.sh", "/dev/null"
        )
        source = source.replace("/usr/local/Ascend/nnal/atb/set_env.sh", "/dev/null")
        for old, new in changes:
            self.assertIn(old, source)
            source = source.replace(old, new)
        copy = self.root / script.name
        copy.write_text(source, encoding="utf8", newline="\n")
        env = self.shell_env(**extra_env)
        cmd = subprocess.check_output([BASH, copy.as_posix()], env=env, cwd=self.root)
        return cmd.decode().removesuffix("\0").split("\0")

    def test_stage_order_matches_assignments_and_checkpoint(self):
        root = SCRIPTS.parent
        guide = (root / "SKILL.md").read_text(encoding="utf-8")
        templates = (root / "references/state-templates.md").read_text(encoding="utf-8")
        headings = re.findall(r"^## ([ES]\d+(?:\.\d+)? .+)$", guide, re.M)
        stages = [heading.split()[0] for heading in headings]
        self.assertEqual(stages, ["E0", "S1", "S2", "S3", "S3.5", "S4", "S5", "S6"])
        navigation = re.findall(r"\[([ES]\d[^\]]+)\]\(#([^)]+)\)", guide)
        self.assertEqual([title for title, _ in navigation], headings)
        for title, anchor in navigation:
            self.assertEqual(anchor, title.lower().replace(".", "").replace(" ", "-"))
        self.assertIn("`" + "|".join([*stages, "blocked"]) + "`", templates)

    def test_handbooks_are_reachable_directly_from_the_workflow(self):
        """Workers must not need to follow a chain of handbooks to find a procedure."""
        root = SCRIPTS.parent
        guide = (root / "SKILL.md").read_text(encoding="utf-8")
        links = set(re.findall(r"\]\((references/[^)#]+\.md)[#)]", guide))
        handbooks = sorted((root / "references").rglob("*.md"))
        self.assertEqual(links, {p.relative_to(root).as_posix() for p in handbooks})
        for handbook in handbooks:
            with self.subTest(handbook=handbook.name):
                text = handbook.read_text(encoding="utf-8")
                self.assertNotRegex(text, r"\]\((?!https?://)[^#)\s]+\.md[#)]")

    def test_service_copy_uses_model_and_topology_edits(self):
        baseline = self.argv(SERVE)
        self.assertEqual(baseline[:2], ["-m", "sglang.launch_server"])
        self.assertIn("--trust-remote-code", baseline)
        self.assertNotIn("--dp-size", baseline)
        edited = self.argv(
            SERVE,
            ("MODEL=/models/Qwen3-235B-A22B-Instruct-2507", 'MODEL="/weights/Model Q"'),
            ("--tp-size 16", "--tp-size 8"),
            ("--ep-size 16", "--ep-size 8"),
            ("--attn-dp-size 16", "--attn-dp-size 8"),
            ("--port 30000", "--port 30123"),
            ("--trust-remote-code", ""),
        )
        self.assertEqual(edited[edited.index("--model-path") + 1], "/weights/Model Q")
        self.assertEqual(edited[edited.index("--served-model-name") + 1], "Model Q")
        for flag in ("--tp-size", "--ep-size", "--attn-dp-size"):
            self.assertEqual(baseline[baseline.index(flag) + 1], "16")
            self.assertEqual(edited[edited.index(flag) + 1], "8")
        self.assertEqual(edited[edited.index("--port") + 1], "30123")
        self.assertNotIn("--trust-remote-code", edited)

    def test_moe_tuning_example(self):
        args = self.argv(SERVE)
        self.assertEqual(args[args.index("--moe-a2a-backend") + 1], "ascend_ops")
        self.assertIn("--disable-shared-experts-fusion", args)
        config = json.loads(args[args.index("--moe-ascend-ops-config") + 1])
        self.assertEqual(config, {"prefill": "fused_op", "decode": "fused_op"})
        self.assertEqual(args[args.index("--cuda-graph-backend-decode") + 1], "full")
        first = args.index("--cuda-graph-bs-decode") + 1
        self.assertEqual(args[first : first + 5], ["1", "2", "4", "8", "10"])
        ranks = int(args[args.index("--attn-dp-size") + 1])
        self.assertEqual(
            int(args[args.index("--chunked-prefill-size") + 1]), 1920 * ranks
        )
        self.assertEqual(
            int(args[args.index("--max-running-requests") + 1]), 10 * ranks
        )

    def test_native_profiler_uses_server_path_and_keeps_key_out_of_argv(self):
        profile = ASSETS / "profile/profile.sh"
        output = "/trial P/profiles"
        args = self.argv(
            profile,
            SGLANG_TORCH_PROFILER_DIR=output,
            SGLANG_ADMIN_API_KEY="test-only",
        )
        self.assertEqual(
            args,
            [
                "-m",
                "sglang.profiler",
                "--url",
                "http://127.0.0.1:30000",
                "--output-dir",
                output,
                "--num-steps",
                "5",
                "--cpu",
                "--gpu",
            ],
        )

    def test_profiler_does_not_trace_admin_key(self):
        """An inherited shell trace must not log the admin key during validation."""
        env = self.shell_env(SGLANG_ADMIN_API_KEY="private-test-value")
        result = subprocess.run(
            [BASH, "-x", (ASSETS / "profile/profile.sh").as_posix()],
            env=env,
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(env["SGLANG_ADMIN_API_KEY"], result.stdout + result.stderr)

    def test_profile_requests_respect_server_mode(self):
        """Only V2 selects a stage and only a manual default capture sends stop."""
        guide = SCRIPTS.parent / "references/profiling.md"
        http = guide.read_text(encoding="utf-8").split("### Direct HTTP control\n")[1]
        blocks = re.findall(r"```bash\n(.*?)```", http.split("\n### ")[0], re.S)
        curl = self.root / "curl"
        curl.write_text(
            "#!/bin/bash\n"
            "IFS= read -r header\n"
            '[[ $header == "Authorization: Bearer $SGLANG_ADMIN_API_KEY" ]] || exit 1\n'
            'printf "%s\\\\0" "$@"\n'
        )
        curl.chmod(0o755)
        env = self.shell_env(
            REMOTE_TRIAL='/trial with "quotes"',
            PORT="30123",
            SGLANG_ADMIN_API_KEY="test-only",
        )
        for impl, mode, phase in [
            ("default", "auto", "P"),
            ("default", "manual", "D"),
            ("v2", "auto", "P"),
            ("v2", "auto", "D"),
            ("v2", "manual", "D"),
        ]:
            with self.subTest(impl=impl, mode=mode, phase=phase):
                result = subprocess.run(
                    [BASH],
                    input="\n".join(blocks),
                    cwd=self.root,
                    env=dict(env, IMPL=impl, MODE=mode, PHASE=phase),
                    capture_output=True,
                    text=True,
                )
                self.assertNotIn(
                    env["SGLANG_ADMIN_API_KEY"], result.stdout + result.stderr
                )
                if impl == "v2" and mode == "manual":
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.split("\0")
                urls = [arg for arg in args if arg.startswith("http://")]
                base = "http://127.0.0.1:30123"
                expected = [base + "/start_profile"]
                if mode == "manual":
                    expected.append(base + "/stop_profile")
                self.assertEqual(urls, expected)
                body = json.loads(args[args.index("--data") + 1])
                destination = f"{env['REMOTE_TRIAL']}/profiles/{phase}"
                self.assertEqual(body["output_dir"], destination)
                self.assertEqual(body.get("num_steps"), 5 if mode == "auto" else None)
                self.assertEqual(body.get("profile_by_stage", False), impl == "v2")
                stage = "prefill" if phase == "P" else "decode"
                expected_stages = [stage] if impl == "v2" else None
                self.assertEqual(body.get("profile_stages"), expected_stages)

    def test_aisbench_example_keeps_phases_separate(self):
        p = self.argv(PREFILL)
        d = self.argv(DECODE)
        for args in (p, d):
            self.assertEqual(args[0], "aisbench_test.py")
            self.assertEqual(args[args.index("--input_len") + 1], "16384")
            self.assertEqual(args[args.index("--concurrency") + 1], "32")
            self.assertEqual(args[args.index("--data_num") + 1], "64")
            self.assertEqual(args[args.index("--request_rate") + 1], "0")
            self.assertEqual(args[args.index("--npu_num") + 1], "8")
        self.assertEqual(p[p.index("--dataset_type") + 1], "normal")
        self.assertNotIn("--prefix_test", p)
        self.assertNotIn("--repeat_rate", p)
        self.assertEqual(d[d.index("--dataset_type") + 1], "prefix_cache")
        self.assertEqual(d[d.index("--prefix_seed") + 1], "42")
        self.assertEqual(p[p.index("--output_len") + 1], "1")
        self.assertIn("--prefix_test", d)
        self.assertEqual(d[d.index("--output_len") + 1], "1024")
        self.assertEqual(d[d.index("--repeat_rate") + 1], "100%")
        self.assertEqual(d[d.index("--prefix_num") + 1], "1")
        service = self.argv(SERVE)
        self.assertNotIn("--disable-radix-cache", service)
        self.assertEqual(
            d[d.index("--dp") + 1], service[service.index("--attn-dp-size") + 1]
        )
        p_trial = self.argv(PREFILL, ("CONCURRENCY=32", "CONCURRENCY=4"))
        d_trial = self.argv(
            DECODE,
            ("CONCURRENCY=32", "CONCURRENCY=96"),
            ("REQUESTS=64", "REQUESTS=192"),
            ("--dp 16", "--dp 2"),
            ("--npu_num 8", "--npu_num 4"),
        )
        for args, concurrency, requests, output in [
            (p_trial, "4", "64", "1"),
            (d_trial, "96", "192", "1024"),
        ]:
            self.assertEqual(args[args.index("--concurrency") + 1], concurrency)
            self.assertEqual(args[args.index("--data_num") + 1], requests)
            self.assertEqual(args[args.index("--output_len") + 1], output)
        self.assertNotIn("--prefix_test", p_trial)
        self.assertIn("--prefix_test", d_trial)
        self.assertEqual(d_trial[d_trial.index("--dp") + 1], "2")
        self.assertEqual(d_trial[d_trial.index("--npu_num") + 1], "4")

    @unittest.skipUnless(os.name == "posix", "executes Linux AISBench launchers")
    def test_benchmark_checks_actual_dataset_and_stream_mode(self):
        """Working help commands must not hide a missing GSM8K runtime dependency."""
        source = self.root / "aisbench_auto_tools_prefix"
        source.mkdir()
        for name in (
            "cal_prefix_hit_rate.py",
            "data_picker.py",
            "generate_dataset.py",
            "save_file.py",
            "GSM8K.jsonl",
        ):
            (source / name).touch()
        (source / "aisbench_test.py").write_text(
            "print('--prefix_seed --prefix_test --repeat_rate --dp --output_len')"
        )
        template = source / "default_api.py"
        template.write_text("models = [dict(\n    type=test_type_for_replace,\n)]\n")
        bench = self.root / "aisbench_benchmark/ais_bench/benchmark"
        (bench / "cli").mkdir(parents=True)
        (bench / "cli/main.py").touch()
        (bench / "models.py").write_text("VLLMCustomAPIChatStream = object()\n")
        dataset = bench / "datasets"
        dataset.mkdir()
        (dataset / "__init__.py").write_text(
            "try:\n    from .gsm8k import GSM8KDataset\nexcept ImportError:\n    pass\n"
        )
        (dataset / "gsm8k.py").write_text(
            "import missing_gsm8k_dependency\nclass GSM8KDataset: pass\n"
        )
        python = self.root / "python3"
        python.write_text(
            f'#!/bin/bash\nif [[ $3 == -c ]]; then exit 0; fi\nexec "{sys.executable}" "$@"\n'
        )
        python.chmod(0o755)
        env = self.shell_env()
        cmd = [BASH, SCRIPTS / "e0/prepare_aisbench.sh", self.root, "apply", "", "1"]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No module named 'missing_gsm8k_dependency'", result.stderr)
        (self.root / "lib").mkdir()
        (self.root / "lib/missing_gsm8k_dependency.py").touch()
        subprocess.check_output(cmd, env=env)
        copy = (self.root / "tools/default_api.py").read_text()
        for client, expected in [
            ("VLLMCustomAPIChatStream", True),
            ("VLLMCustomAPIChat", False),
        ]:
            scope = {client: object()}
            exec(copy.replace("test_type_for_replace", client), scope)
            self.assertIs(scope["models"][0]["stream"], expected)
        self.assertNotIn("stream=", template.read_text())

    @unittest.skipUnless(os.name == "posix", "uses a POSIX launcher fixture")
    def test_bootstrap_skips_a_broken_python3_without_replaying_e0(self):
        """An unusable python3 on PATH must not hide a working python command."""
        stub = self.root / "python3"
        stub.write_text("#!/bin/bash\nexit 49\n")
        stub.chmod(0o700)
        (self.root / "python").symlink_to(sys.executable)
        proc = subprocess.run(
            ["bash", BOOTSTRAP.with_name("bootstrap.sh"), "--dry-run", "--json"],
            cwd=self.root,
            env={"PATH": f"{self.root}:{os.environ['PATH']}"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(json.loads(proc.stdout)["blockers"][0]["step"], "config")
        self.assertFalse((self.root / "E0_RESULT.json").exists())

    def test_plan_no_remote_or_receipt(self):
        config = dict(
            schema="npu-bringup-e0/v1",
            target=dict(alias="invalid.invalid", machine_type="A3", npu_mode="direct"),
            mindie=dict(client="example"),
            container=dict(name="example", work_root="/work", weights_path="/model"),
        )
        for path, rc in [("/work", 0), ("/work/../root", 2)]:
            config["container"]["work_root"] = path
            (self.root / "e0.json").write_text(json.dumps(config))
            p = subprocess.run(
                [sys.executable, "-I", BOOTSTRAP, "--dry-run", "--json"],
                cwd=self.root,
                env={"PATH": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, rc, p.stderr)
            self.assertEqual(
                json.loads(p.stdout)["status"], "blocked" if rc else "planned"
            )
            self.assertFalse((self.root / "E0_RESULT.json").exists())

    def test_image_only_plan(self):
        cfg = dict(
            schema="npu-bringup-e0/v1",
            target=dict(alias="test", machine_type="A3", npu_mode="static-only"),
            mindie=dict(client="example"),
            container=dict(
                work_root="/work", weights_path="/data/model", privileged=True
            ),
        )
        template = json.loads((ASSETS / "config/e0.example.json").read_bytes())
        self.assertIn("image", template["container"])
        self.assertNotIn("name", template["container"])
        for image, path, rc in [
            (None, "/data/model", 2),
            ("test/image:one", "/home", 2),
            ("test/image:one", "/data/model", 0),
        ]:
            cfg["container"].update(image=image, weights_path=path)
            (self.root / "e0.json").write_text(json.dumps(cfg))
            p = subprocess.run(
                [sys.executable, "-I", BOOTSTRAP, "--dry-run", "--json"],
                cwd=self.root,
                env={"PATH": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, rc, p.stderr)
            self.assertFalse((self.root / "E0_CONTAINER.json").exists())

    def test_plan_requires_one_explicit_integration(self):
        cfg = dict(
            schema="npu-bringup-e0/v1",
            target=dict(alias="test", machine_type="A3", npu_mode="static-only"),
            container=dict(
                image="example:test",
                work_root="/work",
                weights_path="/data/model",
                privileged=True,
            ),
        )
        for supplied, expected in [
            (None, 2),
            ("--all", 2),
            ("all", 2),
            ("auto", 2),
            ("first,second", 2),
            ("4c09dc39d4ef", 2),
            ("example-client", 0),
        ]:
            if supplied:
                cfg["mindie"] = dict(client=supplied)
            (self.root / "e0.json").write_text(json.dumps(cfg))
            proc = subprocess.run(
                [sys.executable, "-I", BOOTSTRAP, "--dry-run", "--json"],
                cwd=self.root,
                env={"PATH": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, expected, proc.stderr)
            if expected:
                self.assertIn(
                    "mindie.client", json.loads(proc.stdout)["blockers"][0]["error"]
                )

    def test_native_docker_only_and_lost_reply(self):
        mod = runpy.run_path(str(BOOTSTRAP))
        state = self.root / "E0_CONTAINER.json"
        c = dict(
            image="test/image:one",
            work_root="/work",
            weights_path="/models/model",
            privileged=True,
        )
        image_id = "sha256:" + "1" * 64
        actual = {}
        created = []

        def docker(action, *args):
            if action == "image":
                return image_id
            if action == "create" and not actual:
                name = args[0]
                created.append(name)
                self.assertEqual(
                    args[1:],
                    (image_id, "/models/model", "0,1,2,3", "A3", "--privileged"),
                )
                actual.update(
                    Name="/" + name,
                    Id="2" * 64,
                    Image=image_id,
                    Config=dict(
                        Labels={"sglang.bringup.e0": name},
                        Entrypoint=["sleep"],
                        Cmd=["infinity"],
                    ),
                    HostConfig=dict(
                        Privileged=True, IpcMode="host", NetworkMode="host"
                    ),
                )
                raise RuntimeError("reply lost")
            self.assertIn(action, ["inspect", "create"])
            self.assertIn(args[0], [actual["Id"], created[0]])
            return json.dumps(actual)

        def provision():
            return mod["bound_container"](
                {"alias": "test"},
                c,
                dict(device_ids=[0, 1, 2, 3], machine_type="A3"),
                "apply",
                state,
                docker,
            )

        with self.assertRaisesRegex(RuntimeError, "reply lost"):
            provision()
        self.assertEqual(provision()["Id"], actual["Id"])
        self.assertEqual(provision()["Name"], actual["Name"])
        self.assertEqual(len(created), 1)
        for obj, key, bad in [
            (actual["HostConfig"], "Privileged", False),
            (actual["Config"], "Labels", {}),
            (actual, "Image", "sha256:" + "3" * 64),
        ]:
            original = obj[key]
            obj[key] = bad
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                provision()
            obj[key] = original

    def inventory_sample(self, product, cards, dies):
        listing = f"Total Count : {cards}\n"
        rows = []
        for card in range(cards):
            listing += f"NPU ID : {card}\nChip Count : {dies // cards}\n"
            for chip in range(dies // cards):
                rows.append(f"| {card} {product} | OK | 40 |")
                if dies != cards:
                    rows.append(
                        f"| {chip} {card * (dies // cards) + chip} | 0000:11:00.0 |"
                    )
        rows.append("| NPU | Process id | Process name |")
        rows.extend(f"| No running processes found in NPU {i} |" for i in range(cards))
        return dict(
            python="3.9",
            tz="+0000",
            nodes=list(range(dies)),
            listing=listing,
            info="\n".join(rows),
        )

    def test_a3_and_a5_inventory_and_image(self):
        mod = runpy.run_path(str(BOOTSTRAP))
        for machine, product, cards, dies in [
            ("A3", "Ascend910", 8, 16),
            ("A5", "Ascend950DT", 8, 8),
        ]:
            t = dict(alias="test", machine_type=machine, npu_mode="static-only")
            observed = self.inventory_sample(product, cards, dies)
            result = mod["inventory"](t, observed)
            self.assertEqual(result["device_ids"], list(range(dies)))
            self.assertEqual(result["busy"], [])
            self.assertEqual(result["physical_cards"], cards)
            self.assertEqual(result["npu_mode"], "static-only")
            for wrong in (
                observed["info"].replace(product, "Ascend999"),
                observed["info"].replace("OK", "Alarm", 1),
                observed["info"].replace(
                    "No running processes found in NPU 1", "unavailable"
                ),
            ):
                with self.assertRaises(ValueError):
                    mod["inventory"](t, dict(observed, info=wrong))
            with self.assertRaises(ValueError):
                mod["inventory"](t, dict(observed, nodes=[0]))
            cfg = dict(
                schema="npu-bringup-e0/v1",
                target=t,
                mindie={"client": "example"},
                container=dict(
                    image="test/sglang:cann9.3.0.P250-950-20261223",
                    privileged=True,
                    work_root="/work",
                    weights_path="/models/weights",
                ),
            )
            if machine == "A3":
                with self.assertRaisesRegex(ValueError, "platform marker"):
                    mod["validate"](cfg)
            else:
                mod["validate"](cfg)
                cfg["container"]["image"] = "test/sglang:cann9.3.0.P250-a3-20261223"
                with self.assertRaisesRegex(ValueError, "platform marker"):
                    mod["validate"](cfg)
            cfg["container"]["privileged"] = False
            with self.assertRaisesRegex(ValueError, "approval"):
                mod["validate"](cfg)

    @unittest.skipUnless(shutil.which("ssh"), "requires OpenSSH")
    def test_long_scratch_preserves_ssh_route_without_oversized_socket(self):
        """A valid SSH exit alone cannot prove that the alias and proxy were applied."""
        config = self.root / "client config"
        config.write_text(
            "Host test\n    HostName target.invalid\n    Port 2222\n    ProxyCommand false\n"
            "    StrictHostKeyChecking no\n    ForwardAgent yes\n"
        )
        target = dict(alias="test", ssh_config=str(config))
        scratch = self.root / ("run-" * 28)
        scratch.mkdir()
        route = runpy.run_path(str(BOOTSTRAP))["ssh_route"](target, scratch)
        result = subprocess.check_output(
            ["ssh", "-G", "-T", *route[1:]], encoding="utf8"
        )
        self.assertIn("hostname target.invalid\n", result)
        self.assertIn("port 2222\n", result)
        self.assertIn("proxycommand false\n", result)
        self.assertIn("stricthostkeychecking true\n", result)
        self.assertIn("forwardagent no\n", result)
        if os.name == "posix":
            self.assertIn("controlmaster false\n", result)
            self.assertNotIn("controlpath /", result)

    def test_direct_host_uses_only_ssh_and_native_inventory(self):
        mod = runpy.run_path(str(BOOTSTRAP))
        target = dict(
            alias="test", machine_type="A5", host="test", user="tester", port=22
        )
        cfg = dict(
            schema="npu-bringup-e0/v1",
            target=target,
            mindie=dict(client="example"),
            container=dict(name="example", work_root="/work", weights_path="/model"),
        )
        mod["validate"](cfg)
        self.assertEqual(target["npu_mode"], "static-only")
        for legacy in ("shared", "exclusive"):
            target["npu_mode"] = legacy
            with self.assertRaisesRegex(ValueError, "static-only"):
                mod["validate"](cfg)
        target["npu_mode"] = "direct"
        mod["validate"](cfg)
        observed = self.inventory_sample("Ascend950DT", 1, 1)
        observed["info"] = observed["info"].replace(
            "No running processes found in NPU 0", "0 | 123 | worker"
        )
        fake_ssh = self.root / "ssh"
        fake_ssh.write_text(
            "#!/bin/bash\n[[ $1 == 'bash -s --' ]] || exit 2\n"
            "script=$(cat)\n[[ $script == *npu-smi* && $script != *mindie* ]] || exit 3\n"
            f"printf '%s\\n' '{json.dumps(observed)}'\n"
        )
        fake_ssh.chmod(0o755)
        result = mod["host"](target, [BASH, fake_ssh.as_posix()])
        self.assertEqual(result["busy"], [0])
        self.assertNotIn("remote_doctor", result)
        self.assertEqual(result["npu_mode"], "direct")

    def test_dual_chip_busy_mapping_and_incomplete_rows(self):
        inventory = runpy.run_path(str(BOOTSTRAP))["inventory"]
        target = dict(alias="test", machine_type="A3", npu_mode="direct")
        observed = self.inventory_sample("Ascend910", 2, 4)
        busy = observed["info"].replace(
            "No running processes found in NPU 1", "1 1 | 100 | worker"
        )
        self.assertEqual(inventory(target, dict(observed, info=busy))["busy"], [3])
        for info in [
            busy + "\n| 0 0 | 999 | worker |",
            busy.replace("1 3 | 0000", "1 2 | 0000"),
            busy.split("Process id")[0],
        ]:
            with self.assertRaises(ValueError):
                inventory(target, dict(observed, info=info))

    def test_local_install_and_kb_cli_do_not_require_a_host(self):
        mod = runpy.run_path(str(BOOTSTRAP))
        cli = self.root / "mindie"
        cli.write_text("""#!/bin/bash
case $1 in
  doctor) printf '%s\\n' '{"hosts":[{"host_id":"example","status":"healthy"}],"checks":[{"name":"privacy","details":"tier=local-only"}],"ok":true}' ;;
  --version) printf '%s\\n' 'mindie-agent test' ;;
  *) exit 97 ;;
esac
""")
        cli.chmod(0o755)
        ssh = self.root / "ssh"
        ssh.write_text("#!/bin/sh\nexit 97\n")
        ssh.chmod(0o755)
        with patch.dict(
            os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"]
        ):
            result = mod["local"](
                dict(client="example", bin=str(cli)), "check", self.root
            )
        self.assertEqual(Path(result["cli"]), cli)
        self.assertTrue(result["doctor_ok"])

    def test_local_install_identifies_failed_step_without_dumping_installer_json(self):
        """A JSON-only installer failure must identify the failed phase without exposing its output."""
        local = runpy.run_path(str(BOOTSTRAP))["local"]
        cli = self.root / "mindie"
        cli.write_text("""#!/bin/bash
if [[ $1 == doctor ]]; then
    printf '%s\\n' '{"hosts": []}'
    exit 0
fi
printf '%s\\n' '{"detail": "private payload"}'
[[ $* == *--dry-run* && $FAIL_AT == install ]] || exit 7
""")
        cli.chmod(0o755)
        ssh = self.root / "ssh"
        ssh.write_text("#!/bin/bash\nexit 97\n", newline="\n")
        ssh.chmod(0o700)
        for step in ("plan", "install"):
            with (
                self.subTest(step=step),
                patch.dict(
                    os.environ,
                    FAIL_AT=step,
                    PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, f"MindIE {step} failed"
                ) as error:
                    local(dict(client="example", bin=str(cli)), "apply", self.root)
                self.assertNotIn("private payload", str(error.exception))
                self.assertIn("exit 7", str(error.exception))

    def test_image_hal_order(self):
        """Only override a shadowed driver; preserve the remaining image search path."""
        docker = self.root / "docker"
        docker.write_text(
            "#!/bin/bash\n[[ $1 == image && $2 == inspect && $6 == test ]] || exit 1\n"
            'printf "%s\\n" "$IMAGE_ENV"\n'
        )
        docker.chmod(0o755)
        driver = "/usr/local/Ascend/driver/lib64/driver"
        stub = "/toolkit/arch/devlib/device"
        other = "/tools with spaces:/cann/lib64"
        for original, corrected in [
            (
                f"{other}:{stub}:/x/devlib/device/:{driver}:",
                f"{other}:{driver}:{stub}:/x/devlib/device/:",
            ),
            (f"{stub}/:{driver}/", f"{driver}/:{stub}/"),
            (f"{other}:{driver}:{stub}", None),
            (f"{other}:{driver}", None),
            (f"{stub}:{other}", None),
            (f"{stub}-backup:{driver}", None),
            (None, None),
        ]:
            image = ["OTHER=unchanged"]
            if original is not None:
                image.append("LD_LIBRARY_PATH=" + original)
            result = subprocess.check_output(
                [
                    BASH,
                    (SCRIPTS / "e0/create_container.sh").as_posix(),
                    "driver-env",
                    "test",
                ],
                env=self.shell_env(IMAGE_ENV=json.dumps(image)),
                text=True,
            )
            self.assertEqual(
                result, f"LD_LIBRARY_PATH={corrected}\n" if corrected else ""
            )

    def test_full_docker_disk_prevents_pull_and_create(self):
        for name, body in {
            "docker": 'printf "%s\\n" "$1" >> "$LOG"; printf "%s\\n" "$ROOT"',
            "df": 'printf "Filesystem 1-blocks Used Available\\n/dev/test 1024 1024 0\\n"',
        }.items():
            stub = self.root / name
            stub.write_text("#!/bin/bash\n" + body + "\n")
            stub.chmod(0o755)
        log = self.root / "commands"
        proc = subprocess.run(
            [
                BASH,
                (SCRIPTS / "e0/create_container.sh").as_posix(),
                "image",
                "example:950",
                "apply",
                "/data/model",
            ],
            env=self.shell_env(ROOT=self.root.as_posix(), LOG=log.as_posix()),
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("0 bytes available", proc.stderr)
        self.assertEqual(log.read_text().splitlines(), ["info"])

    def test_offline_operator_revision(self):
        """An offline check must honor a recorded fallback but reject a moved branch."""
        mod = runpy.run_path(str(BOOTSTRAP))
        name = "ops-transformer"
        url = mod["RUNTIME"][name][0]
        c = dict(id="container", image_id="image", cann="9.3.0.P250", work_root="/work")
        path = f"/work/repos/{name}"
        pin = dict(path=path, url=url, ref="master", commit="1" * 40)
        receipt = dict(evidence=dict(container=c, repos={name: pin}))
        resolve = mod["operator_revision"]
        self.assertEqual(resolve(self.root, c, path, url, "check"), (c["cann"], None))
        (self.root / "E0_RESULT.json").write_text(json.dumps(receipt))
        for key in ("id", "image_id", "cann"):
            other = dict(c, **{key: "different"})
            self.assertEqual(
                resolve(self.root, other, path, url, "check"), (other["cann"], None)
            )
        for action in ("apply", "check"):
            self.assertEqual(
                resolve(self.root, c, path, url, action), ("master", pin["commit"])
            )
        docker = self.root / "docker"
        docker.write_text(
            '#!/bin/bash\nif [[ $2 == -i ]]; then printf "%040d\\n" 2; else printf yes; fi\n'
        )
        docker.chmod(0o755)
        with (
            patch.dict(os.environ, self.shell_env()),
            self.assertRaisesRegex(ValueError, "ops-transformer master moved"),
        ):
            mod["repos"]({}, c, [BASH, "-c"], "check", self.root)

    def test_shared_git_task_preserves_dirty_local_checkout(self):
        src = self.root / "fixture"
        src.mkdir()

        def git(*args):
            return subprocess.check_output(["git", "-C", src, *args], text=True).strip()

        git("init", "-q", "-b", "main")
        (src / "file.md").write_text("source")
        git("add", "file.md")
        git(
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        )
        head = git("rev-parse", "HEAD")
        target = self.root / "dest"
        script = SCRIPTS / "e0/prepare_repos.sh"
        cli = [
            BASH,
            script.as_posix(),
            "clone",
            target.as_posix(),
            src.as_uri(),
            "main",
        ]
        self.assertEqual(subprocess.check_output(cli, text=True).strip(), head)
        self.assertEqual(subprocess.check_output(cli, text=True).strip(), head)
        (target / "file.md").write_text("must survive")
        result = subprocess.run(cli, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((target / "file.md").read_text(), "must survive")


if __name__ == "__main__":
    unittest.main()
