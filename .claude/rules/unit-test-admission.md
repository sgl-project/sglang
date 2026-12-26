---
paths:
  - "test/**/*.py"
  - "python/sglang/multimodal_gen/test/**/*.py"
---

# Unit Test Admission Criteria

Default to **no new unit test**. When a change is straightforward, or integration
or E2E tests already cover the behavior, do not add a unit case. A new case
must earn its cost in the per-commit CPU suite; "more coverage" is not a reason.

Admit a new case only when it is one of these four:

1. **Bug regression with a concrete failure mechanism.** Guards a bug that
   actually happened (issue, CI failure, incident). Before committing, verify
   the case fails on the pre-fix code and passes on the fix. State the
   black-box behavior that must not come back in the docstring -- the live
   constraint, not the incident; root cause and repro belong in the issue and
   PR. For concurrency bugs, reproduce the exact interleaving deterministically
   (`create_task` + `sleep(0)` scheduling); a stress loop that cannot hit the
   bug on the buggy code has zero guard value.

2. **Consistency check or non-trivial invariant.** Round-trips, Python/Rust
   parity, agreement across ranks, boundary/alignment math, or protocol
   semantics (FIFO fairness, idempotency). The case must pin down a conclusion
   that required reasoning, not restate the implementation.

3. **Security boundary.** Guards a trust boundary: input validation that must
   reject, authorization that must deny, path containment, or secret/redaction
   handling. Name the concrete misuse the case blocks.

4. **Clean repo-wide structural rule.** One enforcement point for a rule that
   spans the repo and cannot be covered by an integration or E2E test --
   registry completeness, an import ratchet, a single-owner invariant. The rule
   holds everywhere and has one place that enforces it; a shape check for one
   function is not structural. Example:
   `test/registered/unit/test_global_config_read_ratchet.py`.

## Explicitly rejected

These patterns do not qualify, even when the code they touch is hard to reach:

- **`__new__` constructor bypasses.** `X.__new__(X)` or `object.__new__(X)`
  plus hand-set attributes skips `__init__` and breaks on every new constructor
  field. Build the object through its real constructor, extract the testable
  logic into a plain module or function the test constructs directly, or drop
  the test. `scripts/lint/check_test_anti_patterns.py` rejects new
  `.__new__(...)` calls in `test/registered/` and `python/sglang/test/`.
- **Echoed constants and defaults.** Re-asserting a production constant,
  default, or one-line getter against its own value.
- **Mock-call or wiring tests.** Cases whose only evidence is `assert_called*`,
  `call_args*`, `call_count`, `called`, `mock_calls`, or echoing a mock's own
  return value. Mock an external boundary only when the assertion still checks
  an observable result, state transition, or error.
  `scripts/lint/check_test_anti_patterns.py` rejects new mock-only test
  functions in `test/registered/`.
- **AST or source-string code-shape scans.** Assertions over source text or
  ASTs that pin how a function body is written, literal code fragments, exact
  call-site counts, or `ast.parse` + `exec` method-extraction hacks.
  `scripts/lint/check_test_anti_patterns.py` rejects new `ast.parse`,
  `inspect.getsource`, `inspect.getsourcelines`, and `.read_text()` calls on
  `__file__` / `.py` source paths in `test/registered/`; genuine repo-wide
  structural checks belong in `scripts/lint/` as pre-commit hooks.
- **Single-model or niche-hardware cases in `base-a-test-cpu`.** Model-specific
  or accelerator-specific behavior (AMD/ROCm/HIP/AITER/Gluon/Quark, Ascend NPU,
  Intel XPU, MLU, MUSA, SAIL, MPS) belongs in its own hardware suite or in the
  matching E2E, nightly, or weekly tier -- regardless of which directory under
  `test/registered/unit/` the file lives in. `base-a-test-cpu` is only for
  CPU-only, hardware-agnostic component contracts; never dual-register a file
  on both `base-a-test-cpu` and a hardware suite.
  `scripts/lint/check_test_anti_patterns.py` rejects new `base-a-test-cpu`
  registrations under `test/registered/unit/npu/` and
  `test/registered/unit/hardware_backend/{musa,mlu,mlx}/`.
- **Fake `sys.modules` package injection to simulate GPU or vendor code on CPU.**
  Do not inject fake GPU/vendor packages (such as `deep_gemm`, `aiter`,
  `torch_npu`, or `flashinfer`) via `monkeypatch.setitem(sys.modules, ...)` or
  `patch.dict("sys.modules", ...)` just to exercise hardware paths on CPU CI.
  Use `maybe_stub_sgl_kernel()` only for transitive `sgl_kernel` imports on
  genuine CPU-agnostic contracts; test hardware paths on their real hardware
  suite or E2E.
- **Hand-written fake doubles mimicking production state transitions.** Do not
  hand-copy production lifecycle transitions or mutate private attributes (for
  example stubbing a leader/coordinator and poking `_num_live_groups` or
  internal queues) just to assert a thin dispatch wrapper. Construct the real
  object or cover the lifecycle through an integration or E2E test.
- **`mp.spawn` / `get_context("spawn")` in `register_cpu_ci` tests.** Spawning
  fresh Python interpreters re-imports `torch` and `sglang` in every rank and
  dominates CPU CI runtime. Use `fork_ranks` or `get_context("fork")` with
  `run_in_child` from `sglang.test.test_utils` instead (joining any parent
  background threads before forking). `scripts/lint/check_test_anti_patterns.py`
  rejects new spawn calls in `register_cpu_ci` files.

## Counterexamples

Reject patterns like these on sight, even when they increase line coverage:

1. **Echoing a mock's own return value:**

   ```python
   with patch.object(torch, "npu", SimpleNamespace(get_device_name=lambda _: "Ascend-910")):
       assert NPUDeviceMixin().get_device_name(0) == "Ascend-910"
   ```

   Only proves the one-line wrapper forwarded its argument to the patched mock.

2. **Bypassing `__init__` and asserting mocked `call_args`:**

   ```python
   backend = object.__new__(AscendAttnBackend)
   with patch.object(torch_npu, "npu_sparse_flash_attention", return_value=(out, None, None)) as op:
       assert backend._forward_sparse(...) is out
       assert op.call_args.kwargs["layout_kv"] == "TND"
   ```

   Breaks on every refactor of internal attributes or kernel kwargs while testing zero real compute.

3. **Echoing constants, defaults, or Python itself:**

   ```python
   assert Mxfp4W4A4Config.get_name() == "mxfp4"
   assert not Mxfp4W4A4Config().is_static_cfg()
   assert torch.equal(DeepseekVL2MlpProjector(identity_cfg)(x), x)
   ```

   Re-asserts a constant, a one-line getter, or `nn.Identity()`.

4. **Regex or AST-`exec` source scans:**

   ```python
   source = Path(layernorm_module.__file__).read_text()
   assert re.search(r"try:\s*\n\s*from sgl_kernel_npu", source) is not None
   ```

   Pins exact source syntax instead of runtime behavior.

5. **Hardware-skipped tests registered in `base-a-test-cpu`:**

   ```python
   register_cpu_ci(est_time=4, suite="base-a-test-cpu")

   @unittest.skipUnless(_gfx95_available(), "requires gfx95")
   class TestAmdFusedMhcNumerical(unittest.TestCase): ...
   ```

   Pays per-PR CPU import cost while never executing on CPU CI.

## Falsification and docstrings

- Before keeping a new case, name the concrete production deletion or bug that
  turns it red and that no other test catches. If you cannot name one -- or if
  replacing the function under test with a stub returning the mocked value
  still passes -- drop the case.
- Do not write boilerplate module docstrings such as `"""Unit tests for foo.py."""`.
  State the live black-box constraint or invariant the file guards.

If none of the four admitted categories fits, drop the case. Do not rationalize
it as protecting against some future diff or as silent-failure bookkeeping.

Each additional case in a file must guard a distinct failure mode: one strong
case beats several weak ones. Keep admitted cases compact by reusing existing
helpers and minimal inputs rather than repeating boilerplate setups or testing
redundant parameter variants.

New cases join an existing file in the same subsystem by default. Create a new
file only when it needs a different fixture, dependency, owner, or CI contract;
every file pays a separate interpreter-import cost in the CPU gate.

Suite cadence is part of admission: if a failing run cannot be attributed to a
single PR's diff, the test belongs in a nightly or weekly suite rather than a
per-commit lane.

## Good examples

When a new CPU unit test is genuinely admitted, follow short, real-constructor,
zero-mock examples such as:

- `test/registered/unit/elastic_ep/test_fan_out_straggler.py` (protocol/concurrency invariant)
- `test/registered/unit/constrained/test_llguidance_accept_token.py` (state-machine bug regression)

Test mechanics (placement, CI registration, fixtures) live in
[`write-sglang-test`](../../.agents/skills/write-sglang-test/SKILL.md).
