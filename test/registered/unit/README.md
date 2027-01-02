# Unit Tests

CPU-only component tests that do **not** launch a server, load model weights,
or require an accelerator. GPU operator correctness belongs under
`test/registered/kernels/ops/<group>/`.

Before adding any case, read
[`.claude/rules/unit-test-admission.md`](../../../.claude/rules/unit-test-admission.md).
**Default to no new unit test.** Do not add tests for line coverage; every new
case must meet one of the four admission categories, pass the falsification
check, and avoid all listed counterexamples. Prefer adding cases to an existing
file in the same subsystem rather than creating a new file.

## Quick Start

1. Check whether an existing test file under `test/registered/unit/` already
   covers the subsystem, and add a case there only if it meets
   [`.claude/rules/unit-test-admission.md`](../../../.claude/rules/unit-test-admission.md).
2. If a new file is genuinely required (different fixture, dependency, owner, or
   CI contract), mirror `python/sglang/srt/`:
   ```
   srt/mem_cache/radix_cache.py       ->  unit/mem_cache/test_radix_cache.py
   srt/sampling/sampling_params.py    ->  unit/sampling/test_sampling_params.py
   ```
3. Register for CI at the **top of the file** (after imports, before test classes):
   ```python
   from sglang.test.ci.ci_register import register_cpu_ci
   register_cpu_ci(est_time=5, suite="base-a-test-cpu")
   ```
   Hardware-specific tests (AMD/ROCm/HIP/AITER/Gluon/Quark, Ascend NPU, Intel
   XPU, MLU, MUSA, SAIL, MPS) must register on their own backend suite, never
   `base-a-test-cpu` (and never dual-register with `base-a-test-cpu`).
4. Run locally:
   ```bash
   pytest test/registered/unit/ -v            # all unit tests
   pytest test/registered/unit/mem_cache/ -v  # one module
   ```

## Examples

Clean, real-constructor, zero-mock examples in this tree:

- `test/registered/unit/elastic_ep/test_fan_out_straggler.py`
- `test/registered/unit/constrained/test_llguidance_accept_token.py`

### Basic unit test

```python
"""<Live black-box invariant or failure mode this file guards>."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest

from sglang.srt.<module> import TargetClass
from sglang.test.test_utils import CustomTestCase


class TestTargetClass(CustomTestCase):
    def test_concrete_invariant(self):
        obj = TargetClass(...)
        self.assertEqual(obj.method(), expected)


if __name__ == "__main__":
    unittest.main()
```

### Stubbing GPU-only imports for CPU tests

Some modules (e.g. `scheduler.py`, `io_struct.py`) transitively import packages like
`sgl_kernel` that require a GPU to initialize. To run CPU contract tests against
these modules on CPU-only CI, stub the problematic package **before** importing it.

`maybe_stub_sgl_kernel()` in `test_utils.py` does this for `sgl_kernel`: it's a no-op
on GPU machines, and on CPU it installs a `sys.meta_path` finder that auto-creates empty
stub modules for all `sgl_kernel.*` submodules.

```python
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.managers.io_struct import FlushCacheReqInput
from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
```

See `maybe_stub_sgl_kernel()` in `python/sglang/test/test_utils.py` for the
implementation. Do not mutate `sys.modules` directly or inject fake GPU/vendor
packages (`deep_gemm`, `aiter`, `torch_npu`, `flashinfer`) via
`patch.dict("sys.modules", ...)` or `monkeypatch.setitem(sys.modules, ...)` to
force hardware-specific code to run on CPU CI; test hardware paths on their
target hardware suite or E2E instead.

Construct backends through their real constructors; use `published_topology()`
from `sglang.test.test_utils` to scope runtime configuration on CPU. If an optional
accelerator import leaves a kernel symbol undefined, replace that boundary with
a scoped `patch.object(module, "kernel", replacement, create=True)`. Dispatch
tests must fail on unexpected exceptions rather than treating them as evidence
that another route was selected.
Configure speculative routing through `published_topology(speculative_eagle_topk=...)`
rather than removed environment switches, so tests follow the current runtime policy.

## Rules

- **Default to no new unit test**; every case must satisfy
  [`.claude/rules/unit-test-admission.md`](../../../.claude/rules/unit-test-admission.md)
  (and pass `scripts/lint/check_test_anti_patterns.py`).
- **No** `popen_launch_server()` or `Engine(...)`, and **no** model weight loading.
- **No** `__new__` constructor bypasses, mock-only assertions (`assert_called*`,
  `call_args*`, `call_count`, `called`, `mock_calls`, or echoing a mock's own
  return value), or AST/source-string scans (`ast.parse`, `inspect.getsource`,
  `.read_text()` on `.py` / `__file__`).
- Use `CustomTestCase` (from `sglang.test.test_utils`, adds CI retry).
- State the live black-box invariant in the module/test docstring -- never a
  boilerplate `"""Unit tests for foo.py."""`.
