from pathlib import Path

import pytest
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


if __name__ == "__main__":
    checks = Path(__file__).resolve().parents[3] / "unit" / "fault_tolerance"
    raise SystemExit(pytest.main([str(checks)]))
