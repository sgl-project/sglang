import re
import unittest

import sgl_kernel  # noqa: F401
import torch

kernel = torch.ops.sgl_kernel

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    get_available_cpu_ids,
)

register_cpu_ci(est_time=6, suite="extra-tp-test-cpu-intel")


class TestBinding(CustomTestCase):
    def test_binding(self):
        start_id = 1
        n_cpu = 6

        # Confine to an already-set SGLANG_CPU_OMP_THREADS_BIND; otherwise
        # fall back to the original hardcoded core range.
        cpu_ids_list = get_available_cpu_ids(n_cpu)
        if cpu_ids_list is None:
            expected_cores = list(map(str, range(start_id, start_id + n_cpu)))
        else:
            expected_cores = list(map(str, cpu_ids_list[:n_cpu]))
        cpu_ids = ",".join(expected_cores)
        output = kernel.init_cpu_threads_env(cpu_ids)

        bindings = re.findall(r"OMP tid: \d+, core (\d+)", output)
        self.assertEqual(len(bindings), n_cpu)

        self.assertEqual(bindings, expected_cores)


if __name__ == "__main__":
    unittest.main()
