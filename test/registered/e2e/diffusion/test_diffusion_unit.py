import os

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.ci.diffusion_suite_bridge import run_diffusion_suite

# ci-cost-override: compatibility bridge preserves the existing diffusion lane.
register_cuda_ci(
    est_time=3600,
    stage="base-b-diffusion-unit",
    runner_config="1-gpu-large",
)


if __name__ == "__main__":
    # Tiny CPU kernels otherwise fan out across the entire shared GPU host.
    # Set the default before the runner launches pytest and its workers.
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    run_diffusion_suite("unit")
