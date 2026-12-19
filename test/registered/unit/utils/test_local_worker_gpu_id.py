"""Unit tests for the local GPU id a worker rank is placed on."""

import itertools
import unittest

from sglang.srt.utils.device import local_worker_gpu_id
from sglang.srt.weight_cache.protocol import compute_local_gpu_id
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BASE_GPU_IDS = (0, 3)
GPU_ID_STEPS = (1, 2, 3)
TOPOLOGIES = ((1, 1), (2, 1), (1, 4), (2, 2), (2, 4), (4, 2), (4, 4))  # (tp, pp)


def _engine_ids(base_gpu_id, step, tp, pp, dp_gpu_offset=0):
    return {
        (pp_rank, tp_rank): local_worker_gpu_id(
            base_gpu_id,
            step,
            tp,
            tp_rank,
            pp_rank,
            pp,
            dp_gpu_offset=dp_gpu_offset,
        )
        for pp_rank in range(pp)
        for tp_rank in range(tp)
    }


class TestLocalWorkerGpuId(CustomTestCase):
    def test_ranks_occupy_distinct_evenly_spaced_gpus(self):
        # tp * pp ranks must land on tp * pp distinct GPUs, base + step * k.
        for base, step, (tp, pp) in itertools.product(
            BASE_GPU_IDS, GPU_ID_STEPS, TOPOLOGIES
        ):
            with self.subTest(base=base, step=step, tp=tp, pp=pp):
                ids = sorted(_engine_ids(base, step, tp, pp).values())
                self.assertEqual(ids, [base + step * k for k in range(tp * pp)])

    def test_pipeline_stage_offset_follows_gpu_id_step(self):
        # tp=2 pp=2 step=2 used to give 0, 2, 2, 4: stage 1 collided with tp rank 1.
        ids = _engine_ids(base_gpu_id=0, step=2, tp=2, pp=2)
        self.assertEqual(ids, {(0, 0): 0, (0, 1): 2, (1, 0): 4, (1, 1): 6})

    def test_dp_gpu_offset_is_added_unscaled(self):
        # The data-parallel controller already scales its offset by gpu_id_step.
        ids = _engine_ids(base_gpu_id=1, step=2, tp=2, pp=2, dp_gpu_offset=8)
        self.assertEqual(sorted(ids.values()), [9, 11, 13, 15])

    def test_ranks_wrap_within_a_node(self):
        # Multi-node: global ranks fold onto the node's local slots.
        self.assertEqual(
            local_worker_gpu_id(
                0, 2, tp_size_per_node=2, tp_rank=3, pp_rank=3, pp_size_per_node=2
            ),
            local_worker_gpu_id(
                0, 2, tp_size_per_node=2, tp_rank=1, pp_rank=1, pp_size_per_node=2
            ),
        )

    def test_weight_cache_daemon_matches_the_engine(self):
        # A daemon and the engine rank it serves must share one physical GPU.
        for base, step, (tp, pp) in itertools.product(
            BASE_GPU_IDS, GPU_ID_STEPS, TOPOLOGIES
        ):
            engine = _engine_ids(base, step, tp, pp)
            for (pp_rank, tp_rank), gpu_id in engine.items():
                with self.subTest(base=base, step=step, tp=tp, pp=pp):
                    self.assertEqual(
                        compute_local_gpu_id(
                            pp_rank,
                            tp_rank,
                            pp,
                            tp,
                            base_gpu_id=base,
                            gpu_id_step=step,
                        ),
                        gpu_id,
                    )


if __name__ == "__main__":
    unittest.main()
