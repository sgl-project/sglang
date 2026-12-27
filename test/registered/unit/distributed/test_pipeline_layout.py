import unittest

from sglang.srt.distributed.pipeline_layout import PipelineLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestPipelineLayout(unittest.TestCase):
    def test_two_four_two_keeps_tp_on_one_tray(self):
        layout = PipelineLayout((2, 4, 2))
        self.assertEqual(
            layout.workers_on_node(0, 2),
            [(0, 0, 0), (0, 1, 1), (2, 0, 2), (2, 1, 3)],
        )
        self.assertEqual(layout.workers_on_node(1, 2), [(1, i, i) for i in range(4)])
        self.assertEqual(layout.group_ranks(), [[0, 1], [2, 3, 4, 5], [6, 7]])

    def test_each_receiver_has_exactly_one_matching_sender(self):
        for widths in ((2, 4, 2), (1, 3, 2), (4, 2, 2)):
            layout = PipelineLayout(widths)
            for src, src_width in enumerate(widths):
                dst = (src + 1) % len(widths)
                sent = []
                for lane in range(src_width):
                    for dest in layout.destinations(lane, src, dst):
                        dst_stage, dst_lane = layout.locate(dest)
                        self.assertEqual(dst_stage, dst)
                        self.assertEqual(
                            layout.source(dst_lane, src), layout.offsets[src] + lane
                        )
                        sent.append(dest)
                self.assertCountEqual(sent, layout.group_ranks()[dst])

    def test_query_parallel_loop_stage_groups(self):
        layout = PipelineLayout((2, 4, 2))
        tp, cp = layout.attention_group_ranks((1, 2, 1))
        self.assertEqual(tp, [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(cp, [[0], [1], [2, 4], [3, 5], [6], [7]])
        for groups in (tp, cp):
            self.assertCountEqual(sum(groups, []), range(8))

    def test_expert_groups_of_the_loop_stage(self):
        ep, tp = PipelineLayout((2, 4, 2)).expert_group_ranks((1, 4, 1))
        self.assertEqual(ep, [[0], [1], [2, 3, 4, 5], [6], [7]])
        self.assertEqual(tp, [[0, 1], [2], [3], [4], [5], [6, 7]])
        ep, tp = PipelineLayout((2, 4, 2)).expert_group_ranks((1, 2, 1))
        self.assertEqual(ep, [[0], [1], [2, 4], [3, 5], [6], [7]])
        self.assertEqual(tp, [[0, 1], [2, 3], [4, 5], [6, 7]])

    def test_query_parallel_size_must_divide_stage_width(self):
        with self.assertRaises(ValueError):
            PipelineLayout((2, 4, 2)).attention_group_ranks((1, 3, 1))

    def test_stage_wider_than_one_host(self):
        layout = PipelineLayout((1, 6, 1))
        workers = [layout.workers_on_node(node, 2) for node in range(2)]
        self.assertEqual(
            [gpu for host in workers for _, _, gpu in host], list(range(4)) * 2
        )
        self.assertCountEqual(
            [(stage, lane) for host in workers for stage, lane, _ in host],
            [layout.locate(rank) for rank in range(8)],
        )


if __name__ == "__main__":
    unittest.main()
