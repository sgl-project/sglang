"""Exercise both DSA NextN architectures with small, local BF16 models."""

import tempfile
import unittest
from functools import partial

import sglang as sgl
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.mlu import dsa_mtp as dsa
from sglang.test.mlu.graph_replay import assert_graph_replays, record_graph_replays
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=420, suite="extra-test-1-mlu")


def _record_index_share(path, runner):
    bs = runner.raw_bs
    if bs != 3:
        return
    buffers = runner.buffers
    first_slots = set()
    mismatches = 0
    for row, length, seed in zip(
        buffers.req_pool_indices[:bs].tolist(),
        buffers.seq_lens[:bs].tolist(),
        buffers.dsa_seed_topk[:bs].tolist(),
    ):
        slots = runner.draft_attn_backend.req_to_token[row, :length].tolist()
        first_slots.add(slots[0])
        # Below index_topk the seed enumerates logical positions in order.
        if length <= len(seed):
            valid = seed[:length] == slots
        else:
            selected = set(seed)
            valid = len(selected) == len(seed) and selected.issubset(slots)
        mismatches += not valid
    with open(path, "a") as log:
        print(len(first_slots), mismatches, file=log)


class TestMLUDSAMTP(CustomTestCase):
    def test_deepseek_v32(self):
        self._check_mtp(glm=False, steps=3)

    def test_glm_52(self):
        self._check_mtp(glm=True, steps=5)

    def _check_mtp(self, *, glm, steps):
        # A small vocabulary exercises accepted drafts with dummy weights.
        prompts = [
            [(i + 5 + n * 79) % 4 for i in range(length)]
            for n, length in enumerate((63, 65, 2047))
        ]
        params = dict(temperature=0, max_new_tokens=10, ignore_eos=True)
        baseline = None
        for own_chain in (False, True) if glm else (False,):
            config = dsa.create_dsa_mtp_config(glm=glm, vocab_size=4)
            if own_chain:
                config.dsa_draft_attends_to_own_chain = True
            with dsa.engine_args(config, mem_fraction_static=0.35) as common:
                if baseline is None:
                    baseline = dsa.generate_baseline(prompts, params, **common)
                options = common | dsa.speculative_args(steps=steps)
                for graph in (False, True):
                    with self.subTest(own_chain=own_chain, graph=graph):
                        accepted = dsa.check_greedy_batch(
                            self, prompts, params, baseline, options, graph=graph
                        )
                        self.assertGreater(accepted, 0)

    def test_glm_52_mixed_sampling(self):
        prompts = [
            [(j + i * 17 + 5) % 128 for j in range(size)]
            for i, size in enumerate((129, 131, 2051))
        ]
        # Cold prefill allocates private pages before radix insertion shares them.
        for prompt in prompts[1:]:
            prompt[: len(prompts[0])] = prompts[0]
        with (
            dsa.engine_args(max_total_tokens=12288) as common,
            tempfile.NamedTemporaryFile(mode="r") as seeds,
            record_graph_replays(
                on_decode=partial(_record_index_share, seeds.name)
            ) as log,
            sgl.Engine(
                **common,
                **dsa.speculative_args(steps=5),
                chunked_prefill_size=4096,
                disable_overlap_schedule=False,
                cuda_graph_bs_decode=[1, 2, 4],
            ) as engine,
        ):
            # Reuse the same graph bucket while the greedy row changes and
            # requests finish at different times. Give each row distinct choices
            # so the near-uniform dummy logits cannot hide a row mix-up.
            lengths = (9, 17, 21)
            for turn, temps in enumerate(((0, 0.8, 0.6), (0.6, 0.8, 0))):
                params = [
                    dict(
                        temperature=t,
                        top_p=0.95,
                        top_k=2 if t else -1,
                        logit_bias={str(i * 8 + j): 12 - j * 0.2 for j in (3, 4, 5)},
                        max_new_tokens=n,
                        ignore_eos=True,
                    )
                    for i, (t, n) in enumerate(zip(temps, lengths))
                ]
                outputs = engine.generate(input_ids=prompts, sampling_params=params)
                self.assertEqual(len(outputs), len(prompts))
                for i, (out, n, t) in enumerate(zip(outputs, lengths, temps)):
                    self.assertEqual(len(out["output_ids"]), n)
                    self.assertGreater(out["meta_info"]["spec_verify_ct"], 0)
                    first = i * 8 + 3
                    allowed = {first, first + 1} if t else {first}
                    self.assertLessEqual(set(out["output_ids"]), allowed)
                assert_graph_replays(self, log, decode=(3, 4))
                pages, mismatches = zip(*(map(int, row.split()) for row in seeds))
                if turn == 0:
                    self.assertEqual(pages[0], len(prompts))
                    self.assertEqual(pages[-1], 1)
                self.assertFalse(any(mismatches), mismatches)


if __name__ == "__main__":
    unittest.main()
