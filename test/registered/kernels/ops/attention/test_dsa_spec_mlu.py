"""Check MLU DSA draft metadata and causal verification with padded KV rows."""

import unittest
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.mlu.attention.multi_step_backend import (
    MLUMultiStepDraftBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.kernels.dsa_indexer_mlu import (
    create_dsa_layer,
    create_forward_batch,
    create_mlu_dsa_backend,
    create_mlu_dsa_runner,
    enter_mlu_indexer_scope,
    run_indexer,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


class TestMLUDSASpeculation(CustomTestCase):
    def test_draft_visible_lengths(self):
        enter_mlu_indexer_scope(self)
        table = torch.arange(3 * 128, dtype=torch.int32, device="mlu").view(3, 128)
        runner = create_mlu_dsa_runner(
            req_to_token=table, page_size=16, is_draft_worker=True
        )
        # Only the second step of an own-chain draft needs the next page.
        lengths = torch.tensor([15, 63])
        batch = NS(
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([2, 1], device="mlu"),
            seq_lens=lengths.to("mlu"),
            seq_lens_cpu=lengths,
        )
        for glm, own_chain in product((False, True), repeat=2):
            with self.subTest(glm=glm, own_chain=own_chain):
                hf = runner.model_config.hf_config
                hf.dsa_draft_attends_to_own_chain = own_chain
                hf.architectures = [
                    "GlmMoeDsaForCausalLMNextN" if glm else "DeepseekV3ForCausalLMNextN"
                ]
                hf.index_n_heads = 32 if glm else 64
                hf.index_share_for_mtp_iteration = glm
                # Only a fixed prefix on a single chain can reuse the seed.
                worker = NS(draft_runner=runner, topk=1)
                EagleDraftWorker._init_dsa_index_share_state(worker)
                reuse = glm and not own_chain
                self.assertEqual(worker.index_share_for_mtp_iteration, reuse)
                self.assertEqual(worker.seed_dsa_topk_from_draft_extend, reuse)
                wrapper = MLUMultiStepDraftBackend(
                    runner, topk=1, speculative_num_steps=3
                )
                wrapper.init_forward_metadata(batch)
                for step, backend in enumerate(wrapper.attn_backends, start=1):
                    meta = backend.forward_metadata
                    self.assertEqual(backend.indexer_n_heads, hf.index_n_heads)
                    self.assertEqual(meta.page_size, 16)
                    self.assertEqual(meta.extend_lens_cpu, [1, 1])
                    offset = step if own_chain else 0
                    self.assertEqual(meta.seq_lens.tolist(), [15 + offset, 63 + offset])
                    self.assertEqual(meta.max_seq_len_kv, 63 + offset)
                    torch.testing.assert_close(
                        meta.block_tables.cpu(),
                        table.cpu()[[2, 1], : 63 + offset : 16] // 16,
                    )

    def test_draft_indexer_across_page_boundary(self):
        """A 128K request row must not inflate eager logits or hide the next page."""
        enter_mlu_indexer_scope(self)
        # The fixture seeds the cache up to the final draft write. Step two
        # crosses both a page boundary and the indexer's 2048-token threshold.
        case = create_forward_batch(prefill=False, lengths=[2049, 65])
        slots = case.backend.req_to_token
        runner = create_mlu_dsa_runner(
            req_to_token=torch.nn.functional.pad(
                slots, (0, 128 * 1024 - slots.shape[1])
            ),
            token_to_kv_pool=case.backend.token_to_kv_pool,
            is_draft_worker=True,
        )
        runner.model_config.hf_config.dsa_draft_attends_to_own_chain = True
        wrapper = MLUMultiStepDraftBackend(runner, topk=1, speculative_num_steps=3)
        batch = case.batch
        prefix = batch.seq_lens_cpu - 2
        batch.seq_lens = prefix.to("mlu")
        batch.seq_lens_sum = int(prefix.sum())
        for cpu_lens, pages in ((prefix, [32, 33]), (None, [2048, 2048])):
            with self.subTest(cpu_lengths=cpu_lens is not None):
                batch.seq_lens_cpu = cpu_lens
                wrapper.init_forward_metadata(batch)
                self.assertEqual(
                    [
                        b.forward_metadata.block_tables.shape[1]
                        for b in wrapper.attn_backends
                    ],
                    pages,
                )
                case.backend = wrapper.attn_backends[-1]
                selected = run_indexer(case, chunked=False)
                torch.testing.assert_close(
                    selected.cpu().sort(1).values, case.expected.sort(1).values
                )

    def test_chain_and_compacted_draft_extend(self):
        # Verify crosses a page boundary. Draft extend ends exactly on one
        # and must not count its window twice.
        table = torch.arange(2 * 256, dtype=torch.int32).view(2, 256)
        backend = create_mlu_dsa_backend(req_to_token=table)
        for mode, width, prefix in (
            (ForwardMode.TARGET_VERIFY, 4, 63),
            (ForwardMode.DRAFT_EXTEND_V2, 7, 121),
        ):
            with self.subTest(mode=mode):
                lens = torch.tensor([prefix, 60])
                seq_lens = lens + width if mode.is_draft_extend_v2() else lens
                batch = NS(
                    forward_mode=mode,
                    spec_info=NS(num_tokens_per_req=width, topk=1),
                    batch_size=2,
                    seq_lens=seq_lens,
                    seq_lens_cpu=seq_lens,
                    req_pool_indices=torch.tensor([1, 0]),
                )
                backend.init_forward_metadata(batch)
                meta = backend.forward_metadata
                expected = lens[:, None] + torch.arange(1, width + 1)
                self.assertEqual(meta.seq_lens.tolist(), expected.flatten().tolist())
                self.assertEqual(
                    meta.block_tables.tolist(), [[4, 5]] * width + [[0, 1]] * width
                )
                self.assertEqual(meta.max_seq_len_kv, prefix + width)
                self.assertEqual(meta.extend_lens_cpu, [width, width])

    def test_padded_decode_and_verify_preserve_kv(self):
        """Rows beyond the planned batch must not write KV or return output."""
        enter_mlu_indexer_scope(self)
        for width, chunked in ((None, False), (4, False), (4, True)):
            with self.subTest(verify_width=width, chunked=chunked):
                case = create_forward_batch(
                    prefill=False, lengths=[63, 65, 2049], verify_width=width
                )
                self._check_padded_sparse(case, chunked=chunked)

    def _check_padded_sparse(self, case, *, chunked):
        backend, batch, expected = case.backend, case.batch, case.expected
        rows = case.k.shape[0]
        pool = backend.token_to_kv_pool
        # Metadata is planned before padding. A padded write would corrupt live KV.
        loc = batch.out_cache_loc
        guard = backend.req_to_token[0, 2].item()
        batch.out_cache_loc = torch.cat([loc, loc.new_tensor([guard])])
        batch._attn_output = None
        batch.mha_return_lse = False
        cache = pool.get_key_buffer(0)
        index_cache = pool.get_index_k_buffer(0).view(-1, 128)
        guard_key = index_cache[guard].clone()
        cache.zero_()
        cache[guard].fill_(91)
        store = pool.set_kv_buffer

        def checked_store(*, loc_info, cache_k, **kwargs):
            self.assertEqual(loc_info.numel(), cache_k.shape[0])
            store(loc_info=loc_info, cache_k=cache_k, **kwargs)

        with patch.object(pool, "set_kv_buffer", side_effect=checked_store):
            selected = run_indexer(case, chunked=chunked, padded=True)
            torch.testing.assert_close(
                selected[:-1].cpu().sort(1).values, expected.sort(1).values
            )
            self.assertTrue((selected[-1] == -1).all().item())
            # Zero queries give a uniform average of the visible slot markers.
            markers = torch.arange(1, rows + 2, dtype=torch.float32) * 64
            kv = (
                markers.to("mlu", torch.bfloat16)[:, None, None]
                .expand(-1, 1, 576)
                .contiguous()
            )
            out = backend.forward(
                kv.new_zeros((rows + 1, 8, 576)),
                kv,
                None,
                create_dsa_layer(),
                batch,
                topk_indices=selected,
            )
        values = torch.zeros(cache.shape[0])
        values[guard] = 91
        values[loc.cpu()] = markers[:-1]
        valid = expected >= 0
        mean = (values[expected.clamp_min(0)] * valid).sum(1) / valid.sum(1)
        torch.testing.assert_close(
            out[:-1].float().cpu(),
            mean[:, None].expand_as(out[:-1]),
            rtol=0.009,
            atol=0.001,
        )
        self.assertTrue((out[-1] == 0).all().item())
        self.assertTrue((cache[guard] == 91).all().item())
        torch.testing.assert_close(index_cache[guard], guard_key)


if __name__ == "__main__":
    unittest.main()
