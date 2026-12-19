import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestNpuCpVocabParallelReduceScatter(unittest.TestCase):
    def test_cp_vocab_parallel_embed_reduce_scatter_bit_exact(self):
        from sglang.srt.layers.cp import interleave as interleave_mod
        from sglang.srt.layers.cp import utils as cp_utils_mod

        vocab_size = 64
        hidden_size = 8
        cp_size = 4
        torch.manual_seed(0)
        full_table = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)

        for block_size in (1, 64):
            for total_tokens in (16, 256, 254):
                if block_size == 64 and total_tokens < 64:
                    continue
                with self.subTest(block_size=block_size, total_tokens=total_tokens):
                    input_ids = torch.randint(0, vocab_size, (total_tokens,))
                    spec_hs = torch.randn(
                        total_tokens, hidden_size, dtype=torch.bfloat16
                    )
                    for cp_rank in range(cp_size):
                        strategy = interleave_mod.InterleaveCPStrategy(
                            cp_size=cp_size,
                            block_size=block_size,
                        )

                        def _reduce_scatter(out, inp, _r=cp_rank):
                            chunk = out.shape[0]
                            out.copy_(inp[_r * chunk : (_r + 1) * chunk])

                        tp_group = SimpleNamespace(
                            world_size=cp_size,
                            ranks=list(range(cp_size)),
                            reduce_scatter_tensor=_reduce_scatter,
                        )
                        fake_parallel = SimpleNamespace(
                            attn_cp_size=cp_size,
                            attn_cp_rank=cp_rank,
                            tp_group=tp_group,
                            attn_cp_group=tp_group,
                        )
                        embed = SimpleNamespace(
                            use_attn_tp_group=False,
                            tp_size=cp_size,
                            _embed_local_shard=lambda ids: full_table[ids.long()],
                        )
                        with (
                            patch.object(
                                type(strategy),
                                "cp_rank",
                                new=property(lambda _self, _r=cp_rank: _r),
                            ),
                            patch.object(
                                cp_utils_mod, "is_cp_active", return_value=True
                            ),
                            patch.object(
                                cp_utils_mod, "get_cp_strategy", return_value=strategy
                            ),
                            patch.object(
                                cp_utils_mod, "get_parallel", return_value=fake_parallel
                            ),
                            patch.object(
                                interleave_mod,
                                "get_parallel",
                                return_value=fake_parallel,
                            ),
                            patch.object(
                                interleave_mod,
                                "is_interleave_extend",
                                return_value=True,
                            ),
                            patch.object(
                                cp_utils_mod,
                                "get_moe_a2a_backend",
                                return_value=SimpleNamespace(is_none=lambda: False),
                            ),
                        ):
                            metadata = strategy.build_metadata(
                                num_tokens=total_tokens,
                                seqs_len=[total_tokens],
                                extend_seqs_len=[total_tokens],
                            )
                            fb = SimpleNamespace(
                                input_ids=input_ids,
                                positions=torch.arange(total_tokens),
                                extend_seq_lens_cpu=[total_tokens],
                                attn_cp_metadata=metadata,
                                forward_mode=SimpleNamespace(
                                    is_context_parallel_extend=lambda: True
                                ),
                                spec_info=SimpleNamespace(hidden_states=spec_hs),
                            )
                            got = cp_utils_mod.cp_vocab_parallel_embed_reduce_scatter(
                                embed, input_ids, fb
                            )
                            ref = cp_utils_mod.cp_shard_hidden_states(
                                full_table[input_ids.long()], fb
                            )
                            actual_n = metadata.per_rank_actual_token[cp_rank]
                            torch.testing.assert_close(
                                got[:actual_n], ref[:actual_n], rtol=0, atol=0
                            )
                            with cp_utils_mod.cp_shard_model_inputs(
                                got,
                                fb.positions,
                                fb,
                                input_ids,
                                input_embeds_sharded=True,
                            ) as (sh_emb, _, _):
                                self.assertIs(sh_emb, got)
                                ref_spec = cp_utils_mod.cp_shard_hidden_states(
                                    spec_hs, fb
                                )
                                torch.testing.assert_close(
                                    fb.spec_info.hidden_states[:actual_n],
                                    ref_spec[:actual_n],
                                    rtol=0,
                                    atol=0,
                                )


if __name__ == "__main__":
    unittest.main()
