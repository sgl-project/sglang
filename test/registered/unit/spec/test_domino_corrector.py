import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.sampling import sampling_params_pool as sp_pool
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import domino_corrector as dc
from sglang.srt.speculative.domino_corrector import (
    CorrectorContext,
    CorrectorDraftSampler,
    CorrectorSampling,
    TransformerCorrector,
    check_corrector_pd_transfer,
)
from sglang.srt.speculative.domino_utils import (
    corrector_pool_size,
    corrector_unary_scores,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _rotate(x, positions):
    # build complex pairs from the two halves used for NeoX rotary embeddings
    left, right = x.chunk(2, dim=-1)
    dims = torch.arange(left.shape[-1], dtype=x.dtype)
    angles = positions[:, None] / 10000 ** (dims / left.shape[-1])
    rotated = torch.complex(left, right) * torch.polar(torch.ones_like(angles), angles)
    return torch.cat((rotated.real, rotated.imag), -1)


def _attend(q, k, v, mask):
    scores = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
    weights = scores.masked_fill(~mask, -torch.inf).softmax(-1).nan_to_num()
    return (weights @ v).transpose(-3, -2).flatten(-2)


def _teacher_forced_states(model, hidden, tokens, context, valid):
    """Evaluate every slot together with a causal mask, as in training."""
    slots = torch.arange(1, hidden.shape[1] + 1)
    past = torch.arange(-context.shape[1], 0)
    causal = slots[:, None] >= slots
    token_stream = model.input_token(tokens)
    streams = torch.stack((token_stream, token_stream + model.input_hidden(hidden)))

    def heads(x):
        return x.unflatten(-1, (model.blocks[0].heads, -1)).transpose(-3, -2)

    for block in model.blocks:
        query, key, value = block.self_qkv(block.self_norm(streams)).chunk(3, -1)
        update = _attend(
            _rotate(heads(query), slots),
            _rotate(heads(key[0]), slots),
            heads(value[0]),
            causal,
        )
        streams = streams + block.self_out(update)
        key, value = block.cross_kv(context).chunk(2, -1)
        query = block.cross_q(block.cross_norm(streams))
        update = _attend(
            _rotate(heads(query), slots),
            _rotate(heads(key), past),
            heads(value),
            valid[:, None, None, :],
        )
        streams = streams + block.cross_out(update)
        gate, up = block.mlp_gate_up(block.mlp_norm(streams)).chunk(2, -1)
        streams = streams + block.mlp_down(torch.nn.functional.silu(gate) * up)
    return model.output_norm(streams[1])


def _corrector_case():
    torch.manual_seed(42)
    config = {
        "d_model": 8,
        "heads": 2,
        "layers": 2,
        "context_window": 3,
        "context_attention": True,
    }
    model = TransformerCorrector(6, config, eps=1e-5).double()
    embed = nn.Embedding(13, 6).double()
    head = nn.Sequential(
        nn.Linear(14, 5, bias=False), nn.SiLU(), nn.Linear(5, 13, bias=False)
    ).double()
    hidden = torch.randn(3, 4, 6, dtype=torch.float64)
    context = torch.randn(3, 3, 6, dtype=torch.float64)
    valid = torch.tensor([[1, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=torch.bool)
    anchors = torch.tensor([1, 3, 5])
    unary = torch.randn(3, 4, 13, dtype=torch.float64) * 0.1
    return model, embed, head, hidden, context, valid, anchors, unary


class TestDominoCorrector(unittest.TestCase):
    def test_incremental_states_and_picks_match_teacher_forcing(self):
        model, embed, head, hidden, context, valid, anchors, unary = _corrector_case()
        corrected_inputs = []
        head[1].register_forward_hook(
            lambda module, args, output: corrected_inputs.append(args[0])
        )

        for prefix in (0, 1):
            corrected_inputs.clear()
            picks, _ = model.propose(
                hidden=hidden,
                anchors=anchors,
                context_kv=model.project_context(context),
                context_mask=valid,
                token_inputs=model.token_table(embed, 13),
                embed_proj=head,
                unary_picks=unary[:, :prefix].argmax(-1),
                unary_scores=unary[:, prefix:],
            )
            prior_picks = torch.cat((anchors[:, None], picks[:, :-1]), dim=1)
            states = _teacher_forced_states(
                model, hidden, embed(prior_picks), context, valid
            )
            expected = torch.cat((hidden[:, prefix:], states[:, prefix:]), dim=-1)
            torch.testing.assert_close(
                torch.stack(corrected_inputs, dim=1), head[0](expected)
            )
            torch.testing.assert_close(picks[:, :prefix], unary[:, :prefix].argmax(-1))
            torch.testing.assert_close(
                picks[:, prefix:], (unary[:, prefix:] + head(expected)).argmax(-1)
            )

    def test_candidate_pool_scores_only_its_tokens(self):
        model, embed, head, hidden, context, valid, anchors, unary = _corrector_case()

        def propose(candidate_ids):
            scores = unary
            if candidate_ids is not None:
                scores = unary.gather(2, candidate_ids[:, None, :].expand(-1, 4, -1))
            return model.propose(
                hidden=hidden,
                anchors=anchors,
                context_kv=model.project_context(context),
                context_mask=valid,
                token_inputs=model.token_table(embed, 13),
                embed_proj=head,
                unary_picks=unary[:, :0].argmax(-1),
                unary_scores=scores,
                candidate_ids=candidate_ids,
            )[0]

        full = propose(None)
        # A pool holding the whole vocabulary, in any order, changes nothing.
        everything = torch.stack([torch.randperm(13) for _ in range(3)])
        torch.testing.assert_close(propose(everything), full)

        pool = everything[:, :5]
        picks = propose(pool)
        prior_picks = torch.cat((anchors[:, None], picks[:, :-1]), dim=1)
        states = _teacher_forced_states(
            model, hidden, embed(prior_picks), context, valid
        )
        logits = unary + head(torch.cat((hidden, states), dim=-1))
        outside = torch.ones(3, 13, dtype=torch.bool).scatter_(1, pool, False)
        expected = logits.masked_fill(outside[:, None, :], -torch.inf).argmax(-1)
        torch.testing.assert_close(picks, expected)

    def test_sampled_slots_return_the_q_they_were_drawn_from(self):
        model, embed, head, hidden, context, valid, anchors, unary = _corrector_case()
        pool = torch.stack([torch.randperm(13)[:5] for _ in range(3)])
        slot_pool = pool[:, None, :].expand(-1, 3, -1)
        temperatures = torch.tensor([0.7, 1.0, 1.3])
        picks, q_rows = model.propose(
            hidden=hidden,
            anchors=anchors,
            context_kv=model.project_context(context),
            context_mask=valid,
            token_inputs=model.token_table(embed, 13),
            embed_proj=head,
            unary_picks=unary[:, :1].argmax(-1),
            unary_scores=unary[:, 1:].gather(2, slot_pool),
            candidate_ids=pool,
            sampling=CorrectorSampling(
                temperatures=temperatures,
                greedy_mask=torch.tensor([False, True, False]),
                noise=torch.empty(3, 3, 5).exponential_(),
            ),
        )
        # q is conditioned on the tokens the walk drew, not on the greedy ones.
        prior_picks = torch.cat((anchors[:, None], picks[:, :-1]), dim=1)
        states = _teacher_forced_states(
            model, hidden, embed(prior_picks), context, valid
        )
        logits = unary + head(torch.cat((hidden, states), dim=-1))
        logits = logits[:, 1:].gather(2, slot_pool).float()
        q = (logits / temperatures[:, None, None]).softmax(-1)
        torch.testing.assert_close(q_rows[[0, 2]], q[[0, 2]])
        choices = (slot_pool == picks[:, 1:, None]).float().argmax(-1, keepdim=True)
        self.assertTrue((q_rows.gather(2, choices) > 0).all())
        # A greedy row of a sampled batch keeps the argmax as a point mass.
        self.assertEqual(choices[1, :, 0].tolist(), logits[1].argmax(-1).tolist())
        self.assertEqual(q_rows[1].gather(1, choices[1]).flatten().tolist(), [1.0] * 3)
        self.assertEqual(q_rows[1].sum(-1).tolist(), [1.0] * 3)

    def test_sampled_slot_follows_its_q(self):
        model, embed, head, hidden, context, valid, anchors, unary = _corrector_case()
        rows = 20000
        pool = torch.tensor([[2, 7, 11, 4]]).expand(rows, -1)
        torch.manual_seed(0)
        picks, q_rows = model.propose(
            hidden=hidden[:1, :1].expand(rows, -1, -1),
            anchors=anchors[:1].expand(rows),
            context_kv=model.project_context(context[:1]).expand(rows, -1, -1, -1),
            context_mask=valid[:1].expand(rows, -1),
            token_inputs=model.token_table(embed, 13),
            embed_proj=head,
            unary_picks=torch.empty((rows, 0), dtype=torch.int64),
            unary_scores=unary[:1, :1, [2, 7, 11, 4]].expand(rows, -1, -1) * 20,
            candidate_ids=pool,
            sampling=CorrectorSampling(
                temperatures=torch.full((rows,), 2.0),
                greedy_mask=torch.zeros(rows, dtype=torch.bool),
                noise=torch.empty(1, rows, 4).exponential_(),
            ),
        )
        drawn = (pool == picks).float().mean(0)
        self.assertGreater(q_rows[0, 0].min().item(), 0.05)
        torch.testing.assert_close(drawn, q_rows[0, 0], atol=0.015, rtol=0)

    def test_unary_prefix_covering_all_slots_skips_rollout(self):
        model, embed, head, hidden, context, valid, anchors, unary = _corrector_case()
        lm_head = nn.Linear(6, 13, bias=False).double()
        tp_group = SimpleNamespace(world_size=1, all_gather=lambda x, dim: x)
        expected_unary = lm_head(hidden).argmax(-1)
        for num_unary_slots in (4, 6):
            picks, scores, candidate_ids = corrector_unary_scores(
                hidden,
                lm_head,
                tp_group=tp_group,
                vocab_size=13,
                num_unary_slots=num_unary_slots,
                candidate_pool_size=5,
                in_cuda_graph=False,
            )
            torch.testing.assert_close(picks, expected_unary)
            self.assertEqual(tuple(scores.shape), (3, 0, 13))
            self.assertIsNone(candidate_ids)
            self.assertFalse(
                dc._rollout_kernel_serves(
                    hidden, model, num_unary_slots=num_unary_slots, pool=5, emb_dim=5
                )
            )

        pool = torch.stack([torch.randperm(13)[:5] for _ in range(3)])
        with patch.object(
            model, "_rollout_plan", side_effect=AssertionError("rollout should skip")
        ):
            picks, q_rows = model.propose(
                hidden=hidden,
                anchors=anchors,
                context_kv=model.project_context(context),
                context_mask=valid,
                token_inputs=model.token_table(embed, 13),
                embed_proj=head,
                unary_picks=unary.argmax(-1),
                unary_scores=unary[:, :0],
                candidate_ids=pool,
            )
        torch.testing.assert_close(picks, unary.argmax(-1))
        self.assertIsNone(q_rows)


class TestRolloutKernelDispatch(unittest.TestCase):
    def test_pool_size_is_zero_without_a_pool(self):
        pool = dict(candidate_pool_size=8, vocab_size=13)
        self.assertEqual(corrector_pool_size(num_corrected_slots=2, **pool), 8)
        self.assertEqual(corrector_pool_size(num_corrected_slots=0, **pool), 0)
        # a pool no smaller than the vocabulary scores over the vocabulary
        self.assertEqual(
            corrector_pool_size(
                num_corrected_slots=2, candidate_pool_size=13, vocab_size=13
            ),
            0,
        )
        self.assertEqual(
            corrector_pool_size(
                num_corrected_slots=2, candidate_pool_size=0, vocab_size=13
            ),
            0,
        )

    def test_only_gfx950_can_fuse_the_dense_steps(self):
        hidden = SimpleNamespace(
            device=torch.device("cuda:0"),
            is_cuda=True,
            dtype=torch.bfloat16,
            shape=(8, 4, 256),
        )
        with patch.object(dc, "current_arch") as arch:
            for gfx in (None, "gfx942", "gfx951", "gfx1250"):
                with self.subTest(gfx=gfx):
                    arch.return_value.hip = gfx and SimpleNamespace(gcn_arch=gfx)
                    self.assertFalse(dc._fused_rollout(hidden, hidden, head_dim=64))

    def test_rocm_skips_the_cuda_cluster_kernel(self):
        model, *_ = _corrector_case()
        hidden = SimpleNamespace(
            device=torch.device("cuda:0"),
            is_cuda=True,
            dtype=torch.bfloat16,
            shape=(1, 3, 6),
        )
        with (
            patch.object(dc, "is_cuda", return_value=False),
            patch.object(torch.cuda, "get_device_capability") as capability,
        ):
            self.assertFalse(
                dc._rollout_kernel_serves(
                    hidden, model, num_unary_slots=1, pool=8, emb_dim=5
                )
            )
        capability.assert_not_called()

    def test_serving_decision_is_made_once_per_shape(self):
        model, _, _, hidden, *_ = _corrector_case()
        shape = dict(num_unary_slots=1, pool=8, emb_dim=5)
        with patch.object(
            dc, "_rollout_kernel_decides", wraps=dc._rollout_kernel_decides
        ) as decides:
            for _ in range(3):
                self.assertFalse(dc._rollout_kernel_serves(hidden, model, **shape))
            self.assertEqual(decides.call_count, 1)
            dc._rollout_kernel_serves(hidden, model, **{**shape, "pool": 4})
            self.assertEqual(decides.call_count, 2)


class TestWideHead(unittest.TestCase):
    def test_weight_update_rewrites_the_cached_copy_in_place(self):
        model, *_ = _corrector_case()
        weight = nn.Parameter(torch.randn(5, 10, dtype=torch.bfloat16))
        self.assertIsNone(model._direct_weight_update_error)
        wide = model._wide_head(weight, 6, torch.float32)
        torch.testing.assert_close(wide, weight[:, :6].float())
        self.assertIs(model._wide_head(weight, 6, torch.float32), wide)
        # direct updates skip post_load_weights, so they are refused once a copy exists
        self.assertIsNotNone(model._direct_weight_update_error)
        # loaders write through .data, which leaves the version counter unchanged
        weight.data.mul_(2)
        # what a loader's post_load_weights does; captured graphs keep reading ``wide``
        model.refresh_derived_weights()
        torch.testing.assert_close(wide, weight[:, :6].float())
        self.assertIs(model._wide_head(weight, 6, torch.float32), wide)


class TestOneLaunchInputs(unittest.TestCase):
    def _inputs(self, model, hidden_products):
        hidden = torch.randn(2, 3, 6)
        embed_proj = nn.Sequential(
            nn.Linear(14, 5, bias=False), nn.SiLU(), nn.Linear(5, 13, bias=False)
        )
        with patch.object(dc, "_rollout_kernel_serves", return_value=True):
            return model.one_launch_inputs(
                hidden=hidden,
                anchors=torch.tensor([1, 3]),
                context_kv=torch.randn(2, 3, 2, 16),
                context_mask=torch.ones(2, 3, dtype=torch.bool),
                token_inputs=torch.randn(13, 8),
                embed_proj=embed_proj,
                num_unary_slots=1,
                pool=4,
                sampling=None,
                hidden_products=hidden_products,
                hidden_rows=hidden.reshape(-1, 6),
            )

    def test_hidden_products_replace_the_two_products(self):
        model = _corrector_case()[0].float()
        part, query = torch.randn(2, 3, 5), torch.randn(2, 3, 8)
        prepared = self._inputs(model, lambda rows: (part, query))
        self.assertIs(prepared.hidden_part, part)
        torch.testing.assert_close(prepared.hidden_query, query)
        # a runtime that does not serve the batch returns None: computed here
        prepared = self._inputs(model, lambda rows: None)
        self.assertEqual(tuple(prepared.hidden_part.shape), (2, 3, 5))
        self.assertEqual(tuple(prepared.hidden_query.shape), (2, 3, 8))


class TestCorrectorContext(unittest.TestCase):
    def test_window_across_extend_verify_slot_reuse_and_pd_transfer(self):
        ctx = CorrectorContext(
            TransformerCorrector(
                hidden_size=2,
                config={"context_window": 3, "layers": 1, "heads": 1, "d_model": 2},
                eps=1e-5,
            ),
            pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
            req_pool_rows=2,
        )
        generations = torch.zeros(2, dtype=torch.long)

        def write(locs, values):
            features = torch.tensor(values, dtype=torch.float32)[:, None]
            ctx.write(
                locs,
                torch.stack((features, -features, features, -features), dim=-1),
            )

        def extend(slots, starts, lengths, values):
            positions = torch.cat(
                [
                    torch.arange(start, start + length)
                    for start, length in zip(starts, lengths)
                ]
            )
            batch = SimpleNamespace(
                reqs=[
                    SimpleNamespace(kv=SimpleNamespace(req_pool_idx=i)) for i in slots
                ],
                prefix_lens=starts,
                req_pool_indices=torch.tensor(slots),
                seq_lens=torch.tensor(starts) + torch.tensor(lengths),
            )
            locs = ctx.extend_locs(batch, positions, torch.tensor(lengths), generations)
            write(locs, values)

        def check(slots, ends, values, valid):
            kv, mask = ctx.gather(torch.tensor(slots), torch.tensor(ends))
            self.assertEqual(kv[:, :, 0, 0].tolist(), values)
            self.assertEqual(
                kv[:, :, 0, 1].tolist(), [[-v for v in row] for row in values]
            )
            self.assertEqual(mask.tolist(), valid)

        # A long chunk wraps. A warm prefix starts with only its new rows.
        extend([1, 0], [0, 9], [5, 1], [1, 2, 3, 4, 5, 10])
        check([0, 1], [10, 5], [[0, 0, 10], [3, 4, 5]], [[0, 0, 1], [1, 1, 1]])
        extend([0], [10], [1], [11])
        check([0], [11], [[0, 10, 11]], [[0, 1, 1]])

        locs = ctx.verify_locs(
            torch.tensor([0, 1]),
            torch.tensor([[11, 12, 13, 14], [5, 6, 7, 8]]),
            torch.tensor([1, 4]),
        )
        write(locs, [12, 90, 91, 92, 6, 7, 8, 9])
        check([1, 0], [9, 12], [[7, 8, 9], [10, 11, 12]], [[1, 1, 1], [1, 1, 1]])

        generations[0] += 1
        extend([0], [11], [1], [42])
        check([0], [12], [[0, 0, 42]], [[0, 0, 1]])

        # PD: decode receives each window's rows and floor into its own slots.
        decode = CorrectorContext(
            TransformerCorrector(
                hidden_size=2,
                config={"context_window": 3, "layers": 1, "heads": 1, "d_model": 2},
                eps=1e-5,
            ),
            pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
            req_pool_rows=3,
        )
        decode.kv.fill_(99)
        decode.ring.min_pos.fill_(1)
        (ptr,), (nbytes,), (row_bytes,) = decode.buf_infos()
        self.assertEqual((ptr, nbytes), (decode.kv.data_ptr(), decode.kv.nbytes))
        self.assertEqual(row_bytes, decode.kv.nbytes // decode.kv.shape[0])
        self.assertEqual(decode.floor_buf_infos(), decode.ring.floor_buf_infos())
        for src, dst, seq_len in ((1, 2, 9), (0, 0, 12)):
            src_rows = torch.from_numpy(ctx.transfer_rows(src, seq_len)).long()
            dst_rows = torch.from_numpy(decode.transfer_rows(dst, seq_len)).long()
            self.assertEqual(len(src_rows), 3)
            decode.kv[dst_rows] = ctx.kv[src_rows]
            decode.ring.min_pos[dst] = ctx.ring.min_pos[src]
        for got, want in zip(
            decode.gather(torch.tensor([2, 0]), torch.tensor([9, 12])),
            ctx.gather(torch.tensor([1, 0]), torch.tensor([9, 12])),
        ):
            self.assertTrue(torch.equal(got, want))
        decode.reset_floor(2, 9)
        self.assertFalse(decode.gather(torch.tensor([2]), torch.tensor([9]))[1].any())

    def test_pd_transfer_backends(self):
        def check(mode, backend):
            check_corrector_pd_transfer(
                disaggregation_mode=mode, transfer_backend=backend
            )

        for mode, backend in (
            ("null", "mori"),
            ("prefill", "mooncake"),
            ("decode", "nixl"),
            ("decode", "fake"),
        ):
            check(mode, backend)
        with self.assertRaisesRegex(ValueError, "mooncake or nixl"):
            check("prefill", "mori")


class TestCorrectorDraftSampler(unittest.TestCase):
    def _sampler_fixture(self):
        torch.manual_seed(7)
        config = {
            "d_model": 4,
            "heads": 2,
            "layers": 1,
            "context_window": 3,
            "context_attention": True,
        }
        corrector = TransformerCorrector(6, config, eps=1e-5)
        context = CorrectorContext(
            corrector,
            pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
            req_pool_rows=3,
        )
        context.kv.normal_()
        context.ring.min_pos[2] = 6
        embed = nn.Embedding(11, 6)
        lm_head = nn.Linear(6, 11, bias=False)
        embed_proj = nn.Sequential(
            nn.Linear(10, 5, bias=False), nn.SiLU(), nn.Linear(5, 11, bias=False)
        )
        block_size, slots = 4, torch.tensor([2, 0])
        hidden_states = torch.randn(2 * block_size, 6)
        input_ids = torch.randint(0, 11, (2 * block_size,))
        positions = (torch.tensor([[8], [5]]) + torch.arange(block_size)).flatten()

        with patch.object(sp_pool, "num_watermark_fields", return_value=0):
            table = sp_pool.SamplingParamsTable(3, "cpu")
        table.values[table.TEMPERATURE].view(torch.float32)[2] = 0.8
        table.values[table.TOP_K, 2] = 50
        table.values[table.TOP_K, 1] = 1

        def sampler(num_unary_slots, candidate_pool_size, sampling_enabled=False):
            return CorrectorDraftSampler(
                corrector=corrector,
                context=context,
                embedding=embed,
                lm_head=lm_head,
                embed_proj=embed_proj,
                tp_group=SimpleNamespace(world_size=1, all_gather=lambda x, dim: x),
                vocab_size=11,
                block_size=block_size,
                num_unary_slots=num_unary_slots,
                candidate_pool_size=candidate_pool_size,
                sampling_enabled=sampling_enabled,
                sampling_params_table=table,
                max_bs=2,
            )

        def capture(head):
            head.capture_hook(
                None,
                SimpleNamespace(hidden_states=hidden_states),
                SimpleNamespace(
                    input_ids=input_ids, req_pool_indices=slots, positions=positions
                ),
                hidden_states.shape[0],
            )

        return SimpleNamespace(
            corrector=corrector,
            context=context,
            embed=embed,
            lm_head=lm_head,
            embed_proj=embed_proj,
            block_size=block_size,
            slots=slots,
            hidden_states=hidden_states,
            input_ids=input_ids,
            positions=positions,
            sampler=sampler,
            capture=capture,
        )

    def test_captured_rollout_reads_the_graph_inputs(self):
        env = self._sampler_fixture()
        block_size, slots = env.block_size, env.slots
        hidden = env.hidden_states.view(2, block_size, -1)[:, 1:]
        context_kv, context_mask = env.context.gather(slots, torch.tensor([8, 5]))
        self.assertEqual(context_mask.tolist(), [[0, 1, 1], [1, 1, 1]])
        unary = env.lm_head(hidden)
        for prefix in (0, 1):
            expected, _ = env.corrector.propose(
                hidden=hidden,
                anchors=env.input_ids.view(2, block_size)[:, 0],
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=env.corrector.token_table(env.embed, 11),
                embed_proj=env.embed_proj,
                unary_picks=unary[:, :prefix].argmax(-1),
                unary_scores=unary[:, prefix:],
            )
            # A pool as large as the vocabulary scores the whole vocabulary.
            for pool_size in (0, 11):
                head = env.sampler(prefix, pool_size)
                env.capture(head)
                torch.testing.assert_close(head.out.view(2, -1), expected)
                eager, _, _ = head.propose(
                    hidden_states=env.hidden_states,
                    input_ids=env.input_ids,
                    req_pool_indices=slots,
                    positions=env.positions,
                    in_cuda_graph=False,
                )
                torch.testing.assert_close(eager, expected)

        # Sampled: request 0 draws, request 1 is greedy, slot 1 is uncorrected.
        sampling_info = SimpleNamespace(facts=SamplingFacts())
        head = env.sampler(1, 5, sampling_enabled=True)
        head.prepare_step(bs=2, sampling_info=sampling_info)
        torch.manual_seed(3)
        env.capture(head)
        tokens = head.out.view(2, -1)
        torch.manual_seed(3)
        eager = head.propose(
            hidden_states=env.hidden_states,
            input_ids=env.input_ids,
            req_pool_indices=slots,
            positions=env.positions,
            in_cuda_graph=False,
            sampling=head.eager_sampling(
                bs=2, sampling_info=sampling_info, req_pool_indices=slots
            ),
        )
        for captured, ran in zip((tokens, head.candidate_out, head.q_out), eager):
            torch.testing.assert_close(captured, ran)
        # What the accept scatters is each slot's proposal distribution.
        dense = torch.zeros(2, block_size - 1, 11).scatter_(
            -1, head.candidate_out, head.q_out
        )
        torch.testing.assert_close(dense.sum(-1), torch.ones(2, block_size - 1))
        self.assertTrue((dense.gather(-1, tokens[..., None]) > 0).all())
        point_mass = torch.zeros(2, block_size - 1, 11).scatter_(
            -1, tokens[..., None], 1.0
        )
        torch.testing.assert_close(dense[:, 0], point_mass[:, 0])
        torch.testing.assert_close(dense[1], point_mass[1])
        self.assertLess(dense[0, 1:].max().item(), 1.0)

        mixed = head.eager_sampling(
            bs=2, sampling_info=sampling_info, req_pool_indices=torch.tensor([2, 1])
        )
        self.assertEqual(mixed.greedy_mask.tolist(), [False, True])
        torch.testing.assert_close(mixed.temperatures, torch.tensor([0.8, 1.0]))
        all_greedy = SimpleNamespace(facts=SamplingFacts(all_greedy=True))
        forced = head.eager_sampling(
            bs=2, sampling_info=all_greedy, req_pool_indices=torch.tensor([2, 1])
        )
        self.assertTrue(forced.greedy_mask.all())
        torch.testing.assert_close(forced.temperatures, torch.ones(2))
        head.prepare_step(bs=2, sampling_info=all_greedy)
        env.capture(head)
        self.assertTrue(head.greedy_mask.all())
        torch.testing.assert_close(head.temperatures, torch.ones(2))
        greedy = torch.zeros(2, block_size - 1, 11).scatter_(
            -1, head.candidate_out, head.q_out
        )
        torch.testing.assert_close(
            greedy, torch.zeros_like(greedy).scatter_(-1, head.out.view(2, -1, 1), 1.0)
        )

    def test_unary_prefix_ge_slots_disables_sampling_and_avoids_negative_dim(self):
        env = self._sampler_fixture()
        sampling_info = SimpleNamespace(facts=SamplingFacts())
        expected_unary = env.lm_head(
            env.hidden_states.view(2, env.block_size, -1)[:, 1:]
        ).argmax(-1)
        # slots == prefix, slots < prefix, and full-vocab pool all disable sampling.
        for num_unary_slots, pool_size in ((3, 5), (5, 5), (1, 11)):
            with self.subTest(num_unary_slots=num_unary_slots, pool_size=pool_size):
                head = env.sampler(num_unary_slots, pool_size, sampling_enabled=True)
                self.assertEqual(head.num_unary_slots, min(num_unary_slots, 3))
                self.assertFalse(head.sampling_enabled)
                self.assertEqual(head.candidate_out.shape, (2, 3, 0))
                self.assertEqual(head.q_out.shape, (2, 3, 0))
                self.assertEqual(head.noise.shape[-1], 0)
                self.assertIsNone(
                    head.eager_sampling(
                        bs=2, sampling_info=sampling_info, req_pool_indices=env.slots
                    )
                )
                env.capture(head)
                eager_tokens, eager_cands, eager_q = head.propose(
                    hidden_states=env.hidden_states,
                    input_ids=env.input_ids,
                    req_pool_indices=env.slots,
                    positions=env.positions,
                    in_cuda_graph=False,
                    sampling=None,
                )
                self.assertIsNone(eager_cands)
                self.assertIsNone(eager_q)
                torch.testing.assert_close(head.out.view(2, 3), eager_tokens)
                if num_unary_slots >= 3:
                    torch.testing.assert_close(eager_tokens, expected_unary)

    def test_worker_corrector_sampling_and_graph_output_guard(self):
        from sglang.srt.speculative import dflash_worker_v2 as worker_mod

        resolve = worker_mod.DFlashWorkerV2._resolve_corrector_sampling_enabled
        kwargs = {
            "has_corrector": True,
            "selector_sampling_enabled": True,
            "vocab_size": 11,
        }
        self.assertTrue(
            resolve(
                block_size=4, pure_draft_prefix_len=1, candidate_pool_size=5, **kwargs
            )
        )
        for block_size, prefix, pool in ((4, 3, 5), (3, 3, 5), (4, 1, 11), (4, 1, 0)):
            self.assertFalse(
                resolve(
                    block_size=block_size,
                    pure_draft_prefix_len=prefix,
                    candidate_pool_size=pool,
                    **kwargs,
                )
            )

        env = self._sampler_fixture()
        sampling_info = SimpleNamespace(facts=SamplingFacts())
        expected_unary = env.lm_head(
            env.hidden_states.view(2, env.block_size, -1)[:, 1:]
        ).argmax(-1)
        head_unary = env.sampler(5, 5, sampling_enabled=True)
        env.capture(head_unary)
        for flag in (False, True):
            worker = SimpleNamespace(
                _draft_sampler=head_unary,
                _corrector_sampling_enabled=flag,
                _selector_sample=None,
            )
            draft_next = worker_mod.DFlashWorkerV2._read_corrector_graph_output(
                worker, bs=2, block_size=env.block_size, sampling_info=sampling_info
            )
            torch.testing.assert_close(draft_next, expected_unary)
            self.assertIsNone(worker._selector_sample)

        head_sampled = env.sampler(1, 5, sampling_enabled=True)
        head_sampled.prepare_step(bs=2, sampling_info=sampling_info)
        env.capture(head_sampled)
        worker = SimpleNamespace(
            _draft_sampler=head_sampled,
            _corrector_sampling_enabled=True,
            _selector_sample=None,
        )
        worker_mod.DFlashWorkerV2._read_corrector_graph_output(
            worker, bs=2, block_size=env.block_size, sampling_info=sampling_info
        )
        self.assertIsNotNone(worker._selector_sample)
        self.assertEqual(tuple(worker._selector_sample[1].shape), (2, 3, 5))

        validate_worker = SimpleNamespace(
            selector=None,
            lilicorr=None,
            _lilicorr_sampling_enabled=False,
            _corrector_sampling_enabled=False,
            corrector=env.corrector,
        )
        with (
            patch.object(
                worker_mod, "is_dflash_sampling_verify_available", return_value=False
            ),
            self.assertRaisesRegex(ValueError, "target-only sampling verification"),
        ):
            worker_mod.DFlashWorkerV2._validate_phase1_sampling_support(
                validate_worker, SimpleNamespace(sampling_info=sampling_info)
            )


if __name__ == "__main__":
    unittest.main()
