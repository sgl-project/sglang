import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia import dspark_binding
from sglang.srt.layers import logits_processor as logits_processor_mod
from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
from sglang.srt.layers.logits_processor import (
    VERIFY_VOCAB_SHARDS,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify, dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DsparkDraftSampler,
    make_draft_sampler_buffers,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
    TargetVerifyResult,
)
from sglang.srt.speculative.dspark_components.dspark_vp_shard import DsparkVpShard
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BS, GAMMA, VOCAB = 3, 4, 50


class TestDraftSamplerBuffers(CustomTestCase):
    def test_adopts_only_compatible_sampling_buffers(self):
        model = SimpleNamespace(
            markov_head=SimpleNamespace(
                vocab_shard=None, step_logits_dtype=lambda dtype: dtype
            ),
            lm_head=SimpleNamespace(org_vocab_size=VOCAB),
            sample_from_anchor=False,
            confidence_head=None,
        )
        buffers = make_draft_sampler_buffers(
            model=model,
            gamma=GAMMA,
            max_bs=BS,
            device="cpu",
            greedy_draft=False,
            sharded_accept=False,
        )

        def build(candidate, walker=None):
            return DsparkDraftSampler(
                model=model,
                gamma=GAMMA,
                max_bs=BS,
                device="cpu",
                noise=None,
                tp_sync=None,
                greedy_draft=False,
                sampling_params_table=None,
                buffers=candidate,
                markov_walker=walker,
            )

        logits = buffers.step_logits
        replace = msgspec.structs.replace
        with mock.patch(
            "sglang.srt.kernel_plugins.nvidia.dspark_binding.megakernel_draft_sampler",
            return_value=None,
        ):
            sampler = build(buffers)
            self.assertIs(sampler.params, buffers.params)
            self.assertIs(sampler.step_logits, logits)

            walker = SimpleNamespace(gamma=GAMMA, vocab=VOCAB)
            self.assertIs(build(buffers, walker).step_logits, logits)
            with self.assertRaisesRegex(ValueError, "INT8 Markov"):
                build(buffers, SimpleNamespace(gamma=GAMMA, vocab=VOCAB + 1))

            for candidate, error in (
                (replace(buffers, greedy_draft=True), "mode mismatch"),
                (
                    replace(
                        buffers,
                        params=buffers.params._replace(temperatures=torch.ones(BS - 1)),
                    ),
                    "temperatures shape",
                ),
                (replace(buffers, step_logits=None), "require step logits"),
                (replace(buffers, step_logits=logits[:-1]), "step logits shape"),
                (replace(buffers, step_logits=logits.float()), "step logits dtype"),
            ):
                with (
                    self.subTest(error=error),
                    self.assertRaisesRegex(AssertionError, error),
                ):
                    build(candidate)


class TestPluginDraftSampler(CustomTestCase):
    def test_runs_on_tp_shards_but_not_on_vp_shards(self):
        """A plugin's draft sampler drafts from this TP rank's shard of the step
        logits. A vocab-parallel head's shard belongs to another group, so that
        draft stays on SGLang's own Markov block."""
        width = VOCAB // 2
        tokens = torch.arange(BS * GAMMA).view(BS, GAMMA)

        def factory(*, step_logits, max_bs, **_):
            self.assertEqual(step_logits.shape, (BS, GAMMA, width))
            return lambda bs: lambda hidden, anchor: (tokens[:bs], None)

        model = SimpleNamespace(
            markov_head=SimpleNamespace(
                vocab_shard=SimpleNamespace(width=width),
                step_logits_dtype=lambda dtype: dtype,
            ),
            lm_head=SimpleNamespace(
                org_vocab_size=VOCAB, num_embeddings_per_partition=width
            ),
            sample_from_anchor=False,
            confidence_head=None,
            _megakernel=SimpleNamespace(built=SimpleNamespace(draft_sampler=factory)),
        )

        def drafts_with_plugin(vp_shard):
            with (
                mock.patch.object(DsparkVpShard, "for_head", return_value=vp_shard),
                mock.patch.object(
                    dspark_binding,
                    "get_dp_tp_group",
                    return_value=SimpleNamespace(world_size=1),
                ),
            ):
                sampler = DsparkDraftSampler(
                    model=model,
                    gamma=GAMMA,
                    max_bs=BS,
                    device="cpu",
                    noise=None,
                    tp_sync=None,
                    greedy_draft=False,
                    sampling_params_table=None,
                    sharded_accept=True,
                )
            stock = object()
            drafted = sampler._draft_strategy.run(
                model_hidden=None,
                sample_hidden=None,
                anchor_tokens=torch.zeros(BS, dtype=torch.int64),
                batch_size=BS,
                stock=lambda *args, **kwargs: stock,
            )
            return drafted is not stock and torch.equal(drafted[0], tokens)

        self.assertTrue(drafts_with_plugin(None))
        self.assertFalse(drafts_with_plugin(SimpleNamespace(spans_replicas=False)))


class TestGreedyDraftAccept(CustomTestCase):
    def test_sampling_accept_reads_a_one_hot_draft(self):
        # The sampling accept gets a one-hot draft at the target vocab width.
        torch.manual_seed(0)
        draft_tokens = torch.randint(0, VOCAB, (BS, GAMMA))
        block = DraftBlockResult(
            draft_tokens=draft_tokens,
            corrected_logits=None,
            greedy_mask=torch.zeros(BS, dtype=torch.bool),
            temperatures=torch.ones(BS),
            greedy_draft=True,
        )
        seen = {}

        def fake_accept(**kwargs):
            seen["draft_probs"] = kwargs["draft_probs"]
            zeros = torch.zeros(BS, dtype=torch.int64)
            return zeros, zeros, zeros

        with mock.patch.object(
            dspark_verify.AcceptSampling, "execute", side_effect=fake_accept
        ):
            dspark_verify.accept_draft_tokens(
                candidates=torch.zeros(BS, GAMMA + 1, dtype=torch.int64),
                target_logits=torch.randn(BS * (GAMMA + 1), VOCAB),
                draft_block=block,
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(),
                ),
                draft_input=None,
                gamma=GAMMA,
                verify_num_draft_tokens=GAMMA + 1,
            )
        probs = seen["draft_probs"]
        self.assertEqual(probs.shape, (BS, GAMMA, VOCAB))
        expected = torch.nn.functional.one_hot(draft_tokens, VOCAB).float()
        self.assertTrue(torch.equal(probs, expected))


class TestAcceptSamplingPrimitives(CustomTestCase):
    def test_predrawn_uniform_samples_skip_internal_rng_and_forward_exact_coins(self):
        from sglang.srt.speculative.dflash_utils import (
            build_speculative_verify_target_probs,
        )

        rows = GAMMA + 1
        torch.manual_seed(0)
        candidates = torch.randint(0, VOCAB, (BS, rows))
        target_logits = torch.randn(BS * rows, VOCAB)
        draft_probs = torch.full((BS, GAMMA, VOCAB), 1.0 / VOCAB)
        sampling_info = SimpleNamespace(
            temperatures=torch.ones(BS, 1),
            top_ps=torch.full((BS,), 0.9),
            top_ks=torch.zeros(BS, dtype=torch.int32),
            min_ps=None,
            facts=SamplingFacts(need_top_p=True),
        )
        # Non-contiguous slice from a combined (BS, GAMMA + 1) coin buffer.
        coins = torch.rand(BS, GAMMA + 1, dtype=torch.float32)
        u = coins[:, :GAMMA]
        u_final = coins[:, GAMMA]
        self.assertFalse(u_final.is_contiguous())
        seen = {}

        def fake_chain(
            *,
            predicts,
            accept_index,
            accept_token_num,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            **_,
        ):
            for out in (predicts, accept_index, accept_token_num):
                out.zero_()
            seen["u"] = uniform_samples.clone()
            seen["u_contig"] = uniform_samples.is_contiguous()
            seen["u_final"] = uniform_samples_for_final_sampling.clone()
            seen["u_final_contig"] = uniform_samples_for_final_sampling.is_contiguous()
            seen["target_probs"] = target_probs.clone()

        expected_probs = build_speculative_verify_target_probs(
            next_token_logits=target_logits,
            sampling_info=sampling_info,
            draft_token_num=rows,
            bs=BS,
            max_top_k=None,
            uniform_top_k_value=None,
        )

        torch.manual_seed(123)
        expected_next = torch.rand(1)
        torch.manual_seed(123)
        with mock.patch.object(
            dspark_accept, "chain_speculative_sampling_triton", fake_chain
        ):
            dspark_accept.AcceptSampling.execute(
                candidates=candidates,
                target_logits=target_logits,
                draft_probs=draft_probs,
                sampling_info=sampling_info,
                draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
                gamma=GAMMA,
                verify_num_draft_tokens=rows,
                uniform_samples=u,
                uniform_samples_final=u_final,
            )
        after_next = torch.rand(1)

        self.assertTrue(seen["u_contig"])
        self.assertTrue(seen["u_final_contig"])
        self.assertTrue(torch.equal(seen["u"], u))
        self.assertTrue(torch.equal(seen["u_final"], u_final))
        self.assertTrue(torch.equal(after_next, expected_next))
        torch.testing.assert_close(seen["target_probs"], expected_probs)

    def test_caller_uniforms_and_target_probs_contract(self):
        def cpu_chain_sample(**kw):
            u = kw["uniform_samples"]
            u_final = kw["uniform_samples_for_final_sampling"]
            cands, p, q = kw["candidates"], kw["target_probs"], kw["draft_probs"]
            self.assertTrue(u.is_contiguous() and u_final.is_contiguous())
            for r in range(cands.shape[0]):
                acc = cands.shape[1] - 1
                dist = p[r, acc]
                for s in range(acc):
                    tok = int(cands[r, s + 1])
                    if float(u[r, s] * q[r, s, tok]) > float(p[r, s, tok]):
                        acc, dist = s, (p[r, s] - q[r, s]).clamp_min(0.0)
                        break
                cdf = (dist / dist.sum()).cumsum(-1)
                kw["accept_index"][r, : acc + 1] = kw["retrive_index"][r, : acc + 1]
                kw["accept_token_num"][r] = acc
                kw["predicts"][kw["accept_index"][r, acc]] = min(
                    int(torch.searchsorted(cdf, u_final[r])), cdf.numel() - 1
                )

        bs, gamma, vocab = 3, 2, 4
        width = gamma + 1
        target_probs = torch.tensor(
            [[[0.0, 0.4, 0.2, 0.4], [0.0, 0.2, 0.4, 0.4], [0.25] * 4]] * bs
        )
        # Combined (bs, gamma + 1) draw buffer: u[:, -1] is non-contiguous (stride 3).
        u = torch.tensor([[0.9, 0.1, 0.1], [0.1, 0.9, 0.9], [0.1, 0.1, 0.6]])
        self.assertFalse(u[:, -1].is_contiguous())
        base = dict(
            candidates=torch.tensor([[0, 1, 2]] * bs, dtype=torch.int64),
            draft_probs=torch.tensor(
                [[[0.2, 0.8, 0.0, 0.0], [0.2, 0.0, 0.8, 0.0]]] * bs
            ),
            draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
            gamma=gamma,
            verify_num_draft_tokens=width,
        )
        top_p_info = SamplingBatchInfo(
            vocab_size=vocab,
            temperatures=torch.ones((bs, 1)),
            top_ps=torch.full((bs,), 0.9),
            facts=SamplingFacts(need_top_p=True),
        )
        zero_logits = torch.zeros((bs * width, vocab))

        def execute(**extra):
            return dspark_accept.AcceptSampling.execute(
                **{
                    **base,
                    "target_logits": zero_logits,
                    "sampling_info": top_p_info,
                    **extra,
                }
            )

        with (
            envs.SGLANG_OPT_DSPARK_SPLIT_ACCEPT_MIN_LOGITS.override(0),
            mock.patch.object(
                dspark_accept, "chain_speculative_sampling_triton", cpu_chain_sample
            ),
        ):
            for probs_arg, group in (
                (target_probs, SimpleNamespace(world_size=2)),
                (target_probs.view(bs * width, vocab), None),
            ):
                got = execute(
                    split_group=group,
                    uniform_samples=u[:, :gamma],
                    uniform_samples_final=u[:, -1],
                    target_probs=probs_arg,
                )
                self.assertEqual(
                    [t.tolist() for t in got], [[0, 1, 2], [2, 3, 2], [0, 0, 0]]
                )

            plain = SimpleNamespace(temperatures=torch.ones(bs), facts=SamplingFacts())
            logits = torch.randn(bs * width, vocab)
            torch.manual_seed(42)
            default_out = execute(target_logits=logits, sampling_info=plain)
            rng_default = torch.rand(1)
            torch.manual_seed(42)
            u_draw, u_final_draw = torch.rand((bs, gamma)), torch.rand((bs,))
            self.assertTrue(torch.equal(rng_default, torch.rand(1)))
            supplied_out = execute(
                sampling_info=plain,
                uniform_samples=u_draw,
                uniform_samples_final=u_final_draw,
                target_probs=torch.softmax(logits, dim=-1),
            )
            for got_t, want_t in zip(supplied_out, default_out, strict=True):
                self.assertTrue(torch.equal(got_t, want_t))

        for field, shape in (
            ("target_probs", (bs, width * 2, vocab // 2)),
            ("target_probs", (bs * width * 2, vocab // 2)),
            ("target_probs", (bs * width * vocab,)),
            ("uniform_samples", (bs, width)),
            ("uniform_samples", (bs + 1, gamma)),
            ("uniform_samples_final", (bs, 1)),
            ("uniform_samples_final", (bs + 1,)),
        ):
            with self.assertRaisesRegex(ValueError, f"{field} must have shape"):
                execute(**{field: torch.zeros(shape)})

    def test_softmax_temp_execute_routes_fp32_to_flashinfer_and_bf16_to_triton(self):
        temps = torch.ones(2)
        with (
            mock.patch.object(dspark_accept, "inputs_on_cuda", return_value=True),
            mock.patch.object(dspark_accept, "_flashinfer_softmax", object()),
            mock.patch.object(
                dspark_accept.SoftmaxTemp, "flashinfer", return_value="fi"
            ) as fi,
            mock.patch.object(
                dspark_accept.SoftmaxTemp, "triton", return_value="tr"
            ) as tr,
        ):
            self.assertEqual(
                dspark_accept.SoftmaxTemp.execute(
                    logits=torch.zeros(4, 8, dtype=torch.float32),
                    temperatures=temps,
                    rows_per_request=2,
                ),
                "fi",
            )
            self.assertEqual(
                dspark_accept.SoftmaxTemp.execute(
                    logits=torch.zeros(4, 8, dtype=torch.bfloat16),
                    temperatures=temps,
                    rows_per_request=2,
                ),
                "tr",
            )
            fi.assert_called_once()
            tr.assert_called_once()

    def test_gathered_shards_to_float32_crops_to_vocab_size_and_handles_empty(self):
        empty = torch.empty((0, 2, 16), dtype=torch.bfloat16)
        out_empty = logits_processor_mod.gathered_shards_to_float32(
            empty, vocab_size=30
        )
        self.assertEqual(out_empty.shape, (0, 30))
        self.assertEqual(out_empty.dtype, torch.float32)

        # Contiguous [rows, num_shards, shard] input uses the fallback cleanly.
        contig = torch.randn((4, 2, 16), dtype=torch.bfloat16)
        got_contig = logits_processor_mod.gathered_shards_to_float32(
            contig, vocab_size=30
        )
        self.assertTrue(torch.equal(got_contig, contig.reshape(4, 32)[:, :30].float()))

        # Genuine all-gather view: [num_shards, rows, shard].permute(1, 0, 2)
        # restores a contiguous gathered tensor for the fused CUDA kernel.
        rank_major = torch.randn((2, 4, 16), dtype=torch.bfloat16)
        shards = rank_major.permute(1, 0, 2)
        self.assertTrue(shards.permute(1, 0, 2).is_contiguous())
        captured = {}

        def fake_gathered_softcap(gathered, softcap, out):
            self.assertTrue(gathered.is_contiguous())
            captured["gathered_shape"] = tuple(gathered.shape)
            captured["softcap"] = softcap
            captured["out_shape"] = tuple(out.shape)
            full = gathered.permute(1, 0, 2).reshape(gathered.shape[1], -1)
            return out.copy_(full[:, : out.shape[1]].float())

        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                logits_processor_mod,
                "gathered_softcap_logits",
                side_effect=fake_gathered_softcap,
            ),
        ):
            got = logits_processor_mod.gathered_shards_to_float32(shards, vocab_size=30)

        self.assertEqual(captured["gathered_shape"], (2, 4, 16))
        self.assertIsNone(captured["softcap"])
        self.assertEqual(captured["out_shape"], (4, 30))
        expected = shards.reshape(4, 32)[:, :30].float()
        self.assertTrue(torch.equal(got, expected))


SHARD, STRIDE = VOCAB // 2, GAMMA + 1


def _draft_shard():
    return SimpleNamespace(
        start=0, width=SHARD, gather=SimpleNamespace(gather_stacked=lambda t: t)
    )


class TestAcceptRoutingOnTargetShards(CustomTestCase):
    def _accept(self, *, draft_block, facts, target_predict=None):
        return dspark_verify.accept_draft_tokens(
            candidates=torch.zeros(BS, STRIDE, dtype=torch.int64),
            target_logits=torch.randn(BS * STRIDE, SHARD),
            draft_block=draft_block,
            sampling_info=SimpleNamespace(facts=facts),
            draft_input=None,
            gamma=GAMMA,
            verify_num_draft_tokens=STRIDE,
            target_sharded=True,
            target_predict=target_predict,
        )

    def test_mixed_batch_reads_the_target_shard(self):
        """Greedy rows take the shard-key tokens; sampled rows run the sharded chain
        rule on the target shard's own columns."""
        predict = torch.arange(BS * STRIDE)
        lens = torch.zeros(BS, dtype=torch.int64)
        sampled = mock.Mock(return_value=(lens, lens, lens))
        greedy = mock.Mock(return_value=(lens, torch.ones_like(lens), lens))
        block = DraftBlockResult(
            draft_tokens=torch.zeros(BS, GAMMA, dtype=torch.int64),
            corrected_logits=torch.randn(BS, GAMMA, SHARD),
            greedy_mask=torch.tensor([True, False, False]),
            temperatures=torch.ones(BS),
            greedy_draft=False,
            vocab_shard=_draft_shard(),
            noise=SimpleNamespace(key=7, offset=torch.zeros(1, dtype=torch.int64)),
        )
        with (
            mock.patch.object(dspark_verify, "accept_sampling_sharded", sampled),
            mock.patch.object(dspark_verify.AcceptGreedy, "execute", greedy),
        ):
            _, bonus, _ = self._accept(
                draft_block=block,
                facts=SamplingFacts(any_greedy=True),
                target_predict=predict,
            )
        self.assertEqual(bonus.tolist(), [1, 0, 0])
        self.assertTrue(sampled.call_args.kwargs["target_sharded"])
        self.assertIs(greedy.call_args.kwargs["target_predict"], predict)

    def test_sampled_rows_need_the_draft_shard_accept(self):
        block = DraftBlockResult(
            draft_tokens=torch.zeros(BS, GAMMA, dtype=torch.int64),
            corrected_logits=torch.randn(BS, GAMMA, VOCAB),
            greedy_mask=torch.zeros(BS, dtype=torch.bool),
            temperatures=torch.ones(BS),
            greedy_draft=False,
        )
        with self.assertRaises(ValueError):
            self._accept(draft_block=block, facts=SamplingFacts())


def _spec(**overrides):
    return SimpleNamespace(
        **{
            "speculative_use_rejection_sampling": False,
            "speculative_use_block_verification": False,
            "speculative_accept_threshold_single": 1.0,
            "speculative_accept_threshold_acc": 1.0,
            **overrides,
        }
    )


class TestTargetVocabShardsSwitch(CustomTestCase):
    def test_refusal_table(self):
        eligible = dict(
            tp_size=4,
            model_type="deepseek_v41",
            num_logits_processors=1,
            simulate_acc_len=0.0,
            observers_read_logits=False,
            verify_rule_allows=True,
        )
        cases = {
            "eligible": {},
            "TP 2": dict(tp_size=2),
            "TP 8": dict(tp_size=8),
            "unvalidated target": dict(model_type="qwen3"),
            "two logits processors": dict(num_logits_processors=2),
            "simulated accept length": dict(simulate_acc_len=2.0),
            "observer reads full rows": dict(observers_read_logits=True),
            "rejection sampling or accept thresholds": dict(verify_rule_allows=False),
        }
        for name, change in cases.items():
            with self.subTest(name):
                refusal = dspark_worker_v2._target_vocab_shards_refusal(
                    **{**eligible, **change}
                )
                self.assertEqual(refusal is None, not change)

    def test_opt_in_keeps_shards_without_the_runtime_switch(self):
        """On gfx95 the worker opts the target in before graph capture: shards-only
        verify graphs, no NVIDIA runtime switch, and temperature rows only when the
        draft shard covers the target shard's columns."""
        tp_group = SimpleNamespace(cpu_group=None, world_size=4)
        for gfx95, draft_width in ((True, 4), (True, 8), (False, 4)):
            with (
                self.subTest(gfx95=gfx95, draft_width=draft_width),
                envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(False),
                published_topology(tp_size=4),
                get_parallel().override(tp_group=tp_group),
                mock.patch.object(
                    dspark_worker_v2, "is_gfx95_supported", return_value=gfx95
                ),
                mock.patch.object(
                    dspark_worker_v2, "target_model_type", return_value="deepseek_v41"
                ),
                mock.patch.object(dspark_worker_v2, "get_spec", return_value=_spec()),
            ):
                model = torch.nn.Module()
                model.logits_processor = LogitsProcessor(SimpleNamespace(vocab_size=16))
                model.lm_head = SimpleNamespace(
                    shard_indices=SimpleNamespace(
                        org_vocab_start_index=0, num_org_elements=4
                    )
                )
                worker = SimpleNamespace(
                    target_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(model=model)
                    ),
                    draft_model=SimpleNamespace(
                        markov_head=SimpleNamespace(
                            vocab_shard=SimpleNamespace(start=0, width=draft_width)
                        )
                    ),
                    _sharded_accept=True,
                    _rejection_noise=None,
                    _simulate_acc_len=0.0,
                    _observers=SimpleNamespace(reads_target_logits=False),
                    _target_tp_rank=0,
                )
                on = DSparkWorkerV2._enable_target_vocab_shards(worker)
                processor = model.logits_processor
                self.assertEqual(on, gfx95)
                self.assertEqual(processor.sharded_verify, gfx95)
                if gfx95:
                    self.assertEqual(
                        processor.verify_logits_variants, (VERIFY_VOCAB_SHARDS,)
                    )
                    self.assertEqual(worker._target_temperature_keys, draft_width == 4)


def _verify_step(*, return_logprob=False, sampling_mask=None, **facts):
    return SimpleNamespace(
        batch=SimpleNamespace(
            return_logprob=return_logprob,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(**facts),
                sampling_mask_batch_indices=sampling_mask,
            ),
        )
    )


def _shard_worker(*, opted_in=True, temperature_keys=True):
    return SimpleNamespace(
        _target_vocab_shards=opted_in, _target_temperature_keys=temperature_keys
    )


class TestPerStepKeepOrGather(CustomTestCase):
    def test_keep_or_gather_table(self):
        greedy = dict(all_greedy=True, any_greedy=True)
        cases = {
            # name: (keeps the shards, worker kwargs, step kwargs)
            "greedy": (True, {}, greedy),
            "temperature": (True, {}, {}),
            "temperature, no keys": (False, dict(temperature_keys=False), {}),
            "greedy, no keys": (True, dict(temperature_keys=False), greedy),
            "top-k": (False, {}, dict(need_top_k=True)),
            "top-p": (False, {}, dict(need_top_p=True)),
            "min-p": (False, {}, dict(need_min_p=True)),
            "seeded": (False, {}, dict(seeded=True)),
            "greedy, seeded": (True, {}, dict(seeded=True, **greedy)),
            "penalties": (False, {}, dict(penalties=True)),
            "grammar": (False, {}, dict(grammar=True, **greedy)),
            "logprobs": (False, {}, dict(return_logprob=True, **greedy)),
            "sampling mask": (False, {}, dict(sampling_mask=torch.zeros(1), **greedy)),
            "not opted in": (False, dict(opted_in=False), greedy),
        }
        draft_block = SimpleNamespace(vocab_shard=_draft_shard())
        for name, (want, worker_kwargs, step_kwargs) in cases.items():
            with self.subTest(name):
                got = DSparkWorkerV2._keeps_target_vocab_shards(
                    _shard_worker(**worker_kwargs),
                    verify=_verify_step(**step_kwargs),
                    draft_block=draft_block,
                )
                self.assertEqual(got, want)

    def test_a_step_after_a_compact_replay_gathers_the_strided_rows(self):
        """After a shards-only compact graph replay the verify rows are the epilogue's
        shard-width strided buffer; a step that needs full rows gathers exactly those
        bs * stride rows into new FP32 logits and never writes the buffer."""
        torch.manual_seed(0)
        rows = BS * STRIDE
        full = torch.randn(rows, VOCAB)
        strided = torch.full(((BS + 1) * STRIDE, SHARD), 3.0)
        strided[:rows] = full[:, :SHARD]
        strided_before = strided.clone()
        layout = LogitsLayout(
            kind="vocab",
            group="tp",
            vocab=VocabSlice(start=0, valid=SHARD, vocab_size=VOCAB),
        )
        replay = TargetVerifyResult(
            # the replay's compact rows hold other values than the strided buffer
            logits_output=LogitsProcessorOutput(
                next_token_logits=torch.full((rows, SHARD), -7.0),
                hidden_states=torch.zeros(rows, 4),
                next_token_logits_layout=layout,
            ),
            can_run_cuda_graph=True,
            expert_distribution_metrics=None,
        )
        executor = SimpleNamespace(
            verify_num_draft_tokens=STRIDE,
            verify_epilogue=SimpleNamespace(
                begin_step=lambda verify_lens, armed: None,
                strided_logits=strided,
                strided_hidden=torch.zeros((BS + 1) * STRIDE, 4),
            ),
            _run_ragged=lambda **kwargs: replay,
        )
        target_verify, _ = TargetVerifyExecutor.run_compact(
            executor,
            batch=None,
            layout=SimpleNamespace(
                is_full_block=lambda stride: True,
                verify_lens=torch.full((BS,), STRIDE),
            ),
            draft_block_ids=torch.zeros(BS, 1, dtype=torch.int64),
            draft_tokens=torch.zeros(BS, GAMMA, dtype=torch.int64),
            bs=BS,
            device="cpu",
            verify_window=SimpleNamespace(
                positions_2d=torch.zeros(BS, STRIDE, dtype=torch.int64),
                verify_cache_loc=torch.zeros(rows, dtype=torch.int64),
                iteration_ids=None,
            ),
        )
        logits_output = target_verify.logits_output

        class _TwoRanks:
            world_size = 2

            def all_gather_into_tensor(self, out, local):
                out.copy_(torch.cat([local, full[:, SHARD:].reshape(-1)]))

        with mock.patch.object(LogitsLayout, "process_group", return_value=_TwoRanks()):
            keeps = DSparkWorkerV2._keeps_target_vocab_shards(
                _shard_worker(),
                verify=_verify_step(return_logprob=True, all_greedy=True),
                draft_block=SimpleNamespace(vocab_shard=_draft_shard()),
            )
            # what the verify step does for a step that does not keep the shards
            logits_output.gather_vocab_shard()
        self.assertFalse(keeps)
        self.assertIsNone(logits_output.next_token_logits_layout)
        self.assertTrue(torch.equal(logits_output.next_token_logits, full))
        self.assertTrue(torch.equal(strided, strided_before))


if __name__ == "__main__":
    unittest.main()
