# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for FlashInfer POD-Attention args, gating, TBO split, and planning."""

from __future__ import annotations

import argparse
import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.attention_hook import (  # noqa: E402
    FLASHINFER_POD_SUPPORTED_SMS,
    validate_flashinfer_pod_attention,
)
from sglang.srt.batch_overlap.two_batch_overlap import (  # noqa: E402
    TboForwardBatchPreparer,
)
from sglang.srt.configs.model_config import AttentionArch  # noqa: E402
from sglang.srt.layers.attention.base_attn_backend import (  # noqa: E402
    AttentionBackend,
)
from sglang.srt.layers.attention.flashinfer_backend import (  # noqa: E402
    FLASHINFER_KV_INDICES_PADDING,
    FLASHINFER_POD_MAX_GQA_GROUP_SIZE,
    FlashInferIndicesUpdaterPodAttention,
    PodAttentionMetadata,
    _can_run_pod_layer,
    _pod_unsupported_reason,
    _resolve_pod_mixed_split,
)
from sglang.srt.layers.radix_attention import AttentionType  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.runtime_context import (  # noqa: E402
    get_context,
    get_exec,
    get_parallel,
    get_schedule,
    override_platform,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _mc(num_qo: int = 32, num_kv: int = 2, q_scalar=None, **kw) -> SimpleNamespace:
    hf = SimpleNamespace(
        architectures=["LlamaForCausalLM"], query_pre_attn_scalar=q_scalar
    )
    hf.get_text_config = lambda: hf
    return SimpleNamespace(
        **{
            "attention_arch": AttentionArch.MHA,
            "is_encoder_decoder": False,
            "has_attention_sinks": False,
            "linear_attn_registry_result": None,
            "head_dim": 128,
            "v_head_dim": 128,
            "hf_config": hf,
            "hf_text_config": hf,
            "get_max_num_attention_heads": lambda: num_qo,
            "get_num_kv_heads": lambda tp, dcp=1: num_kv,
            **kw,
        }
    )


def _sa(**kw) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "enable_flashinfer_pod_attention": True,
            "enable_mixed_chunk": True,
            "chunked_prefill_size": 2048,
            "dcp_size": 1,
            "attention_backend": "flashinfer",
            "prefill_attention_backend": None,
            "decode_attention_backend": None,
            "_resolved_overrides": [],
            "_model_config": _mc(),
            **kw,
        }
    )


def _mixed_batch(prefixes, extends, mixed_prefill_reqs, **kw) -> ForwardBatch:
    seq_lens = [p + e for p, e in zip(prefixes, extends)]
    bs, total = len(seq_lens), sum(extends)
    return ForwardBatch(
        **{
            "forward_mode": ForwardMode.MIXED,
            "batch_size": bs,
            "input_ids": torch.arange(total, dtype=torch.int64),
            "positions": torch.arange(total, dtype=torch.int64),
            "req_pool_indices": torch.arange(bs, dtype=torch.int32),
            "seq_lens": torch.tensor(seq_lens, dtype=torch.int32),
            "seq_lens_cpu": torch.tensor(seq_lens, dtype=torch.int32),
            "out_cache_loc": torch.arange(total, dtype=torch.int64),
            "seq_lens_sum": sum(seq_lens),
            "mixed_prefill_reqs": mixed_prefill_reqs,
            "extend_prefix_lens": torch.tensor(prefixes, dtype=torch.int32),
            "extend_prefix_lens_cpu": list(prefixes),
            "extend_seq_lens": torch.tensor(extends, dtype=torch.int32),
            "extend_seq_lens_cpu": list(extends),
            "extend_num_tokens": total,
            **kw,
        }
    )


class _DummyMixedBackend(AttentionBackend):
    def __init__(self):
        self.calls = []

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kw):
        self.calls.append(("decode", save_kv_cache))
        return q

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kw):
        self.calls.append(("extend", save_kv_cache))
        return q


class TestFlashInferPodAttention(CustomTestCase):
    def test_cli_and_server_args_validation(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        self.assertFalse(
            parser.parse_args(["--model-path", "dummy"]).enable_flashinfer_pod_attention
        )
        self.assertTrue(
            parser.parse_args(
                ["--model-path", "dummy", "--enable-flashinfer-pod-attention"]
            ).enable_flashinfer_pod_attention
        )
        with get_context().override_server_args(
            enable_mixed_chunk=True, enable_flashinfer_pod_attention=True
        ):
            self.assertTrue(get_exec().kernel.enable_flashinfer_pod_attention)
            self.assertTrue(get_schedule().enable_mixed_chunk)

        with override_platform(is_cuda=False, device_sm=0):
            validate_flashinfer_pod_attention(
                _sa(
                    enable_flashinfer_pod_attention=False,
                    enable_mixed_chunk=False,
                    chunked_prefill_size=None,
                    dcp_size=4,
                )
            )
        for sm in sorted(FLASHINFER_POD_SUPPORTED_SMS):
            with override_platform(is_cuda=True, device_sm=sm):
                validate_flashinfer_pod_attention(_sa())

        hybrid_mc = _mc(linear_attn_registry_result=(object(), object()))
        rejects = [
            ((False, 90), {}, "SM80/SM89/SM90"),
            ((True, 75), {}, "SM80/SM89/SM90"),
            ((True, 100), {}, "SM80/SM89/SM90"),
            ((True, 90), {"enable_mixed_chunk": False}, "mixed-chunk"),
            ((True, 90), {"chunked_prefill_size": None}, "chunked"),
            ((True, 90), {"chunked_prefill_size": -1}, "chunked"),
            ((True, 90), {"dcp_size": 2}, "dcp-size"),
            ((True, 90), {"attention_backend": "triton"}, "flashinfer"),
            (
                (True, 90),
                {
                    "attention_backend": None,
                    "prefill_attention_backend": "flashinfer",
                    "decode_attention_backend": "triton",
                },
                "flashinfer",
            ),
            (
                (True, 90),
                {"_model_config": _mc(attention_arch=AttentionArch.MLA)},
                "MLA",
            ),
            ((True, 90), {"_model_config": hybrid_mc}, "hybrid linear-attention"),
        ]
        for (is_cuda, sm), ov, pat in rejects:
            with (
                override_platform(is_cuda=is_cuda, device_sm=sm),
                self.assertRaisesRegex(ValueError, pat),
            ):
                validate_flashinfer_pod_attention(_sa(**ov))

        for sm, ok in ((100, False), (90, True)):
            with override_platform(is_cuda=True, device_sm=sm, is_mps=False):
                sa = ServerArgs(
                    model_path="dummy",
                    enable_mixed_chunk=True,
                    enable_flashinfer_pod_attention=True,
                )
                if ok:
                    sa.resolve_once()
                    self.assertTrue(sa.enable_flashinfer_pod_attention)
                else:
                    with self.assertRaisesRegex(ValueError, "SM80/SM89/SM90"):
                        sa.resolve_once()

    def test_gating_and_tbo_mixed_split(self):
        self.assertEqual(32 // 2, FLASHINFER_POD_MAX_GQA_GROUP_SIZE)
        bf16 = dict(q_dtype=torch.bfloat16, kv_dtype=torch.bfloat16)
        with (
            override_platform(is_cuda=True, device_sm=90),
            get_parallel().override(attn_tp_size=1, attn_dcp_size=1),
        ):
            self.assertIsNone(_pod_unsupported_reason(_mc(), **bf16))
            for mc_kw, fn_kw in (
                ({"attention_arch": AttentionArch.MLA}, {}),
                ({"linear_attn_registry_result": (object(), object())}, {}),
                ({"has_attention_sinks": True}, {}),
                ({"num_qo": 32, "num_kv": 1}, {}),  # GQA group_size=32 > 16
                ({"num_qo": 7, "num_kv": 2}, {}),
                ({"head_dim": 192, "v_head_dim": 192}, {}),
                ({"head_dim": 128, "v_head_dim": 64}, {}),
                ({}, {"kv_dtype": torch.float8_e4m3fn}),
                ({}, {"uses_dequant_workspace": True}),
            ):
                self.assertIsNotNone(
                    _pod_unsupported_reason(_mc(**mc_kw), **{**bf16, **fn_kw})
                )
        with (
            override_platform(is_cuda=True, device_sm=90),
            get_parallel().override(attn_tp_size=2, attn_dcp_size=2),
        ):
            self.assertIsNotNone(_pod_unsupported_reason(_mc(), **bf16))

        self.assertEqual(
            _resolve_pod_mixed_split(_mixed_batch([4, 0, 10, 7], [12, 5, 1, 1], 2)),
            (2, 2, 17, 2),
        )
        self.assertEqual(
            _resolve_pod_mixed_split(_mixed_batch([15, 8, 9], [1, 1, 1], 1)),
            (1, 2, 1, 2),
        )
        for bad_fb in (
            _mixed_batch([0, 4], [8, 6], 2),
            _mixed_batch([8, 9], [1, 1], 0),
            _mixed_batch([0, 8], [4, 1], None),
            _mixed_batch([0, 8], [4, 1], 1, forward_mode=ForwardMode.EXTEND),
            _mixed_batch([0, 8], [4, 1], 1, spec_info=object()),
            _mixed_batch([0, 8], [4, 2], 1),
        ):
            self.assertIsNone(_resolve_pod_mixed_split(bad_fb))

        scale = 128**-0.5
        meta = PodAttentionMetadata(object(), 6, 1, sm_scale=scale)
        upd = SimpleNamespace(
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=128,
            q_data_type=torch.bfloat16,
            data_type=torch.bfloat16,
        )
        q = torch.zeros(7, 8 * 128, dtype=torch.bfloat16)
        kv = (torch.zeros(32, 2, 128, dtype=torch.bfloat16),) * 2
        lkw = dict(
            tp_q_head_num=8,
            tp_k_head_num=2,
            tp_v_head_num=2,
            head_dim=128,
            v_head_dim=128,
            scaling=scale,
            sliding_window_size=-1,
            logit_cap=0.0,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            pos_encoding_mode="NONE",
            sinks=None,
            k_scale_float=1.0,
            v_scale_float=1.0,
            q_scale_float=None,
        )
        self.assertTrue(_can_run_pod_layer(q, SimpleNamespace(**lkw), meta, upd, kv))
        for bad_l, bad_kv in (
            ({"sliding_window_size": 128}, kv),
            ({"logit_cap": 30.0}, kv),
            ({"sinks": torch.zeros(8)}, kv),
            ({"k_scale_float": 0.5}, kv),
            ({"scaling": 256**-0.5}, kv),
            ({"attn_type": AttentionType.ENCODER_ONLY}, kv),
            ({}, (torch.zeros(4, 2, 16, 128, dtype=torch.bfloat16),) * 2),
        ):
            self.assertFalse(
                _can_run_pod_layer(
                    q, SimpleNamespace(**{**lkw, **bad_l}), meta, upd, bad_kv
                )
            )
        # Direct CTA_TILE_Q_D=16 layer guard even if updater had group_size=32.
        upd32 = SimpleNamespace(
            **{**upd.__dict__, "num_qo_heads": 32, "num_kv_heads": 1}
        )
        self.assertFalse(
            _can_run_pod_layer(
                q,
                SimpleNamespace(
                    **{
                        **lkw,
                        "tp_q_head_num": 32,
                        "tp_k_head_num": 1,
                        "tp_v_head_num": 1,
                    }
                ),
                meta,
                upd32,
                kv,
            )
        )

        tbo_fb = _mixed_batch([2, 0, 5, 6, 7], [4, 3, 1, 1, 1], mixed_prefill_reqs=2)
        for s_seq, s_tok, exp_a, exp_b in ((1, 4, 1, 1), (2, 7, 2, 0), (3, 8, 2, 0)):
            with get_parallel().override(attn_tp_size=1, moe_dense_tp_size=1):
                n_tot = tbo_fb.input_ids.shape[0]
                a = TboForwardBatchPreparer.filter_batch(
                    tbo_fb,
                    start_token_index=0,
                    end_token_index=s_tok,
                    start_seq_index=0,
                    end_seq_index=s_seq,
                    out_num_token_non_padded=torch.tensor([s_tok], dtype=torch.int32),
                )
                b = TboForwardBatchPreparer.filter_batch(
                    tbo_fb,
                    start_token_index=s_tok,
                    end_token_index=n_tot,
                    start_seq_index=s_seq,
                    end_seq_index=tbo_fb.batch_size,
                    out_num_token_non_padded=torch.tensor(
                        [n_tot - s_tok], dtype=torch.int32
                    ),
                )
                self.assertEqual(
                    (a.mixed_prefill_reqs, b.mixed_prefill_reqs), (exp_a, exp_b)
                )

    def test_pod_updater_plan_invariants_and_dispatch(self):
        req_to_token = torch.arange(5 * 20, dtype=torch.int32).view(5, 20) + 100
        pack_sizes = []

        class _RunnerIds:
            def pack_read_stream(
                self, plan, *, req_pool_indices, seq_lens, indptr, out, kind=None
            ):
                pack_sizes.append(out.numel())
                for i in range(len(seq_lens)):
                    r, n, s = int(req_pool_indices[i]), int(seq_lens[i]), int(indptr[i])
                    out[s : s + n] = req_to_token[r, :n]
                return False

        sentinel_kv = torch.full((6,), -7, dtype=torch.int32)
        runner = SimpleNamespace(
            model_config=_mc(num_qo=16, num_kv=4, q_scalar=256),
            dtype=torch.bfloat16,
            device="cpu",
            req_to_token_pool=SimpleNamespace(size=5),
        )
        backend = SimpleNamespace(
            flashinfer_kv_cache_dtype=torch.bfloat16,
            kv_indptr=[sentinel_kv],
            runner_ids=_RunnerIds(),
        )
        with (
            get_context().override_server_args(
                enable_mixed_chunk=True, enable_flashinfer_pod_attention=True
            ),
            get_parallel().override(attn_tp_size=1, attn_dcp_size=1, attn_cp_size=1),
        ):
            updater = FlashInferIndicesUpdaterPodAttention(runner, backend)

        self.assertAlmostEqual(updater.default_sm_scale, 256**-0.5)
        exp_p = torch.cat([req_to_token[3, :6], req_to_token[1, :4]])
        exp_d = torch.cat(
            [req_to_token[4, :5], req_to_token[0, :8], req_to_token[2, :3]]
        )
        for use_host in (True, False):
            fb = _mixed_batch(
                [2, 0, 4, 7, 2],
                [4, 4, 1, 1, 1],
                2,
                req_pool_indices=torch.tensor([3, 1, 4, 0, 2], dtype=torch.int32),
            )
            if not use_host:
                fb.seq_lens_cpu = fb.extend_seq_lens_cpu = None
            calls = []
            pack_sizes.clear()
            updater.update(
                fb, 2, 3, SimpleNamespace(plan=lambda *a, **kw: calls.append((a, kw)))
            )
            self.assertTrue((sentinel_kv == -7).all())
            self.assertEqual(
                pack_sizes, [len(exp_p) + len(exp_d) + FLASHINFER_KV_INDICES_PADDING]
            )
            (qo_p, kv_p, idx_p, lp_p, qo_d, kv_d, idx_d, lp_d), kw = calls[0]
            self.assertEqual(
                (qo_p.tolist(), kv_p.tolist(), lp_p.tolist()),
                ([0, 4, 8], [0, 6, 10], [1, 1]),
            )
            self.assertEqual(
                (qo_d.tolist(), kv_d.tolist(), lp_d.tolist()),
                ([0, 1, 2, 3], [0, 5, 13, 16], [1, 1, 1]),
            )
            torch.testing.assert_close(idx_p, exp_p)
            torch.testing.assert_close(idx_d, exp_d)
            self.assertEqual(
                idx_p.storage_offset() + idx_p.numel(), idx_d.storage_offset()
            )
            self.assertAlmostEqual(kw["sm_scale"], 256**-0.5)

        dummy = _DummyMixedBackend()
        q = torch.zeros(4, 128)
        self.assertIs(
            dummy.forward(
                q, None, None, SimpleNamespace(), _mixed_batch([0, 4], [3, 1], 1), False
            ),
            q,
        )
        self.assertEqual(dummy.calls, [("extend", False)])


if __name__ == "__main__":
    unittest.main()
