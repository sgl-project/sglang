import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.dllm.algorithm.nemotron_fast_diffuser import NemotronFastDiffuser
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNemotronFastDiffuser(CustomTestCase):
    def _launch_args(self, **overrides):
        return SimpleNamespace(
            **{
                "device": "cuda",
                "dllm_fdfo": True,
                "pp_size": 1,
                "dcp_size": 1,
                "attn_cp_size": 1,
                "attn_dp_size": 1,
                "ep_join_mode": None,
                "enable_lora": False,
                "_model_config": SimpleNamespace(quantization=None),
                "speculative_algorithm": None,
                "enable_two_batch_overlap": False,
                "attention_backend": "flashinfer",
                "prefill_attention_backend": None,
                "decode_attention_backend": None,
                **overrides,
            }
        )

    def _config_args(
        self,
        *,
        vocab_size=512,
        mask_token_id=100,
        dllm_algorithm_config=None,
        max_prefill_tokens=16384,
        context_len=4096,
        max_total_tokens=None,
    ):
        model_config = SimpleNamespace(
            vocab_size=vocab_size,
            context_len=context_len,
            hf_config=SimpleNamespace(
                architectures=["NemotronLabsDiffusionModel"],
                block_size=32,
                mask_token_id=mask_token_id,
            ),
        )
        args = SimpleNamespace(
            dllm_algorithm="NemotronFastDiffuser",
            model_path="dummy",
            revision=None,
            max_running_requests=1,
            max_prefill_tokens=max_prefill_tokens,
            max_total_tokens=max_total_tokens,
            dllm_algorithm_config=dllm_algorithm_config,
            dllm_fdfo=True,
        )
        return model_config, args

    def _request(self, **overrides):
        sampling = SimpleNamespace(
            top_k=1,
            frequency_penalty=0,
            presence_penalty=0,
            repetition_penalty=1,
            min_new_tokens=0,
            min_p=0,
            logit_bias=None,
            json_schema=None,
            regex=None,
            ebnf=None,
            structural_tag=None,
        )
        return SimpleNamespace(
            **{
                "sampling_params": sampling,
                "custom_logit_processor": None,
                "return_logprob": False,
                "return_sampling_mask": False,
                "return_hidden_states": False,
                "grammar": None,
                **overrides,
            }
        )

    def test_config_rejects_invalid_mask_token_id_and_block_size(self):
        model_config, args = self._config_args(vocab_size=1, mask_token_id=0)
        with patch(
            "sglang.srt.dllm.config.ModelConfig.from_server_args",
            return_value=model_config,
        ):
            with self.assertRaisesRegex(ValueError, "non-mask token"):
                DllmConfig.from_server_args(args)
        for mask_token_id, valid in (
            (-1, False),
            (512, False),
            (True, False),
            (None, False),
            (0, True),
            (511, True),
        ):
            with self.subTest(mask_token_id=mask_token_id):
                model_config, args = self._config_args(mask_token_id=mask_token_id)
                with patch(
                    "sglang.srt.dllm.config.ModelConfig.from_server_args",
                    return_value=model_config,
                ):
                    if valid:
                        config = DllmConfig.from_server_args(args)
                        self.assertEqual(config.mask_id, mask_token_id)
                    else:
                        with self.assertRaisesRegex(ValueError, "mask_token_id"):
                            DllmConfig.from_server_args(args)
        for (
            yaml_text,
            max_prefill_tokens,
            context_len,
            max_total_tokens,
            expected,
            err_pattern,
        ) in (
            ("", 16384, 4096, None, 32, None),
            ("false\n", 16384, 4096, None, None, "YAML mapping"),
            ("0\n", 16384, 4096, None, None, "YAML mapping"),
            ("[]\n", 16384, 4096, None, None, "YAML mapping"),
            ('""\n', 16384, 4096, None, None, "YAML mapping"),
            ('block_size: "32"\n', 16384, 4096, None, None, "block_size"),
            ("block_size: null\n", 16384, 4096, None, None, "block_size"),
            ("block_size: true\n", 16384, 4096, None, None, "block_size"),
            ("block_size: 1\n", 16384, 4096, None, None, "block_size"),
            ("block_size: 33\n", 32, 4096, None, None, "max_prefill_tokens"),
            ("block_size: 32\n", 31, 4096, None, None, "max_prefill_tokens"),
            ("block_size: 32\n", 16384, 32, 1024, None, "context_len"),
            ("block_size: 32\n", 16384, 39, 1024, None, "context_len"),
            ("block_size: 32\n", 16384, 64, 32, None, "max_total_tokens"),
            ("block_size: 32\n", 16384, 64, 39, None, "max_total_tokens"),
            ("block_size: 32\n", 32, 40, 40, 32, None),
            ("block_size: 2\n", 16384, 4096, None, 2, None),
            ("threshold: 0.9\n", 16384, 4096, None, 32, None),
            (
                "threshold: 2\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                f"threshold: {10**400}\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                "threshold: true\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                "threshold: .nan\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                "3: 1\nextra: 2\n",
                16384,
                4096,
                None,
                None,
                "Unknown NemotronFastDiffuser options",
            ),
        ):
            with (
                self.subTest(
                    yaml_text=yaml_text.strip(),
                    max_prefill_tokens=max_prefill_tokens,
                    context_len=context_len,
                    max_total_tokens=max_total_tokens,
                ),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                cfg_path = Path(tmpdir) / "algo.yaml"
                cfg_path.write_text(yaml_text)
                model_config, args = self._config_args(
                    dllm_algorithm_config=str(cfg_path),
                    max_prefill_tokens=max_prefill_tokens,
                    context_len=context_len,
                    max_total_tokens=max_total_tokens,
                )
                with patch(
                    "sglang.srt.dllm.config.ModelConfig.from_server_args",
                    return_value=model_config,
                ):
                    if expected is not None:
                        config = DllmConfig.from_server_args(args)
                        self.assertEqual(config.block_size, expected)
                    else:
                        with self.assertRaisesRegex(ValueError, err_pattern):
                            DllmConfig.from_server_args(args)
        nemotron_cfg = DllmConfig(
            algorithm="NemotronFastDiffuser",
            algorithm_config={},
            block_size=32,
            mask_id=100,
            max_running_requests=1,
            first_done_first_out_mode=True,
            requires_separate_context_encoding=True,
        )
        other_dllm_cfg = DllmConfig(
            algorithm="LowConfidence",
            algorithm_config={},
            block_size=32,
            mask_id=100,
            max_running_requests=1,
            first_done_first_out_mode=False,
            requires_separate_context_encoding=False,
        )
        for dllm_cfg, max_req_len, max_req_input_len, should_pass in (
            (nemotron_cfg, 31, -6, False),
            (nemotron_cfg, 38, 1, False),
            (nemotron_cfg, 39, 2, True),
            (other_dllm_cfg, 38, 1, True),
            (None, 31, 1, True),
        ):
            with self.subTest(
                algorithm=None if dllm_cfg is None else dllm_cfg.algorithm,
                max_req_input_len=max_req_input_len,
            ):
                sched = SimpleNamespace(
                    server_args=SimpleNamespace(),
                    max_req_len=max_req_len,
                    max_req_input_len=max_req_input_len,
                    _abort_dllm_req=lambda req: None,
                )
                with (
                    patch(
                        "sglang.srt.dllm.mixin.scheduler.get_exec",
                        return_value=SimpleNamespace(
                            dllm=SimpleNamespace(
                                dllm_algorithm=(
                                    None if dllm_cfg is None else dllm_cfg.algorithm
                                )
                            )
                        ),
                    ),
                    patch(
                        "sglang.srt.dllm.mixin.scheduler.DllmConfig.from_server_args",
                        return_value=dllm_cfg,
                    ),
                ):
                    if should_pass:
                        SchedulerDllmMixin.init_diffusion_llm(sched)
                        self.assertIs(sched.dllm_config, dllm_cfg)
                    else:
                        with self.assertRaisesRegex(ValueError, "prompt headroom"):
                            SchedulerDllmMixin.init_diffusion_llm(sched)
        for bad_mask_id in (-1, True):
            with self.subTest(direct_mask_id=bad_mask_id):
                with self.assertRaisesRegex(ValueError, "mask_id"):
                    NemotronFastDiffuser(
                        DllmConfig(
                            algorithm="NemotronFastDiffuser",
                            algorithm_config={},
                            block_size=4,
                            mask_id=bad_mask_id,
                            max_running_requests=1,
                            first_done_first_out_mode=True,
                            requires_separate_context_encoding=True,
                        )
                    )
        for bad_opts, err_pattern in (
            ({"threshold": 10**400}, "threshold must be between 0 and 1"),
            ({3: 1, "extra": 2}, "Unknown NemotronFastDiffuser options"),
        ):
            with self.subTest(bad_opts=repr(bad_opts)):
                with self.assertRaisesRegex(ValueError, err_pattern):
                    NemotronFastDiffuser(
                        DllmConfig(
                            algorithm="NemotronFastDiffuser",
                            algorithm_config=bad_opts,
                            block_size=4,
                            mask_id=0,
                            max_running_requests=1,
                            first_done_first_out_mode=True,
                            requires_separate_context_encoding=True,
                        )
                    )

    def test_launch_rejects_attention_dp(self):
        with self.assertRaisesRegex(ValueError, "attention DP"):
            NemotronFastDiffuser.configure_server_args(
                self._launch_args(attn_dp_size=2)
            )

    def test_launch_keeps_graph_choices_and_disables_prefix_caching(self):
        for decode, prefill in (
            (Backend.FULL, Backend.BREAKABLE),
            (Backend.DISABLED, Backend.FULL),
            (Backend.DISABLED, Backend.DISABLED),
        ):
            with self.subTest(decode=decode, prefill=prefill):
                args = self._launch_args(
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=decode),
                        prefill=PhaseConfig(backend=prefill),
                    ),
                    disable_radix_cache=False,
                    chunked_prefill_size=128,
                )
                NemotronFastDiffuser.configure_server_args(args)
                resolved = resolving_view(args)
                self.assertEqual(resolved.cuda_graph_config.decode.backend, decode)
                self.assertEqual(resolved.cuda_graph_config.prefill.backend, prefill)
                self.assertTrue(resolved.disable_radix_cache)
                self.assertEqual(resolved.chunked_prefill_size, -1)

    def test_requests_for_hidden_states_are_rejected(self):
        for hidden_states in (False, True):
            error = NemotronFastDiffuser.validate_request(
                self._request(return_hidden_states=hidden_states)
            )
            self.assertEqual(error is not None, hidden_states)

    def test_mask_predictions_still_resolve_the_block(self):
        for mask_id, seed_id, best_id, mask_logit, best_logit in (
            (3, 0, 1, 5.0, 1.0),
            (0, 1, 3, 120.0, 2.0),
            (2, 0, 3, 120.0, 2.0),
            (2, 0, 1, 120.0, 2.0),
            (4, 0, 3, 120.0, 2.0),
        ):
            with self.subTest(mask_id=mask_id, best_id=best_id):
                algorithm = NemotronFastDiffuser(
                    DllmConfig(
                        algorithm="NemotronFastDiffuser",
                        algorithm_config={},
                        block_size=4,
                        mask_id=mask_id,
                        max_running_requests=1,
                        first_done_first_out_mode=True,
                        requires_separate_context_encoding=True,
                    )
                )
                batch = SimpleNamespace(
                    input_ids=torch.tensor([seed_id, mask_id, mask_id, mask_id])
                )
                row = torch.zeros(5)
                row[best_id] = best_logit
                row[mask_id] = mask_logit
                logits = row.unsqueeze(0).repeat(4, 1)
                for _ in range(3):
                    done = algorithm.step(batch, logits, [{}])
                self.assertEqual(done, [True])
                self.assertEqual(
                    batch.input_ids.tolist(), [seed_id, best_id, best_id, best_id]
                )

        algorithm = NemotronFastDiffuser(
            DllmConfig(
                algorithm="NemotronFastDiffuser",
                algorithm_config={},
                block_size=3,
                mask_id=0,
                max_running_requests=1,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
            )
        )
        near_tie_logits = torch.full((3, 5), -100.0, dtype=torch.float32)
        near_tie_logits[:, 1] = 0.0
        near_tie_logits[:, 2] = 2**-25
        batch = SimpleNamespace(input_ids=torch.tensor([4, 0, 4]))
        algorithm.step(batch, near_tie_logits, [{}])
        self.assertEqual(batch.input_ids[1].item(), 2)

        batch = SimpleNamespace(input_ids=torch.tensor([2, 0, 0]))
        token_order = torch.tensor(
            [[0.0, 0.0, 10.0], [120.0, 0.0, 2**-20], [120.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        done = algorithm.step(batch, token_order, [{}])
        self.assertEqual(done, [False])
        self.assertEqual(batch.input_ids.tolist(), [2, 2, 0])

        batch = SimpleNamespace(input_ids=torch.tensor([2, 0, 0]))
        pos_order = torch.tensor(
            [[0.0, 0.0, 10.0], [120.0, 0.0, -50.0], [120.0, -50.0, 2**-20]],
            dtype=torch.float32,
        )
        done = algorithm.step(batch, pos_order, [{}])
        self.assertEqual(done, [False])
        self.assertEqual(batch.input_ids.tolist(), [2, 0, 2])

        for threshold, logits, mask_id, seed_id, expected_ids, expected_done in (
            (
                0.0,
                torch.tensor(
                    [[10.0, 0.0, 0.0], [0.0, -200.0, 116.0], [0.0, -200.0, 140.0]],
                    dtype=torch.float32,
                ),
                2,
                1,
                [1, 0, 0],
                [True],
            ),
            (
                1e-50,
                torch.tensor(
                    [[10.0, 0.0, 0.0], [0.0, -200.0, 116.0], [0.0, -200.0, 140.0]],
                    dtype=torch.float32,
                ),
                2,
                1,
                [1, 0, 2],
                [False],
            ),
            (
                5e-324,
                torch.tensor(
                    [[10.0, 0.0, 0.0], [0.0, -200.0, 744.5], [0.0, -200.0, 745.0]],
                    dtype=torch.float32,
                ),
                2,
                1,
                [1, 0, 2],
                [False],
            ),
            (
                0.9,
                torch.tensor(
                    [
                        [25.0, 0.0, -64.0],
                        [25.0, 0.0, -64.0],
                        [2.1972246170043945, 0.0, -64.0],
                    ],
                    dtype=torch.float32,
                ),
                1,
                2,
                [2, 0, 0],
                [True],
            ),
            (
                0.49999999999999994,
                torch.tensor([[0.0, 0.0, -64.0]], dtype=torch.float32).repeat(3, 1),
                1,
                2,
                [2, 0, 0],
                [True],
            ),
            (
                0.1,
                torch.tensor([[0.0] * 10 + [-1000.0]], dtype=torch.float32).repeat(
                    3, 1
                ),
                10,
                1,
                [1, 0, 0],
                [True],
            ),
            (
                1.0,
                torch.tensor(
                    [[-100.0, 100.0, -100.0, -100.0]], dtype=torch.float32
                ).repeat(3, 1),
                0,
                2,
                [2, 1, 1],
                [True],
            ),
            (
                float.fromhex("0x1.2215f10b80f1bp-17"),
                torch.full((3, 131072), -0.125, dtype=torch.float32).index_fill(
                    1, torch.tensor([17]), 0.0
                ),
                100,
                1,
                [1, 17, 17],
                [True],
            ),
            (
                float.fromhex("0x1.2215f10b80f1cp-17"),
                torch.full((3, 131072), -0.125, dtype=torch.float32).index_fill(
                    1, torch.tensor([17]), 0.0
                ),
                100,
                1,
                [1, 17, 100],
                [False],
            ),
            (
                float.fromhex("0x1.1257f03441b1ep-1"),
                torch.stack(
                    [
                        torch.full((128,), -128.0, dtype=torch.float32).index_fill(
                            0, torch.tensor([17]), 0.0
                        ),
                        torch.full((128,), -128.0, dtype=torch.float32)
                        .index_fill(0, torch.tensor([17]), 0.0)
                        .index_fill(0, torch.tensor([100]), -0.1435546875),
                        torch.full((128,), -128.0, dtype=torch.float32).index_fill(
                            0, torch.tensor([18]), 0.0
                        ),
                    ]
                ),
                100,
                1,
                [1, 17, 18],
                [True],
            ),
            (
                0.9,
                torch.stack(
                    [
                        torch.full((128,), -128.0, dtype=torch.float32).index_fill(
                            0, torch.tensor([17]), 0.0
                        ),
                        torch.full((128,), -128.0, dtype=torch.float32)
                        .index_fill(0, torch.tensor([17]), 0.0)
                        .index_fill(0, torch.tensor([100]), -0.1435546875)
                        .index_fill(0, torch.tensor([19]), -36.25),
                        torch.full((128,), -128.0, dtype=torch.float32)
                        .index_fill(0, torch.tensor([18]), 0.0)
                        .index_fill(0, torch.tensor([100]), -0.1435546875),
                    ]
                ),
                100,
                1,
                [1, 100, 18],
                [False],
            ),
            (
                0.0,
                torch.full((3, 4), -torch.inf, dtype=torch.float32).index_fill(
                    1, torch.tensor([0]), 0.0
                ),
                0,
                2,
                [2, 1, 1],
                [True],
            ),
            (
                0.9,
                torch.full((3, 4), -torch.inf, dtype=torch.float32).index_fill(
                    1, torch.tensor([0]), 0.0
                ),
                0,
                2,
                [2, 1, 0],
                [False],
            ),
            (
                float.fromhex("0x0.33802fd28b3c2p-1022"),
                torch.full((3, 128), -100.0, dtype=torch.float32)
                .index_fill(1, torch.tensor([17]), 0.0)
                .index_fill(1, torch.tensor([100]), 710.0),
                100,
                1,
                [1, 17, 17],
                [True],
            ),
            (
                float.fromhex("0x0.33802fd28b3c4p-1022"),
                torch.full((3, 128), -100.0, dtype=torch.float32)
                .index_fill(1, torch.tensor([17]), 0.0)
                .index_fill(1, torch.tensor([100]), 710.0),
                100,
                1,
                [1, 17, 100],
                [False],
            ),
        ):
            with self.subTest(threshold=threshold):
                thr_algo = NemotronFastDiffuser(
                    DllmConfig(
                        algorithm="NemotronFastDiffuser",
                        algorithm_config={"threshold": threshold},
                        block_size=3,
                        mask_id=mask_id,
                        max_running_requests=1,
                        first_done_first_out_mode=True,
                        requires_separate_context_encoding=True,
                    )
                )
                batch = SimpleNamespace(
                    input_ids=torch.tensor([seed_id, mask_id, mask_id])
                )
                done = thr_algo.step(batch, logits, [{}])
                self.assertEqual(done, expected_done)
                self.assertEqual(batch.input_ids.tolist(), expected_ids)

        nf_algo = NemotronFastDiffuser(
            DllmConfig(
                algorithm="NemotronFastDiffuser",
                algorithm_config={"threshold": 0.9},
                block_size=4,
                mask_id=0,
                max_running_requests=1,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
            )
        )
        for bad_tok, bad_val, first_expected in (
            (3, float("nan"), 3),
            (0, float("nan"), 1),
            (4, float("inf"), 4),
        ):
            for bad_first in (False, True):
                with self.subTest(
                    bad_tok=bad_tok, bad_val=bad_val, bad_first=bad_first
                ):
                    nf_logits = torch.full((4, 16), -10.0, dtype=torch.float32)
                    nf_logits[0, 8] = 10.0
                    weak_idx, bad_idx, strong_idx = (
                        (2, 1, 3) if bad_first else (1, 2, 3)
                    )
                    nf_logits[weak_idx, 2] = -2.0
                    nf_logits[weak_idx, 6] = -2.0
                    nf_logits[weak_idx, 7] = -2.0
                    nf_logits[bad_idx, bad_tok] = bad_val
                    nf_logits[strong_idx, 5] = 0.0
                    nf_logits[strong_idx, 6] = -1.0
                    batch = SimpleNamespace(input_ids=torch.tensor([8, 0, 0, 0]))
                    done = nf_algo.step(batch, nf_logits, [{}])
                    self.assertEqual(done, [False])
                    self.assertEqual(
                        batch.input_ids.tolist(),
                        [8, first_expected, 0, 0] if bad_first else [8, 0, 0, 5],
                    )

        perm_vocab = 8192
        perm_half = (perm_vocab - 2) // 2
        row_contig = torch.empty(perm_vocab, dtype=torch.float32)
        row_contig[0], row_contig[1] = 0.0, -0.5
        row_contig[2 : 2 + perm_half] = -24.0
        row_contig[2 + perm_half :] = -32.0
        row_inter = torch.empty(perm_vocab, dtype=torch.float32)
        row_inter[0], row_inter[1] = 0.0, -0.5
        row_inter[2::2] = -24.0
        row_inter[3::2] = -32.0
        row_clear = torch.full((perm_vocab,), -64.0, dtype=torch.float32)
        row_clear[1] = 20.0
        saved_threads = torch.get_num_threads()
        try:
            for num_threads in (1, 4):
                torch.set_num_threads(num_threads)
                for perm_thr, perm_logits, init_ids, exp_ids in (
                    (
                        float.fromhex("0x1.829a02f53e890p-2"),
                        torch.stack([row_clear, row_contig, row_inter, row_clear]),
                        [1, 0, 0, 0],
                        [1, 0, 0, 1],
                    ),
                    (
                        0.9,
                        torch.stack([row_clear, row_contig, row_inter, row_clear]),
                        [1, 0, 0, 1],
                        [1, 1, 0, 1],
                    ),
                ):
                    with self.subTest(perm_thr=perm_thr, num_threads=num_threads):
                        perm_algo = NemotronFastDiffuser(
                            DllmConfig(
                                algorithm="NemotronFastDiffuser",
                                algorithm_config={"threshold": perm_thr},
                                block_size=4,
                                mask_id=0,
                                max_running_requests=1,
                                first_done_first_out_mode=True,
                                requires_separate_context_encoding=True,
                            )
                        )
                        batch = SimpleNamespace(input_ids=torch.tensor(init_ids))
                        done = perm_algo.step(batch, perm_logits, [{}])
                        self.assertEqual(done, [False])
                        self.assertEqual(batch.input_ids.tolist(), exp_ids)
        finally:
            torch.set_num_threads(saved_threads)

        import sglang.kernels as kernels
        import sglang.kernels.ops.sampling as sampling

        spec = kernels.select_kernel("sampling.nemotron_diffusion_step")
        self.assertIs(spec.backend, kernels.KernelBackend.TRITON)
        resolved = kernels.get_kernel(
            "sampling.nemotron_diffusion_step", kernels.KernelBackend.TRITON
        )
        self.assertTrue(callable(resolved))
        self.assertTrue(callable(sampling.nemotron_diffusion_step))
        self.assertTrue(
            spec.is_available(
                kernels.PlatformInfo(
                    device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0
                )
            )
        )
        self.assertFalse(spec.is_available(kernels.PlatformInfo(device_type="cpu")))

        from sglang.kernels.ops.sampling.nemotron_diffusion_step_triton import (
            _choose_split_dd,
        )

        for v_sz, bs, n_rows, sms, l2, exp_split in (
            (131072, 1, 32, 132, 60 << 20, 32),
            (262144, 1, 32, 148, 128 << 20, 64),
            (32768, 1, 32, 132, 60 << 20, 16),
            (131072, 1, 1025, 24, 4 << 20, 16),
            (131072, 1, 8192, 132, 4 << 20, 2),
        ):
            with self.subTest(split_dd_case=(v_sz, bs, n_rows, sms, l2)):
                got = _choose_split_dd(v_sz, bs, n_rows, sms, 32, l2)
                self.assertEqual(got, exp_split)
                self.assertLessEqual(40 * n_rows * got, l2 // 4)

    def test_context_seeds_survive_scheduler_handoff_and_batched_denoising(self):
        algorithm = NemotronFastDiffuser(
            DllmConfig(
                algorithm="NemotronFastDiffuser",
                algorithm_config={"threshold": 0.9},
                block_size=4,
                mask_id=3,
                max_running_requests=2,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
            )
        )
        context_logits = torch.tensor([[0.0, 0.0, 5.0, -5.0], [5.0, 0.0, 0.0, -5.0]])
        block_logits = torch.tensor(
            [
                [
                    [0.0, 5.0, 0.0, -10.0],
                    [4.0, 0.0, 0.0, -10.0],
                    [0.0, 4.0, 0.0, -10.0],
                    [0.0, 0.0, 1.0, -10.0],
                ],
                [
                    [0.0, 0.0, 4.0, -10.0],
                    [0.0, 1.0, 0.0, -10.0],
                    [0.0, 0.0, 2.0, -10.0],
                    [4.0, 0.0, 0.0, -10.0],
                ],
            ]
        )

        def forward(batch, pp_proxy_tensors=None):
            output = (
                LogitsProcessorOutput(
                    full_logits=block_logits[-batch.batch_size :].flatten(0, 1),
                    next_token_logits=None,
                )
                if batch.forward_mode.is_dllm_extend()
                else LogitsProcessorOutput(next_token_logits=context_logits)
            )
            return SimpleNamespace(logits_output=output, can_run_graph=False)

        embedding = torch.nn.Embedding(7, 2)
        runner = SimpleNamespace(
            forward=forward,
            model=SimpleNamespace(get_input_embeddings=lambda: embedding),
        )
        context_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, input_ids=torch.tensor([5, 6])
        )
        result = algorithm.run(runner, context_batch)
        requests = [SimpleNamespace(dllm_algo_state=None) for _ in range(2)]
        scheduler = SimpleNamespace(
            dllm_config=SimpleNamespace(requires_separate_context_encoding=True),
            metrics_reporter=SimpleNamespace(report_prefill_stats=Mock()),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=requests,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        SchedulerDllmMixin.process_batch_result_dllm(
            scheduler,
            batch,
            SimpleNamespace(
                copy_done=None,
                dllm_algo_state=result[3],
                can_run_cuda_graph=False,
            ),
        )
        states = [request.dllm_algo_state for request in requests]
        inputs = torch.zeros(8, dtype=torch.long)
        denoise_batch = SimpleNamespace(
            forward_mode=ForwardMode.DLLM_EXTEND, input_ids=inputs, batch_size=2
        )
        for expected in (
            [[2, 0, 1, 3], [0, 3, 3, 0]],
            [[2, 0, 1, 2], [0, 3, 2, 0]],
        ):
            output = algorithm.run(runner, denoise_batch, states)
            self.assertEqual(inputs.view(2, 4).tolist(), expected)
            states = output[3]
        self.assertEqual(output[2], [4, 0])
        self.assertIsNone(states[0])
        remaining = SimpleNamespace(
            forward_mode=ForwardMode.DLLM_EXTEND,
            input_ids=inputs.view(2, 4)[1].clone(),
            batch_size=1,
        )
        final = algorithm.run(runner, remaining, states[1:])
        self.assertEqual(final[2], [4])
        self.assertEqual(remaining.input_ids.tolist(), [0, 1, 2, 0])


if __name__ == "__main__":
    unittest.main()
