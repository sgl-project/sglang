import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.auto_kv_sizing import (
    decide_auto_kv_sizing,
    record_auto_kv_sizing,
    recorded_auto_kv_sizing,
)
from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import (
    _handle_dflash,
    _handle_dspark,
    _handle_frozen_kv_mtp,
    _handle_ngram,
    handle_speculative_decoding,
)
from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _eagle_args(model_arch="Qwen3_5MoeForConditionalGeneration", **overrides):
    fields = dict(
        model_path="dummy",
        device="cuda",
        page_size=1,
        speculative_algorithm="EAGLE",
        speculative_num_steps=3,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=4,
    )
    args = ServerArgs(**(fields | overrides))
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=[model_arch],
            get_text_config=lambda: SimpleNamespace(),
        )
    )
    return args


class TestSpeculativeMaxRunningRequests(CustomTestCase):
    def _resolve_eagle(self, gpu_mem_mb, **overrides):
        args = _eagle_args(**overrides)
        with patch(
            "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
            return_value=gpu_mem_mb,
        ):
            handle_speculative_decoding(args)
        return resolution_result(args, "max_running_requests")

    def test_vram_tiers_and_non_cuda_devices(self):
        cases = (
            # unknown / small VRAM stay at legacy 48
            (None, {}, 48),
            (16 * 1024, {}, 48),
            (24 * 1024, {}, 48),
            (32 * 1024, {}, 48),
            (46068, {}, 48),  # L40S 48 GB
            (60 * 1024 - 1, {}, 48),
            # >=80 GiB datacenter GPUs (H100 ~81,559 MiB, RTX 6000 Pro 96 GB, H200, B200, B300)
            (60 * 1024, {}, 128),
            (81559, {}, 128),
            (97887, {}, 128),
            (143771, {}, 128),
            (192 * 1024, {}, 128),
            # non-CUDA devices stay at 48 regardless of reported capacity
            (256 * 1024, {"device": "cpu"}, 48),
            (128 * 1024, {"device": "npu"}, 48),
            (128 * 1024, {"device": "xpu"}, 48),
        )
        for gpu_mem_mb, overrides, expected in cases:
            with self.subTest(gpu_mem_mb=gpu_mem_mb, overrides=overrides):
                self.assertEqual(self._resolve_eagle(gpu_mem_mb, **overrides), expected)

    def test_token_budget_scales_down_for_wider_drafts(self):
        cases = (
            # (steps, topk, draft_tokens, expected_max_running_requests)
            (1, 1, 2, 128),
            (3, 1, 4, 128),
            (4, 1, 5, 96),
            (5, 1, 6, 80),
            (6, 1, 7, 72),
            (5, 4, 8, 64),
            (6, 10, 32, 48),  # wide tree stays at 48
        )
        for steps, topk, draft_tokens, expected in cases:
            with self.subTest(steps=steps, topk=topk, draft_tokens=draft_tokens):
                actual = self._resolve_eagle(
                    143771,
                    speculative_num_steps=steps,
                    speculative_eagle_topk=topk,
                    speculative_num_draft_tokens=draft_tokens,
                )
                self.assertEqual(actual, expected)

    def test_auto_chosen_eagle_params_feed_token_budget(self):
        # auto params for Qwen3.5/3.6 choose (3, 1, 4) -> 128; Llama chooses (5, 4, 8) -> 64
        self.assertEqual(
            self._resolve_eagle(
                143771,
                model_arch="Qwen3_5MoeForConditionalGeneration",
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            ),
            128,
        )
        self.assertEqual(
            self._resolve_eagle(
                143771,
                model_arch="LlamaForCausalLM",
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            ),
            64,
        )

    def test_adaptive_speculative_uses_widest_candidate_width(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [1, 3, 5]}}, f)
            f.flush()
            # widest candidate is 5 steps -> 6 draft tokens -> 512 // 6 aligned = 80
            actual = self._resolve_eagle(
                143771,
                speculative_adaptive=True,
                speculative_adaptive_config=f.name,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            )
            self.assertEqual(actual, 80)

    def test_explicit_max_running_requests_is_preserved(self):
        self.assertEqual(
            self._resolve_eagle(143771, max_running_requests=32),
            32,
        )
        self.assertEqual(
            self._resolve_eagle(143771, max_running_requests=256),
            256,
        )

    def test_bounded_by_decode_cuda_graph_max_bs_and_preserves_auto_kv_sizing(self):
        # decode graph max_bs=64 caps default to 64 (dp=1) or 128 (dp=2)
        cg_64 = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, max_bs=64),
            prefill=PhaseConfig(backend=Backend.BREAKABLE, bs=[8192]),
        )
        self.assertEqual(
            self._resolve_eagle(143771, cuda_graph_config=cg_64, attn_dp_size=1),
            64,
        )
        self.assertEqual(
            self._resolve_eagle(
                143771, cuda_graph_config=cg_64, tp_size=2, attn_dp_size=2
            ),
            128,
        )
        # sub-48 decode graph keeps the 48 floor
        cg_4 = CudaGraphConfig(decode=PhaseConfig(backend=Backend.FULL, max_bs=4))
        self.assertEqual(
            self._resolve_eagle(143771, cuda_graph_config=cg_4),
            48,
        )

        # verify recorded_auto_kv_sizing does not flip after speculative_hook runs
        args = _eagle_args(
            model_arch="Qwen3NextForCausalLM",
            cuda_graph_config=cg_64,
            chunked_prefill_size=8192,
        )
        args._raw_input = {"mem_fraction_static": None}
        with (
            override_platform(is_cuda=True, is_sm100=True),
            patch(
                "sglang.srt.arg_groups.auto_kv_sizing.use_mla_backend",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=192 * 1024,
            ),
        ):
            decision = decide_auto_kv_sizing(args)
            self.assertTrue(decision.active)
            record_auto_kv_sizing(args, decision)
            handle_speculative_decoding(args)
            self.assertEqual(resolution_result(args, "max_running_requests"), 64)
            self.assertTrue(recorded_auto_kv_sizing(args).active)

    def test_bounded_by_a2a_dispatch_token_budgets(self):
        # DeepEP v2 default capacity=128, D=4 -> 32 reqs/rank: dp=1 stays 48, dp=2 gets 64, dp=4 gets 128
        for dp_size, expected in ((1, 48), (2, 64), (4, 128)):
            with (
                self.subTest(backend="deepep_v2", dp_size=dp_size),
                envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
            ):
                self.assertEqual(
                    self._resolve_eagle(
                        143771,
                        moe_a2a_backend="deepep_v2",
                        tp_size=max(dp_size, 2),
                        attn_dp_size=dp_size,
                    ),
                    expected,
                )

        # DeepEP v1 default capacity=128, D=4, dp=2 -> 64
        with envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            self.assertEqual(
                self._resolve_eagle(
                    143771,
                    moe_a2a_backend="deepep",
                    tp_size=2,
                    attn_dp_size=2,
                ),
                64,
            )

        # FlashInfer one-sided A2A explicit cap=256, D=4, dp=1 -> 64
        with envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(256):
            self.assertEqual(
                self._resolve_eagle(
                    143771,
                    moe_a2a_backend="flashinfer_nvlink_one_sided",
                    chunked_prefill_size=8192,
                ),
                64,
            )

        # PPLX default capacity=128, TP=DP=2, EAGLE3 D=4 -> 32 reqs/rank -> 64 total
        cg_64 = CudaGraphConfig(decode=PhaseConfig(backend=Backend.FULL, max_bs=64))
        for pplx_cap, expected in ((128, 64), (256, 128)):
            with (
                self.subTest(backend="pplx", pplx_cap=pplx_cap),
                envs.SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(pplx_cap),
            ):
                self.assertEqual(
                    self._resolve_eagle(
                        81559,
                        speculative_algorithm="EAGLE3",
                        moe_a2a_backend="pplx",
                        tp_size=2,
                        attn_dp_size=2,
                        chunked_prefill_size=256,
                        cuda_graph_config=cg_64,
                    ),
                    expected,
                )

        # MegaMoE CUDA aligns per-rank cap down to attn_tp_size (300 // 4 = 75 -> 72 for tp=8, dp=1)
        with (
            override_platform(is_hip=False),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(300),
        ):
            self.assertEqual(
                self._resolve_eagle(
                    143771,
                    moe_a2a_backend="megamoe",
                    tp_size=8,
                    attn_dp_size=1,
                ),
                72,
            )

    def test_bounded_by_draft_a2a_dispatch_token_budget(self):
        # TP=DP=2, 256-token DeepEP target + 128-token FlashInfer draft -> 32 reqs/rank -> 64 total
        with (
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(256),
            envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
        ):
            self.assertEqual(
                self._resolve_eagle(
                    143771,
                    moe_a2a_backend="deepep",
                    speculative_moe_a2a_backend="flashinfer_nvlink_one_sided",
                    tp_size=2,
                    attn_dp_size=2,
                    chunked_prefill_size=128,
                ),
                64,
            )
            # explicit draft backend "none" falls back to target budget alone
            self.assertEqual(
                self._resolve_eagle(
                    143771,
                    moe_a2a_backend="deepep",
                    speculative_moe_a2a_backend="none",
                    tp_size=2,
                    attn_dp_size=2,
                ),
                128,
            )

        # draft-only A2A backend with target="none" still bounds default cap
        with envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            self.assertEqual(
                self._resolve_eagle(
                    143771,
                    moe_a2a_backend="none",
                    speculative_moe_a2a_backend="deepep",
                    tp_size=2,
                    attn_dp_size=2,
                ),
                64,
            )

    def test_ernie_megamoe_unsharded_draft_extend_budget(self):
        cg_64 = CudaGraphConfig(
            decode=PhaseConfig(
                backend=Backend.FULL,
                bs=[2, 4, 8, 16, 32, 64],
                max_bs=64,
            )
        )
        # TP4/DP2 with 256-token MegaMoE budget + MTP width 4: unsharded draft-extend gathers
        # both DP groups (32 * 4 * 2 = 256), so default resolves to 64 and passes validation
        for extra_overrides, disable_draft_extend, expected in (
            ({}, False, 64),
            ({"speculative_moe_a2a_backend": "none"}, False, 128),
            ({}, True, 128),
        ):
            with (
                self.subTest(
                    extra_overrides=extra_overrides,
                    disable_draft_extend=disable_draft_extend,
                ),
                override_platform(is_cuda=True, is_hip=False, is_sm90=True),
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256),
                envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.override(
                    disable_draft_extend
                ),
                patch(
                    "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                    return_value=143771,
                ),
            ):
                args = _eagle_args(
                    model_arch=ERNIE5_5_MOE_ARCH,
                    moe_a2a_backend="megamoe",
                    tp_size=4,
                    attn_dp_size=2,
                    chunked_prefill_size=256,
                    cuda_graph_config=cg_64,
                    **extra_overrides,
                )
                handle_speculative_decoding(args)
                self.assertEqual(
                    resolution_result(args, "max_running_requests"), expected
                )
                validate_mega_moe_token_budget(args, ERNIE5_5_MOE_ARCH)

    def test_other_speculative_algorithms_follow_same_budget(self):
        with patch(
            "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
            return_value=143771,
        ):
            # DFLASH block=16 stays at 48; block=8 gets 64
            for block_size, expected in ((16, 48), (8, 64)):
                args = ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    speculative_algorithm="DFLASH",
                    speculative_draft_model_path="draft",
                    speculative_num_draft_tokens=block_size,
                    speculative_draft_attention_backend="flashinfer",
                )
                _handle_dflash(args)
                self.assertEqual(
                    resolution_result(args, "max_running_requests"), expected
                )

            # FROZEN_KV_MTP: unset draft tokens stays 48; D=6 gets 80
            for draft_tokens, expected in ((None, 48), (6, 80)):
                args = ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    speculative_algorithm="FROZEN_KV_MTP",
                    speculative_num_draft_tokens=draft_tokens,
                )
                _handle_frozen_kv_mtp(args)
                self.assertEqual(
                    resolution_result(args, "max_running_requests"), expected
                )

            # NGRAM: default 12 stays 48; explicit 4 with breadth=2 gets 128
            for draft_tokens, breadth, expected in ((None, 4, 48), (4, 2, 128)):
                args = ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    page_size=1,
                    speculative_algorithm="NGRAM",
                    speculative_num_draft_tokens=draft_tokens,
                    speculative_ngram_max_bfs_breadth=breadth,
                )
                _handle_ngram(args)
                self.assertEqual(
                    resolution_result(args, "max_running_requests"), expected
                )

            # DSPARK: block_size=3 -> verify width 4 -> 128; block_size=5 -> width 6 -> 80
            for block_size, expected in ((3, 128), (5, 80)):
                args = ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    page_size=1,
                    speculative_algorithm="DSPARK",
                    speculative_draft_model_path="draft",
                    speculative_dspark_block_size=block_size,
                )
                args._model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
                )
                with patch(
                    "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                    side_effect=RuntimeError("offline"),
                ):
                    _handle_dspark(args)
                self.assertEqual(
                    resolution_result(args, "max_running_requests"), expected
                )


if __name__ == "__main__":
    unittest.main()
