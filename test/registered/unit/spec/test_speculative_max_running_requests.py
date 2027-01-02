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
from sglang.srt.arg_groups.moe_hook import (
    validate_deepep_v2_dispatch_token_budget,
    validate_deepep_v2_speculative_draft,
    validate_flashinfer_a2a_token_budget,
)
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import (
    _handle_dflash,
    _handle_dspark,
    _handle_frozen_kv_mtp,
    _handle_ngram,
    _speculative_graph_buffer_bytes_per_req,
    handle_speculative_decoding,
)
from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _mock_model_config(
    *,
    model_arch="Qwen3_5MoeForConditionalGeneration",
    context_len=262144,
    num_heads=16,
    head_dim=256,
    v_head_dim=None,
    swa_v_head_dim=None,
    sliding_window_size=None,
    vocab_size=248320,
    attention_arch=AttentionArch.MHA,
    kv_lora_rank=None,
):
    resolved_v = head_dim if v_head_dim is None else v_head_dim
    resolved_swa_v = resolved_v if swa_v_head_dim is None else swa_v_head_dim
    text_cfg = SimpleNamespace(
        max_position_embeddings=context_len,
        num_attention_heads=num_heads,
        head_dim=head_dim,
        v_head_dim=resolved_v,
        swa_v_head_dim=resolved_swa_v,
        sliding_window=sliding_window_size,
        vocab_size=vocab_size,
        kv_lora_rank=kv_lora_rank,
    )
    return SimpleNamespace(
        attention_arch=attention_arch,
        context_len=context_len,
        num_attention_heads=num_heads,
        head_dim=head_dim,
        v_head_dim=resolved_v,
        swa_v_head_dim=resolved_swa_v,
        sliding_window_size=sliding_window_size,
        vocab_size=vocab_size,
        kv_lora_rank=kv_lora_rank,
        get_max_num_attention_heads=lambda: num_heads,
        hf_config=SimpleNamespace(
            architectures=[model_arch],
            get_text_config=lambda: text_cfg,
        ),
        hf_text_config=text_cfg,
    )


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
    args._model_config = _mock_model_config(model_arch=model_arch)
    return args


class TestSpeculativeMaxRunningRequests(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch(
                "sglang.srt.arg_groups.speculative_hook.current_platform",
                CudaSRTPlatform(),
            )
        )

    def _resolve_eagle(self, gpu_mem_mb, **overrides):
        args = _eagle_args(**overrides)
        with patch(
            "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
            return_value=gpu_mem_mb,
        ):
            handle_speculative_decoding(args)
        return resolution_result(args, "max_running_requests")

    def test_vram_tiers_and_non_cuda_devices(self):
        # VRAM threshold boundary (unknown / <60 GiB stay 48; >=60 GiB get 128)
        for gpu_mem_mb, expected in (
            (None, 48),
            (46068, 48),
            (60 * 1024 - 1, 48),
            (60 * 1024, 128),
            (81559, 128),
            (143771, 128),
        ):
            with self.subTest(gpu_mem_mb=gpu_mem_mb):
                self.assertEqual(self._resolve_eagle(gpu_mem_mb), expected)

        # non-CUDA devices must return 48 without probing device memory capacity
        for device, platform in (
            ("cpu", CpuSRTPlatform()),
            ("mlu", MluSRTPlatform()),
            ("npu", NPUSRTPlatform()),
            ("xpu", XpuSRTPlatform()),
        ):
            with (
                self.subTest(device=device),
                patch(
                    "sglang.srt.arg_groups.speculative_hook.current_platform",
                    platform,
                ),
                patch(
                    "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                    side_effect=RuntimeError(f"{device} device is not available"),
                ),
            ):
                args = _eagle_args(device=device)
                handle_speculative_decoding(args)
                self.assertEqual(resolution_result(args, "max_running_requests"), 48)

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
        cg_64 = CudaGraphConfig(decode=PhaseConfig(backend=Backend.FULL, max_bs=64))

        # DeepEP v2 target (draft disabled so validate_deepep_v2_speculative_draft passes):
        # capacity=128, D=4 -> 32 reqs/rank: dp=2 gets 64, dp=4 gets 128
        for dp_size, expected in ((2, 64), (4, 128)):
            with (
                self.subTest(backend="deepep_v2", dp_size=dp_size),
                envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
                patch(
                    "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                    return_value=143771,
                ),
            ):
                args = _eagle_args(
                    moe_a2a_backend="deepep_v2",
                    speculative_moe_a2a_backend="none",
                    tp_size=dp_size,
                    ep_size=dp_size,
                    attn_dp_size=dp_size,
                    chunked_prefill_size=128,
                    cuda_graph_config=cg_64,
                )
                handle_speculative_decoding(args)
                self.assertEqual(
                    resolution_result(args, "max_running_requests"), expected
                )
                validate_deepep_v2_speculative_draft(args)
                validate_deepep_v2_dispatch_token_budget(args)

        # FlashInfer one-sided A2A: TP=DP=2, chunk=128, capacity=128, D=4 -> 64 total
        with (
            envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=143771,
            ),
        ):
            args = _eagle_args(
                moe_a2a_backend="flashinfer_nvlink_one_sided",
                tp_size=2,
                ep_size=2,
                attn_dp_size=2,
                chunked_prefill_size=128,
                cuda_graph_config=cg_64,
            )
            handle_speculative_decoding(args)
            self.assertEqual(resolution_result(args, "max_running_requests"), 64)
            validate_flashinfer_a2a_token_budget(args)

        # PPLX default capacity=128, TP=DP=2, EAGLE3 D=4 -> 32 reqs/rank -> 64 total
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
                        ep_size=2,
                        attn_dp_size=2,
                        chunked_prefill_size=128,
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
                    ep_size=8,
                    attn_dp_size=1,
                ),
                72,
            )

    def test_bounded_by_mooncake_nixl_and_draft_a2a_budgets(self):
        cg_64 = CudaGraphConfig(decode=PhaseConfig(backend=Backend.FULL, max_bs=64))

        # Qwen3.5-35B-A3B-FP8 repro: TP=EP=DP=2, EAGLE 3/1/4, DeepEP(256) target +
        # mooncake/nixl(128) draft, or nixl(128) target -> 32 reqs/rank -> 64 total
        cases = (
            (
                "deepep",
                "mooncake",
                envs.SGLANG_MOONCAKE_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
                128,
                64,
            ),
            (
                "deepep",
                "mooncake",
                envs.SGLANG_MOONCAKE_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
                256,
                128,
            ),
            (
                "nixl",
                None,
                envs.SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
                128,
                64,
            ),
            (
                "deepep",
                "nixl",
                envs.SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
                128,
                64,
            ),
            (
                "nixl",
                None,
                envs.SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
                256,
                128,
            ),
            (
                "deepep",
                "flashinfer_nvlink_one_sided",
                envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
                128,
                64,
            ),
            (
                "deepep",
                "none",
                envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
                128,
                128,
            ),
        )
        for target_a2a, draft_a2a, env_var, cap_val, expected in cases:
            with (
                self.subTest(target_a2a=target_a2a, draft_a2a=draft_a2a, cap=cap_val),
                envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(256),
                env_var.override(cap_val),
            ):
                self.assertEqual(
                    self._resolve_eagle(
                        143771,
                        moe_a2a_backend=target_a2a,
                        speculative_moe_a2a_backend=draft_a2a,
                        tp_size=2,
                        ep_size=2,
                        attn_dp_size=2,
                        chunked_prefill_size=128,
                        cuda_graph_config=cg_64,
                    ),
                    expected,
                )

    def test_ernie_unsharded_draft_extend_a2a_budgets(self):
        cg_64 = CudaGraphConfig(
            decode=PhaseConfig(
                backend=Backend.FULL,
                bs=[2, 4, 8, 16, 32, 64],
                max_bs=64,
            )
        )
        # ERNIE-5.5-Flash TP=EP=4, DP=2 with 256-token MegaMoE or PPLX budget + MTP
        # width 4: unsharded draft-extend gathers both DP groups (32 * 4 * 2 = 256),
        # so default resolves to 64 (128 when draft-extend A2A is off)
        for backend, env_var, chunk in (
            (
                "megamoe",
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK,
                256,
            ),
            ("pplx", envs.SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK, 512),
        ):
            for extra_overrides, disable_draft_extend, expected in (
                ({}, False, 64),
                ({"speculative_moe_a2a_backend": "none"}, False, 128),
                ({}, True, 128),
            ):
                with (
                    self.subTest(
                        backend=backend,
                        extra_overrides=extra_overrides,
                        disable_draft_extend=disable_draft_extend,
                    ),
                    override_platform(is_cuda=True, is_hip=False, is_sm90=True),
                    env_var.override(256),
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
                        moe_a2a_backend=backend,
                        tp_size=4,
                        ep_size=4,
                        attn_dp_size=2,
                        chunked_prefill_size=chunk,
                        cuda_graph_config=cg_64,
                        **extra_overrides,
                    )
                    handle_speculative_decoding(args)
                    self.assertEqual(
                        resolution_result(args, "max_running_requests"), expected
                    )
                    if backend == "megamoe":
                        validate_mega_moe_token_budget(args, ERNIE5_5_MOE_ARCH)

        # ERNIE TP=EP=4, DP=2 decode-only + FlashInfer A2A (128-token workspace) with
        # draft A2A=none: validator budgets per-DP-rank decode tokens (32 * 4 = 128),
        # so default must resolve to 64 and pass validate_flashinfer_a2a_token_budget
        with (
            envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=143771,
            ),
        ):
            args = _eagle_args(
                model_arch=ERNIE5_5_MOE_ARCH,
                disaggregation_mode="decode",
                moe_a2a_backend="flashinfer_nvlink_one_sided",
                speculative_moe_a2a_backend="none",
                tp_size=4,
                ep_size=4,
                attn_dp_size=2,
                cuda_graph_config=cg_64,
            )
            handle_speculative_decoding(args)
            self.assertEqual(resolution_result(args, "max_running_requests"), 64)
            validate_flashinfer_a2a_token_budget(args)

    def test_ignored_draft_a2a_backend_does_not_lower_cap(self):
        cg_128 = CudaGraphConfig(decode=PhaseConfig(backend=Backend.FULL, max_bs=128))
        with (
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=192 * 1024,
            ),
        ):
            # DSpark with DP=1 and target A2A=none ignores --speculative-moe-a2a-backend
            dspark_args = ServerArgs(
                model_path="dummy",
                device="cuda",
                page_size=1,
                tp_size=8,
                attn_dp_size=1,
                moe_a2a_backend="none",
                speculative_algorithm="DSPARK",
                speculative_draft_model_path="draft",
                speculative_dspark_block_size=3,
                speculative_moe_a2a_backend="deepep",
                cuda_graph_config=cg_128,
            )
            dspark_args._model_config = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
            )
            with patch(
                "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                side_effect=RuntimeError("offline"),
            ):
                _handle_dspark(dspark_args)
            self.assertEqual(
                resolution_result(dspark_args, "max_running_requests"), 128
            )

            # multi-layer EAGLE inherits target A2A and ignores --speculative-moe-a2a-backend
            self.assertEqual(
                self._resolve_eagle(
                    192 * 1024,
                    moe_a2a_backend="none",
                    speculative_moe_a2a_backend="deepep",
                    enable_multi_layer_eagle=True,
                    cuda_graph_config=cg_128,
                ),
                128,
            )

        # multi-layer EAGLE on ERNIE inherits target MegaMoE even when draft flag says "none"
        cg_64 = CudaGraphConfig(
            decode=PhaseConfig(
                backend=Backend.FULL, bs=[2, 4, 8, 16, 32, 64], max_bs=64
            )
        )
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256),
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=143771,
            ),
        ):
            args = _eagle_args(
                model_arch=ERNIE5_5_MOE_ARCH,
                moe_a2a_backend="megamoe",
                speculative_moe_a2a_backend="none",
                enable_multi_layer_eagle=True,
                tp_size=4,
                ep_size=4,
                attn_dp_size=2,
                chunked_prefill_size=256,
                cuda_graph_config=cg_64,
            )
            handle_speculative_decoding(args)
            self.assertEqual(resolution_result(args, "max_running_requests"), 64)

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

    def _resolve_with_model_dims(
        self,
        gpu_mem_mb,
        *,
        context_len=262144,
        num_heads=16,
        head_dim=256,
        v_head_dim=None,
        swa_v_head_dim=None,
        sliding_window_size=None,
        vocab_size=248320,
        attention_arch=AttentionArch.MHA,
        kv_lora_rank=None,
        draft_model_config=None,
        sm_count=132,
        is_gfx942=False,
        model_arch="Qwen3_5ForConditionalGeneration",
        **overrides,
    ):
        args = _eagle_args(model_arch=model_arch, **overrides)
        args._model_config = _mock_model_config(
            model_arch=model_arch,
            context_len=context_len,
            num_heads=num_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            swa_v_head_dim=swa_v_head_dim,
            sliding_window_size=sliding_window_size,
            vocab_size=vocab_size,
            attention_arch=attention_arch,
            kv_lora_rank=kv_lora_rank,
        )
        effective_draft = (
            args._model_config if draft_model_config is None else draft_model_config
        )
        core_count_patch = (
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_core_count",
                side_effect=sm_count,
            )
            if callable(sm_count)
            else patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_core_count",
                return_value=sm_count,
            )
        )
        with (
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=gpu_mem_mb,
            ),
            core_count_patch,
            patch(
                "sglang.srt.arg_groups.speculative_hook.is_gfx942_supported",
                return_value=is_gfx942,
            ),
            patch(
                "sglang.srt.arg_groups.speculative_hook.build_draft_model_config",
                return_value=effective_draft,
            ),
        ):
            handle_speculative_decoding(args)
        return resolution_result(args, "max_running_requests")

    def test_vram_headroom_preserves_128_for_non_triton_and_normal_triton(self):
        # FlashInfer / FA3 / FlashMLA keep 128 on 80 GB GPUs even with
        # deterministic inference and rejection sampling enabled.
        for backend in ("flashinfer", "fa3", "flashmla"):
            with self.subTest(backend=backend):
                actual = self._resolve_with_model_dims(
                    81559,
                    tp_size=2,
                    attention_backend=backend,
                    enable_deterministic_inference=True,
                    speculative_use_rejection_sampling=True,
                    mem_fraction_static=0.88,
                )
                self.assertEqual(actual, 128)

        # Ordinary 8-split Triton keeps 128 on 80 GB GPUs even with rejection
        # sampling enabled and mem_fraction_static up to 0.90.
        for mem_frac in (0.80, 0.85, 0.88, 0.90):
            for rs in (False, True):
                with self.subTest(backend="triton", mem_frac=mem_frac, rs=rs):
                    actual = self._resolve_with_model_dims(
                        81559,
                        tp_size=2,
                        attention_backend="triton",
                        speculative_use_rejection_sampling=rs,
                        mem_fraction_static=mem_frac,
                    )
                    self.assertEqual(actual, 128)

        # Reclaiming 10.5 GiB of dead buffers leaves ample headroom at 128 on
        # 80 GB H100 with mem_fraction_static=0.80 even under deterministic Triton.
        self.assertEqual(
            self._resolve_with_model_dims(
                81559,
                tp_size=2,
                attention_backend="triton",
                enable_deterministic_inference=True,
                speculative_use_rejection_sampling=True,
                mem_fraction_static=0.80,
            ),
            128,
        )

    def test_vram_headroom_bounds_triton_high_split_configs(self):
        # Tighter deterministic Triton configs on 80 GB H100 scale down smoothly
        # with floor 48.
        cases = (
            # (tp, context_len, mem_frac, expected)
            (2, 262144, 0.86, 112),
            (2, 262144, 0.88, 96),
            (2, 262144, 0.90, 80),
            (1, 262144, 0.86, 80),
            (1, 524288, 0.86, 48),
        )
        for tp_size, ctx_len, mem_frac, expected in cases:
            with self.subTest(tp_size=tp_size, ctx_len=ctx_len, mem_frac=mem_frac):
                actual = self._resolve_with_model_dims(
                    81559,
                    tp_size=tp_size,
                    context_len=ctx_len,
                    attention_backend="triton",
                    enable_deterministic_inference=True,
                    speculative_use_rejection_sampling=True,
                    mem_fraction_static=mem_frac,
                )
                self.assertEqual(actual, expected)

        # Non-deterministic explicit split_tile_size or high num_kv_splits uses
        # the exact same budget math (no deterministic-only special case).
        for extra in (
            {"triton_attention_split_tile_size": 256},
            {"triton_attention_num_kv_splits": 1024},
        ):
            with self.subTest(extra=extra):
                actual = self._resolve_with_model_dims(
                    81559,
                    tp_size=2,
                    attention_backend="triton",
                    speculative_use_rejection_sampling=True,
                    mem_fraction_static=0.86,
                    **extra,
                )
                self.assertEqual(actual, 112)

        # Larger 141 GB H200 has ample non-static headroom and keeps 128.
        self.assertEqual(
            self._resolve_with_model_dims(
                143771,
                tp_size=2,
                attention_backend="triton",
                enable_deterministic_inference=True,
                speculative_use_rejection_sampling=True,
                mem_fraction_static=0.85,
            ),
            128,
        )

        # Draft-only Triton override is still accounted for even when target is FlashInfer.
        self.assertEqual(
            self._resolve_with_model_dims(
                81559,
                tp_size=1,
                attention_backend="flashinfer",
                speculative_draft_attention_backend="triton",
                enable_deterministic_inference=True,
                speculative_use_rejection_sampling=True,
                mem_fraction_static=0.86,
            ),
            88,
        )

        # Attention DP scales the per-rank cap by attn_dp_size.
        self.assertEqual(
            self._resolve_with_model_dims(
                81559,
                tp_size=2,
                attn_dp_size=2,
                attention_backend="triton",
                enable_deterministic_inference=True,
                speculative_use_rejection_sampling=True,
                mem_fraction_static=0.88,
            ),
            128,
        )

        # Disabled decode CUDA graphs or active auto_kv_sizing skip the graph-buffer cap.
        cg_disabled = CudaGraphConfig(decode=PhaseConfig(backend=Backend.DISABLED))
        self.assertEqual(
            self._resolve_with_model_dims(
                81559,
                tp_size=1,
                context_len=524288,
                attention_backend="triton",
                enable_deterministic_inference=True,
                mem_fraction_static=0.86,
                cuda_graph_config=cg_disabled,
            ),
            128,
        )

        auto_kv_args = _eagle_args(
            model_arch="Qwen3NextForCausalLM",
            tp_size=1,
            attention_backend="triton",
            enable_deterministic_inference=True,
            speculative_use_rejection_sampling=True,
            mem_fraction_static=0.86,
            chunked_prefill_size=8192,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=128),
                prefill=PhaseConfig(backend=Backend.BREAKABLE, bs=[8192]),
            ),
        )
        auto_kv_args._model_config = _mock_model_config(
            model_arch="Qwen3NextForCausalLM", context_len=524288
        )
        auto_kv_args._raw_input = {"mem_fraction_static": None}
        with (
            override_platform(is_cuda=True, is_sm100=True),
            patch(
                "sglang.srt.arg_groups.auto_kv_sizing.use_mla_backend",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=81559,
            ),
        ):
            decision = decide_auto_kv_sizing(auto_kv_args)
            self.assertTrue(decision.active)
            record_auto_kv_sizing(auto_kv_args, decision)
            handle_speculative_decoding(auto_kv_args)
            self.assertEqual(
                resolution_result(auto_kv_args, "max_running_requests"), 128
            )

        # Explicit --max-running-requests is always preserved.
        self.assertEqual(
            self._resolve_with_model_dims(
                81559,
                tp_size=1,
                context_len=524288,
                attention_backend="triton",
                enable_deterministic_inference=True,
                mem_fraction_static=0.86,
                max_running_requests=128,
            ),
            128,
        )

    def test_vram_headroom_accounts_for_draft_window_standalone_mla_tbo_and_adaptive(
        self,
    ):
        # F1: --speculative-draft-window-size does not shrink TritonMultiStepDraftBackend's
        # allocated kv_indices row width, so the cap stays identical to the unwindowed run.
        unwindowed = self._resolve_with_model_dims(
            81559,
            tp_size=2,
            attention_backend="triton",
            enable_deterministic_inference=True,
            speculative_use_rejection_sampling=True,
            mem_fraction_static=0.86,
        )
        windowed = self._resolve_with_model_dims(
            81559,
            tp_size=2,
            attention_backend="triton",
            enable_deterministic_inference=True,
            speculative_use_rejection_sampling=True,
            speculative_draft_window_size=4096,
            mem_fraction_static=0.86,
        )
        self.assertEqual(windowed, unwindowed)
        self.assertEqual(windowed, 112)

        # F2: STANDALONE uses draft model geometry (not target width) for decode partials.
        smaller_draft = _mock_model_config(
            model_arch="LlamaForCausalLM",
            context_len=262144,
            num_heads=32,
            head_dim=64,
            v_head_dim=64,
            vocab_size=128256,
        )
        wider_draft = _mock_model_config(
            model_arch="LlamaForCausalLM",
            context_len=262144,
            num_heads=32,
            head_dim=256,
            v_head_dim=256,
            vocab_size=128256,
        )
        with patch(
            "sglang.srt.arg_groups.speculative_hook._resolve_speculative_algorithm_alias",
            return_value="STANDALONE",
        ):
            smaller_cap = self._resolve_with_model_dims(
                81559,
                model_arch="LlamaForCausalLM",
                tp_size=1,
                num_heads=32,
                head_dim=128,
                v_head_dim=128,
                vocab_size=128256,
                speculative_algorithm="STANDALONE",
                speculative_draft_model_path="draft_small",
                draft_model_config=smaller_draft,
                attention_backend="triton",
                enable_deterministic_inference=True,
                mem_fraction_static=0.86,
            )
            wider_cap = self._resolve_with_model_dims(
                81559,
                model_arch="LlamaForCausalLM",
                tp_size=1,
                num_heads=32,
                head_dim=128,
                v_head_dim=128,
                vocab_size=128256,
                speculative_algorithm="STANDALONE",
                speculative_draft_model_path="draft_wide",
                draft_model_config=wider_draft,
                attention_backend="triton",
                enable_deterministic_inference=True,
                mem_fraction_static=0.86,
            )
        self.assertEqual(smaller_cap, 128)
        self.assertEqual(wider_cap, 56)

        # F3: MLA uses _mla_decode_kv_splits_cap (132 SMs -> 256 splits) and kv_lora_rank.
        mla_cap = self._resolve_with_model_dims(
            81559,
            model_arch="DeepseekV3ForCausalLM",
            attention_arch=AttentionArch.MLA,
            context_len=131072,
            num_heads=32,
            head_dim=192,
            v_head_dim=128,
            kv_lora_rank=512,
            vocab_size=129280,
            tp_size=1,
            sm_count=132,
            attention_backend="triton",
            mem_fraction_static=0.88,
        )
        self.assertEqual(mla_cap, 96)

        # gfx942 pins 304 CUs' 512 splits to 256, matching 132-SM sizing.
        mla_gfx942_cap = self._resolve_with_model_dims(
            81559,
            model_arch="DeepseekV3ForCausalLM",
            attention_arch=AttentionArch.MLA,
            context_len=131072,
            num_heads=32,
            head_dim=192,
            v_head_dim=128,
            kv_lora_rank=512,
            vocab_size=129280,
            tp_size=1,
            sm_count=304,
            is_gfx942=True,
            attention_backend="triton",
            mem_fraction_static=0.88,
        )
        self.assertEqual(mla_gfx942_cap, 96)

        # F4: TBO initializes primary + 2 children at full max_bs (3x target buffers).
        tbo_cap = self._resolve_with_model_dims(
            81559,
            tp_size=2,
            attention_backend="triton",
            enable_deterministic_inference=True,
            speculative_use_rejection_sampling=True,
            enable_two_batch_overlap=True,
            mem_fraction_static=0.86,
        )
        self.assertEqual(tbo_cap, 88)

        # F8: Adaptive speculative decoding sums over all validated candidate steps
        # and does not silently swallow invalid configs.
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [1, 3]}}, f)
            f.flush()
            adaptive_cap = self._resolve_with_model_dims(
                81559,
                tp_size=2,
                attention_backend="triton",
                enable_deterministic_inference=True,
                speculative_use_rejection_sampling=True,
                speculative_adaptive=True,
                speculative_adaptive_config=f.name,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
                mem_fraction_static=0.86,
            )
            self.assertLess(adaptive_cap, unwindowed)

        bad_args = _eagle_args(
            tp_size=2,
            attention_backend="triton",
            speculative_adaptive=True,
            speculative_adaptive_config="/nonexistent/adaptive_config.json",
            mem_fraction_static=0.86,
        )
        with (
            patch(
                "sglang.srt.arg_groups.speculative_hook.build_draft_model_config",
                return_value=bad_args._model_config,
            ),
            self.assertRaises(FileNotFoundError),
        ):
            _speculative_graph_buffer_bytes_per_req(bad_args, bad_args, 4, 1)

    def test_vram_headroom_row_width_eagle3_window_bundled_draft_and_gpu_ids(self):
        # F1: Decode-ahead row width at context_len=4096 (row_width=4104) crosses
        # the 128 -> 256 MLA split boundary on 132 SMs.
        mla_4096_cap = self._resolve_with_model_dims(
            81559,
            model_arch="DeepseekV3ForCausalLM",
            attention_arch=AttentionArch.MLA,
            context_len=4096,
            num_heads=64,
            head_dim=192,
            v_head_dim=128,
            kv_lora_rank=512,
            vocab_size=129280,
            tp_size=1,
            sm_count=132,
            attention_backend="triton",
            mem_fraction_static=0.90,
        )
        # 256 splits * 64 heads * 513 * 4 B = 32.06 MiB/req -> 1794 / 32.27 = 55 -> 48
        # (raw ctx=4096 with 128 splits would only charge 16.03 MiB/req -> 104).
        self.assertEqual(mla_4096_cap, 48)

        # F2: LlamaForCausalLMEagle3 gets its runner sliding window from
        # --speculative-draft-window-size even when the checkpoint has none.
        eagle3_draft = _mock_model_config(
            model_arch="LlamaForCausalLMEagle3",
            context_len=262144,
            num_heads=16,
            head_dim=256,
            v_head_dim=256,
            sliding_window_size=None,
            vocab_size=248320,
        )
        eagle3_windowed = self._resolve_with_model_dims(
            81559,
            tp_size=2,
            speculative_algorithm="EAGLE3",
            speculative_draft_window_size=4096,
            draft_model_config=eagle3_draft,
            attention_backend="triton",
            enable_deterministic_inference=True,
            speculative_use_rejection_sampling=True,
            mem_fraction_static=0.86,
        )
        # Adds 2 full-width window rows + 3*4096 clipped rows -> tighter than 112.
        self.assertEqual(eagle3_windowed, 96)

        # F3: Bundled drafts (same checkpoint path) still run configure_draft_model()
        # so Dots3 NEXTN uses its SWA head count (32) rather than target heads (64).
        from sglang.srt.configs.dots3 import Dots3Config

        with tempfile.TemporaryDirectory() as tmp_dir:
            Dots3Config(
                architectures=["Dots3NoteForCausalLM"],
                num_hidden_layers=2,
                layer_types=["full_attention", "sliding_attention"],
                max_position_embeddings=131072,
                num_attention_heads=64,
                num_key_value_heads=64,
                swa_num_attention_heads=32,
                swa_num_key_value_heads=32,
                kv_lora_rank=512,
                swa_kv_lora_rank=512,
                sliding_window_size=512,
                vocab_size=152064,
            ).save_pretrained(tmp_dir)
            dots_args = ServerArgs(
                model_path=tmp_dir,
                device="cuda",
                page_size=1,
                tp_size=2,
                attention_backend="triton",
                speculative_algorithm="NEXTN",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
                mem_fraction_static=0.88,
            )
            with (
                patch(
                    "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                    return_value=81559,
                ),
                patch(
                    "sglang.srt.arg_groups.speculative_hook.get_device_core_count",
                    return_value=132,
                ),
                patch(
                    "sglang.srt.arg_groups.speculative_hook.is_gfx942_supported",
                    return_value=False,
                ),
            ):
                handle_speculative_decoding(dots_args)
            # With 32 SWA heads (16 local at TP2), 256 splits costs ~8.0 MiB/req
            # (total ~16.5 MiB/req -> 128), whereas 64 target heads would cap at 80.
            self.assertEqual(resolution_result(dots_args, "max_running_requests"), 128)

        # F4: Assigned worker GPU IDs (base_gpu_id, gpu_id_step) drive SM probing
        # instead of hardcoded GPU 0.
        probed_gpu_ids: list[int] = []

        def _sm_by_gpu(gpu_id: int = 0) -> int:
            probed_gpu_ids.append(gpu_id)
            return {0: 114, 1: 132, 3: 132}[gpu_id]

        cap_gpu1 = self._resolve_with_model_dims(
            81559,
            model_arch="DeepseekV3ForCausalLM",
            attention_arch=AttentionArch.MLA,
            context_len=131072,
            num_heads=32,
            head_dim=192,
            v_head_dim=128,
            kv_lora_rank=512,
            vocab_size=129280,
            tp_size=1,
            base_gpu_id=1,
            sm_count=_sm_by_gpu,
            attention_backend="triton",
            mem_fraction_static=0.88,
        )
        self.assertEqual(probed_gpu_ids, [1])
        # GPU 1 has 132 SMs -> 256 splits -> 96 (GPU 0's 114 SMs would give 128).
        self.assertEqual(cap_gpu1, 96)

        probed_gpu_ids.clear()
        self._resolve_with_model_dims(
            81559,
            model_arch="DeepseekV3ForCausalLM",
            attention_arch=AttentionArch.MLA,
            context_len=131072,
            num_heads=64,
            head_dim=192,
            v_head_dim=128,
            kv_lora_rank=512,
            vocab_size=129280,
            tp_size=2,
            base_gpu_id=1,
            gpu_id_step=2,
            sm_count=_sm_by_gpu,
            attention_backend="triton",
            mem_fraction_static=0.88,
        )
        self.assertEqual(probed_gpu_ids, [1, 3])


if __name__ == "__main__":
    unittest.main()
