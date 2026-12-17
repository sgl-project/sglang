"""Unit tests for the intel_xpu attention-backend default on Intel XPU."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import PretrainedConfig

from sglang.srt.arg_groups import attention_hook
from sglang.srt.arg_groups import model_override_base as base_module
from sglang.srt.arg_groups.model_overrides import gemma4 as gemma4_module
from sglang.srt.arg_groups.overrides import _attention_backend_default
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.utils import device as device_module
from sglang.test.test_utils import CustomTestCase


class TestDefaultAttentionBackendOnXpu(CustomTestCase):
    """Each case pins one kernel limit that keeps the XPU MHA default on triton."""

    # Unnamed facts fall through to the real device, so every case pins the
    # whole chain ahead of the is_xpu branch.
    XPU = dict(
        is_sail=False,
        is_hopper_with_cuda_12_3=False,
        is_sm100=False,
        is_hip=False,
        is_mlu=False,
        is_xpu=True,
        has_flashinfer=False,
        xpu_arch="xe2",
    )

    @staticmethod
    def _model_config(
        head_dim=128,
        v_head_dim=None,
        *,
        q_heads=32,
        per_layer_q_heads=None,
        kv_heads=8,
        swa_q_heads=None,
        swa_kv_heads=None,
        sinks=False,
        alibi=None,
        dtype=torch.bfloat16,
        hf_quant_config=None,
        compression_config=None,
        text_config=None,
        attn_temperature_len=None,
        attn_logit_softcapping=None,
        architecture="LlamaForCausalLM",
        is_multimodal=False,
        model_path="sglang-test/not-a-real-repo",
    ):
        v_head_dim = head_dim if v_head_dim is None else v_head_dim
        # resolve_checkpoint_quant_spec reads the HF config itself, and only sees
        # a key that is actually absent as absent, so unset keys stay off.
        hf_config_fields = {"architectures": [architecture]}
        for key, value in (
            ("quantization_config", hf_quant_config),
            ("compression_config", compression_config),
            ("text_config", text_config),
            ("attn_temperature_len", attn_temperature_len),
            ("attn_logit_softcapping", attn_logit_softcapping),
            ("swa_num_attention_heads", swa_q_heads),
        ):
            if value is not None:
                hf_config_fields[key] = value
        hf_config = PretrainedConfig(**hf_config_fields)
        total_q_heads = max(per_layer_q_heads) if per_layer_q_heads else q_heads
        model_config = SimpleNamespace(
            hf_config=hf_config,
            # Non-multimodal checkpoints share one config object, as ModelConfig
            # does; the SWA Q-head count is read off this one.
            hf_text_config=hf_config,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            swa_head_dim=head_dim,
            swa_v_head_dim=v_head_dim,
            has_asymmetric_kv=head_dim != v_head_dim,
            has_attention_sinks=sinks,
            is_multimodal=is_multimodal,
            dtype=dtype,
            hf_quant_config={} if hf_quant_config is None else hf_quant_config,
            # The standalone-hf_quant_config.json probe reads these; the default
            # is a repo id that is neither a local path nor in the HF cache.
            model_path=model_path,
            revision=None,
            # Sharding math as ModelConfig does it, so a guard reading the wrong
            # parallel width lands on a different head count.
            get_num_attention_heads=lambda tp: max(1, q_heads // tp),
            get_max_num_attention_heads=lambda: total_q_heads,
            get_num_kv_heads=lambda tp: max(1, kv_heads // tp),
            # get_swa_num_kv_heads falls back to the full count when the
            # checkpoint declares no swa_num_key_value_heads.
            get_swa_num_kv_heads=lambda tp: max(
                1, (kv_heads if swa_kv_heads is None else swa_kv_heads) // tp
            ),
        )
        if alibi is not None:
            model_config.use_alibi = alibi
        return model_config

    @staticmethod
    def _graph_config(decode=Backend.DISABLED, prefill=Backend.DISABLED):
        return CudaGraphConfig(
            decode=PhaseConfig(backend=decode), prefill=PhaseConfig(backend=prefill)
        )

    def _default(
        self,
        *,
        use_mla=False,
        spec_algorithm=None,
        kv_cache_dtype="auto",
        page_size=None,
        uses_mamba_radix_cache=False,
        mamba_radix_cache_strategy="auto",
        tp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        cuda_graph_config=None,
        enable_unified_memory=False,
        enable_page_major_kv_layout=False,
        chunked_prefill_size=8192,
        disaggregation_mode="null",
        model_config=None,
        **facts,
    ):
        server_args = SimpleNamespace(
            speculative_algorithm=spec_algorithm,
            speculative_eagle_topk=None,
            kv_cache_dtype=kv_cache_dtype,
            tp_size=tp_size,
            attn_dp_size=attn_dp_size,
            attn_cp_size=attn_cp_size,
            page_size=page_size,
            uses_mamba_radix_cache=uses_mamba_radix_cache,
            mamba_radix_cache_strategy=mamba_radix_cache_strategy,
            enable_unified_memory=enable_unified_memory,
            enable_page_major_kv_layout=enable_page_major_kv_layout,
            chunked_prefill_size=chunked_prefill_size,
            disaggregation_mode=disaggregation_mode,
            # XPU keeps both phases off unless asked; handle_xpu_backends has
            # resolved them by the time this pass runs.
            cuda_graph_config=(
                self._graph_config() if cuda_graph_config is None else cuda_graph_config
            ),
        )
        with override_platform(**{**self.XPU, **facts}):
            return base_module.get_default_attn_backend(
                server_args,
                use_mla_backend=use_mla,
                model_config=model_config or self._model_config(),
            )

    def test_xpu_mha_selects_intel_xpu(self):
        self.assertEqual(self._default(), "intel_xpu")

    def test_xpu_mla_keeps_triton(self):
        # sgl_kernel's mla_decode has no page_size 1 path.
        self.assertEqual(self._default(use_mla=True), "triton")

    def test_xpu_spec_decode_keeps_triton(self):
        # intel_xpu moves page_size to 128, which eagle topk > 1 rejects, and
        # topk is only resolved after this pass.
        self.assertEqual(self._default(spec_algorithm="EAGLE"), "triton")

    def test_quantized_kv_cache_keeps_triton(self):
        # forward_extend hardcodes k_descale/v_descale to None, so the kernel
        # raises "fp8 KV cache prefill requires k_descale and v_descale".
        for dtype in ("fp8_e4m3", "fp8_e5m2", "mxfp8", "nvfp4", "int8"):
            with self.subTest(dtype):
                self.assertEqual(self._default(kv_cache_dtype=dtype), "triton")

    def test_checkpoint_fp8_kv_cache_under_auto_keeps_triton(self):
        # --kv-cache-dtype auto still resolves to an fp8 pool when the
        # checkpoint asks for one, which configure_kv_cache_dtype reads off
        # kv_cache_quant_algo (or a compressed-tensors kv_cache_scheme).
        quant_configs = {
            "modelopt flat": {"quant_method": "modelopt", "kv_cache_quant_algo": "FP8"},
            "modelopt lowercase": {"kv_cache_quant_algo": "fp8"},
            "modelopt nested": {"quantization": {"kv_cache_quant_algo": "FP8"}},
            "compressed-tensors scheme": {
                "kv_cache_scheme": {
                    "type": "float",
                    "num_bits": 8,
                    "strategy": "tensor",
                }
            },
        }
        for name, hf_quant_config in quant_configs.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(hf_quant_config=hf_quant_config)
                    ),
                    "triton",
                )

    def test_standalone_hf_quant_config_fp8_kv_keeps_triton(self):
        # ModelConfig reads hf_quant_config.json and keeps only the quant
        # method, so a checkpoint declaring FP8 KV nowhere else leaves
        # hf_quant_config empty while get_quant_config still resolves an fp8
        # pool from that file at load time.
        cases = {
            "nested quantization block": {
                "producer": {"name": "modelopt"},
                "quantization": {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8"},
            },
            "flat": {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8"},
        }
        for name, payload in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as model_dir:
                with open(os.path.join(model_dir, "hf_quant_config.json"), "w") as f:
                    json.dump(payload, f)
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(model_path=model_dir)
                    ),
                    "triton",
                )
        # The same directory without the file stays eligible, so the probe is
        # reading the file rather than rejecting every local path.
        with tempfile.TemporaryDirectory() as model_dir:
            self.assertEqual(
                self._default(model_config=self._model_config(model_path=model_dir)),
                "intel_xpu",
            )
        # Weight-only FP8 in that file leaves the KV pool alone.
        with tempfile.TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, "hf_quant_config.json"), "w") as f:
                json.dump({"quantization": {"quant_algo": "FP8"}}, f)
            self.assertEqual(
                self._default(model_config=self._model_config(model_path=model_dir)),
                "intel_xpu",
            )

    def test_unquantized_kv_cache_under_auto_stays_eligible(self):
        # Weight-only quantization leaves the KV pool in the compute dtype.
        for name, hf_quant_config in {
            "no quant config": {},
            "weight-only fp8": {"quant_method": "fp8"},
            "kv_cache_quant_algo auto": {"kv_cache_quant_algo": "auto"},
        }.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(hf_quant_config=hf_quant_config)
                    ),
                    "intel_xpu",
                )

    def test_bf16_kv_cache_matching_model_dtype_stays_eligible(self):
        # An explicit bf16 pool on a bf16 model is the compute dtype, so the
        # decode cast is a no-op and layer.k_scale stays None.
        self.assertEqual(
            self._default(
                kv_cache_dtype="bf16",
                model_config=self._model_config(dtype=torch.bfloat16),
            ),
            "intel_xpu",
        )
        self.assertEqual(
            self._default(
                kv_cache_dtype="bfloat16",
                model_config=self._model_config(dtype=torch.bfloat16),
            ),
            "intel_xpu",
        )
        # A bf16 pool under a fp16 model is a real dtype conversion.
        self.assertEqual(
            self._default(
                kv_cache_dtype="bf16",
                model_config=self._model_config(dtype=torch.float16),
            ),
            "triton",
        )

    def test_mha_limits_match_the_kernel_sources(self):
        limits = base_module._IntelXpuMhaLimits
        self.assertEqual(
            base_module._INTEL_XPU_MHA_LIMITS,
            {
                "xe2": limits(
                    paged_head_sizes=frozenset({64, 80, 96, 128, 192, 256, 512}),
                    nopage_head_sizes=frozenset({64, 72, 80, 96, 128, 192, 256, 512}),
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    soft_cap_head_sizes=frozenset({128, 256}),
                    alibi_head_sizes=frozenset({128}),
                    paged_bidirectional_blocks=True,
                ),
                "xe3p": limits(
                    paged_head_sizes=frozenset({64, 128, 256}),
                    nopage_head_sizes=frozenset({64, 72, 96, 128}),
                    dtypes=frozenset({torch.bfloat16}),
                    soft_cap_head_sizes=frozenset(),
                    alibi_head_sizes=frozenset(),
                    paged_bidirectional_blocks=False,
                ),
            },
        )

    def test_head_dims_follow_the_xpu_arch(self):
        served = {
            ("xe2", None): {64, 80, 96, 128, 192, 256, 512},
            ("xe2", 1): {64, 80, 96, 128, 192, 256, 512},
            ("xe3p", None): {64, 128, 256},
            ("xe3p", 64): {64, 128, 256},
            ("xe3p", 1): {64, 128},
        }
        for (arch, page_size), heads in served.items():
            for head_dim in (32, 64, 72, 80, 96, 112, 128, 160, 192, 256, 512):
                expected = "intel_xpu" if head_dim in heads else "triton"
                with self.subTest(arch=arch, page_size=page_size, head_dim=head_dim):
                    self.assertEqual(
                        self._default(
                            xpu_arch=arch,
                            page_size=page_size,
                            model_config=self._model_config(head_dim),
                        ),
                        expected,
                    )

    def test_unknown_xpu_arch_keeps_triton(self):
        self.assertEqual(self._default(xpu_arch=None), "triton")

    def test_compute_dtype_follows_the_xpu_arch(self):
        for arch, dtype, expected in (
            ("xe2", torch.bfloat16, "intel_xpu"),
            ("xe2", torch.float16, "intel_xpu"),
            ("xe2", torch.float32, "triton"),
            ("xe3p", torch.bfloat16, "intel_xpu"),
            ("xe3p", torch.float16, "triton"),
            ("xe3p", torch.float32, "triton"),
        ):
            with self.subTest(arch=arch, dtype=dtype):
                self.assertEqual(
                    self._default(
                        xpu_arch=arch, model_config=self._model_config(dtype=dtype)
                    ),
                    expected,
                )

    def test_xe3p_keeps_triton_for_features_only_xe2_compiles(self):
        cases = {
            "logit soft cap": dict(
                architecture="Gemma2ForCausalLM", attn_logit_softcapping=50.0
            ),
            "alibi": dict(alibi=True),
            "bidirectional image blocks": dict(
                architecture="Gemma3ForConditionalGeneration", is_multimodal=True
            ),
        }
        for name, fields in cases.items():
            for arch, expected in (("xe2", "intel_xpu"), ("xe3p", "triton")):
                with self.subTest(name, arch=arch):
                    self.assertEqual(
                        self._default(
                            xpu_arch=arch,
                            page_size=128,
                            model_config=self._model_config(128, **fields),
                        ),
                        expected,
                    )

    def test_missing_architectures_stay_eligible(self):
        for architectures in (None, []):
            for page_size in (None, 1):
                with self.subTest(architectures=architectures, page_size=page_size):
                    model_config = self._model_config(is_multimodal=True)
                    model_config.hf_config.architectures = architectures
                    self.assertEqual(
                        self._default(page_size=page_size, model_config=model_config),
                        "intel_xpu",
                    )

    def test_docs_list_the_mha_page_sizes(self):
        doc = Path(__file__).resolve().parents[3] / (
            "docs/docs/hardware-platforms/xpu.mdx"
        )
        listed = re.search(
            r"intel_xpu attention backend supports \[([\d, ]+)\]", doc.read_text()
        )
        self.assertIsNotNone(listed)
        self.assertEqual(
            tuple(int(size) for size in listed.group(1).split(",")),
            base_module._INTEL_XPU_MHA_PAGE_SIZES,
        )

    def test_head_dim_outside_the_kernel_set_keeps_triton(self):
        for head_dim in sorted(
            base_module._INTEL_XPU_MHA_LIMITS["xe2"].paged_head_sizes
        ):
            with self.subTest(f"served {head_dim}"):
                self.assertEqual(
                    self._default(model_config=self._model_config(head_dim)),
                    "intel_xpu",
                )
        # The paged-prefill dispatch raises "Unsupported head size" for these.
        for head_dim in (32, 112, 160):
            with self.subTest(f"unserved {head_dim}"):
                self.assertEqual(
                    self._default(model_config=self._model_config(head_dim)), "triton"
                )

    def test_wide_gqa_keeps_triton(self):
        # The decode dispatch accepts q_group_size 1..16.
        limit = base_module._INTEL_XPU_MAX_Q_GROUP_SIZE
        self.assertEqual(
            self._default(model_config=self._model_config(q_heads=limit, kv_heads=1)),
            "intel_xpu",
        )
        self.assertEqual(
            self._default(
                model_config=self._model_config(q_heads=limit * 2, kv_heads=1)
            ),
            "triton",
        )

    def test_asymmetric_kv_keeps_triton(self):
        # SplitDecodeKernelRunner::initialize sizes V/O from params.d, not
        # params.dv, so (192, 128) writes out of bounds instead of raising.
        self.assertEqual(
            self._default(model_config=self._model_config(192, 128)), "triton"
        )

    def test_attention_sinks_outside_head_dim_64_keep_triton(self):
        # The generated decode kernels assert head_size == 64 for sinks.
        self.assertEqual(
            self._default(model_config=self._model_config(64, sinks=True)), "intel_xpu"
        )
        for head_dim in (128, 256):
            with self.subTest(head_dim):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(head_dim, sinks=True)
                    ),
                    "triton",
                )

    def test_hybrid_mamba_no_buffer_keeps_triton(self):
        # no_buffer resolves before this pass and makes
        # _intel_xpu_page_constraint force page_size 1, which the XPU graph
        # path rejects; extra_buffer pages normally and stays eligible.
        self.assertEqual(
            self._default(
                uses_mamba_radix_cache=True, mamba_radix_cache_strategy="no_buffer"
            ),
            "triton",
        )
        self.assertEqual(
            self._default(
                uses_mamba_radix_cache=True, mamba_radix_cache_strategy="extra_buffer"
            ),
            "intel_xpu",
        )
        # An explicit page size is never rewritten to 1, so it stays eligible.
        self.assertEqual(
            self._default(
                page_size=128,
                uses_mamba_radix_cache=True,
                mamba_radix_cache_strategy="no_buffer",
            ),
            "intel_xpu",
        )

    def test_compressed_tensors_fp8_kv_under_auto_keeps_triton(self):
        # resolve_checkpoint_quant_spec also reads compression_config and a
        # multimodal text_config, so FP8 KV declared in either still reaches
        # configure_kv_cache_dtype and prefill raises "fp8 KV cache requires
        # k_descale and v_descale".
        kv_cache_scheme = {
            "type": "float",
            "num_bits": 8,
            "strategy": "tensor",
            "symmetric": True,
            "dynamic": False,
        }
        refused = {
            "compression_config": dict(
                compression_config={
                    "quant_method": "compressed-tensors",
                    "format": "naive-quantized",
                    "kv_cache_scheme": kv_cache_scheme,
                }
            ),
            "text_config.quantization_config": dict(
                text_config={
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "kv_cache_scheme": kv_cache_scheme,
                    }
                }
            ),
        }
        for name, fields in refused.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(**fields)), "triton"
                )
        # Weight-only compressed-tensors declares no kv_cache_scheme, so
        # configure_kv_cache_dtype leaves the pool in the compute dtype.
        self.assertEqual(
            self._default(
                model_config=self._model_config(
                    compression_config={
                        "quant_method": "compressed-tensors",
                        "format": "naive-quantized",
                        "config_groups": {
                            "group_0": {
                                "weights": {"type": "int", "num_bits": 8},
                                "targets": ["Linear"],
                            }
                        },
                    }
                )
            ),
            "intel_xpu",
        )

    def test_explicit_page_size_1_with_graph_capture_keeps_triton(self):
        # _check_page_size_1_graph_compat raises at startup unless every phase
        # has graphs off: the MHA page_size 1 path compacts the page table and
        # reads seqlens.max().item(), neither of which a graph records.
        capturing = {
            "decode full": self._graph_config(decode=Backend.FULL),
            "decode breakable": self._graph_config(decode=Backend.BREAKABLE),
            "prefill full": self._graph_config(prefill=Backend.FULL),
        }
        for name, graph_config in capturing.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(page_size=1, cuda_graph_config=graph_config), "triton"
                )
        # Both phases off is the XPU default, where page_size 1 does start.
        self.assertEqual(self._default(page_size=1), "intel_xpu")
        # Only page_size 1 takes that path, so a paged size stays eligible with
        # capture on.
        for page_size in (None, 128):
            with self.subTest(f"page_size {page_size} with decode full"):
                self.assertEqual(
                    self._default(
                        page_size=page_size,
                        cuda_graph_config=self._graph_config(decode=Backend.FULL),
                    ),
                    "intel_xpu",
                )

    def test_max_per_layer_gqa_group_keeps_triton(self):
        # num_attention_heads_per_layer can hold a layer wider than the scalar
        # num_attention_heads (Laguna: [16, 32] over 1 KV head), and the decode
        # dispatch is built for 16.
        limit = base_module._INTEL_XPU_MAX_Q_GROUP_SIZE
        self.assertEqual(
            self._default(
                model_config=self._model_config(
                    per_layer_q_heads=[limit, limit], kv_heads=1
                )
            ),
            "intel_xpu",
        )
        self.assertEqual(
            self._default(
                model_config=self._model_config(
                    per_layer_q_heads=[limit, limit * 2], kv_heads=1
                )
            ),
            "triton",
        )

    def test_gqa_group_uses_attention_tp_size(self):
        # Attention shards over tp_size // attn_dp_size // attn_cp_size, so tp 2
        # with attn_dp 2 leaves attention un-sharded at 32 q heads over 1 KV head.
        wide = dict(q_heads=32, kv_heads=1)
        for name, parallel in {
            "attention DP": dict(tp_size=2, attn_dp_size=2),
            "attention CP": dict(tp_size=2, attn_cp_size=2),
        }.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(**wide), **parallel),
                    "triton",
                )
        # Plain TP really does shard the heads, so the same model fits.
        self.assertEqual(
            self._default(model_config=self._model_config(**wide), tp_size=2),
            "intel_xpu",
        )

    def test_grok_xai_temperature_scaling_keeps_triton(self):
        # grok.py copies attn_temperature_len into
        # RadixAttention.xai_temperature_len, which the triton kernels apply to
        # the query; the XPU kernels take no such parameter and would drop the
        # scaling silently instead of failing.
        self.assertEqual(
            self._default(model_config=self._model_config(attn_temperature_len=1024)),
            "triton",
        )
        # The disabled sentinel and an absent key both mean no scaling.
        self.assertEqual(
            self._default(model_config=self._model_config(attn_temperature_len=-1)),
            "intel_xpu",
        )
        self.assertEqual(self._default(), "intel_xpu")

    def test_attention_sinks_with_page_size_1_keep_triton(self):
        # page_size 1 routes through mha_fwd_nopage, which takes no sink pointer:
        # "No-page attention does not support sink logits".
        self.assertEqual(
            self._default(page_size=1, model_config=self._model_config(64, sinks=True)),
            "triton",
        )
        # The paged sizes keep the sink-capable paged kernel, and an unset page
        # size resolves to 128 later rather than to 1.
        for page_size in (None, 64, 128):
            with self.subTest(f"page_size {page_size}"):
                self.assertEqual(
                    self._default(
                        page_size=page_size,
                        model_config=self._model_config(64, sinks=True),
                    ),
                    "intel_xpu",
                )
        # Without sinks, page_size 1 with graphs off stays eligible.
        self.assertEqual(self._default(page_size=1), "intel_xpu")

    def test_alibi_outside_head_dim_128_keeps_triton(self):
        for head_dim in sorted(
            base_module._INTEL_XPU_MHA_LIMITS["xe2"].paged_head_sizes
        ):
            expected = "intel_xpu" if head_dim == 128 else "triton"
            with self.subTest(f"head_dim {head_dim}"):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(head_dim, alibi=True)
                    ),
                    expected,
                )

    def test_alibi_with_page_size_1_keeps_triton(self):
        self.assertEqual(
            self._default(page_size=1, model_config=self._model_config(alibi=True)),
            "triton",
        )
        for page_size in (None, 64, 128):
            with self.subTest(f"page_size {page_size}"):
                self.assertEqual(
                    self._default(
                        page_size=page_size,
                        model_config=self._model_config(alibi=True),
                    ),
                    "intel_xpu",
                )

    def test_models_without_alibi_keep_their_eligibility(self):
        for alibi in (None, False):
            for head_dim, page_size in ((64, 1), (256, None)):
                with self.subTest(alibi=alibi, head_dim=head_dim, page_size=page_size):
                    self.assertEqual(
                        self._default(
                            page_size=page_size,
                            model_config=self._model_config(head_dim, alibi=alibi),
                        ),
                        "intel_xpu",
                    )

    def test_page_major_kv_layout_keeps_triton(self):
        # handle_page_major_kv_layout allows only triton/fa3/fa4/flashinfer/
        # trtllm_mha for MHA and asserts on anything else, and it derives
        # enable_page_major_kv_layout from enable_unified_memory in a hook that
        # runs after this pass, so both flags have to be read here.
        for name, flags in {
            "unified memory implies page-major": dict(enable_unified_memory=True),
            "page-major asked for directly": dict(enable_page_major_kv_layout=True),
            "both": dict(enable_unified_memory=True, enable_page_major_kv_layout=True),
        }.items():
            with self.subTest(name):
                self.assertEqual(self._default(**flags), "triton")
        # Neither flag leaves an otherwise eligible model on intel_xpu.
        self.assertEqual(self._default(), "intel_xpu")

    def test_swa_gqa_group_counts_toward_the_limit(self):
        # A hybrid-SWA checkpoint's sliding layers can carry their own head
        # counts and reach the same decode dispatch as the full-attention ones.
        limit = base_module._INTEL_XPU_MAX_Q_GROUP_SIZE
        cases = {
            "full 16, swa 16": (dict(q_heads=limit, kv_heads=1), "intel_xpu"),
            "full 32, swa 32": (dict(q_heads=limit * 2, kv_heads=1), "triton"),
            # Sliding layers keep fewer KV heads than the full layers.
            "full 8, swa 32": (
                dict(q_heads=limit * 2, kv_heads=4, swa_kv_heads=1),
                "triton",
            ),
            # Sliding layers keep more KV heads, so the full ratio decides.
            "full 32, swa 8": (
                dict(q_heads=limit * 2, kv_heads=1, swa_kv_heads=4),
                "triton",
            ),
            # Sliding layers carry their own wider Q-head count.
            "full 16, swa 32 via swa_num_attention_heads": (
                dict(q_heads=limit, kv_heads=1, swa_q_heads=limit * 2),
                "triton",
            ),
            "full 16, swa 16 via swa_num_attention_heads": (
                dict(q_heads=limit, kv_heads=1, swa_q_heads=limit),
                "intel_xpu",
            ),
        }
        for name, (fields, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(**fields)), expected
                )

    def test_unreadable_head_metadata_keeps_triton(self):
        # A config that reports a non-integer head count cannot be judged, so
        # the default must refuse rather than divide by it.
        model_config = self._model_config()
        model_config.get_swa_num_kv_heads = lambda _tp: None
        self.assertEqual(self._default(model_config=model_config), "triton")

    def test_logit_soft_cap_outside_head_dim_128_256_keeps_triton(self):
        # torch.ops.sgl_kernel.fwd raises "logit soft-cap is only compiled for
        # head_dim 128 and 256", on the paged and no-page kernels alike.
        xe2 = base_module._INTEL_XPU_MHA_LIMITS["xe2"]
        for head_dim in sorted(xe2.paged_head_sizes):
            expected = "intel_xpu" if head_dim in xe2.soft_cap_head_sizes else "triton"
            with self.subTest(f"head_dim {head_dim}"):
                self.assertEqual(
                    self._default(
                        model_config=self._model_config(
                            head_dim,
                            architecture="Gemma2ForCausalLM",
                            attn_logit_softcapping=50.0,
                        )
                    ),
                    expected,
                )

    def test_models_without_logit_soft_cap_stay_eligible(self):
        # The soft-cap clause must not cost every small-head model its default,
        # so an absent or zero cap leaves the unused kernel path out of it.
        cases = {
            "absent": dict(),
            "disabled with 0.0": dict(attn_logit_softcapping=0.0),
            "disabled with 0": dict(attn_logit_softcapping=0),
        }
        for name, fields in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    self._default(model_config=self._model_config(64, **fields)),
                    "intel_xpu",
                )
        # grok.py is the exception: it caps at 30.0 when the key is absent, so
        # absence cannot be read as "no cap" for that architecture.
        self.assertEqual(
            self._default(
                model_config=self._model_config(64, architecture="Grok1ForCausalLM")
            ),
            "triton",
        )

    def test_bidirectional_image_blocks_with_page_size_1_keep_triton(self):
        # prepare_attn_masks hands the backend bidirectional_block_ids, and
        # flash_attn_with_kvcache gathers page_size 1 into the no-page varlen
        # kernel, which carries no block mask: "bidirectional_block_ids
        # (bidirectional-block mask) requires page_size > 1".
        for architecture in sorted(base_module._BIDIRECTIONAL_IMAGE_BLOCK_ARCHS):
            with self.subTest(architecture):
                self.assertEqual(
                    self._default(
                        page_size=1,
                        model_config=self._model_config(
                            architecture=architecture, is_multimodal=True
                        ),
                    ),
                    "triton",
                )

    def test_bidirectional_image_blocks_stay_eligible_on_paged_sizes(self):
        # Only page_size 1 loses the mask, so the paged sizes keep the default,
        # and an unset page size resolves to 128 later rather than to 1.
        for page_size in (None, 64, 128):
            with self.subTest(f"page_size {page_size}"):
                self.assertEqual(
                    self._default(
                        page_size=page_size,
                        model_config=self._model_config(
                            architecture="Gemma3ForConditionalGeneration",
                            is_multimodal=True,
                        ),
                    ),
                    "intel_xpu",
                )

    def test_text_only_gemma3_keeps_page_size_1(self):
        # prepare_attn_masks sets the block ids only for an image batch, and
        # Gemma3ForConditionalGeneration is multimodal-disabled unless the server
        # passes --enable-multimodal, so a text-only run never loses the mask.
        self.assertEqual(
            self._default(
                page_size=1,
                model_config=self._model_config(
                    architecture="Gemma3ForConditionalGeneration"
                ),
            ),
            "intel_xpu",
        )

    def test_other_multimodal_models_keep_page_size_1(self):
        # A multimodal checkpoint whose attention never builds the block mask is
        # unaffected; only the archs implementing prepare_attn_masks are.
        self.assertEqual(
            self._default(
                page_size=1,
                model_config=self._model_config(
                    architecture="Qwen2VLForConditionalGeneration", is_multimodal=True
                ),
            ),
            "intel_xpu",
        )

    def test_local_checkpoint_file_path_stays_eligible(self):
        # try_to_load_from_cache validates its first argument as a repo id and
        # raises HFValidationError on a path, so a local single-file checkpoint
        # such as .gguf must not reach it.
        with tempfile.TemporaryDirectory() as model_dir:
            gguf = os.path.join(model_dir, "model.gguf")
            with open(gguf, "wb") as f:
                f.write(b"GGUF")
            self.assertEqual(
                self._default(model_config=self._model_config(model_path=gguf)),
                "intel_xpu",
            )

    def test_gemma4_takes_triton_before_this_pass(self):
        # _gemma4_overrides declares triton for every Gemma 4 arch on XPU, so
        # they never reach the bidirectional-block check.
        for architecture in (
            "Gemma4ForConditionalGeneration",
            "Gemma4ForCausalLM",
            "Gemma4UnifiedForConditionalGeneration",
            "DiffusionGemmaForBlockDiffusion",
        ):
            with self.subTest(architecture), override_platform(**self.XPU):
                self.assertNotIn(
                    architecture, base_module._BIDIRECTIONAL_IMAGE_BLOCK_ARCHS
                )
                self.assertEqual(
                    gemma4_module._gemma4_default_attention_backend(
                        architecture == "DiffusionGemmaForBlockDiffusion"
                    ),
                    "triton",
                )

    def test_deterministic_inference_applies_the_same_guard(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        # This pass fills the backend before _attention_backend_default runs, so
        # an unserved config would otherwise reach the kernel through it.
        cases = {
            "served": (self._model_config(), "auto", False, "intel_xpu"),
            "soft cap at head_dim 64": (
                self._model_config(
                    64, architecture="Gemma2ForCausalLM", attn_logit_softcapping=50.0
                ),
                "auto",
                False,
                "triton",
            ),
            "fp8 kv cache": (self._model_config(), "fp8_e4m3", False, "triton"),
            "mla": (self._model_config(), "auto", True, "triton"),
        }
        for name, (model_config, kv_cache_dtype, use_mla, expected) in cases.items():
            view = ResolvedView(
                SimpleNamespace(
                    enable_deterministic_inference=True,
                    attention_backend=None,
                    prefill_attention_backend=None,
                    decode_attention_backend=None,
                    speculative_algorithm=None,
                    model_path=model_config.model_path,
                    kv_cache_dtype=kv_cache_dtype,
                    tp_size=1,
                    attn_dp_size=1,
                    attn_cp_size=1,
                    page_size=None,
                    uses_mamba_radix_cache=False,
                    mamba_radix_cache_strategy="auto",
                    enable_unified_memory=False,
                    enable_page_major_kv_layout=False,
                    chunked_prefill_size=8192,
                    disaggregation_mode="null",
                    cuda_graph_config=self._graph_config(),
                )
            )
            with (
                self.subTest(name),
                override_platform(**self.XPU),
                patch(
                    "sglang.srt.arg_groups.overrides.model_config_of",
                    return_value=model_config,
                ),
                patch(
                    "sglang.srt.arg_groups.overrides.use_mla_backend",
                    return_value=use_mla,
                ),
            ):
                self.assertEqual(
                    _deterministic_attention_backend(view),
                    {"attention_backend": expected},
                )

    def test_page_sizes_the_kernels_lack_keep_triton(self):
        for page_size, expected in (
            (16, "triton"),
            (32, "triton"),
            (256, "triton"),
            (None, "intel_xpu"),
            (1, "intel_xpu"),
            (64, "intel_xpu"),
            (128, "intel_xpu"),
        ):
            with self.subTest(page_size=page_size):
                self.assertEqual(self._default(page_size=page_size), expected)

    def test_chunked_prefill_not_divisible_by_the_page_keeps_triton(self):
        cases = (
            (dict(chunked_prefill_size=64), "triton"),
            (dict(chunked_prefill_size=192, page_size=128), "triton"),
            (dict(chunked_prefill_size=64, page_size=64), "intel_xpu"),
            (dict(chunked_prefill_size=192, page_size=64), "intel_xpu"),
            (dict(chunked_prefill_size=100, page_size=1), "intel_xpu"),
            (dict(chunked_prefill_size=-1), "intel_xpu"),
            (dict(chunked_prefill_size=64, disaggregation_mode="decode"), "intel_xpu"),
            (dict(tp_size=8, attn_dp_size=8, chunked_prefill_size=512), "triton"),
            (dict(tp_size=8, attn_dp_size=8, chunked_prefill_size=8192), "intel_xpu"),
        )
        for overrides, expected in cases:
            with self.subTest(**overrides):
                self.assertEqual(self._default(**overrides), expected)

    def test_explicit_backend_is_not_overridden(self):
        # The eligibility guard only picks a default; an explicit intel_xpu
        # still reaches the kernel even for a config the guard would skip.
        view = SimpleNamespace(
            attention_backend="intel_xpu",
            prefill_attention_backend=None,
            decode_attention_backend=None,
        )
        self.assertEqual(_attention_backend_default(view), {})

    def test_other_vendors_unchanged(self):
        cases = {
            "amd": (dict(is_xpu=False, is_hip=True), "aiter"),
            "hopper": (dict(is_xpu=False, is_hopper_with_cuda_12_3=True), "fa3"),
            "cuda with flashinfer": (
                dict(is_xpu=False, has_flashinfer=True),
                "flashinfer",
            ),
            "cuda without flashinfer": (dict(is_xpu=False), "triton"),
        }
        for label, (facts, expected) in cases.items():
            with self.subTest(label):
                self.assertEqual(self._default(**facts), expected)

    def test_unsupported_config_is_ignored_off_xpu(self):
        # The guard must not touch another vendor's selection.
        unserved = self._model_config(32)
        self.assertEqual(
            self._default(
                is_xpu=False,
                is_hip=True,
                kv_cache_dtype="fp8_e4m3",
                model_config=unserved,
            ),
            "aiter",
        )


class TestXpuArchProbe(CustomTestCase):
    def _arch(self, **probes):
        kernel = types.ModuleType("sgl_kernel")
        for name, probe in probes.items():
            setattr(kernel, name, probe)
        with (
            patch.object(device_module, "is_xpu", return_value=True),
            patch.dict(sys.modules, {"sgl_kernel": kernel}),
        ):
            return device_module.get_xpu_arch.__wrapped__()

    def test_known_architectures_map_to_their_limits_keys(self):
        for xe2, xe3, expected in (
            (True, False, "xe2"),
            (False, True, "xe3p"),
            (False, False, None),
        ):
            with self.subTest(xe2=xe2, xe3=xe3):
                self.assertEqual(
                    self._arch(is_xe2_arch=lambda: xe2, is_xe3_arch=lambda: xe3),
                    expected,
                )

    def test_unsupported_architecture_returns_none(self):
        def unsupported():
            raise RuntimeError("Unsupported XPU architecture.")

        self.assertIsNone(self._arch(is_xe2_arch=unsupported, is_xe3_arch=unsupported))

    def test_kernel_without_the_probes_returns_none(self):
        self.assertIsNone(self._arch(is_xe2_arch=lambda: True))
        self.assertIsNone(self._arch())

    def test_unrelated_errors_propagate(self):
        def broken():
            raise ValueError("not an architecture failure")

        with self.assertRaises(ValueError):
            self._arch(is_xe2_arch=broken, is_xe3_arch=lambda: False)


class TestXpuDcpGqaGroup(CustomTestCase):
    def _check(self, *, attn_dp_size=1, attn_cp_size=1):
        view = SimpleNamespace(
            tp_size=8,
            dcp_size=2,
            attn_dp_size=attn_dp_size,
            attn_cp_size=attn_cp_size,
            attention_backend="intel_xpu",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            speculative_algorithm=None,
        )
        model_config = SimpleNamespace(
            hf_config=PretrainedConfig(architectures=["LlamaForCausalLM"]),
            head_dim=128,
            v_head_dim=128,
            attention_chunk_size=None,
            is_encoder_decoder=False,
            get_max_num_attention_heads=lambda: 64,
            get_num_kv_heads=lambda tp, dcp=1: max(1, 2 // (tp // dcp)),
        )
        with (
            patch.object(attention_hook, "resolved_view", return_value=view),
            patch.object(attention_hook, "use_mla_backend", return_value=False),
        ):
            attention_hook._check_xpu_dcp(None, model_config)

    def test_gqa_group_shards_over_the_attention_tp_width(self):
        self._check()
        for name, parallel in {
            "attention DP": dict(attn_dp_size=2),
            "attention CP": dict(attn_cp_size=2),
        }.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "GQA group of 32"):
                    self._check(**parallel)


if __name__ == "__main__":
    unittest.main()
