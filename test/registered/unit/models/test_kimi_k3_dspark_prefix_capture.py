"""Kimi-K3 DSPARK capture stream choice and gfx950 row-sharded prefix capture."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_config
from sglang.srt.kernel_plugins.nvidia import binding as nvidia_binding
from sglang.srt.kernel_plugins.nvidia.kimi_k31_verify_binding import (
    K31VerifyHostBinding,
)
from sglang.srt.kernel_plugins.nvidia.kimi_k31_verify_dsa_binding import (
    K31SparseVerifyHostBinding,
)
from sglang.srt.layers.layer_boundary.residual import attn_bank, attn_bank_hip
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    configure_aux_hidden_state_capture,
)
from sglang.srt.models import kimi_k3
from sglang.srt.models.kimi_k3_amd import kimi_k3_hip
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

WORLD = 8
# 9 tokens over 8 ranks: the row-sharded tail leaves 2 rows on ranks 0-3,
# 1 on rank 4 and none on ranks 5-7.
TOTAL = 9
HIDDEN = 4


# Like RCCL, every rank's all-gather must send the same padded row count.
class _EqualSizeGroup:
    world_size = WORLD

    def __init__(self, full: torch.Tensor, rank: int):
        self.full = full
        self.rank = rank

    def _rank_rows(self, rank: int, width: int) -> torch.Tensor:
        rows = self.full[rank * width : (rank + 1) * width]
        return torch.nn.functional.pad(rows, (0, 0, 0, width - rows.shape[0]))

    def all_gather_into_tensor(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        width = -(-TOTAL // WORLD)
        if inp.shape[0] != width or out.shape[0] != width * WORLD:
            raise RuntimeError("all-gather needs equal sizes on every rank")
        # This rank must send its own rows, padded; the others' come from `full`.
        if not torch.equal(inp, self._rank_rows(self.rank, inp.shape[0])):
            raise RuntimeError("this rank sent rows other than its own shard")
        out.copy_(torch.cat([self._rank_rows(r, inp.shape[0]) for r in range(WORLD)]))

    def all_gather(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
        width = -(-TOTAL // WORLD)
        if inp.shape[0] != width:
            raise RuntimeError("all-gather needs equal sizes on every rank")
        if not torch.equal(inp, self._rank_rows(self.rank, width)):
            raise RuntimeError("this rank sent rows other than its own shard")
        return torch.cat([self._rank_rows(r, width) for r in range(WORLD)], dim=dim)


class TestDSparkPrefixCaptureRowShards(CustomTestCase):
    def _capture(self, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        full = torch.arange(TOTAL * HIDDEN, dtype=torch.float32).view(TOTAL, HIDDEN)
        start, valid = attn_bank_hip.row_shard(TOTAL, WORLD, rank)
        bank = SimpleNamespace(block_residual=torch.zeros(TOTAL, 1, HIDDEN))
        model = SimpleNamespace(
            dspark_aux_hidden_stream="prefix",
            attn_bank=SimpleNamespace(require=lambda: bank),
        )
        with (
            envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.override(True),
            patch.object(attn_bank, "_is_gfx95", True),
            patch.object(attn_bank, "attn_bank_hip", attn_bank_hip, create=True),
            get_parallel().override(
                attn_tp_size=WORLD,
                attn_tp_rank=rank,
                attn_tp_group=_EqualSizeGroup(full, rank),
            ),
            patch.object(kimi_k3, "_is_gfx95", True),
            patch.object(
                kimi_k3,
                "gather_stream_rows_hip",
                kimi_k3_hip.gather_stream_rows_hip,
                create=True,
            ),
        ):
            captured = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                model,
                0,
                full[start : start + valid],
                forward_batch=SimpleNamespace(residual_stream=ResidualStream()),
            )
        return captured, full

    def test_prefix_capture_off_gfx950_returns_the_stream_rows(self):
        """Off gfx950 a prefix draft reads the stream rows themselves, not a mixture."""
        rows = torch.arange(TOTAL * HIDDEN, dtype=torch.float32).view(TOTAL, HIDDEN)
        model = SimpleNamespace(dspark_aux_hidden_stream="prefix")
        with patch.object(kimi_k3, "_is_gfx95", False):
            captured = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                model,
                0,
                rows,
                forward_batch=SimpleNamespace(residual_stream=ResidualStream()),
            )
        self.assertTrue(torch.equal(captured, rows))

    def test_full_stream_on_gfx950_is_returned_without_a_gather(self):
        """A rank holding every row (no row-sharded tail) must not enter the gather."""
        rows = torch.arange(TOTAL * HIDDEN, dtype=torch.float32).view(TOTAL, HIDDEN)
        bank = SimpleNamespace(block_residual=torch.zeros(TOTAL, 1, HIDDEN))
        model = SimpleNamespace(
            dspark_aux_hidden_stream="prefix",
            attn_bank=SimpleNamespace(require=lambda: bank),
        )
        with (
            envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.override(True),
            patch.object(kimi_k3, "_is_gfx95", True),
            patch.object(
                kimi_k3,
                "gather_stream_rows_hip",
                kimi_k3_hip.gather_stream_rows_hip,
                create=True,
            ),
            patch.object(
                kimi_k3_hip,
                "gather_row_shards",
                side_effect=AssertionError("gathered a full stream"),
            ),
        ):
            captured = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                model,
                0,
                rows,
                forward_batch=SimpleNamespace(residual_stream=ResidualStream()),
            )
        self.assertTrue(torch.equal(captured, rows))

    def test_short_and_empty_row_shards_capture_every_row(self):
        """A row-sharded prefix capture, tokens not divisible by attention TP,
        must still hand the draft every row, in order, on every rank."""
        for rank in (0, 4, 5, 7):
            with self.subTest(rank=rank):
                captured, full = self._capture(rank)
                self.assertTrue(torch.equal(captured, full))


# The Kimi-K3.1 DSpark export's layout: a Qwen3 decoder under DSparkDraftModel.
SPECULATORS_QWEN3_EXPORT = {
    "architectures": ["DSparkDraftModel"],
    "speculators_model_type": "dspark",
    "aux_hidden_state_layer_ids": [2, 4],
    "block_size": 7,
    "markov_rank": 8,
    "markov_head_type": "vanilla",
    "mask_token_id": 7,
    "transformer_layer_config": {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "layer_types": ["sliding_attention"] * 2,
        "sliding_window": 16,
        "vocab_size": 32,
    },
}


# A KimiK3LinearForCausalLM without weights, capture off and no stream set;
# each config case checks that the setter writes the stream.
def _new_capture_owner() -> kimi_k3.KimiK3LinearForCausalLM:
    backbone = SimpleNamespace(
        start_layer=0,
        end_layer=4,
        carries_bank_slices=False,
        dspark_layers_to_capture=None,
    )
    parallel = SimpleNamespace(pp_group=SimpleNamespace(is_last_rank=False))
    with (
        patch.object(kimi_k3, "KimiK3LinearModel", return_value=backbone),
        patch.object(kimi_k3, "get_parallel", return_value=parallel),
        patch.object(kimi_k3, "LogitsProcessor"),
    ):
        return kimi_k3.KimiK3LinearForCausalLM(
            SimpleNamespace(vocab_size=16, hidden_size=HIDDEN)
        )


class TestDSparkCaptureStreamFromDraftConfig(CustomTestCase):
    def _set_capture(
        self,
        owner: kimi_k3.KimiK3LinearForCausalLM,
        config: dict,
        algorithm: str = "DSPARK",
        **server_args,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(json.dumps(config))
            with get_context().override_server_args(
                speculative_algorithm=algorithm,
                speculative_draft_model_path=directory,
                trust_remote_code=False,
                **server_args,
            ):
                draft_hf_config = (
                    get_config(
                        model=directory,
                        trust_remote_code=False,
                        model_override_args=json.loads(
                            server_args.get("json_model_override_args", "{}")
                        ),
                    )
                    if algorithm == "DSPARK"
                    else None
                )
                configure_aux_hidden_state_capture(
                    model=owner,
                    eagle_use_aux_hidden_state=False,
                    eagle_aux_hidden_state_layer_ids=None,
                    dflash_use_aux_hidden_state=True,
                    dflash_target_layer_ids=[3],
                    is_dspark=algorithm == "DSPARK",
                    draft_hf_config=draft_hf_config,
                )

    def _stream(self, config: dict, algorithm: str = "DSPARK", **server_args) -> str:
        owner = _new_capture_owner()
        self._set_capture(owner, config, algorithm=algorithm, **server_args)
        self.assertTrue(owner.capture_aux_hidden_states)
        self.assertEqual(owner.model.dspark_layers_to_capture, [3])
        return owner.model.dspark_aux_hidden_stream

    def test_aux_stream_config_honors_launch_json_overrides(self):
        """The capture stream must match the draft configuration's launch overrides."""
        stream = self._stream(
            {"model_type": "qwen3", "dflash_config": {"aux_hidden_stream": "attn_res"}},
            json_model_override_args=json.dumps(
                {"dflash_config": {"aux_hidden_stream": "prefix"}}
            ),
        )
        self.assertEqual(stream, "prefix")

    def test_configure_uses_supplied_draft_config_without_reopening_checkpoint(self):
        """Stream selection must use the runner's already-loaded draft config (e.g.
        from --decrypted-draft-config-file) instead of reopening config.json."""
        owner = _new_capture_owner()
        draft_cfg = SimpleNamespace(
            to_dict=lambda: {
                "model_type": "qwen3",
                "dflash_config": {"aux_hidden_stream": "prefix"},
            }
        )
        with patch(
            "sglang.srt.hf_transformers.get_config",
            side_effect=AssertionError("reopened draft checkpoint"),
        ):
            configure_aux_hidden_state_capture(
                model=owner,
                eagle_use_aux_hidden_state=False,
                eagle_aux_hidden_state_layer_ids=None,
                dflash_use_aux_hidden_state=True,
                dflash_target_layer_ids=[3],
                is_dspark=True,
                draft_hf_config=draft_cfg,
            )
        self.assertEqual(owner.model.dspark_aux_hidden_stream, "prefix")

    def test_parser_hands_the_prefix_stream_for_a_qwen3_dense_export(self):
        """Speculators exports (with or without optional speculators_model_type) get prefix."""
        self.assertEqual(self._stream(SPECULATORS_QWEN3_EXPORT), "prefix")
        markerless = {
            k: v
            for k, v in SPECULATORS_QWEN3_EXPORT.items()
            if k != "speculators_model_type"
        }
        self.assertEqual(self._stream(markerless), "prefix")

    def test_nvidia_verify_megakernel_bypasses_prefix_stream(self):
        """K3.1 verify megakernels skip installation and capture hooks for prefix."""
        wrapper = SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(dspark_aux_hidden_stream="prefix")
            )
        )
        hooks = []
        spec = SimpleNamespace(
            name="k31-sparse-verify",
            binding="default",
            max_rows=16,
            tensor_verify_binding_kind=31,
            tensor_verify_build=lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError("tensor_verify_build must not run for prefix")
            ),
        )
        hf_config = SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"])
        for gathered_streams, should_fail in (
            (["prefix", "prefix"], False),
            (["prefix", "attn_res"], True),
        ):
            with (
                self.subTest(gathered_streams=gathered_streams),
                get_context().override_server_args(model_path="dummy"),
                patch.object(nvidia_binding, "megakernel_enabled", return_value=True),
                patch.object(nvidia_binding, "msa_serves", return_value=False),
                patch.object(
                    nvidia_binding, "_find_spec_on_every_rank", return_value=spec
                ),
                patch.object(nvidia_binding, "_tokens_per_request", return_value=8),
                patch.object(nvidia_binding, "_requirement_reasons", return_value=[]),
                patch.object(nvidia_binding, "_layout_reasons", return_value=[]),
                patch.object(nvidia_binding, "_gather_reasons", return_value=[]),
                patch.object(
                    nvidia_binding, "_kimi_build_widths", return_value=(8, 16)
                ),
                patch.object(
                    nvidia_binding,
                    "_binding_class",
                    return_value=SimpleNamespace,
                ),
                patch.object(
                    nvidia_binding.torch.cuda, "mem_get_info", return_value=(0, 0)
                ),
                patch.object(
                    nvidia_binding, "_gather_tp", return_value=gathered_streams
                ),
            ):
                if should_fail:
                    with self.assertRaisesRegex(
                        RuntimeError, "DSPARK aux hidden stream"
                    ):
                        nvidia_binding.install_megakernel(
                            model=wrapper,
                            hf_config=hf_config,
                            capture_tail_hooks=hooks,
                            is_draft=False,
                        )
                else:
                    nvidia_binding.install_megakernel(
                        model=wrapper,
                        hf_config=hf_config,
                        capture_tail_hooks=hooks,
                        is_draft=False,
                    )
        self.assertEqual(hooks, [])
        self.assertNotIn("_megakernel", wrapper.__dict__)

        fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        built = SimpleNamespace(
            query_width=8,
            configure_aux=lambda _ids: (_ for _ in ()).throw(
                AssertionError("configure_aux must not run for prefix")
            ),
        )
        for binding_cls in (K31VerifyHostBinding, K31SparseVerifyHostBinding):
            with self.subTest(binding=binding_cls.__name__):
                binding = binding_cls(SimpleNamespace(model=wrapper))
                binding.graph_policy = object()
                binding.configure_aux(built, [3])
                self.assertIsNone(binding.aux)
                self.assertFalse(binding.can_run_graph(built, fb))
                self.assertIsNone(binding.plan(built, torch.zeros(8), fb))
                if binding_cls is K31SparseVerifyHostBinding:
                    self.assertIsNone(binding.graph_variants())

    def test_explicit_attn_res_overrides_the_speculators_default(self):
        """An explicit dflash_config.aux_hidden_stream wins over the speculators default."""
        config = dict(
            SPECULATORS_QWEN3_EXPORT, dflash_config={"aux_hidden_stream": "attn_res"}
        )
        self.assertEqual(self._stream(config), "attn_res")

    def test_a_draft_without_a_stream_or_speculators_type_keeps_attn_res(self):
        """Only a speculators export defaults to prefix; other drafts keep attn_res."""
        self.assertEqual(self._stream({"model_type": "qwen3"}), "attn_res")

    def test_dflash_keeps_attn_res_without_reading_the_draft_config(self):
        """A DFLASH target keeps attn_res even when draft_hf_config requests prefix."""
        owner = _new_capture_owner()
        draft_cfg = SimpleNamespace(
            to_dict=lambda: {
                "model_type": "qwen3",
                "dflash_config": {"aux_hidden_stream": "prefix"},
            }
        )
        configure_aux_hidden_state_capture(
            model=owner,
            eagle_use_aux_hidden_state=False,
            eagle_aux_hidden_state_layer_ids=None,
            dflash_use_aux_hidden_state=True,
            dflash_target_layer_ids=[3],
            is_dspark=False,
            draft_hf_config=draft_cfg,
        )
        self.assertEqual(owner.model.dspark_aux_hidden_stream, "attn_res")

    def test_malformed_stream_config_is_rejected(self):
        """An unknown stream or a non-object dflash_config must stop a DSPARK launch,
        naming the field, and leave capture off with no layers set."""
        for dflash_config, field in (
            ({"aux_hidden_stream": "prefixx"}, "aux_hidden_stream"),
            (True, "dflash_config"),
            ([], "dflash_config"),
        ):
            with self.subTest(dflash_config=dflash_config):
                owner = _new_capture_owner()
                with self.assertRaisesRegex(ValueError, field):
                    self._set_capture(
                        owner, {"model_type": "qwen3", "dflash_config": dflash_config}
                    )
                self.assertFalse(owner.capture_aux_hidden_states)
                self.assertIsNone(owner.model.dspark_layers_to_capture)


if __name__ == "__main__":
    unittest.main()
