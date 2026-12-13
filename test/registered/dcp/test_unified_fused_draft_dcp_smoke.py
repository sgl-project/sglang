"""Fused speculative drafts on the unified memory pool under decode context
parallelism: each server boots, logs where the draft's KV sits, and serves a
request.

The two cases cover both ways the draft's KV relates to the target's DCP width:

- Kimi-Linear with a DSpark draft on `trtllm_mha`. The MHA draft runs
  replicated, so each target token holds one draft row per DCP rank, and the
  boot log reports `x 2 token replicas`.
- Ling-2.6-flash with its NEXTN head on `cutedsl_mla`. The MLA draft splits
  across DCP ranks like the target, so it stores one latent row per token and
  the boot log reports no replicas.

Both models keep only their first few layers, from a local copy of the
checkpoint's config (`--json-model-override-args` would rewrite the DSpark
draft's config too), and load dummy weights, so the checks are on boot,
placement and serving, not on output quality. Blackwell
only: on Hopper, DCP admits only flashinfer, which serves neither the DSpark
draft nor MLA target verify.

    python -m pytest test/registered/dcp/test_unified_fused_draft_dcp_smoke.py -v
"""

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import requests
import torch
from huggingface_hub import snapshot_download

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=600, stage="weekly", runner_config="4-gpu-b200")

KIMI_LINEAR_MODEL = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
# The checkpoint's first four layers, numbered from 1 as its config numbers
# them: three KDA layers, then one MLA layer.
KIMI_KDA_LAYERS = [1, 2, 3]
KIMI_FULL_LAYERS = [4]
LING_MODEL = "inclusionAI/Ling-2.6-flash"
# One layer group (`layer_group_size=8`): seven linear layers, then one MLA layer.
LING_NUM_LAYERS = 8


def _has_two_blackwell_gpus() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    return all(torch.cuda.get_device_capability(i) >= (10, 0) for i in range(2))


def _shrunk_checkpoint(model: str, root: Path, shrink) -> str:
    """The checkpoint's config, tokenizer and code, without weights, with
    ``shrink`` applied to its config."""
    # Download into ``target`` rather than copying the cached snapshot: a warm
    # cache's snapshot directory also holds weight shards a previous run fetched.
    target = root / model.replace("/", "--")
    snapshot_download(
        model,
        local_dir=target,
        allow_patterns=["*.json", "*.py", "*.txt", "*.model", "*.jinja"],
    )
    config_path = target / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    shrink(config)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return str(target)


def _shrink_kimi_linear(config: dict) -> None:
    config["num_hidden_layers"] = len(KIMI_KDA_LAYERS) + len(KIMI_FULL_LAYERS)
    config["linear_attn_config"].update(
        kda_layers=KIMI_KDA_LAYERS, full_attn_layers=KIMI_FULL_LAYERS
    )


def _shrink_ling(config: dict) -> None:
    config["num_hidden_layers"] = LING_NUM_LAYERS


def _write_dspark_draft(root: Path) -> str:
    """A two-layer dummy Qwen3 DSpark draft with Kimi-Linear's dimensions,
    reading every kept target layer."""
    num_target_layers = len(KIMI_KDA_LAYERS) + len(KIMI_FULL_LAYERS)
    draft_dir = root / "qwen3-dspark-kimi-linear"
    draft_dir.mkdir()
    config = {
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3",
        "dtype": "bfloat16",
        "hidden_size": 2304,
        "intermediate_size": 9216,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "max_position_embeddings": 1048576,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "vocab_size": 163840,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "mask_token_id": 163839,
        "block_size": 7,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "num_target_layers": num_target_layers,
        "target_layer_ids": list(range(num_target_layers)),
        "layer_types": ["full_attention"] * 2,
        "tie_word_embeddings": False,
        "use_cache": True,
    }
    (draft_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(draft_dir)


class _FusedDraftDCPSmoke:
    """Mixin; each case pairs it with CustomTestCase."""

    model: str
    shrink = None
    # Matches the boot-log line for the draft's KV in the target's `full` sub-pool.
    placement_pattern: str

    @classmethod
    def server_args(cls, tmp: Path) -> list:
        raise NotImplementedError

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.tmp = Path(tempfile.mkdtemp(prefix="fused_draft_dcp_"))
        cls.log_path = cls.tmp / "server.log"
        cls.log = open(cls.log_path, "w")
        model_path = _shrunk_checkpoint(cls.model, cls.tmp, cls.shrink)
        cls.process = popen_launch_server(
            model_path,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 4,
            other_args=[
                "--trust-remote-code",
                "--tp-size",
                "2",
                "--dcp-size",
                "2",
                "--attention-backend",
                "cutedsl_mla",
                # Target verify under DCP needs the decode backend; prefill mode
                # would verify on trtllm_mla, which DCP does not support.
                "--speculative-attention-mode",
                "decode",
                "--enable-unified-memory",
                "--load-format",
                "dummy",
                "--context-length",
                "4096",
                "--max-running-requests",
                "16",
                "--mem-fraction-static",
                "0.6",
                *cls.server_args(cls.tmp),
            ],
            return_stdout_stderr=(cls.log, cls.log),
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            kill_process_tree(cls.process.pid)
        if getattr(cls, "log", None) is not None and not cls.log.closed:
            cls.log.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def placement_lines(self) -> list:
        self.log.flush()
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        return re.findall(r"fused draft .*", text)

    def test_placement_and_generate(self):
        lines = self.placement_lines()
        self.assertTrue(
            any(re.search(self.placement_pattern, line) for line in lines),
            f"no fused draft placement matching {self.placement_pattern!r}; "
            f"logged: {lines}",
        )
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": ["The capital of France is", "One plus one equals"],
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 16,
                    "ignore_eos": True,
                },
            },
            timeout=300,
        )
        response.raise_for_status()
        for output in response.json():
            self.assertEqual(output["meta_info"]["completion_tokens"], 16)


@unittest.skipUnless(_has_two_blackwell_gpus(), "requires two Blackwell GPUs")
class TestKimiLinearDSparkFusedDraftDCP2(_FusedDraftDCPSmoke, CustomTestCase):
    model = KIMI_LINEAR_MODEL
    shrink = staticmethod(_shrink_kimi_linear)
    placement_pattern = r"fused draft region in 'full': .* x 2 token replicas "

    @classmethod
    def server_args(cls, tmp: Path) -> list:
        return [
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-draft-model-path",
            _write_dspark_draft(tmp),
            "--speculative-draft-load-format",
            "dummy",
            "--speculative-draft-attention-backend",
            "trtllm_mha",
        ]


@unittest.skipUnless(_has_two_blackwell_gpus(), "requires two Blackwell GPUs")
class TestLingNextNFusedDraftDCP2(_FusedDraftDCPSmoke, CustomTestCase):
    model = LING_MODEL
    shrink = staticmethod(_shrink_ling)
    # Split across DCP ranks like the target: no replicas suffix.
    placement_pattern = r"fused draft latent region in 'full': (?!.*token replicas)"

    @classmethod
    def server_args(cls, tmp: Path) -> list:
        return [
            "--mamba-radix-cache-strategy",
            "extra_buffer",
            "--max-mamba-cache-size",
            "256",
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
        ]


if __name__ == "__main__":
    unittest.main()
