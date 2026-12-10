"""Unit tests for the HiDraft runtime."""

from __future__ import annotations

import pytest
import torch

from sglang.srt.speculative.hidraft.config import (
    parse_hidraft_config,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_config_parsing_and_validation():
    cfg = parse_hidraft_config(None)
    assert cfg.budget == 0 and cfg.recent == 512

    cfg2 = parse_hidraft_config(
        '{"budget": 2047, "recent": 512, "compact_rope": false}'
    )
    assert cfg2.budget == 2047 and cfg2.compact_rope is False

    with pytest.raises(ValueError, match="Unknown keys"):
        parse_hidraft_config('{"bogus": 1}')
    with pytest.raises(ValueError, match="must be > recent"):
        parse_hidraft_config('{"budget": 512, "recent": 512}')
    with pytest.raises(ValueError, match="exceeds max"):
        parse_hidraft_config('{"budget": 4096, "recent": 512}')


def test_config_types_and_file_path(tmp_path):
    with pytest.raises(ValueError, match="Invalid --hidraft-config"):
        parse_hidraft_config('{"budget": "abc"}')
    path = tmp_path / "hidraft.json"
    path.write_text('{"budget": 1535, "recent": 256}')
    cfg = parse_hidraft_config(str(path))
    assert cfg.budget == 1535 and cfg.recent == 256


@pytest.mark.parametrize("topk", [None, 1, 4])
def test_eagle_tree_drafting_is_rejected(monkeypatch, topk):
    """HiDraft supports chain drafting only; topk > 1 must fail at launch."""
    from types import SimpleNamespace

    import sglang.srt.arg_groups.speculative_hook as hook

    cfg = SimpleNamespace(
        enable_hidraft=True,
        hidraft_config=None,
        speculative_algorithm="EAGLE3",
        speculative_eagle_topk=topk,
        device="cuda",
        pp_size=1,
        disaggregation_mode="null",
        dcp_size=1,
        attn_cp_size=1,
        enable_hisparse=False,
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    if topk == 4:
        with pytest.raises(ValueError, match="speculative-eagle-topk"):
            hook._resolve_hidraft(None)
    else:
        hook._resolve_hidraft(None)


def test_hisparse_is_rejected(monkeypatch):
    """HiSparse keeps most target KV on host; HiDraft's scorer needs it on GPU."""
    from types import SimpleNamespace

    import sglang.srt.arg_groups.speculative_hook as hook

    cfg = SimpleNamespace(
        enable_hidraft=True,
        hidraft_config=None,
        speculative_algorithm="DFLASH",
        speculative_eagle_topk=None,
        device="cuda",
        pp_size=1,
        disaggregation_mode="null",
        dcp_size=1,
        attn_cp_size=1,
        enable_hisparse=True,
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    with pytest.raises(ValueError, match="HiSparse"):
        hook._resolve_hidraft(None)


def test_mtp_draft_detection_keeps_absolute_rope():
    """NEXTN aliases to EAGLE; bundled MTP heads must not get compact RoPE."""
    from types import SimpleNamespace

    from sglang.srt.speculative.hidraft.controller import _is_mtp_draft

    class Qwen3_5ForCausalLMMTP(torch.nn.Module):
        pass

    class LlamaForCausalLMEagle3(torch.nn.Module):
        pass

    def runner(model, path):
        return SimpleNamespace(
            model=model, model_config=SimpleNamespace(model_path=path)
        )

    target = runner(torch.nn.Module(), "org/target")
    # MTP class name, separate path.
    assert _is_mtp_draft(target, runner(Qwen3_5ForCausalLMMTP(), "org/mtp"))
    # Bundled head: same checkpoint as the target.
    assert _is_mtp_draft(target, runner(torch.nn.Module(), "org/target"))
    # EAGLE-3 drafter keeps the short-window default.
    assert not _is_mtp_draft(target, runner(LlamaForCausalLMEagle3(), "org/eagle3"))
