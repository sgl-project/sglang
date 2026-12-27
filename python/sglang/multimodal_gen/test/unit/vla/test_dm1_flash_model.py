# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
    DM1FlashArchConfig,
    DM1FlashCoreModel,
    _gated_delta_decode_step,
    _pytorch_chunk_gated_delta_rule,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_expert_hopper import (
    HopperActionExpert,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import (
    DM1ActionNormalizer,
    DM1FlashPolicy,
    DM1IncompleteResponseError,
    _build_hopper_expert,
    load_dm1_flash_weights,
    normalize_task_body,
    parse_cot_response,
    smart_resize,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_prefill import (
    _causal_sdpa,
    _select_attention,
)


def _tiny_arch() -> DM1FlashArchConfig:
    return DM1FlashArchConfig(
        vision_depth=1,
        vision_hidden_size=32,
        vision_intermediate_size=64,
        vision_num_heads=4,
        vision_patch_size=16,
        vision_temporal_patch_size=2,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=16,
        vision_out_hidden_size=32,
        vlm_num_layers=4,
        vlm_hidden_size=32,
        vlm_intermediate_size=64,
        vlm_num_attention_heads=4,
        vlm_num_key_value_heads=2,
        vlm_head_dim=16,
        vlm_vocab_size=64,
        vlm_mrope_section=(1, 1, 0),
        vlm_linear_conv_kernel_dim=4,
        vlm_linear_num_key_heads=2,
        vlm_linear_num_value_heads=4,
        vlm_linear_key_head_dim=8,
        vlm_linear_value_head_dim=8,
        vlm_layer_types=(
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ),
        prefix_layer_indices=(3,),
        action_num_layers=1,
        action_hidden_size=32,
        action_intermediate_size=64,
        action_num_attention_heads=4,
        action_num_key_value_heads=2,
        action_head_dim=16,
        action_dim=64,
        chunk_size=50,
        eos_token_id=63,
    )


def test_gated_delta_chunk_matches_step_by_step_recurrence():
    torch.manual_seed(0)
    length, heads, dim = 11, 4, 8
    q = torch.randn(1, length, heads, dim)
    k = torch.randn(1, length, heads, dim)
    v = torch.randn(1, length, heads, dim)
    g = -torch.rand(1, length, heads)
    beta = torch.sigmoid(torch.randn(1, length, heads))

    chunk_out, chunk_state = _pytorch_chunk_gated_delta_rule(
        q, k, v, g, beta, chunk_size=4
    )
    state = torch.zeros(heads, dim, dim)
    step_outs = []
    for t in range(length):
        y, state = _gated_delta_decode_step(
            q[0, t], k[0, t], v[0, t], g[0, t], beta[0, t], state
        )
        step_outs.append(y)
    seq_out = torch.stack(step_outs, dim=0).unsqueeze(0)
    torch.testing.assert_close(chunk_out, seq_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(chunk_state, state, atol=1e-5, rtol=1e-5)


def test_tiny_core_forward_no_cot_and_cot_and_action_masking():
    torch.manual_seed(42)
    cfg = _tiny_arch()
    model = DM1FlashCoreModel(cfg)
    for p in model.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.02)

    tubelets = torch.randint(0, 255, (1, 2, 3, 32, 32), dtype=torch.uint8)
    img_emb = model.visual._encode_local_tubelets(tubelets)
    assert img_emb.shape == (1, cfg.vision_out_hidden_size)

    ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    pos = torch.arange(5, dtype=torch.long).unsqueeze(0).expand(3, 5).clone()
    img_idx = torch.tensor([2], dtype=torch.long)
    vid_idx = torch.empty((0,), dtype=torch.long)
    vid_emb = torch.empty((0, cfg.vision_out_hidden_size))
    k_caches = [torch.zeros(1, cfg.vlm_num_key_value_heads, 64, cfg.vlm_head_dim)]
    v_caches = [torch.zeros_like(k_caches[0])]

    gen_no_cot = model.language_model.prefill_and_decode(
        ids,
        pos,
        img_idx,
        vid_idx,
        img_emb,
        vid_emb,
        cot=False,
        max_cot_tokens=4,
        k_caches=k_caches,
        v_caches=v_caches,
    )
    assert gen_no_cot == []

    gen_cot = model.language_model.prefill_and_decode(
        ids,
        pos,
        img_idx,
        vid_idx,
        img_emb,
        vid_emb,
        cot=True,
        max_cot_tokens=3,
        k_caches=k_caches,
        v_caches=v_caches,
    )
    assert 1 <= len(gen_cot) <= 3

    invalid = torch.ones(64, dtype=torch.bool)
    invalid[7:14] = False
    invalid[63] = False
    mods = model.precompute_step_modulations(2)
    visible = 5 + len(gen_cot)
    out = model.action_expert.denoise(
        torch.randn(50, 64),
        invalid,
        torch.tensor([visible], dtype=torch.long),
        [k_caches[0][:, :, :visible, :]],
        [v_caches[0][:, :, :visible, :]],
        None,
        model.action_in_proj,
        model.action_out_proj,
        mods,
    )
    assert out.shape == (50, 64)
    assert torch.isfinite(out).all()
    assert (out[:, invalid] == 0.0).all()


def test_weight_loader_exhaustive_mapping_and_rejections(tmp_path, monkeypatch):
    cfg = _tiny_arch()
    model = DM1FlashCoreModel(cfg)
    raw_tensors = {}
    for name, param in model.named_parameters():
        if name.startswith("visual."):
            raw = "model.vlm.model." + name
        elif name.startswith("language_model."):
            raw = "model.vlm.model." + name
        else:
            raw = "model." + name
        raw_tensors[raw] = torch.ones_like(param, dtype=torch.float32)

    save_file(raw_tensors, str(tmp_path / "model.safetensors"))
    loaded = load_dm1_flash_weights(
        model, tmp_path, device=torch.device("cpu"), compute_dtype=torch.bfloat16
    )
    assert loaded == len(raw_tensors)
    assert model.language_model.embed_tokens.weight.dtype == torch.bfloat16
    assert model.action_in_proj.weight.dtype == torch.float32
    assert model.action_expert.layers[0].mlp.gate_proj.weight.dtype == torch.bfloat16

    seen_revisions = []

    def fake_download(model_id, *, revision=None, **_kwargs):
        seen_revisions.append((model_id, revision))
        raise RuntimeError("stop-after-download")

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.loader.weights.hub.maybe_download_model",
        fake_download,
    )
    with pytest.raises(RuntimeError, match="stop-after-download"):
        DM1FlashPolicy.from_pretrained(
            "Dexmal/DM1-Flash",
            device=torch.device("cpu"),
            revision="rev-pinned-123",
        )
    assert seen_revisions == [("Dexmal/DM1-Flash", "rev-pinned-123")]

    policy = DM1FlashPolicy(
        model,
        processor=None,
        normalizer=None,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        enable_action_cuda_graph=False,
    )
    _ = policy._get_step_mods(10)
    _ = policy._get_step_mods(7)
    _ = policy._get_step_mods(15)
    assert list(policy._step_mods_cache.keys()) == [10]

    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import (
        _ActionExpertGraphRunner,
        _VlmDecodeGraphRunner,
    )

    k_c = [torch.full((1, cfg.vlm_num_key_value_heads, 64, cfg.vlm_head_dim), 3.0)]
    v_c = [torch.full_like(k_c[0], 5.0)]
    exp_runner = _ActionExpertGraphRunner(
        model, k_c, v_c, policy._get_step_mods(10), torch.device("cpu")
    )
    monkeypatch.setattr(
        exp_runner,
        "_capture_bucket",
        lambda _b: (_ for _ in ()).throw(RuntimeError("capture-fail")),
    )
    assert (
        exp_runner.run(
            torch.zeros((50, 64)), torch.zeros((64,), dtype=torch.bool), 10, 10
        )
        is None
    )
    assert 1024 in exp_runner._failed_buckets

    dec_runner = _VlmDecodeGraphRunner(
        model, k_c, v_c, torch.device("cpu"), torch.float32
    )
    monkeypatch.setattr(
        dec_runner,
        "_capture",
        lambda: (_ for _ in ()).throw(RuntimeError("capture-fail")),
    )
    assert (
        dec_runner.decode(
            torch.tensor([1]),
            [None] * cfg.vlm_num_layers,
            [None] * cfg.vlm_num_layers,
            start_slot=5,
            start_mrope_pos=5,
            limit=4,
            eos_token_id=63,
        )
        is None
    )
    assert dec_runner._failed is True
    assert float(k_c[0][0, 0, 0, 0]) == 3.0

    extra = dict(raw_tensors)
    extra["model.unexpected_weight"] = torch.zeros(1)
    save_file(extra, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="Unexpected DM1-Flash checkpoint tensor"):
        load_dm1_flash_weights(
            model, tmp_path, device=torch.device("cpu"), compute_dtype=torch.bfloat16
        )

    missing = dict(raw_tensors)
    missing.pop("model.action_out_proj.bias")
    save_file(missing, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="Missing 1 required"):
        load_dm1_flash_weights(
            model, tmp_path, device=torch.device("cpu"), compute_dtype=torch.bfloat16
        )


def test_prompt_helpers_cot_parser_and_normalizer():
    assert (
        normalize_task_body("Task: TASK:  pick   up.\n\n  block!") == "pick up.\nblock"
    )
    with pytest.raises(ValueError):
        normalize_task_body("Task: null!!!")
    assert smart_resize(480, 640, 1, 65_536, 307_200) == (480, 640)
    assert smart_resize(480, 640, 16, 32_768, 1_048_576) == (192, 288)

    cot = parse_cot_response(
        True,
        [10, 248069, 11, 12, 13, 248046],
        'Locate <box view="1" xyxy="100,200,500,600">cube</box></think>\nGrasp <point view="2" xy="0.5,0.5">handle</point><|im_end|>',
        prompt_tokens=100,
    )
    assert cot["thinking"].startswith("Locate")
    assert cot["answer"].startswith("Grasp")
    assert len(cot["boxes"]) == 1 and cot["boxes"][0]["xyxy_px"] == [64, 96, 320, 288]
    assert len(cot["points"]) == 1 and cot["points"][0]["xy_px"] == [320, 240]

    with pytest.raises(DM1IncompleteResponseError):
        parse_cot_response(True, [10, 11, 12], "incomplete", prompt_tokens=100)

    mins = [-1.0] * 64
    maxs = [1.0] * 64
    mins[7], maxs[7] = -0.2, 0.4
    mins[13], maxs[13] = 0.0, 1.0
    norm = DM1ActionNormalizer(mins, maxs)
    raw = np.zeros((50, 64), dtype=np.float32)
    raw[:, 7] = 1.0
    raw[:, 13] = 1.5
    raw[:, 21] = 1.0
    raw[:, 63] = 0.25
    single = norm.denormalize_masked(raw, dual_arm=False)
    assert single[0][7] == pytest.approx(0.4)
    assert single[0][13] == pytest.approx(1.0)
    assert single[0][21] == 0.0
    assert single[0][63] == pytest.approx(0.25)
    dual = norm.denormalize_masked(raw, dual_arm=True)
    assert dual[0][21] == pytest.approx(1.0)

    head_img = np.full((32, 32, 3), 10, dtype=np.uint8)
    left_img = np.full((32, 32, 3), 100, dtype=np.uint8)
    right_img = np.full((32, 32, 3), 200, dtype=np.uint8)
    views = DM1FlashPolicy._build_views(
        "piperx",
        {"head": head_img, "left_wrist": left_img, "right_wrist": right_img},
        {},
    )
    assert [v.name for v in views] == ["head", "left_wrist", "right_wrist"]
    assert [int(v.current_rgb[0, 0, 0]) for v in views] == [10, 100, 200]


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_tensor_parallel_matches_single_gpu_exactly(tmp_path, tp_size):
    """Verify Vision, VLM prefill/CoT decode, and Action Expert TP=2/4/8 parity vs TP=1."""
    import threading

    from safetensors.torch import save_file

    cfg = DM1FlashArchConfig(
        vision_depth=2,
        vision_hidden_size=32,
        vision_intermediate_size=64,
        vision_num_heads=8,
        vision_patch_size=8,
        vision_temporal_patch_size=2,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=16,
        vision_out_hidden_size=32,
        vlm_num_layers=2,
        vlm_hidden_size=32,
        vlm_intermediate_size=64,
        vlm_num_attention_heads=8,
        vlm_num_key_value_heads=4,
        vlm_head_dim=16,
        vlm_vocab_size=128,
        vlm_linear_conv_kernel_dim=4,
        vlm_linear_num_key_heads=8,
        vlm_linear_num_value_heads=16,
        vlm_linear_key_head_dim=8,
        vlm_linear_value_head_dim=8,
        vlm_layer_types=("linear_attention", "full_attention"),
        prefix_layer_indices=(1,),
        action_num_layers=1,
        action_hidden_size=32,
        action_intermediate_size=64,
        action_num_attention_heads=8,
        action_num_key_value_heads=4,
        action_head_dim=16,
        action_dim=64,
        chunk_size=6,
        eos_token_id=127,
    )
    torch.manual_seed(17)
    ref = DM1FlashCoreModel(cfg)
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0.0, 0.08)
        ref.language_model.embed_tokens.weight[105].fill_(0.5)
        ref.language_model.embed_tokens.weight[45].fill_(-0.5)

    raw_tensors = {}
    for name, p in ref.named_parameters():
        if name.startswith("visual."):
            raw_tensors["model.vlm.model." + name] = p.detach().clone()
        elif name.startswith("language_model."):
            raw_tensors["model.vlm.model." + name] = p.detach().clone()
        else:
            raw_tensors["model." + name] = p.detach().clone()
    save_file(raw_tensors, str(tmp_path / "model.safetensors"))

    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import PreparedView
    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_vision import (
        encode_dm1_vision_views,
    )

    rng = np.random.default_rng(17)
    mixed_views = [
        PreparedView(
            name="head",
            label="Head image: ",
            current_rgb=rng.integers(0, 255, (48, 64, 3), dtype=np.uint8),
            image_size=(16, 16),
            history_rgbs=[
                rng.integers(0, 255, (48, 64, 3), dtype=np.uint8),
                rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
            ],
            video_size=(16, 16),
            timestamps=[-1.0],
        ),
        PreparedView(
            name="left_wrist",
            label="Left Wrist image: ",
            current_rgb=rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
            image_size=(16, 16),
            history_rgbs=[
                rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
                rng.integers(0, 255, (64, 48, 3), dtype=np.uint8),
            ],
            video_size=(16, 16),
            timestamps=[-1.0],
        ),
        PreparedView(
            name="right_wrist",
            label="Right Wrist image: ",
            current_rgb=rng.integers(0, 255, (64, 48, 3), dtype=np.uint8),
            image_size=(16, 16),
            history_rgbs=[],
            video_size=(16, 16),
            timestamps=[],
        ),
    ]

    def _encode_views(
        core_model: DM1FlashCoreModel,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return encode_dm1_vision_views(
            core_model.visual, mixed_views, torch.device("cpu"), torch.float32
        )

    input_ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    positions = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]], dtype=torch.long
    )
    img_idx = torch.tensor([1, 2, 3], dtype=torch.long)
    vid_idx = torch.tensor([4, 5], dtype=torch.long)
    noise = torch.randn((cfg.chunk_size, cfg.action_dim), dtype=torch.float32)
    invalid = torch.zeros((cfg.action_dim,), dtype=torch.bool)
    suffix_pos = torch.tensor([10], dtype=torch.long)

    with torch.no_grad():
        ref_vis, ref_vid = _encode_views(ref)
        ref_k = [torch.zeros((1, cfg.vlm_num_key_value_heads, 32, cfg.vlm_head_dim))]
        ref_v = [torch.zeros_like(ref_k[0])]
        ref_tokens = ref.language_model.prefill_and_decode(
            input_ids,
            positions,
            img_idx,
            vid_idx,
            ref_vis,
            ref_vid,
            cot=True,
            max_cot_tokens=4,
            k_caches=ref_k,
            v_caches=ref_v,
        )
        assert any(t >= cfg.vlm_vocab_size // tp_size for t in ref_tokens)
        ref_mods = ref.precompute_step_modulations(3)
        visible = len(input_ids) + len(ref_tokens)
        ref_actions = ref.action_expert.denoise(
            noise,
            invalid,
            suffix_pos,
            [ref_k[0][:, :, :visible, :]],
            [ref_v[0][:, :, :visible, :]],
            None,
            ref.action_in_proj,
            ref.action_out_proj,
            ref_mods,
        )

    class _BarrierGroup:
        def __init__(self, world_size: int) -> None:
            self.world_size = world_size
            self._barrier = threading.Barrier(world_size)
            self._slots: list[torch.Tensor | None] = [None] * world_size

        def rank_view(self, rank: int):
            parent = self

            class _RankGroup:
                def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
                    parent._slots[rank] = tensor.detach().clone()
                    parent._barrier.wait()
                    summed = sum(parent._slots)  # type: ignore[arg-type]
                    parent._barrier.wait()
                    return summed

                def all_gather(
                    self, tensor: torch.Tensor, dim: int = 0
                ) -> torch.Tensor:
                    parent._slots[rank] = tensor.detach().clone()
                    parent._barrier.wait()
                    gathered = torch.cat(parent._slots, dim=dim)  # type: ignore[arg-type]
                    parent._barrier.wait()
                    return gathered

            return _RankGroup()

    group = _BarrierGroup(tp_size)
    outputs: list[dict[str, object]] = [{} for _ in range(tp_size)]
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            shard = DM1FlashCoreModel(
                cfg, tp_size=tp_size, tp_rank=rank, tp_group=group.rank_view(rank)
            )
            load_dm1_flash_weights(
                shard,
                tmp_path,
                device=torch.device("cpu"),
                compute_dtype=torch.float32,
                tp_size=tp_size,
                tp_rank=rank,
            )
            with torch.no_grad():
                vis, vid = _encode_views(shard)
                ks = [torch.zeros((1, shard.local_vlm_kv_heads, 32, cfg.vlm_head_dim))]
                vs = [torch.zeros_like(ks[0])]
                toks = shard.language_model.prefill_and_decode(
                    input_ids,
                    positions,
                    img_idx,
                    vid_idx,
                    vis,
                    vid,
                    cot=True,
                    max_cot_tokens=4,
                    k_caches=ks,
                    v_caches=vs,
                )
                mods = shard.precompute_step_modulations(3)
                vis_len = len(input_ids) + len(toks)
                acts = shard.action_expert.denoise(
                    noise,
                    invalid,
                    suffix_pos,
                    [ks[0][:, :, :vis_len, :]],
                    [vs[0][:, :, :vis_len, :]],
                    None,
                    shard.action_in_proj,
                    shard.action_out_proj,
                    mods,
                )
            outputs[rank] = {"vis": vis, "vid": vid, "tokens": toks, "actions": acts}
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for rank in range(tp_size):
        assert torch.allclose(outputs[rank]["vis"], ref_vis, atol=1e-5)  # type: ignore[arg-type]
        assert torch.allclose(outputs[rank]["vid"], ref_vid, atol=1e-5)  # type: ignore[arg-type]
        assert outputs[rank]["tokens"] == ref_tokens
        assert torch.allclose(outputs[rank]["actions"], ref_actions, atol=1e-5)  # type: ignore[arg-type]


@pytest.mark.parametrize("this_rank_builds, failed_peers", [(False, 0), (True, 1)])
def test_one_failed_kernel_build_disables_the_hopper_expert_on_every_rank(
    monkeypatch, this_rank_builds, failed_peers
):
    votes = []

    def all_reduce(flag):
        votes.append(int(flag))
        return flag + failed_peers

    def probe_without_ninja(core):
        raise FileNotFoundError("ninja")

    if this_rank_builds:
        monkeypatch.setattr(HopperActionExpert, "build_kernels", lambda core: True)
    else:
        monkeypatch.setattr(HopperActionExpert, "supports", probe_without_ninja)
    core = SimpleNamespace(tp_size=2, tp_group=SimpleNamespace(all_reduce=all_reduce))
    assert _build_hopper_expert(core, [], [], [], torch.device("cpu")) is None
    assert votes == [int(not this_rank_builds)]


def _full_width_vision_encoder(device: torch.device):
    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
        DM1VisionEncoder,
    )

    torch.manual_seed(11)
    visual = DM1VisionEncoder(DM1FlashArchConfig(vision_depth=2)).to(device)
    for name, parameter in visual.named_parameters():
        parameter.requires_grad_(False)
        if "norm" in name or "pos_embed" in name:
            continue
        # Mixed magnitudes keep a changed summation order visible after rounding.
        spread = torch.exp(torch.randn_like(parameter)) * 0.02
        parameter.data = (torch.randn_like(parameter) * spread).bfloat16()
    return visual


def test_history_features_follow_the_window_and_ranks_stay_in_step():
    """Cached windows match a cold run, and ranks agree on misses and on failures."""
    import threading

    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
        DM1VisionEncoder,
    )
    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_vision import (
        ClipFeatureCache,
        DM1VisionRuntime,
    )

    world = 2
    barrier = threading.Barrier(world, timeout=20)
    slots: list[torch.Tensor] = [torch.empty(0)] * world

    class _Group:
        def __init__(self, rank: int) -> None:
            self.rank = rank

        def _exchange(self, tensor: torch.Tensor) -> list[torch.Tensor]:
            slots[self.rank] = tensor.clone()
            barrier.wait()
            received = list(slots)
            barrier.wait()
            return received

        def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
            return torch.stack(self._exchange(tensor)).sum(dim=0)

        def all_gather(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
            return torch.cat(self._exchange(tensor), dim=dim)

    torch.manual_seed(3)
    cfg = _tiny_arch()
    weights = DM1VisionEncoder(cfg).state_dict()

    def runtime(rank: int, tp_size: int) -> DM1VisionRuntime:
        visual = DM1VisionEncoder(
            cfg, tp_size=tp_size, tp_rank=rank, tp_group=_Group(rank)
        )
        visual.load_state_dict(weights)
        return DM1VisionRuntime(visual, torch.device("cpu"), torch.float32)

    rng = np.random.default_rng(5)
    # The second camera has another resolution, so one request holds two size groups.
    frames = [
        rng.integers(0, 256, (10, *hw, 3), dtype=np.uint8)
        for hw in ((48, 64), (90, 40))
    ]

    def window(start: int, count: int):
        images = {"top": frames[0][start], "wrist": frames[1][start]}
        history = {
            cam: [(30 * i, stack[i].copy()) for i in range(start, start + count)]
            for cam, stack in zip(images, frames)
        }
        return DM1FlashPolicy._build_views("so101", images, history)

    windows = [(0, 6), (1, 6), (2, 6), (3, 6), (3, 5)]
    outputs: list[list[torch.Tensor]] = [[] for _ in range(world)]
    errors: list[BaseException] = []

    def _fail(encode_local, in_history: bool):
        def run(*args, overlap: bool, **kwargs):
            if overlap == in_history:
                raise RuntimeError("out of memory on this rank")
            return encode_local(*args, overlap=overlap, **kwargs)

        return run

    def worker(rank: int) -> None:
        try:
            tp_runtime = runtime(rank, world)
            tp_runtime.cache = ClipFeatureCache(1 << 20)
            for step, args in enumerate(windows):
                if rank == 1 and step == 2:
                    tp_runtime.cache.clear()
                with torch.no_grad():
                    outputs[rank].append(torch.cat(tp_runtime.encode(window(*args))))
            encode_local = tp_runtime._encode_local
            for in_history in (False, True):
                if rank == 1:
                    tp_runtime._encode_local = _fail(encode_local, in_history)
                with pytest.raises(RuntimeError, match="rank"):
                    tp_runtime.encode(window(4, 6))
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not errors, errors

    cold = runtime(0, 1)
    for step, args in enumerate(windows):
        with torch.no_grad():
            expected = torch.cat(cold.encode(window(*args)))
        for rank in range(world):
            torch.testing.assert_close(
                outputs[rank][step], expected, rtol=1e-4, atol=1e-5
            )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="clip features are reused only on Hopper",
)
@pytest.mark.parametrize("size", [(128, 192), (160, 160), (192, 256), (32, 256)])
def test_reused_clip_features_equal_a_cold_encode(size):
    """A clip encoded alone and reused matches the same clip in a full cold batch."""
    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import PreparedView
    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_vision import (
        DM1VisionRuntime,
    )

    device = torch.device("cuda")
    # Full layer widths, because cuBLAS picks its algorithm from the matmul shape.
    visual = _full_width_vision_encoder(device)
    runtime = DM1VisionRuntime(
        visual, device, torch.bfloat16, feature_cache_bytes=64 << 20
    )
    cold = DM1VisionRuntime(visual, device, torch.bfloat16)
    rng = np.random.default_rng(size)
    frames = list(rng.integers(0, 256, (32, *size, 3), dtype=np.uint8))

    def request(count: int) -> list[PreparedView]:
        history = frames[-count:]
        return [
            PreparedView(
                name="top",
                label="Top image: ",
                current_rgb=frames[0],
                history_rgbs=history,
                image_size=size,
                video_size=size,
                timestamps=[0.0] * (count // 2),
            )
        ]

    with torch.no_grad():
        for count in (2, 4, 10, 32):
            before = len(runtime.cache._entries)
            _, reused = runtime.encode(request(count))
            assert len(runtime.cache._entries) == count // 2 > before
            _, expected = cold.encode(request(count))
            assert torch.equal(reused, expected), count


def test_prefill_uses_sdpa_when_the_fa3_wheel_is_missing(monkeypatch):
    monkeypatch.setattr(
        "sglang.kernels.ops.attention.flash_attention_v3._is_fa3_supported",
        lambda: True,
    )
    monkeypatch.setitem(sys.modules, "sgl_fa3", None)
    attn = SimpleNamespace(num_heads=4, num_kv_heads=1, head_dim=32)
    assert _select_attention(attn, torch.device("cpu")) is _causal_sdpa
