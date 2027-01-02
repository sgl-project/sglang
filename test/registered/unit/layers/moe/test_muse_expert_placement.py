"""The gfx942 form of Muse Spark's expert placement: once from the prefill rows, once more with the other batches',
and the weight updates and counter resets around it."""

import socket
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
from torch import nn

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.rocm_muse_spark import expert_placement as ep
from sglang.srt.utils import triton_load_watch
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_amd_ci(est_time=30, stage="base-a", runner_config="1-gpu-small-amd")

EXPERTS, RANKS, HIDDEN, TOPK = 16, 2, 8, 2


def _moe(rank: int, preshuffled: bool):
    """One rank's half of a small MoE; both ranks draw the same weights."""
    gen = torch.Generator().manual_seed(0)
    n = EXPERTS // RANKS
    w13 = torch.randint(0, 255, (EXPERTS, 4, HIDDEN), generator=gen).to(torch.uint8)
    w2 = torch.randint(0, 255, (EXPERTS, 2, HIDDEN), generator=gen).to(torch.uint8)
    local = slice(rank * n, (rank + 1) * n)
    scale = torch.randint(0, 255, (2, EXPERTS, 4), generator=gen).to(torch.uint8)
    w13, w2 = w13[local].clone(), w2[local].clone()
    w13_scale, w2_scale = (s[local].clone() for s in scale)
    empty = torch.empty(0, dtype=torch.uint8)
    if preshuffled:
        experts = SimpleNamespace(
            a4w4_weights=(w13, w2, w13_scale, w2_scale),
            native_dropped=True,
            w13_weight=empty,
            w2_weight=empty,
        )
    else:
        experts = SimpleNamespace(
            w13_weight=w13,
            w2_weight=w2,
            w13_weight_scale=w13_scale,
            w2_weight_scale=w2_scale,
        )
    router = torch.randn(HIDDEN, EXPERTS, generator=gen)
    # The first rank's experts draw most of the rows.
    bias = torch.linspace(4.0, -4.0, EXPERTS)
    return SimpleNamespace(
        experts=experts,
        num_local_experts=n,
        router=SimpleNamespace(weight=router),
        expert_bias=bias,
        expert_load=torch.zeros(EXPERTS, dtype=torch.int32),
        expert_load_verify=torch.zeros(EXPERTS, dtype=torch.int32),
        slot_experts=None,
    )


def _forward(moe, rank: int, x: torch.Tensor, prefill: bool = True) -> torch.Tensor:
    ids = (x @ moe.router.weight + moe.expert_bias).topk(TOPK, dim=-1).indices
    n = moe.num_local_experts
    flat = ids.reshape(-1)
    if prefill:
        if moe.expert_load is not None:
            moe.expert_load += torch.bincount(flat, minlength=EXPERTS).int()
    else:  # the finalize kernel: this rank's experts only
        local = flat[flat // n == rank]
        moe.expert_load_verify += torch.bincount(local, minlength=EXPERTS).int()
    weights = getattr(moe.experts, "a4w4_weights", None) or (
        moe.experts.w13_weight,
        moe.experts.w2_weight,
        moe.experts.w13_weight_scale,
        moe.experts.w2_weight_scale,
    )
    out = torch.zeros(x.shape[0], dtype=torch.int64)
    for row, routed in enumerate(ids.tolist()):
        for e in routed:
            if e // n == rank:
                out[row] += sum(
                    int(w[e % n].sum()) * 7**k for k, w in enumerate(weights)
                )
    dist.all_reduce(out)
    return out


def _batch(tokens: int, mode=ForwardMode.EXTEND):
    return SimpleNamespace(input_ids=torch.zeros(tokens), forward_mode=mode)


def _init_rank(rank: int, port: int):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=RANKS
    )
    group = SimpleNamespace(
        rank_in_group=rank, ranks=list(range(RANKS)), device_group=None
    )
    return SimpleNamespace(
        tp_group=group,
        attn_dp_size=1,
        moe_ep_size=RANKS,
        moe_ep_rank=rank,
        tp_size=RANKS,
        tp_rank=rank,
        pp_rank=0,
    )


def _run_rank(rank: int, port: int, preshuffled: bool, prefill_first: bool):
    parallel = _init_rank(rank, port)
    gen = torch.Generator().manual_seed(1)
    prompt = torch.randn(256, HIDDEN, generator=gen)
    # Decode rows route differently from the prompt's.
    decode = torch.randn(256, HIDDEN, generator=gen) - 0.7
    with (
        mock.patch.object(ep, "get_parallel", lambda: parallel),
        mock.patch.object(torch.cuda, "synchronize", lambda: None),
        mock.patch.object(triton_load_watch, "_serving_started", True),
    ):
        moe = _moe(rank, preshuffled)
        n = moe.num_local_experts
        placement = ep.ExpertPlacement([moe], local_rows=True)
        placement.on_forward_start()
        address = moe.router.weight.data_ptr()

        def heaviest(x):
            ids = (x @ moe.router.weight + moe.expert_bias).topk(TOPK, dim=-1).indices
            return int(torch.bincount(ids.reshape(-1) // n, minlength=RANKS).max())

        want = _forward(moe, rank, prompt), _forward(moe, rank, decode, prefill=False)
        load = heaviest(prompt)
        if prefill_first:
            weight = moe.router.weight.clone()
            placement.on_forward_end(_batch(ep.MIN_TOKENS - 1))
            assert not placement.placed and torch.equal(moe.router.weight, weight)
            placement.on_forward_end(_batch(1 << 13))
            assert placement.placed and not placement.done
            assert heaviest(prompt) < load
            # Its counts follow the experts; the other batches' start again.
            ids = (prompt @ moe.router.weight + moe.expert_bias).topk(TOPK).indices
            counts = torch.bincount(ids.reshape(-1), minlength=EXPERTS)
            assert torch.equal(moe.expert_load, counts.int())
            assert not moe.expert_load_verify.any()
            _forward(moe, rank, decode, prefill=False)
        else:
            moe.expert_load.zero_()

        load = heaviest(decode)
        weight = moe.router.weight.clone()
        placement.on_forward_end(_batch(ep.MIN_VERIFY_ROWS - 1, ForwardMode.DECODE))
        assert not placement.done and torch.equal(moe.router.weight, weight)
        placement.on_forward_end(_batch(1, ForwardMode.TARGET_VERIFY))
        assert placement.done and moe.expert_load is None
        assert heaviest(decode) <= load
        if not prefill_first:
            assert heaviest(decode) < load

        assert moe.router.weight.data_ptr() == address
        assert torch.equal(_forward(moe, rank, prompt), want[0])
        assert torch.equal(_forward(moe, rank, decode, prefill=False), want[1])
    dist.destroy_process_group()


_PREFIX = "model.language_model.layers.0.mlp"
_STACKS = {
    "w13_weight": "gate_up_proj",
    "w2_weight": "down_proj",
    "w13_weight_scale": "w13_weight_scale",
    "w2_weight_scale": "w2_weight_scale",
}


def _checkpoint(seed: int) -> dict[str, torch.Tensor]:
    """Per-expert tensors with the expert first, the router as [experts, hidden]."""
    gen = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randint(0, 255, shape, generator=gen).to(torch.uint8)
    return dict(
        w13_weight=draw(EXPERTS, 4, HIDDEN),
        w2_weight=draw(EXPERTS, 2, HIDDEN),
        w13_weight_scale=draw(EXPERTS, 4, 2),
        w2_weight_scale=draw(EXPERTS, 2, 2),
        router=torch.randn(EXPERTS, HIDDEN, generator=gen),
        bias=torch.randn(EXPERTS, generator=gen),
    )


def _single_expert(ckpt: dict[str, torch.Tensor], expert: int):
    prefix = f"{_PREFIX}.experts.{expert}"
    for suffix in ("weight", "weight_scale"):
        gate, up = ckpt[f"w13_{suffix}"][expert].chunk(2)
        yield f"{prefix}.gate_proj.{suffix}", gate
        yield f"{prefix}.up_proj.{suffix}", up
        yield f"{prefix}.down_proj.{suffix}", ckpt[f"w2_{suffix}"][expert]


def _loadable_model(rank: int, ckpt: dict[str, torch.Tensor]):
    """The model's real ``load_weights`` over one small MoE layer in checkpoint order."""
    from sglang.srt.rocm_muse_spark.model import MuseSparkTextForCausalLM

    def module(**tensors):
        m = nn.Module()
        for name, t in tensors.items():
            m.register_parameter(name, nn.Parameter(t.clone(), requires_grad=False))
        return m

    n = EXPERTS // RANKS
    moe = nn.Module()
    moe.experts = module(**{k: ckpt[k][rank * n : (rank + 1) * n] for k in _STACKS})
    moe.router = module(weight=ckpt["router"].t().contiguous())
    moe.register_buffer("expert_bias", ckpt["bias"].clone())
    moe.num_local_experts, moe.slot_experts = n, None
    for name in ("expert_load", "expert_load_verify"):
        counts = torch.zeros(EXPERTS, dtype=torch.int32)
        moe.register_buffer(name, counts, persistent=False)
    layer = nn.Module()
    layer.mlp = moe
    text = nn.Module()
    text.layers = nn.ModuleList([layer])
    wrapper = nn.Module()
    wrapper.language_model = text
    # MuseSparkModel reads through to the text model like this.
    object.__setattr__(wrapper, "layers", text.layers)

    class Model(MuseSparkTextForCausalLM):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(
                num_local_experts=EXPERTS, tie_word_embeddings=False
            )
            self.requant_nvfp4_experts = self.nvfp4_checkpoint = False
            self._nvfp4_pending = {}
            self.model = wrapper

        def post_load_weights(self):
            pass

    return Model(), moe


def _update_rank(rank: int, port: int, shards: str):
    parallel = _init_rank(rank, port)
    n = EXPERTS // RANKS
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.model_loader import loader
    from sglang.srt.rocm_muse_spark import model as muse_model

    with (
        mock.patch.object(ep, "get_parallel", lambda: parallel),
        mock.patch.object(muse_model, "get_parallel", lambda: parallel),
        mock.patch.object(loader, "get_parallel", lambda: parallel),
        mock.patch.object(torch.cuda, "synchronize", lambda: None),
        mock.patch.object(triton_load_watch, "_serving_started", True),
    ):
        ckpt = _checkpoint(0)
        model, moe = _loadable_model(rank, ckpt)
        loader.ShardedStateLoader.save_model(model, shards)

        def check(owner: list[int]):
            """Every slot holds all tensors of the expert that moved there."""
            mine = owner[rank * n : (rank + 1) * n]
            for name in _STACKS:
                want = ckpt[name][mine]
                assert torch.equal(getattr(moe.experts, name), want), name
            assert torch.equal(moe.router.weight, ckpt["router"][owner].t())
            assert torch.equal(moe.expert_bias, ckpt["bias"][owner])

        def place(prompt_load, decode_load):
            """Both moves; the owner of each slot, read off the moved bias."""
            before = moe.expert_bias.tolist()
            placement = ep.ExpertPlacement([moe], local_rows=True)
            placement.on_forward_start()
            owners = []
            for load, tokens, mode in (
                (prompt_load, ep.MIN_TOKENS, ForwardMode.EXTEND),
                (decode_load, ep.MIN_VERIFY_ROWS, ForwardMode.DECODE),
            ):
                counts = load[owners[-1]] if owners else load
                if mode == ForwardMode.EXTEND:
                    moe.expert_load.copy_(counts)
                else:
                    mine = slice(rank * n, (rank + 1) * n)
                    moe.expert_load_verify[mine] = counts[mine]
                placement.on_forward_end(_batch(tokens, mode))
                owners.append([before.index(b) for b in moe.expert_bias.tolist()])
            assert placement.placed and placement.done
            assert owners[0] != list(range(EXPERTS)) and owners[1] != owners[0]
            return owners[1]

        def update(new: dict[str, torch.Tensor], names):
            model.load_weights(names)
            ckpt.update(new)

        ramp = torch.arange(EXPERTS, 0, -1, dtype=torch.int32) * 100
        owner = place(ramp, ramp[torch.arange(EXPERTS) ^ 5])
        check(owner)
        for round_ in range(2):
            new = _checkpoint(10 * round_ + 1)
            moved = next(e for s, e in enumerate(owner) if s // n != e // n)
            for expert in (moved, owner.index(moved), 0, EXPERTS - 1):
                changed = {k: ckpt[k].clone() for k in _STACKS}
                for k in _STACKS:
                    changed[k][expert] = new[k][expert]
                update(changed, _single_expert(new, expert))
                check(owner)
            for k, name in _STACKS.items():
                update({k: new[k]}, [(f"{_PREFIX}.experts.{name}", new[k])])
                check(owner)
            new = _checkpoint(10 * round_ + 2)
            router = [(f"{_PREFIX}.gate.weight", new["router"])]
            update({"router": new["router"]}, router)
            check(owner)
            bias = [(f"{_PREFIX}.gate.e_score_correction_bias", new["bias"])]
            update({"bias": new["bias"]}, bias)
            check(owner)
            try:
                cut = new["w2_weight"][:n]
                model.load_weights([(f"{_PREFIX}.experts.down_proj", cut)])
            except RuntimeError as e:
                assert "stack of all experts" in str(e)
            else:
                raise AssertionError("a stack cut to one rank was accepted")
            check(owner)
            if round_ == 0:
                # Placement starts over after a reload: its moves add to the earlier ones.
                moe.expert_load = torch.zeros(EXPERTS, dtype=torch.int32)
                moe.expert_load_verify.zero_()
                again = place(ramp, ramp[torch.arange(EXPERTS) ^ 5])
                owner = [owner[s] for s in again]
                check(owner)

        # A failed disk update rolls back to the shards, which are in checkpoint order.
        model._sharded_padded_weights = {}
        config = SimpleNamespace(model_path=shards, revision=None, is_lm_only=False)
        loader.ShardedStateLoader(LoadConfig()).reload_weights(model, config)
        ckpt = _checkpoint(0)
        check(list(range(EXPERTS)))
        new = _checkpoint(30)
        for k in _STACKS:
            ckpt[k][moved] = new[k][moved]
        model.load_weights(_single_expert(new, moved))
        check(list(range(EXPERTS)))
    dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestMuseExpertPlacementLocalRows(CustomTestCase):
    def test_output_is_kept(self):
        for preshuffled in (False, True):
            for prefill_first in (False, True):
                with self.subTest(preshuffled=preshuffled, prefill_first=prefill_first):
                    fork_ranks(
                        _run_rank,
                        args=(_free_port(), preshuffled, prefill_first),
                        nprocs=RANKS,
                    )

    def test_partial_updates_reach_the_moved_experts(self):
        # Importing the model reads the GPU's properties, which a forked child cannot do.
        with tempfile.TemporaryDirectory() as shards:
            torch.multiprocessing.spawn(
                _update_rank, args=(_free_port(), shards), nprocs=RANKS
            )

    def test_the_first_served_forward_counts_and_dummy_rows_do_not(self):
        for reloaded in (False, True):
            with self.subTest(reloaded=reloaded):
                moe = _moe(0, preshuffled=False)
                placement = ep.ExpertPlacement([moe], local_rows=True)
                with (
                    mock.patch.object(placement, "rebalance") as rebalance,
                    mock.patch.object(triton_load_watch, "_serving_started", reloaded),
                ):
                    # Graph capture calls the model alone; a sizing probe is a whole forward.
                    moe.expert_load += 7
                    moe.expert_load_verify += 7
                    if not reloaded:
                        placement.on_forward_start()
                        placement.on_forward_end(_batch(ep.MIN_TOKENS))
                        rebalance.assert_not_called()
                        self.assertEqual(placement.tokens, 0)
                        triton_load_watch.mark_serving_started()
                    placement.on_forward_start()
                    self.assertFalse(moe.expert_load.any())
                    self.assertFalse(moe.expert_load_verify.any())
                    moe.expert_load += 3
                    placement.on_forward_end(_batch(ep.MIN_TOKENS))
                    rebalance.assert_called_once_with()
                    placement.on_forward_start()
                    self.assertEqual(moe.expert_load.tolist(), [3] * EXPERTS)


if __name__ == "__main__":
    unittest.main()
