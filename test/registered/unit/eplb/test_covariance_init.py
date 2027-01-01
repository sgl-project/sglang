import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from sglang.srt.eplb.covariance_init import _compute_probe_grams, _solve_layer
from sglang.srt.eplb.expert_location import compute_initial_expert_location_metadata
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _check_ranks(rank, path, expected):
    dist.init_process_group(
        "gloo", init_method=f"file://{path}/store", rank=rank, world_size=2
    )
    for online, folder in ((False, "single"), (True, "indexed")):
        config = SimpleNamespace(
            model_path=path / (folder if rank == 0 else "missing"),
            hf_config=SimpleNamespace(
                architectures=["Qwen3MoeForCausalLM"],
                num_hidden_layers=5,
                num_experts=8,
            ),
            quantization=None,
            model_impl="auto",
        )
        with (
            get_context().override_server_args(
                device="cpu",
                tp_size=2,
                ep_size=2,
                init_expert_location="covariance",
                ep_dispatch_algorithm="dynamic",
                enable_eplb=online,
            ),
            get_parallel().override(
                moe_ep_group=SimpleNamespace(cpu_group=dist.group.WORLD, world_size=2)
            ),
        ):
            meta = compute_initial_expert_location_metadata(config, rank)
            torch.testing.assert_close(meta.physical_to_logical_map_cpu, expected)
            inverse = meta.logical_to_all_physical_map[:, :, 0]
            torch.testing.assert_close(
                expected.gather(1, inverse), torch.arange(8).expand(5, 8)
            )
    dist.destroy_process_group()


class TestCovarianceInit(CustomTestCase):
    def test_rectified_probes(self):
        gates = torch.randn(3, 8, 16, generator=torch.Generator().manual_seed(13))
        centered = gates.numpy() - gates.numpy().mean(axis=1, keepdims=True)
        unit = centered / np.linalg.norm(centered, axis=2, keepdims=True)
        for g, u in zip(_compute_probe_grams(list(gates), "cpu").numpy(), unit):
            scale = np.sqrt(g.diagonal())
            np.testing.assert_allclose(
                g / np.outer(scale, scale),
                np.corrcoef(np.maximum(0, u @ unit.reshape(-1, 16).T)),
                atol=1e-6,
            )

    def test_dispersion(self):
        gates = torch.eye(4).repeat_interleave(4, dim=0)
        gram = _compute_probe_grams([gates], "cpu")[0].numpy()
        order = _solve_layer(gram, 4, 0)

        def cost(layout):
            return sum(gram[np.ix_(rank, rank)].sum() for rank in layout.reshape(4, 4))

        self.assertLess(cost(order), cost(np.arange(16)))
        np.testing.assert_array_equal(np.sort(order), np.arange(16))

    def test_distributed_placement(self):
        keys = [
            "layers.1.ffn.gate.weight",
            "language_model.model.layers.2.block_sparse_moe.gate.weight",
            "model.llm.layers.4.mlp.gate.weight",
        ]
        gates = torch.randn(3, 8, 16, generator=torch.Generator().manual_seed(9))
        expected = torch.arange(8).repeat(5, 1)
        for layer, gram in zip([1, 2, 4], _compute_probe_grams(list(gates), "cpu")):
            expected[layer] = torch.from_numpy(_solve_layer(gram.numpy(), 2, layer))
        weights = dict(zip(keys, gates))
        weights[keys[2]] = torch.cat([gates[2], torch.full((2, 16), 1000.0)])
        weights["model.layers.0.mlp.gate_proj.weight"] = gates[0].clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "single").mkdir()
            save_file(weights, path / "single" / "model.safetensors")
            folder = path / "indexed"
            folder.mkdir()
            files = {}
            for i, (key, value) in enumerate(weights.items()):
                files[key] = f"{i}.safetensors"
                save_file({key: value}, folder / files[key])
            (folder / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": files})
            )
            fork_ranks(_check_ranks, args=(path, expected), nprocs=2)


if __name__ == "__main__":
    unittest.main()
