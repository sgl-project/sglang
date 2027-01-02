# SPDX-License-Identifier: Apache-2.0
"""Compare a model's weight layout with its ``load_weights``, on a small checkpoint.

A model test states a small config and the names and shapes of its checkpoint, and calls
``assert_same_weights`` for each build and rank that matters.
"""

import contextlib
import itertools
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.model_loader import loader
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.test.test_utils import CustomTestCase, published_topology

_RANGE = re.compile(r"\{(\d+)-(\d+)\}")


def random_checkpoint(shapes, dtype=torch.bfloat16):
    """Tensors by name. ``{0-3}`` in a name stands for each of these numbers.

    A value is a shape, a pair of shape and dtype, or a dict of these by the last part of
    the name.
    """
    random = torch.Generator().manual_seed(0)
    tensors = {}

    def add(name, value):
        if isinstance(value, dict):
            for leaf, inner in value.items():
                add(f"{name}.{leaf}", inner)
            return
        shape, kind = value if isinstance(value[0], tuple) else (value, dtype)
        if kind == torch.float8_e8m0fnu:
            # Scales near one, as every other code is far too large or too small.
            codes = torch.randint(118, 126, shape, dtype=torch.uint8, generator=random)
            tensors[name] = codes.view(kind)
        elif kind == torch.int8:
            tensors[name] = torch.randint(
                -128, 128, shape, dtype=kind, generator=random
            )
        else:
            tensors[name] = torch.randn(shape, generator=random).to(kind)

    for pattern, value in shapes.items():
        ranges = [range(int(a), int(b) + 1) for a, b in _RANGE.findall(pattern)]
        for numbers in itertools.product(*ranges):
            left = iter(numbers)
            add(_RANGE.sub(lambda _: str(next(left)), pattern), value)
    return tensors


def _group(rank, size):
    """A process group without its other processes."""
    return SimpleNamespace(
        world_size=size,
        rank_in_group=rank,
        is_first_rank=rank == 0,
        is_last_rank=rank == size - 1,
        cpu_group=None,
        barrier=lambda: None,
    )


@contextlib.contextmanager
def one_rank(*, rank=0, size=1, ep_size=1, stage=0, stages=1, fused_shared=False):
    """One rank of a server, without process groups or a GPU."""
    tp_group = _group(rank, size)
    shared = SharedExpertsConfig(num_fused_shared_experts=int(fused_shared))
    with (
        published_topology(tp_size=size, ep_size=ep_size, ranks={"world_rank": rank}),
        get_parallel().override(
            tp_group=tp_group,
            attn_tp_group=tp_group,
            moe_tp_group=_group(get_parallel().moe_tp_rank, size // ep_size),
            moe_ep_group=_group(get_parallel().moe_ep_rank, ep_size),
            pp_group=_group(stage, stages),
            pp_size=stages,
            pp_rank=stage,
        ),
        get_model().override(shared_experts=shared),
        patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
        # DeepSeek's scaled position tables ask for an accelerator. A CPU runner has none.
        patch(
            "sglang.srt.layers.rotary_embedding.rope_variant.get_device",
            return_value="cpu",
        ),
    ):
        yield


class WeightLayoutTestCase(CustomTestCase):
    def assert_same_weights(self, model_class, model_config, checkpoint=None):
        """Both paths leave the same bytes in every tensor that the model holds, also in
        those that its hooks derive, and the same links between its modules. Returns the
        tensors, and the files that the layout read.

        ``checkpoint`` replaces the file in the model's directory.
        """
        expected, _ = self._load(model_class, model_config, checkpoint, layout=False)
        # A silent fallback would compare load_weights with itself.
        with patch.object(
            model_class, "load_weights", side_effect=AssertionError("fell back")
        ):
            actual, files = self._load(
                model_class, model_config, checkpoint, layout=True
            )
        self.assertEqual(_links(expected), _links(actual))
        expected, actual = _contents(expected), _contents(actual)
        names = sorted(expected.keys() | actual.keys())
        self.assertEqual([n for n in names if expected.get(n) != actual.get(n)], [])
        return actual, files

    def assert_refused(self, model_class, model_config, checkpoint, reason):
        """The layout stops the load before any weight is read."""
        with (
            patch.object(
                loader.DefaultModelLoader,
                "load_weights_only",
                side_effect=AssertionError("weights were read"),
            ),
            self.assertRaisesRegex(ValueError, reason),
        ):
            self._load(model_class, model_config, checkpoint, layout=True)

    def _load(self, model_class, model_config, checkpoint, *, layout):
        if checkpoint is not None:
            save_file(checkpoint, Path(model_config.model_path) / "model.safetensors")
        build = loader._initialize_model
        read = loader.buffered_multi_thread_safetensors_weights_iterator

        def build_poisoned(*args, **kwargs):
            # A parameter that a loader forgets must not pass as uninitialized memory.
            model = build(*args, **kwargs)
            for name, param in model.named_parameters():
                # FusedMoE compares an input scale with the 1 that it starts with.
                if not name.endswith("input_scale"):
                    param.data.fill_(-7)
            if isinstance(model, loader.SplitPostLoad):
                model.bind_runtime = partial(self._bind, model, model.bind_runtime)
            return model

        with (
            envs.SGLANG_ENABLE_DECLARATIVE_WEIGHT_LOADER.override(layout),
            patch.object(
                loader,
                "get_model_architecture",
                return_value=(model_class, model_class.__name__),
            ),
            patch.object(loader, "_initialize_model", build_poisoned),
            patch.object(
                loader, "buffered_multi_thread_safetensors_weights_iterator", wraps=read
            ) as reads,
        ):
            model = loader.DefaultModelLoader(LoadConfig()).load_model(
                model_config=model_config, device_config=DeviceConfig("cpu")
            )
        files = {Path(file).name for call in reads.mock_calls for file in call.args[0]}
        return model, files

    def _bind(self, model, bind_runtime):
        """The weights are finished by now, so binding adds and changes no tensor."""
        before = _contents(model)
        bind_runtime()
        self.assertTrue(_contents(model) == before)


def _links(model):
    """The modules that a module refers to beside its own children, by their names."""
    names = {module: name for name, module in model.named_modules()}
    return {
        f"{name}.{attribute}": names.get(value)
        for module, name in names.items()
        for attribute, value in vars(module).items()
        if isinstance(value, torch.nn.Module)
    }


def _contents(model):
    """The bytes of every tensor that the model holds, also as a plain attribute."""
    contents = {}
    for path, module in model.named_modules():
        held = {**vars(module), **module._parameters, **module._buffers}
        for name, value in held.items():
            values = value if isinstance(value, (list, tuple)) else (value,)
            for i, tensor in enumerate(values):
                if isinstance(tensor, torch.Tensor):
                    flat = tensor.detach().cpu().reshape(-1).contiguous()
                    contents[f"{path}.{name}[{i}]"] = (
                        tensor.dtype,
                        tuple(tensor.shape),
                        flat.view(torch.uint8).numpy().tobytes(),
                    )
    return contents
