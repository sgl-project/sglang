# SPDX-License-Identifier: Apache-2.0
"""Private parent-to-child configuration, loaded after the platform is active.

Only the launching process supplies bindings. Never use this codec on a socket.
"""

import importlib
import sys
from dataclasses import is_dataclass
from enum import Enum
from pathlib import Path
from types import FunctionType, SimpleNamespace

import addict
import msgspec
import torch

from sglang.srt.utils.media_wire import MediaDecoder, MediaEncoder


class ConfigEncoder(MediaEncoder):
    def __init__(self):
        super().__init__()
        self.bindings = {}

    def register(self, obj):
        key = (obj.__module__, obj.__qualname__)
        if "<locals>" in key[1]:
            raise TypeError("Worker configuration requires module-level bindings")
        return self.bindings.setdefault(key, len(self.bindings))

    def pack(self, obj):
        if type(obj) is addict.Dict:
            # attention options support attribute access in the worker
            return ["attention_options", self.pack(dict(obj))]
        if type(obj).__qualname__ == "_DefaultTokenizerName":
            return ["default_tokenizer"]
        # An instance exists only once its module is imported, so this check does
        # not import diffusers in a launcher that has none.
        diffusers_images = sys.modules.get("diffusers.image_processor")
        if type(obj) is getattr(diffusers_images, "VaeImageProcessor", None):
            return ["vae_processor", self.pack(dict(obj.config))]
        if isinstance(obj, Enum):
            self.register(type(obj))
        if isinstance(obj, (type, FunctionType)):
            return ["binding", self.register(obj)]
        if isinstance(obj, Path):
            return ["path", str(obj)]
        if isinstance(obj, SimpleNamespace):
            return ["namespace", self.pack(vars(obj))]
        return super().pack(obj)

    def pack_buffer(self, obj):
        if not isinstance(obj, torch.Tensor) or obj.device.type != "cpu":
            raise TypeError("Worker configuration requires CPU tensors")
        return [
            "config_tensor",
            self.register(type(obj)),
            obj.requires_grad,
            super().pack_buffer(obj),
        ]

    def pack_dataclass_fields(self, obj):
        if type(obj).__dictoffset__:
            return vars(obj)
        return super().pack_dataclass_fields(obj)

    def pack_record(self, obj):
        if is_dataclass(obj) or isinstance(obj, msgspec.Struct):
            self.register(type(obj))
        return super().pack_record(obj)


class ConfigDecoder(MediaDecoder):
    def __init__(self, bindings):
        # The private spawn spec supplies this table separately from the MessagePack data.
        self.bindings = []
        for module, name in bindings:
            obj = importlib.import_module(module)
            for part in name.split("."):
                obj = getattr(obj, part)
            self.bindings.append(obj)
        super().__init__(
            cls
            for cls in self.bindings
            if isinstance(cls, type)
            and (is_dataclass(cls) or issubclass(cls, (Enum, msgspec.Struct)))
        )

    def unpack_special(self, tag, args):
        if tag == "attention_options":
            (options,) = args
            return addict.Dict(self.unpack(options))
        if tag == "default_tokenizer":
            from sglang.multimodal_gen.configs.pipeline_configs.pi05 import (
                _DEFAULT_TOKENIZER_NAME,
            )

            return _DEFAULT_TOKENIZER_NAME
        if tag == "vae_processor":
            from diffusers.image_processor import VaeImageProcessor

            return VaeImageProcessor.from_config(self.unpack(args[0]))
        if tag == "binding":
            return self.bindings[args[0]]
        if tag == "path":
            return Path(args[0])
        if tag == "namespace":
            return SimpleNamespace(**self.unpack(args[0]))
        if tag == "config_tensor":
            index, grad, packed = args
            cls = self.bindings[index]
            t = self.unpack(packed)
            if cls is torch.nn.Parameter:
                return torch.nn.Parameter(t, requires_grad=grad)
            if cls is not torch.Tensor:
                t = t.as_subclass(cls)
            return t.requires_grad_(grad)
        return super().unpack_special(tag, args)

    def restore(self, cls, data):
        if is_dataclass(cls) and cls.__dictoffset__:
            obj = object.__new__(cls)
            for key, value in data.items():
                object.__setattr__(obj, key, value)
            return obj
        return super().restore(cls, data)
