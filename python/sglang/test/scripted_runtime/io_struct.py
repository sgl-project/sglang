from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any, Tuple, Union

import msgspec


class RunScript(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    fn_path: str
    args: Tuple[Any, ...] = ()


class Shutdown(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    pass


class HookReady(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    pass


class ScriptSucceeded(
    msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True
):
    pass


class ScriptFailed(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    traceback: str


@dataclass(frozen=True, slots=True)
class OutOfBandError:
    traceback: str

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_json(cls, text: str) -> OutOfBandError:
        return cls(**json.loads(text))


ScriptedCommand = Union[RunScript, Shutdown]
ScriptedReply = Union[HookReady, ScriptSucceeded, ScriptFailed]
