# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Disk-only weight updater adapter for the native MLX backend."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner

_DISK_ONLY_TRANSPORTS = frozenset({"disk"})


class MlxWeightUpdater:
    """Runner-side weight updater exposing only local disk checkpoint reloads."""

    supported_weight_update_transports = _DISK_ONLY_TRANSPORTS

    def __init__(self, mlx_runner: Optional[MlxModelRunner] = None) -> None:
        self.mlx_runner = mlx_runner

    def bind_runner(self, mlx_runner: MlxModelRunner) -> None:
        self.mlx_runner = mlx_runner

    @staticmethod
    def unsupported_transport_message(operation: str) -> str:
        return (
            f"Native MLX backend supports only update_weights_from_disk; "
            f"{operation} is not supported."
        )

    def get_model(self):
        return self.mlx_runner.model if self.mlx_runner is not None else None

    def load_rejection(self, op: str) -> Optional[str]:
        if op == "update_weights_from_disk":
            return None
        return self.unsupported_transport_message(op)

    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: Optional[str] = None,
        recapture_cuda_graph: bool = False,
        **kwargs,
    ) -> Tuple[bool, str]:
        del recapture_cuda_graph, kwargs
        if self.mlx_runner is None:
            return False, "MLX model runner is not initialized."
        return self.mlx_runner.update_weights_from_disk(
            model_path=model_path,
            load_format=load_format,
        )

    def init_weights_update_group(self, *args, **kwargs) -> Tuple[bool, str]:
        return False, self.unsupported_transport_message("init_weights_update_group")

    def destroy_weights_update_group(self, *args, **kwargs) -> Tuple[bool, str]:
        return False, self.unsupported_transport_message("destroy_weights_update_group")

    def receive_weights_from_distributed(self, *args, **kwargs):
        raise RuntimeError(
            self.unsupported_transport_message("update_weights_from_distributed")
        )

    def load_weights_from_distributed(self, *args, **kwargs) -> Tuple[bool, str]:
        return False, self.unsupported_transport_message(
            "update_weights_from_distributed"
        )

    def update_weights_from_tensor(self, *args, **kwargs) -> Tuple[bool, str]:
        return False, self.unsupported_transport_message("update_weights_from_tensor")

    def update_weights_from_ipc(self, *args, **kwargs) -> Tuple[bool, str]:
        return False, self.unsupported_transport_message("update_weights_from_ipc")

    def begin_weight_update(self, *args, **kwargs) -> None:
        raise RuntimeError(self.unsupported_transport_message("begin_weight_update"))

    def end_weight_update(self, *args, **kwargs) -> Optional[str]:
        return self.unsupported_transport_message("end_weight_update")
