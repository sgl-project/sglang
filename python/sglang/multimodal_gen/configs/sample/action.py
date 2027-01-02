# SPDX-License-Identifier: Apache-2.0

import argparse
import dataclasses
import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.sampling_params import (
    SamplingParams,
    _sanitize_filename,
)
from sglang.multimodal_gen.configs.task_type import DataType, ModelTaskType
from sglang.multimodal_gen.configs.utils import expand_path_fields
from sglang.multimodal_gen.runtime.utils.argparse import StoreBoolean

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


@dataclass
class ActionSamplingParams:
    """Sampling parameters for policies that generate continuous actions."""

    supports_action_sessions: ClassVar[bool] = False
    # Model-owned records that may appear in Req.extra on the worker wire.
    request_extra_types: ClassVar[tuple[type, ...]] = ()
    data_type: DataType = DataType.ACTION
    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    request_id: str | None = field(default=None, metadata={"batch_sig_exclude": True})
    prompt: str | list[str] | None = field(
        default="", metadata={"batch_sig_exclude": True}
    )
    num_outputs_per_prompt: int = 1
    allow_dynamic_batching: bool | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    seed: int | list[int] = field(default=42, metadata={"batch_sig_exclude": True})
    generator_device: str | None = None
    num_inference_steps: int = 10
    # Latency budget from scheduler arrival; used by segmented action and fleet scheduling.
    deadline_ms: float | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    # Remaining buffered action duration on the robot at request arrival; used by
    # buffer-aware fleet scheduling.
    buffer_remaining_ms: float | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )

    output_path: str | None = field(default=None, metadata={"batch_sig_exclude": True})
    output_file_name: str | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    save_output: bool = False
    return_file_paths_only: bool = False

    profile: bool = field(default=False, metadata={"batch_sig_exclude": True})
    num_profiled_timesteps: int = field(default=5, metadata={"batch_sig_exclude": True})
    profile_all_stages: bool = field(
        default=False, metadata={"batch_sig_exclude": True}
    )
    debug: bool = field(default=False, metadata={"batch_sig_exclude": True})
    perf_dump_path: str | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    suppress_logs: bool = field(default=False, metadata={"batch_sig_exclude": True})

    enable_sequence_shard: bool | None = None
    max_sequence_length: int | None = None
    no_override_protected_fields: bool = field(
        default=False, metadata={"batch_sig_exclude": True}
    )

    def __post_init__(self) -> None:
        self.data_type = DataType.ACTION
        self._validate()

        env_steps = envs.SGLANG_TEST_NUM_INFERENCE_STEPS
        if env_steps is not None and self.num_inference_steps is not None:
            self.num_inference_steps = env_steps

    build_request_extra = SamplingParams.build_request_extra
    request_task = SamplingParams.request_task

    def apply_request_extra(self, req: Any) -> None:
        req.extra.update(self.build_request_extra())
        if self.supports_action_sessions:
            session_id = req.extra["vla"]["observation"].get("session_id")
            if session_id is not None:
                req.realtime_session_id = f"action/{session_id}"
                req.extra["action_session"] = True

    def _validate(self):
        if self.allow_dynamic_batching is not None and not isinstance(
            self.allow_dynamic_batching, bool
        ):
            raise ValueError("allow_dynamic_batching must be a boolean")
        if (
            not isinstance(self.num_outputs_per_prompt, int)
            or self.num_outputs_per_prompt <= 0
        ):
            raise ValueError(
                "num_outputs_per_prompt must be a positive int, "
                f"got {self.num_outputs_per_prompt!r}"
            )

        if isinstance(self.seed, list):
            if not self.seed:
                raise ValueError("seed list must not be empty")
            for seed in self.seed:
                if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                    raise ValueError(
                        f"seed list must contain non-negative ints, got {self.seed!r}"
                    )
        elif (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError(
                f"seed must be a non-negative int or list of ints, got {self.seed!r}"
            )

        if (
            not isinstance(self.num_inference_steps, int)
            or self.num_inference_steps <= 0
        ):
            raise ValueError(
                "num_inference_steps must be a positive int, "
                f"got {self.num_inference_steps!r}"
            )

        if self.deadline_ms is not None and (
            isinstance(self.deadline_ms, bool)
            or not isinstance(self.deadline_ms, (int, float))
            or not math.isfinite(self.deadline_ms)
            or self.deadline_ms <= 0
        ):
            raise ValueError(
                f"deadline_ms must be a positive number, got {self.deadline_ms!r}"
            )

        if self.buffer_remaining_ms is not None and (
            isinstance(self.buffer_remaining_ms, bool)
            or not isinstance(self.buffer_remaining_ms, (int, float))
            or not math.isfinite(self.buffer_remaining_ms)
            or self.buffer_remaining_ms <= 0
        ):
            raise ValueError(
                "buffer_remaining_ms must be a positive number, "
                f"got {self.buffer_remaining_ms!r}"
            )

        if self.generator_device not in (None, "cuda", "musa", "cpu"):
            raise ValueError(
                "generator_device must be one of None, 'cuda', 'musa', or 'cpu', "
                f"got {self.generator_device!r}"
            )

    def _validate_with_pipeline_config(self, pipeline_config):
        task_type = pipeline_config.resolve_task_type(self.task_type)
        if not task_type.is_action_gen():
            raise ValueError(
                f"ActionSamplingParams requires an ACTION pipeline, got {task_type.name}"
            )

    def _adjust(self, server_args: "ServerArgs"):
        expand_path_fields(self)
        self._validate_with_pipeline_config(server_args.pipeline_config)
        self.data_type = DataType.ACTION
        self.return_file_paths_only = False
        if self.output_path is None and server_args.output_path is not None:
            self.output_path = server_args.output_path
        if self.output_path is None:
            self.save_output = False
        if self.save_output and not server_args.comfyui_mode:
            self._set_output_file_name()

    def _set_output_file_ext(self):
        if self.output_file_name and not self.output_file_name.endswith(".json"):
            self.output_file_name = f"{self.output_file_name}.json"

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "action"
        self.output_file_name = _sanitize_filename(self.output_file_name)
        self._set_output_file_ext()

    def output_file_path(self):
        if self.output_path is None or self.output_file_name is None:
            return None
        return os.path.join(self.output_path, self.output_file_name)

    def _merge_with_user_params(
        self,
        user_params: "ActionSamplingParams",
        explicit_fields: set[str] | None = None,
    ):
        if user_params is None:
            return

        predefined_fields = set(type(self).__annotations__.keys())
        allow_override_protected = not user_params.no_override_protected_fields
        for field_info in dataclasses.fields(user_params):
            field_name = field_info.name
            user_value = getattr(user_params, field_name)
            if field_info.default is not dataclasses.MISSING:
                default_class_value = field_info.default
            elif field_info.default_factory is not dataclasses.MISSING:
                default_class_value = field_info.default_factory()
            else:
                default_class_value = dataclasses.MISSING

            if explicit_fields is not None:
                is_user_modified = field_name in explicit_fields
            else:
                is_user_modified = user_value != default_class_value
            is_protected_field = field_name in predefined_fields
            if is_user_modified and (
                allow_override_protected or not is_protected_field
            ):
                setattr(self, field_name, user_value)

        if explicit_fields is not None:
            self._explicit_fields = set(explicit_fields)
        self.__post_init__()

    @staticmethod
    def add_cli_args(parser: Any) -> Any:
        def add_argument(*name_or_flags, **kwargs):
            kwargs.setdefault("default", argparse.SUPPRESS)
            return parser.add_argument(*name_or_flags, **kwargs)

        add_argument(
            "--prompt",
            type=str,
            nargs="+",
            help="Language instruction(s) for the action policy.",
        )
        add_argument(
            "--num-inference-steps",
            type=int,
            help="Number of action denoising steps.",
        )
        add_argument(
            "--num-outputs-per-prompt",
            type=int,
            help="Number of candidate actions to generate per observation.",
        )
        add_argument(
            "--seed",
            type=int,
            nargs="+",
            help="Random seed for action noise generation.",
        )
        add_argument(
            "--generator-device",
            type=str,
            choices=["cuda", "musa", "cpu"],
            help="Device for random generator. Default: use the model-specific setting.",
        )
        add_argument(
            "--profile",
            action="store_true",
            help="Enable torch profiler for action denoising.",
        )
        add_argument(
            "--num-profiled-timesteps",
            type=int,
            help="Number of denoising timesteps to profile after warmup.",
        )
        add_argument(
            "--profile-all-stages",
            action="store_true",
            dest="profile_all_stages",
            help="Used with --profile, profile all pipeline stages.",
        )
        add_argument("--debug", action="store_true")
        add_argument(
            "--enable-sequence-shard",
            action=StoreBoolean,
            help="Enable sequence dimension shard with sequence parallelism.",
        )
        add_argument(
            "--max-sequence-length",
            type=int,
            help="Maximum prefix sequence length.",
        )
        add_argument(
            "--no-override-protected-fields",
            action="store_true",
            help="If set, disallow user params to override subclass-defined fields.",
        )
        return parser

    @classmethod
    def get_cli_args(cls, args: argparse.Namespace):
        sampling_params_fields = {attr.name for attr in dataclasses.fields(cls)}
        args_attrs = set(vars(args).keys())
        attrs = sampling_params_fields & args_attrs
        cli_args = {
            attr: getattr(args, attr)
            for attr in attrs
            if hasattr(args, attr) and getattr(args, attr) is not None
        }
        if isinstance(cli_args.get("seed"), list) and len(cli_args["seed"]) == 1:
            cli_args["seed"] = cli_args["seed"][0]
        return cli_args
