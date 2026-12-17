from typing import Any

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.server_args import ServerArgs


class DllmConfig:
    def __init__(
        self,
        algorithm: str,
        algorithm_config: dict[str, Any],
        block_size: int,
        mask_id: int,
        max_running_requests: int,
        first_done_first_out_mode: bool = False,
        requires_separate_context_encoding: bool = False,
        capture_input_preparation: bool = False,
        delete_token_id: int | None = None,
        split_token_id: int | None = None,
        commits_verified_prefix: bool = False,
        fuse_bonus_draft: bool = False,
    ):
        self.algorithm = algorithm
        self.algorithm_config = algorithm_config
        self.block_size = block_size
        self.mask_id = mask_id
        self.max_running_requests = max_running_requests
        self.first_done_first_out_mode = first_done_first_out_mode
        self.requires_separate_context_encoding = requires_separate_context_encoding
        self.capture_input_preparation = capture_input_preparation
        self.delete_token_id = delete_token_id
        self.split_token_id = split_token_id
        self.commits_verified_prefix = commits_verified_prefix
        self.fuse_bonus_draft = fuse_bonus_draft

    def validate_request(self, req) -> str | None:
        from sglang.srt.dllm.algorithm import get_algorithm_cls

        return get_algorithm_cls(self.algorithm).validate_request(req)

    @staticmethod
    def from_server_args(
        server_args: ServerArgs,
    ):

        cfg = resolving_view(server_args)
        if cfg.dllm_algorithm is None:
            return None

        model_config = ModelConfig.from_server_args(
            server_args,
            model_path=cfg.model_path,
            model_revision=cfg.revision,
        )
        DLLM_PARAMS = {
            "LLaDA2MoeModelLM": {"block_size": 32, "mask_id": 156895},
            "SDARForCausalLM": {"block_size": 4, "mask_id": 151669},
            "SDARMoeForCausalLM": {"block_size": 4, "mask_id": 151669},
            "NemotronLabsSigmaModel": {
                "block_size": 32,
                "mask_id": -1,
                "algorithms": ("SigmaDiffusion", "SigmaSelfSpec"),
            },
            "DiffusionGemmaForBlockDiffusion": {
                "block_size": getattr(model_config.hf_config, "canvas_length", 256),
                "mask_id": -1,
                "algorithm": "Gemma4Renoise",
            },
        }

        architectures = getattr(model_config.hf_config, "architectures", None) or []
        if not architectures:
            raise RuntimeError("The model config does not declare an architecture")
        arch = architectures[0]
        # Other models may not define these diffusion config fields.
        if arch == "NemotronLabsDiffusionModel":
            mask_id = model_config.hf_config.mask_token_id
            vocab_size = model_config.vocab_size
            if isinstance(mask_id, bool) or not isinstance(mask_id, int):
                raise ValueError(
                    f"mask_token_id must be an integer token ID, got {mask_id!r}"
                )
            if vocab_size < 2:
                raise ValueError(
                    "NemotronLabsDiffusionModel requires vocab_size >= 2 so at "
                    f"least one non-mask token exists, got {vocab_size}"
                )
            if not 0 <= mask_id < vocab_size:
                raise ValueError(
                    "mask_token_id must be within the model vocabulary "
                    f"[0, {vocab_size}), got {mask_id}"
                )
            DLLM_PARAMS[arch] = {
                "block_size": model_config.hf_config.block_size,
                "mask_id": mask_id,
                "algorithm": "NemotronFastDiffuser",
            }
        if arch in DLLM_PARAMS:
            params = DLLM_PARAMS[arch]
            block_size = params["block_size"]
            mask_id = params["mask_id"]
        else:
            raise RuntimeError(f"Unknown diffusion LLM: {arch}")

        from sglang.srt.dllm.algorithm import get_algorithm_cls

        algorithm_cls = get_algorithm_cls(cfg.dllm_algorithm)
        required_algorithm = params.get("algorithm")
        if required_algorithm is not None and required_algorithm != cfg.dllm_algorithm:
            raise ValueError(
                f"{arch} requires the {required_algorithm} diffusion algorithm"
            )
        allowed_algorithms = params.get("algorithms")
        if allowed_algorithms and cfg.dllm_algorithm not in allowed_algorithms:
            raise ValueError(f"{arch} requires one of {', '.join(allowed_algorithms)}")
        if (
            algorithm_cls.supported_architectures
            and arch not in algorithm_cls.supported_architectures
        ):
            raise ValueError(
                f"{cfg.dllm_algorithm} does not support model architecture {arch}"
            )

        delete_token_id = None
        split_token_id = None
        if cfg.dllm_algorithm == "JointThresholdInDel":
            delete_token_id = getattr(model_config.hf_config, "delete_token_id", None)
            split_token_id = getattr(model_config.hf_config, "split_token_id", None)

            if delete_token_id is None or split_token_id is None:
                override_example = (
                    '{"delete_token_id": 156930, "split_token_id": 156931}'
                )
                raise RuntimeError(
                    "JointThresholdInDel is not supported for checkpoint "
                    f"{cfg.model_path!r}: the checkpoint must declare both "
                    "delete_token_id and split_token_id. Use a checkpoint with "
                    "explicit Insert/Delete support. If you are certain this "
                    "checkpoint was trained for Insert/Delete decoding, declare the "
                    "correct token IDs in config.json or pass them with "
                    "`--json-model-override-args "
                    f"'{override_example}'`. "
                    "Use the token IDs defined by your checkpoint."
                )

            vocab_size = model_config.vocab_size
            for token_name, token_id in (
                ("delete_token_id", delete_token_id),
                ("split_token_id", split_token_id),
            ):
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise ValueError(
                        f"{token_name} must be an integer token ID, got {token_id!r}"
                    )
                if not 0 <= token_id < vocab_size:
                    raise ValueError(
                        f"{token_name} must be within the model vocabulary "
                        f"[0, {vocab_size}), got {token_id}"
                    )

            if len({mask_id, delete_token_id, split_token_id}) != 3:
                raise ValueError(
                    "JointThresholdInDel token IDs must be distinct, got "
                    f"mask_id={mask_id}, delete_token_id={delete_token_id}, "
                    f"split_token_id={split_token_id}"
                )

        max_running_requests = (
            1 if cfg.max_running_requests is None else cfg.max_running_requests
        )

        algorithm_config = {}
        if cfg.dllm_algorithm_config is not None:
            try:
                import yaml
            except ImportError:
                raise ImportError(
                    "Please install PyYAML to use YAML config files. "
                    "`pip install pyyaml`"
                )
            with open(cfg.dllm_algorithm_config, "r") as f:
                loaded = yaml.safe_load(f)
            algorithm_config = {} if loaded is None else loaded

            if not isinstance(algorithm_config, dict):
                raise ValueError("The dLLM algorithm config must be a YAML mapping")

            # Parse common algorithm configurations
            block_size = algorithm_config.get("block_size", block_size)

        fuse_bonus_draft = False
        if cfg.dllm_algorithm == "SigmaSelfSpec":
            algorithm_cls.validate_algorithm_config(algorithm_config)
            fuse_bonus_draft = algorithm_config.get("fuse_bonus_draft", False)
            if fuse_bonus_draft and cfg.enable_deterministic_inference:
                raise ValueError(
                    "SigmaSelfSpec bonus fusion requires two-stage Triton attention"
                )
            if (
                fuse_bonus_draft
                and cfg.max_prefill_tokens is not None
                and cfg.max_prefill_tokens < 33
            ):
                raise ValueError(
                    "SigmaSelfSpec bonus fusion requires max_prefill_tokens >= 33"
                )

        if arch == "NemotronLabsDiffusionModel":
            if (
                isinstance(block_size, bool)
                or not isinstance(block_size, int)
                or block_size < 2
            ):
                raise ValueError(
                    "NemotronFastDiffuser block_size must be an integer >= 2"
                )
            if (
                cfg.max_prefill_tokens is not None
                and block_size > cfg.max_prefill_tokens
            ):
                raise ValueError(
                    f"NemotronFastDiffuser block_size ({block_size}) exceeds "
                    f"max_prefill_tokens ({cfg.max_prefill_tokens})"
                )
            min_capacity = block_size + 8
            if model_config.context_len < min_capacity:
                raise ValueError(
                    f"NemotronFastDiffuser context_len ({model_config.context_len}) "
                    f"leaves no prompt headroom for block_size ({block_size}), "
                    f"requires at least {min_capacity} tokens"
                )
            if cfg.max_total_tokens is not None and cfg.max_total_tokens < min_capacity:
                raise ValueError(
                    f"NemotronFastDiffuser max_total_tokens ({cfg.max_total_tokens}) "
                    f"leaves no prompt headroom for block_size ({block_size}), "
                    f"requires at least {min_capacity} tokens"
                )
            algorithm_cls.validate_algorithm_config(algorithm_config)

        checkpoint_block_size = getattr(model_config.hf_config, "block_size", None)
        if (
            getattr(model_config.hf_config, "expert_capacity", None) is not None
            and block_size != checkpoint_block_size
        ):
            raise ValueError(
                "LLaDA2 block routing requires the dLLM block size to match the "
                f"checkpoint block_size ({checkpoint_block_size}), got {block_size}. "
                "Remove the block_size override from --dllm-algorithm-config or "
                "set it to the checkpoint value."
            )

        return DllmConfig(
            algorithm=cfg.dllm_algorithm,
            algorithm_config=algorithm_config,
            block_size=block_size,
            mask_id=mask_id,
            max_running_requests=max_running_requests,
            first_done_first_out_mode=cfg.dllm_fdfo,
            requires_separate_context_encoding=(
                algorithm_cls.requires_separate_context_encoding
            ),
            capture_input_preparation=(
                algorithm_cls.capture_input_preparation
                and algorithm_config.get("capture_input_preparation", True)
            ),
            delete_token_id=delete_token_id,
            split_token_id=split_token_id,
            commits_verified_prefix=algorithm_cls.commits_verified_prefix,
            fuse_bonus_draft=fuse_bonus_draft,
        )
