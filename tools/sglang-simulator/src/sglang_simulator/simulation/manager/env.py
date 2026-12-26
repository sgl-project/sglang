import os
import warnings

if "SGLANG_SIMULATOR_OUTPUT_DIR" in os.environ:
    warnings.warn(
        "SGLANG_SIMULATOR_OUTPUT_DIR is deprecated. Pass "
        "output_dir in the /start_profile request, or use "
        "--profile --profile-output-dir DIR with the serving benchmark.",
        FutureWarning,
        stacklevel=2,
    )


class Envs:
    @classmethod
    def output_dir(cls) -> str:
        return (
            os.getenv("SGLANG_SIMULATOR_OUTPUT_DIR") or "/tmp/sglang_simulator/output"
        )

    @classmethod
    def config_path(cls) -> str:
        SGLANG_SIMULATOR_CONFIG_PATH = os.getenv("SGLANG_SIMULATOR_CONFIG_PATH")
        if not SGLANG_SIMULATOR_CONFIG_PATH or not os.path.exists(
            SGLANG_SIMULATOR_CONFIG_PATH
        ):
            raise RuntimeError(
                f"The mock configuration path is not set or does not exist({SGLANG_SIMULATOR_CONFIG_PATH}). Please set it using the system variable SGLANG_SIMULATOR_CONFIG_PATH"
            )
        return SGLANG_SIMULATOR_CONFIG_PATH

    @classmethod
    def hicache_storage_keys_path(cls) -> str:
        SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH = os.getenv(
            "SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH",
            "/tmp/sglang_simulator/hicache_storage_keys.txt",
        )
        return SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH

    @classmethod
    def simulation_mode(cls) -> str:
        SGLANG_SIMULATOR_OUTPUT_MODE = os.getenv(
            "SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE"
        ).upper()
        assert SGLANG_SIMULATOR_OUTPUT_MODE in ("BLOCKING", "OFFLINE")
        return SGLANG_SIMULATOR_OUTPUT_MODE
