"""Initialize the bounded native ADP1 route through the public SimOpus SDK.

Costs, source projection and FIT remain SDK-owned. Progress is an explicit
simulator policy; neither a successful initialization nor a functional test
admits timing accuracy. A fresh run starts with a cold modeled draft buffer.
"""

import copy
import re

from sglang_simulator.time_predictor.base import InferTimePredictor, PredictorError
from sglang_simulator.time_predictor.native_checkpoint import _geometry, _require
from sglang_simulator.utils.evidence import metrics_cpu_detail_enabled


class SimOpusDSparkTimePredictor(InferTimePredictor):
    supports_dspark = True

    def __init__(
        self,
        model,
        hw,
        config,
        *,
        model_id,
        model_revision,
        system,
        native_capture_profile,
        progress_kind,
        mean_acceptance=None,
        model_seed=None,
        database_mode="SILICON",
        native_analytic_model=None,
        native_source_work_policy=None,
        repeated_points="latest",
        native_cost_evidence_path=None,
        output_token_id=1,
        prompt_kernel_source=None,
    ):
        super().__init__(model, hw, config)
        self._prompt_kernel_source = prompt_kernel_source
        _require(
            model_id == "deepseek-ai/DeepSeek-V4.1-Flash",
            "native route requires V4.1 Flash",
            code="unsupported_model",
        )
        _require(
            type(model_revision) is str
            and re.fullmatch("[0-9a-f]{40}", model_revision),
            "model_revision must be a full lowercase commit",
        )
        _require(
            type(config.tp_size) is int and config.tp_size in (2, 4, 8),
            "native route requires TP2/TP4/TP8",
            code="unsupported_topology",
        )
        _require(
            all(
                type(getattr(config, k)) is int and getattr(config, k) == 1
                for k in ("dp_size", "pp_size", "ep_size", "cp_size")
            ),
            "native route requires ADP1/PP1/EP1/CP1",
            code="unsupported_topology",
        )
        _require(
            config.backend_name == "sglang"
            and type(config.backend_version) is str
            and bool(config.backend_version),
            "native route requires an explicit SGLang version",
        )
        _require(
            type(system) is str and system == hw.name,
            "native hardware must be explicit",
        )
        _require(
            database_mode in ("SILICON", "HYBRID")
            and (database_mode == "HYBRID") == (native_analytic_model is not None),
            "HYBRID requires an explicit SDK analytic asset",
        )
        _require(
            progress_kind in ("source_golden351", "given_mean_acceptance"),
            "native progress policy must be explicit",
        )
        _require(
            (progress_kind == "given_mean_acceptance")
            == (mean_acceptance is not None),
            "mean_acceptance goes with progress_kind given_mean_acceptance",
        )
        _require(
            type(model_seed) is int and model_seed >= 0,
            "progress requires an explicit nonnegative integer model_seed",
        )
        _require(
            type(output_token_id) is int
            and type(model.vocab_size) is int
            and 0 <= output_token_id < model.vocab_size,
            "synthetic output token must be in the vocabulary",
        )

        from sglang_simulator.simulation.sglang.dspark import (
            DSparkSession,
            DSparkTopology,
        )
        from sglang_simulator.simulation.sglang.dspark_runtime import (
            DSparkNativeRuntime,
        )
        from sglang_simulator.time_predictor.simopus_native import (
            SimOpusNativeCostAdapter,
        )
        from sglang_simulator.time_predictor.simopus_sdk import load_sdk, open_database
        from simopus.sdk import build_model_description

        _, sdk = load_sdk()
        try:
            description = build_model_description(
                model_id,
                backend="sglang",
                revision=model_revision,
                allow_download=False,
            )
            _geometry(model, description, model_id)
            database = open_database(
                sdk,
                system,
                config.backend_version,
                database_mode=database_mode,
            )
            capture = sdk.DecodeExecutionProfile.from_dict(native_capture_profile)
            assets = sdk.load_native_segment_assets(
                database,
                execution_profile=capture,
                tp_size=config.tp_size,
                analytic_model=native_analytic_model,
                source_work_policy=native_source_work_policy,
                repeated_points=repeated_points,
            )
            policy = assets.source_policy
            if progress_kind == "source_golden351":
                from sglang_simulator.time_predictor.dspark_golden_progress import (
                    SourceGoldenDSparkProgress,
                )

                progress = SourceGoldenDSparkProgress(policy, model_seed=model_seed)
            else:
                from sglang_simulator.time_predictor.dspark_given_mean_progress import (
                    GivenMeanDSparkProgress,
                )

                progress = GivenMeanDSparkProgress(
                    policy, model_seed=model_seed, mean_acceptance=mean_acceptance
                )
            _require(
                progress.topology == (config.tp_size, 1, 1),
                "progress source topology differs",
                code="unsupported_topology",
            )
            prepared = sdk.build_umd_static_model(
                database,
                model_id,
                backend="sglang",
                revision=model_revision,
                allow_download=False,
                native_segment_assets=assets,
            )
            if metrics_cpu_detail_enabled():
                costs = SimOpusNativeCostAdapter(
                    prepared, assets, cost_evidence_path=native_cost_evidence_path
                )
            else:
                # Reuse this public-factory pair. Asset loading can have an
                # exclusive initialization receipt and must happen only once.
                costs = SimOpusNativeCostAdapter.from_prepared_sdk(
                    prepared,
                    assets,
                    cost_evidence_path=native_cost_evidence_path,
                )
            self.dspark_runtime = DSparkNativeRuntime(
                session=DSparkSession(costs, progress),
                topology=DSparkTopology(config.tp_size, 1, 1),
                output_token_id=output_token_id,
                reference_events=True,
                initial_draft_buffer_capacity=0,
            )
        except PredictorError:
            raise
        except (OSError, ValueError, TypeError, KeyError, NotImplementedError) as error:
            raise PredictorError(
                getattr(error, "code", "provider_initialization_failed"),
                "native SimOpus initialization refused",
            ) from error
        self._database = database
        self._identity = dict(
            model_id=model_id,
            model_revision=model_revision,
            framework_version=config.backend_version,
            system=system,
            native_assets=assets.to_dict(),
            progress_kind=progress_kind,
            progress_model_ref=progress.model_ref,
            initial_draft_buffer="cold",
            accuracy_admitted=False,
        )

    def predict_infer_time(self, batch):
        raise PredictorError(
            "unsupported_execution_profile",
            "native timing requires its worker stage result",
        )

    def predict_prompt_ms(self, batch_size, seq_len):
        """Read the stored cost of the prompts as the client of the run sends them.

        ``prompt_kernel_source`` says how: ``sglang_chat`` or ``sglang_generate``.
        A run that does not say it holds no request before the scheduler.
        """
        if self._prompt_kernel_source is None:
            return 0.0
        from sglang_simulator.time_predictor.simopus_sdk import load_sdk

        try:
            _, sdk = load_sdk()
            return float(
                sdk.ServerPrompt(
                    "prompt",
                    model_path=self._identity["model_id"],
                    kernel_source=self._prompt_kernel_source,
                    batch_size=batch_size,
                    seq_len=seq_len,
                ).query(self._database)
            )
        except Exception as error:
            raise PredictorError(
                getattr(error, "code", "prediction_failed"),
                f"SimOpus prompt time failed: {error}",
            ) from error

    def get_metrics(self):
        runtime = self.dspark_runtime
        return {
            "simopus": {
                **copy.deepcopy(self._identity),
                "contract": "simopus-native-staged-latency",
                "evaluated_costs": runtime.session.cost_model.get_cost_metrics(),
                "committed_steps": runtime.session._last_forward_id + 1,
                "token_progress_modeled_by": "simulator_explicit_policy",
                "timing_qualified": False,
            }
        }

    def reset_metrics(self):
        # Keep causal session/history across profile boundaries; never reroll progress.
        pass
