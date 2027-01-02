# SPDX-License-Identifier: Apache-2.0
"""Model routing in the registry, without Hub access."""

import importlib
import json
import logging
import os
import py_compile
import subprocess
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.multimodal_gen import registry
from sglang.multimodal_gen.configs.pipeline_configs.flux import (
    Flux2KleinBasePipelineConfig,
    Flux2KleinPipelineConfig,
    Flux2PipelineConfig,
    FluxPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    TurboWanT2V1_3B480PConfig,
    Wan2_2_I2V_A14B_Config,
    Wan_Animate_2_14B_Config,
    Wan_Animate_2_14B_Distilled_Config,
)
from sglang.multimodal_gen.configs.sample.qwenimage import QwenImageSamplingParams
from sglang.multimodal_gen.runtime.models import registry as model_registry
from sglang.multimodal_gen.runtime.pipelines.flux_2_nvfp4 import (
    Flux2NvfpPipeline,
    _resolve_flux2_base_model_name,
)


@pytest.fixture(autouse=True)
def clear_registry_cache():
    registry.get_model_info.cache_clear()
    registry._get_config_info.cache_clear()
    registry._discover_unindexed_pipelines.cache_clear()
    yield
    registry.get_model_info.cache_clear()
    registry._get_config_info.cache_clear()
    registry._discover_unindexed_pipelines.cache_clear()


def _checkpoint_dir(
    root,
    *,
    name: str = "ckpt-7f3a",
    index_class: str = "SomePipeline",
    modular_class: str | None = None,
) -> str:
    """Laid out like a published repo: model_index.json, the component folders the index
    verifier looks for, and modular_model_index.json when a class is given."""
    ckpt = root / name
    ckpt.mkdir(parents=True)
    (ckpt / "transformer").mkdir()
    (ckpt / "vae").mkdir()
    index = {"_class_name": index_class, "_diffusers_version": "0.40.0.dev0"}
    (ckpt / "model_index.json").write_text(json.dumps(index))
    if modular_class is not None:
        (ckpt / "modular_model_index.json").write_text(
            json.dumps({**index, "_class_name": modular_class})
        )
    return str(ckpt)


def test_metadata_lookups_do_not_discover_native_pipelines(monkeypatch):
    def unexpected_discovery():
        pytest.fail("Model-path and config lookups must not import native pipelines")

    monkeypatch.setattr(
        registry, "_discover_and_register_pipelines", unexpected_discovery
    )
    model = "Qwen/Qwen-Image"
    assert registry.has_registered_diffusion_model_path(model)
    assert not registry.has_registered_diffusion_model_path("unknown/unknown")
    info = registry.get_model_info(model, backend="diffusers")
    assert info.pipeline_cls.__name__ == "DiffusersPipeline"
    assert info.sampling_param_cls is QwenImageSamplingParams


@pytest.fixture
def undiscovered_pipelines(monkeypatch):
    monkeypatch.setattr(registry, "_PIPELINE_REGISTRY", {})
    monkeypatch.setattr(
        registry, "_PIPELINE_CONFIG_REGISTRY", dict(registry._PIPELINE_CONFIG_REGISTRY)
    )
    monkeypatch.setattr(registry, "_BUILTIN_PIPELINES_DISCOVERED", False)


def test_native_model_info_imports_only_its_own_pipeline(
    tmp_path, monkeypatch, undiscovered_pipelines
):
    def unexpected_discovery():
        pytest.fail("Serving one model must not import every native pipeline")

    imported = []
    register_pipeline_module = registry._register_pipeline_module

    def record(module_name):
        imported.append(module_name)
        register_pipeline_module(module_name)

    monkeypatch.setattr(
        registry, "_discover_and_register_pipelines", unexpected_discovery
    )
    monkeypatch.setattr(registry, "_register_pipeline_module", record)
    path = _checkpoint_dir(
        tmp_path / "models--Qwen--Qwen-Image" / "snapshots",
        index_class="QwenImagePipeline",
    )
    info = registry.get_model_info(path)
    assert info.sampling_param_cls is QwenImageSamplingParams
    assert info.pipeline_cls.pipeline_name == "QwenImagePipeline"
    assert imported == [info.pipeline_cls.__module__]


def test_auto_backend_falls_back_when_the_pipeline_fails_to_import(
    tmp_path, monkeypatch, undiscovered_pipelines
):
    module_name = registry._BUILTIN_MODULES["QwenImagePipeline"]
    # None in sys.modules makes importing the module raise ImportError.
    monkeypatch.setitem(sys.modules, module_name, None)
    path = _checkpoint_dir(
        tmp_path / "models--Qwen--Qwen-Image" / "snapshots",
        index_class="QwenImagePipeline",
    )
    info = registry.get_model_info(path)
    assert info.pipeline_cls.__name__ == "DiffusersPipeline"
    assert not registry._PIPELINE_REGISTRY


@pytest.mark.parametrize(
    "index_class, pipeline",
    [
        ("QwenImagePipeline", "QwenImagePipeline"),
        ("CogVideoXPipeline", "DiffusersPipeline"),
    ],
)
def test_deferring_the_pipeline_import_leaves_it_to_first_use(
    tmp_path, monkeypatch, undiscovered_pipelines, index_class, pipeline
):
    """A launcher that defers the import must resolve the classes an undeferred
    one resolves, and import the pipeline only when its class is used."""
    imported = []
    register_pipeline_module = registry._register_pipeline_module

    def record(module_name):
        imported.append(module_name)
        register_pipeline_module(module_name)

    monkeypatch.setattr(registry, "_register_pipeline_module", record)
    path = _checkpoint_dir(
        tmp_path / "models--Qwen--Qwen-Image" / "snapshots",
        index_class=index_class,
    )
    with registry.defer_pipeline_import():
        deferred = registry.get_model_info(path)
        assert deferred.pipeline == pipeline
        assert imported == []
        pipeline_cls = deferred.pipeline_cls
        assert imported == [pipeline_cls.__module__]
    resolved = registry.get_model_info(path)
    assert resolved.pipeline is pipeline_cls
    assert (deferred.sampling_param_cls, deferred.pipeline_config_cls) == (
        resolved.sampling_param_cls,
        resolved.pipeline_config_cls,
    )


def test_a_deferred_pipeline_that_fails_to_import_is_resolved_again(
    tmp_path, monkeypatch, undiscovered_pipelines
):
    """While the import is deferred, a pipeline that cannot be imported is not
    known to be missing, so it fails where its class is first used. Resolving
    again outside the context must then answer as it does without deferral:
    Diffusers under the auto backend, nothing under the native one."""
    module_name = registry._BUILTIN_MODULES["QwenImagePipeline"]
    # None in sys.modules makes importing the module raise ImportError.
    monkeypatch.setitem(sys.modules, module_name, None)
    path = _checkpoint_dir(
        tmp_path / "models--Qwen--Qwen-Image" / "snapshots",
        index_class="QwenImagePipeline",
    )
    for backend in ("auto", "sglang"):
        with registry.defer_pipeline_import():
            deferred = registry.get_model_info(path, backend=backend)
            assert deferred.pipeline == "QwenImagePipeline"
            with pytest.raises(registry.PipelineImportError):
                deferred.pipeline_cls
        resolved = registry.get_model_info(path, backend=backend)
        if backend == "auto":
            assert resolved.pipeline_cls.__name__ == "DiffusersPipeline"
        else:
            assert resolved is None


def test_every_importable_builtin_pipeline_matches_the_index(undiscovered_pipelines):
    registry.register_builtin_configs()
    named_by_configs = dict(registry._PIPELINE_CONFIG_REGISTRY)
    registry._PIPELINE_CONFIG_REGISTRY.clear()
    indexed = {
        name: (
            registry.get_pipeline_names(name),
            registry.get_pipeline_config_classes(name),
        )
        for name in registry._BUILTIN_MODULES
    }
    assert not registry._PIPELINE_REGISTRY
    for name in named_by_configs.keys() & indexed.keys():
        assert indexed[name][1] == named_by_configs[name], name
    registry._PIPELINE_CONFIG_REGISTRY.clear()
    registry.get_registered_pipeline_names()
    builtins = {
        name: cls
        for name, cls in registry._PIPELINE_REGISTRY.items()
        if cls.__module__.startswith(registry.pipelines.__name__ + ".")
    }
    assert builtins
    for name, cls in builtins.items():
        assert registry._BUILTIN_MODULES[name] == cls.__module__, name
        assert indexed[name] == (
            (name, cls.__name__),
            registry._PIPELINE_CONFIG_REGISTRY.get(name),
        ), name


def test_unknown_pipeline_does_not_import_builtins(undiscovered_pipelines):
    assert registry.get_pipeline_class("MissingPipeline") is None
    assert "QwenImagePipeline" in registry.get_declared_pipeline_names()
    assert not registry._PIPELINE_REGISTRY


def test_external_override_survives_lazy_sibling_import(
    monkeypatch, undiscovered_pipelines
):
    from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
        ComposedPipelineBase,
    )

    class Override(ComposedPipelineBase):
        pipeline_name = "QwenImagePipeline"

    monkeypatch.setattr(registry, "_CONFIG_REGISTRY", dict(registry._CONFIG_REGISTRY))
    args = dict(
        sampling_param_cls=QwenImageSamplingParams,
        pipeline_config_cls=FluxPipelineConfig,
    )
    with pytest.raises(ValueError, match="already registered"):
        registry.register_pipeline(Override, **args)
    registry.register_pipeline(Override, overwrite=True, **args)
    assert list(registry._PIPELINE_REGISTRY) == ["QwenImagePipeline"]
    assert registry.get_pipeline_class("QwenImageEditPipeline") is not None
    assert registry.get_pipeline_class("QwenImagePipeline") is Override
    assert registry.get_pipeline_config_classes("QwenImagePipeline") == (
        FluxPipelineConfig,
        QwenImageSamplingParams,
    )


_PACKAGED_PIPELINE = (
    "from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (\n"
    "    ComposedPipelineBase,\n"
    ")\n"
    "class PackagedPipeline(ComposedPipelineBase):\n"
    "    pipeline_name = 'PackagedPipeline'\n"
    "EntryClass = PackagedPipeline\n"
)


@pytest.mark.parametrize("packaging", ["bytecode", "zip"])
def test_pipeline_packaged_without_a_source_file_is_found(
    tmp_path, monkeypatch, request, undiscovered_pipelines, packaging
):
    """An unindexed extension does not require local source or bulk imports."""
    module_name = registry.pipelines.__name__ + "._packaged_pipeline"
    if packaging == "bytecode":
        entry = tmp_path / "bytecode"
        entry.mkdir()
        source = entry / "_packaged_pipeline.py"
        source.write_text(_PACKAGED_PIPELINE)
        py_compile.compile(
            str(source), cfile=str(entry / "_packaged_pipeline.pyc"), doraise=True
        )
        source.unlink()
    else:
        entry = tmp_path / "pipelines.zip"
        with zipfile.ZipFile(entry, "w") as archive:
            archive.writestr("_packaged_pipeline.py", _PACKAGED_PIPELINE)
    package = registry.pipelines
    monkeypatch.setattr(package, "__path__", [*package.__path__, str(entry)])
    request.addfinalizer(lambda: sys.modules.pop(module_name, None))
    importlib.invalidate_caches()

    assert registry.get_pipeline_class("PackagedPipeline").__module__ == module_name
    assert list(registry._PIPELINE_REGISTRY) == ["PackagedPipeline"]


@pytest.mark.parametrize("modular_class", [None, "SomeModularPipeline"])
def test_detectors_are_probed_with_the_modular_pipeline_class(
    tmp_path, monkeypatch, modular_class
):
    # A checkpoint may ship modular_model_index.json next to model_index.json and name
    # a finer-grained pipeline there; without it the probes are the path and the
    # model_index class only.
    probes = []

    def detector(probe: str) -> bool:
        probes.append(probe)
        return False

    monkeypatch.setattr(registry, "_MODEL_NAME_DETECTORS", [("probe", detector)])
    path = _checkpoint_dir(tmp_path, modular_class=modular_class)
    assert registry._get_config_info(path) is None
    expected = [path.lower(), "somepipeline"]
    if modular_class is not None:
        expected.append(modular_class.lower())
    assert probes == expected


# Wan-Animate-2: both repos ship model_index.json with the same _class_name;
# modular_model_index.json names the variant, and a distill token in the directory's
# own name selects the distilled entry.

_WAN_ANIMATE_2 = "WanAnimate2Pipeline"


@pytest.mark.parametrize(
    "modular_class, config_cls",
    [
        ("WanAnimate2ModularPipeline", Wan_Animate_2_14B_Config),
        ("WanAnimate2DistilledModularPipeline", Wan_Animate_2_14B_Distilled_Config),
        # A mirror that skipped modular_model_index.json leaves only the shared class.
        (None, Wan_Animate_2_14B_Config),
    ],
)
def test_neutral_directory_routes_by_its_modular_pipeline_class(
    tmp_path, modular_class, config_cls
):
    path = _checkpoint_dir(
        tmp_path, index_class=_WAN_ANIMATE_2, modular_class=modular_class
    )
    assert registry._get_config_info(path).pipeline_config_cls is config_cls


def test_distill_token_in_the_directory_name_routes_to_the_distilled_config(tmp_path):
    # The token routes without the modular index; the shared model_index class matches
    # the base detector too, so the distilled entry is registered first.
    path = _checkpoint_dir(
        tmp_path, name="wan_animate_2_distilled", index_class=_WAN_ANIMATE_2
    )
    info = registry._get_config_info(path)
    assert info.pipeline_config_cls is Wan_Animate_2_14B_Distilled_Config


def test_distill_token_in_a_parent_directory_leaves_the_checkpoint_in_charge(tmp_path):
    # Only the directory's own name counts: a base checkpoint kept under a parent such
    # as distillation-runs/ routes by its modular class.
    path = _checkpoint_dir(
        tmp_path / "distillation-runs",
        name="wan_animate_2_base",
        index_class=_WAN_ANIMATE_2,
        modular_class="WanAnimate2ModularPipeline",
    )
    assert (
        registry._get_config_info(path).pipeline_config_cls is Wan_Animate_2_14B_Config
    )


def test_model_id_short_name_selects_the_variant_for_a_neutral_directory():
    info = registry._get_config_info(
        "/models/ckpt-7f3a", model_id="Wan2.2-Animate-2-14B-Distilled-Diffusers"
    )
    assert info.pipeline_config_cls is Wan_Animate_2_14B_Distilled_Config


@pytest.mark.parametrize(
    ("model_id", "config_cls"),
    [
        ("Wan-AI/Wan2.2-I2V-A14B-Diffusers", Wan2_2_I2V_A14B_Config),
        ("wan-ai/wan2.2-i2v-a14b-diffusers", Wan2_2_I2V_A14B_Config),
        ("other/Wan2.2-I2V-A14B-Diffusers", Wan_Animate_2_14B_Config),
    ],
)
def test_qualified_model_id_takes_precedence_only_for_its_namespace(
    tmp_path, model_id, config_cls
):
    path = _checkpoint_dir(
        tmp_path, index_class=_WAN_ANIMATE_2, modular_class="WanAnimate2ModularPipeline"
    )
    assert (
        registry._get_config_info(path, model_id=model_id).pipeline_config_cls
        is config_cls
    )


@pytest.mark.parametrize(
    ("model_id", "same_config", "expected"),
    [
        (
            "IPostYellow/TurboWan2.1-T2V-1.3B-Diffusers",
            False,
            TurboWanT2V1_3B480PConfig,
        ),
        ("TurboWan2.1-T2V-1.3B-Diffusers", True, TurboWanT2V1_3B480PConfig),
        ("TurboWan2.1-T2V-1.3B-Diffusers", False, Wan_Animate_2_14B_Config),
    ],
)
def test_model_id_with_a_shared_short_name(
    tmp_path, monkeypatch, caplog, model_id, same_config, expected
):
    # Local metadata selects a third config, making fallback observable.
    path = _checkpoint_dir(tmp_path, index_class=_WAN_ANIMATE_2)
    registered = registry._MODEL_HF_PATH_TO_NAME
    repo = "IPostYellow/TurboWan2.1-T2V-1.3B-Diffusers"
    mirror = "another-org/TurboWan2.1-T2V-1.3B-Diffusers"
    monkeypatch.setitem(
        registered,
        mirror,
        registered[repo if same_config else "Wan-AI/Wan2.2-I2V-A14B-Diffusers"],
    )
    assert registry._get_config_info(path, model_id).pipeline_config_cls is expected
    if expected is Wan_Animate_2_14B_Config:
        assert (
            "ambiguous" in caplog.text and repo in caplog.text and mirror in caplog.text
        )
    else:
        assert "--model-id" not in caplog.text


@pytest.mark.parametrize("as_hf_cache_path", [False, True])
@pytest.mark.parametrize(
    ("repo_id", "config_cls", "base_repo_id"),
    [
        (
            "black-forest-labs/FLUX.2-dev-NVFP4",
            Flux2PipelineConfig,
            "black-forest-labs/FLUX.2-dev",
        ),
        (
            "black-forest-labs/FLUX.2-klein-4b-nvfp4",
            Flux2KleinPipelineConfig,
            "black-forest-labs/FLUX.2-klein-4B",
        ),
        (
            "black-forest-labs/FLUX.2-klein-9b-nvfp4",
            Flux2KleinPipelineConfig,
            "black-forest-labs/FLUX.2-klein-9B",
        ),
        (
            "black-forest-labs/FLUX.2-klein-base-4b-nvfp4",
            Flux2KleinBasePipelineConfig,
            "black-forest-labs/FLUX.2-klein-base-4B",
        ),
        (
            "black-forest-labs/FLUX.2-klein-base-9b-nvfp4",
            Flux2KleinBasePipelineConfig,
            "black-forest-labs/FLUX.2-klein-base-9B",
        ),
    ],
)
def test_flux2_nvfp4_repo_routes_to_its_own_variant(
    repo_id, config_cls, base_repo_id, as_hf_cache_path
):
    """A transformer-only FLUX.2 NVFP4 repo runs on the native NVFP4 pipeline
    with the config and base repo of its own variant, not FLUX.2-dev's."""
    path = (
        f"/hub/models--{repo_id.replace('/', '--')}/snapshots/0123abcd"
        if as_hf_cache_path
        else repo_id
    )
    info = registry.get_model_info(path)
    assert info.pipeline_cls is Flux2NvfpPipeline
    assert info.pipeline_config_cls is config_cls
    assert _resolve_flux2_base_model_name(path) == base_repo_id


def test_flux2_nvfp4_base_model_is_not_guessed_for_an_unknown_checkpoint():
    with pytest.raises(ValueError, match="--transformer-weights-path"):
        _resolve_flux2_base_model_name("/models/my-flux2-nvfp4-finetune")


@pytest.mark.parametrize("entry", ["Model", '[Model, "Model"]', '(Model, "Model")'])
def test_model_discovery_preserves_nested_declarations(tmp_path, monkeypatch, entry):
    """Skipping expression subtrees must retain declarations under statements.
    Other files are registered without parsing their class bodies."""
    component = tmp_path / "dits"
    component.mkdir()
    (component / "example.py").write_text(
        "import nonexistent_optional_backend\n"
        "if True:\n"
        "    class Model:\n"
        "        _aliases = ['external.Model']\n"
        "        def forward(self, x):\n"
        "            return (x + 1) * 2\n"
        f"    EntryClass = {entry}\n"
    )
    (component / "plain.py").write_text(
        "import torch\nclass Plain:\n    plain_body = 1\n\nEntryClass = Plain\n"
    )
    (component / "aliased.py").write_text(
        "class Base:\n    plain_body = 1\n\nclass Aliased(Base):\n"
        "    _aliases = [\n        'external.Aliased',\n    ]\n\n"
        "EntryClass = [Base, Aliased]\n"
    )
    aliases = {}
    monkeypatch.setattr(model_registry, "MODELS_PATH", str(tmp_path))
    monkeypatch.setattr(model_registry, "COMPONENT_DIRS", ["dits"])
    monkeypatch.setattr(model_registry, "_IMAGE_ENCODER_MODELS", {})
    monkeypatch.setattr(model_registry, "_ALIAS_TO_MODEL", aliases)

    # bypass the cache without changing the registry used by other tests
    with patch.object(
        model_registry.ast, "parse", wraps=model_registry.ast.parse
    ) as parse:
        discovered = model_registry._discover_and_register_models.__wrapped__()
    assert discovered == {
        "Model": ("dits", "example", "Model"),
        "Plain": ("dits", "plain", "Plain"),
        "Base": ("dits", "aliased", "Base"),
        "Aliased": ("dits", "aliased", "Aliased"),
    }
    assert aliases == {"external.Model": "Model", "external.Aliased": "Aliased"}
    assert not any("plain_body" in call.args[0] for call in parse.call_args_list)


SCHNELL_IDS = [
    "black-forest-labs/FLUX.1-schnell",
    "unsloth/FLUX.1-schnell",
    # a Hub repo id is case-insensitive
    "black-forest-labs/flux.1-schnell",
    "UNSLOTH/FLUX.1-Schnell",
]
SCHNELL_REPOS = ("black-forest-labs/FLUX.1-schnell", "unsloth/FLUX.1-schnell")
REVISION = "9f2c1a7b4e6d"


def _flux_checkpoint(root, name: str, *, guidance_embeds: bool) -> str:
    """A published FluxPipeline directory whose transformer config carries the
    checkpoint's own guidance_embeds value: FLUX.1-dev true, FLUX.1-schnell false."""
    path = _checkpoint_dir(root, name=name, index_class="FluxPipeline")
    (Path(path) / "transformer" / "config.json").write_text(
        json.dumps({"guidance_embeds": guidance_embeds})
    )
    return path


SANA_VIDEO_MODEL_INDEX = {
    "_class_name": "SanaVideoPipeline",
    "_diffusers_version": "0.36.0.dev0",
    "scheduler": ["diffusers", "DPMSolverMultistepScheduler"],
    "text_encoder": ["transformers", "Gemma2Model"],
    "tokenizer": ["transformers", "GemmaTokenizerFast"],
    "transformer": ["diffusers", "SanaVideoTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLWan"],
}


def _sana_video_checkpoint(root, name: str) -> str:
    """Efficient-Large-Model/SANA-Video_2B_480p_diffusers at db5f398b: its published
    model_index.json class and a transformer config whose guidance_embeds is also false."""
    path = Path(root) / name
    path.mkdir(parents=True)
    (path / "model_index.json").write_text(json.dumps(SANA_VIDEO_MODEL_INDEX))
    for component in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
        (path / component).mkdir()
    (path / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "SanaVideoTransformer3DModel",
                "_diffusers_version": "0.36.0.dev0",
                "guidance_embeds": False,
            }
        )
    )
    return str(path)


@pytest.fixture
def flux_resolution(monkeypatch):
    """Resolve without the Hub: a directory through the real local reader, an id through its class."""

    def _model_index(model_path: str, revision: str | None = None) -> dict:
        if os.path.isdir(model_path):
            from sglang.multimodal_gen.runtime.loader.weights.hub import (
                verify_model_config_and_directory,
            )

            return verify_model_config_and_directory(model_path)
        return {"_class_name": "FluxPipeline"}

    monkeypatch.setattr(registry, "maybe_download_model_index", _model_index)


def _params(model_path: str, **kwargs):
    return registry.get_model_info(model_path, **kwargs).sampling_param_cls()


def _steps(model_path: str, **kwargs) -> int:
    return _params(model_path, **kwargs).num_inference_steps


def _server_args() -> SimpleNamespace:
    return SimpleNamespace(
        pipeline_class_name=None,
        backend=None,
        model_id=None,
        pipeline_config=FluxPipelineConfig(),
        output_path=None,
        comfyui_mode=False,
    )


@pytest.mark.usefixtures("flux_resolution")
@pytest.mark.parametrize("model_path", SCHNELL_IDS)
def test_flux1_schnell_ids_take_the_card_recipe(model_path: str) -> None:
    """A whole schnell id, in any case and spelling, is the 4-step recipe."""
    params = _params(model_path)
    resolved = (
        type(params).__name__,
        params.num_inference_steps,
        params.guidance_scale,
    )
    assert resolved == ("FluxSchnellSamplingParams", 4, 0.0)


@pytest.mark.parametrize("repo", SCHNELL_REPOS)
@pytest.mark.parametrize("guidance_embeds, expected", [(False, 4), (True, 50)])
@pytest.mark.parametrize("layout", ["relative", "absolute", "cache", "manual-export"])
def test_a_local_flux1_directory_is_identified_by_its_transformer_config(
    tmp_path, monkeypatch, repo, guidance_embeds, expected, layout
) -> None:
    """A local directory takes the recipe only when its name says schnell and its own
    transformer config says guidance_embeds is false; dev contents keep 50 everywhere."""
    cache = "models--" + repo.replace("/", "--")
    if layout == "relative":
        monkeypatch.chdir(tmp_path)
        path = repo
    elif layout == "absolute":
        path = str(tmp_path / repo)
    else:
        revision = "manual-export" if layout == "manual-export" else REVISION
        path = str(tmp_path / cache / "snapshots" / revision)
    _flux_checkpoint(tmp_path, path, guidance_embeds=guidance_embeds)
    assert _steps(path) == expected


def test_a_de_distilled_schnell_keeps_devs_recipe_under_its_own_name(tmp_path) -> None:
    """OpenFLUX.1 has schnell's guidance_embeds false but not its name."""
    path = _flux_checkpoint(tmp_path, "ostris/OpenFLUX.1", guidance_embeds=False)
    assert _steps(path) == 50


def test_a_schnell_basename_without_the_repo_id_keeps_fifty(tmp_path) -> None:
    """The name rule is the repo id, not the checkpoint's basename."""
    path = _flux_checkpoint(tmp_path, "FLUX.1-schnell", guidance_embeds=False)
    assert _steps(path) == 50


@pytest.mark.parametrize("config", [None, "{not json", "{}"])
def test_a_schnell_named_directory_without_a_schnell_config_keeps_fifty(
    tmp_path, monkeypatch, config
) -> None:
    """A transformer config that does not say guidance_embeds is false is not schnell's."""
    monkeypatch.chdir(tmp_path)
    path = _checkpoint_dir(
        tmp_path, name="black-forest-labs/FLUX.1-schnell", index_class="FluxPipeline"
    )
    if config is not None:
        (Path(path) / "transformer" / "config.json").write_text(config)
    assert _steps("black-forest-labs/FLUX.1-schnell") == 50


@pytest.mark.parametrize(
    "name",
    [
        "sana-video-exports/black-forest-labs/FLUX.1-schnell",
        f"sana-video-exports/models--black-forest-labs--FLUX.1-schnell/snapshots/{REVISION}",
    ],
)
def test_a_sana_video_export_under_the_schnell_name_keeps_bases_config(
    tmp_path, name
) -> None:
    """SANA-Video's model_index.json names SanaVideoPipeline and its transformer config
    also says guidance_embeds false, but the export is not schnell."""
    path = _sana_video_checkpoint(tmp_path, name)
    info = registry._get_config_info(path)
    assert (
        info.sampling_param_cls.__name__,
        info.pipeline_config_cls.__name__,
    ) == ("SanaVideoSamplingParams", "SanaVideoPipelineConfig")


@pytest.mark.parametrize(
    "target_embeds, collapsed_embeds, expected",
    [(True, False, 50), (False, True, 4)],
)
def test_a_symlink_and_dotdot_read_the_target_checkpoint(
    tmp_path, monkeypatch, target_embeds, collapsed_embeds, expected
) -> None:
    """The config is read from the path as given; normalizing ``..`` away would read
    the other tree, not the checkpoint the loader opens."""
    _flux_checkpoint(
        tmp_path / "exports/dev",
        "black-forest-labs/FLUX.1-schnell",
        guidance_embeds=target_embeds,
    )
    _flux_checkpoint(
        tmp_path / "models",
        "black-forest-labs/FLUX.1-schnell",
        guidance_embeds=collapsed_embeds,
    )
    (tmp_path / "exports/dev/checkpoints").mkdir(parents=True)
    (tmp_path / "models/link").symlink_to(tmp_path / "exports/dev/checkpoints")
    monkeypatch.chdir(tmp_path / "models")
    assert _steps("link/../black-forest-labs/FLUX.1-schnell") == expected


def test_a_registered_models_cache_directory_keeps_its_model(tmp_path) -> None:
    """A schnell-named path inside FLUX.1-dev's cache directory stays FLUX.1-dev's."""
    path = _flux_checkpoint(
        tmp_path,
        "models--black-forest-labs--FLUX.1-dev/"
        "models--black-forest-labs--FLUX.1-schnell/snapshots/1234",
        guidance_embeds=False,
    )
    assert _steps(path) == 50


@pytest.mark.usefixtures("flux_resolution")
def test_the_default_launch_resolves_the_schnell_recipe(tmp_path, monkeypatch) -> None:
    """The serve CLI keeps the Hub id, and the cache snapshot it resolves to, on the
    4-step recipe; only the Hub download is stubbed."""
    import argparse

    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.entrypoints.cli.utils import (
        add_resolved_pipeline_config_cli_args,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        resolve_sampling_params_cls,
    )
    from sglang.multimodal_gen.runtime.loader.weights import hub as hf_diffusers_utils
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    snapshot = _flux_checkpoint(
        tmp_path,
        f"models--black-forest-labs--FLUX.1-schnell/snapshots/{REVISION}",
        guidance_embeds=False,
    )
    monkeypatch.setattr(
        hf_diffusers_utils, "snapshot_download", lambda **kwargs: snapshot
    )

    def launch(model_path: str):
        argv = ["--model-path", model_path]
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        add_resolved_pipeline_config_cli_args(parser, argv=argv)
        parsed, unknown = parser.parse_known_args(argv)
        args = ServerArgs.from_cli_args(
            parsed, unknown, default_args={"warmup_mode": "server"}, argv=argv
        )
        return args, resolve_sampling_params_cls(args)

    # The suite runs on a CPU torch build on a machine whose NVML still sees a GPU,
    # so the launch is pinned to the CPU platform, as on a CPU-only host.
    with ExitStack() as cpu_platform:
        for name in ("is_cpu", "is_cuda", "is_mps", "is_rocm"):
            cpu_platform.enter_context(
                patch(
                    f"sglang.multimodal_gen.runtime.platforms.current_platform.{name}",
                    return_value=name == "is_cpu",
                )
            )
        args, sampling_cls = launch("black-forest-labs/FLUX.1-schnell")
        assert args.model_path == "black-forest-labs/FLUX.1-schnell"
        assert sampling_cls.__name__ == "FluxSchnellSamplingParams"
        request = SamplingParams.from_user_sampling_params_args(args.model_path, args)
        assert request.num_inference_steps == 4

        resolved = hf_diffusers_utils.maybe_download_model(
            "black-forest-labs/FLUX.1-schnell", force_diffusers_model=True
        )
        assert resolved == snapshot
        _, snapshot_cls = launch(resolved)
        assert snapshot_cls.__name__ == "FluxSchnellSamplingParams"


def _launch_flux(argv: list[str]):
    """The serve CLI's own resolution: ServerArgs from argv, then the request defaults."""
    import argparse

    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.entrypoints.cli.utils import (
        add_resolved_pipeline_config_cli_args,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        resolve_sampling_params_cls,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    add_resolved_pipeline_config_cli_args(parser, argv=argv)
    parsed, unknown = parser.parse_known_args(argv)
    # The suite runs on a CPU torch build on a machine whose NVML still sees a GPU,
    # so the launch is pinned to the CPU platform, as on a CPU-only host.
    with ExitStack() as cpu_platform:
        for name in ("is_cpu", "is_cuda", "is_mps", "is_rocm"):
            cpu_platform.enter_context(
                patch(
                    f"sglang.multimodal_gen.runtime.platforms.current_platform.{name}",
                    return_value=name == "is_cpu",
                )
            )
        args = ServerArgs.from_cli_args(
            parsed, unknown, default_args={"warmup_mode": "server"}, argv=argv
        )
        sampling_cls = resolve_sampling_params_cls(args)
        request = SamplingParams.from_user_sampling_params_args(args.model_path, args)
    return sampling_cls, request


@pytest.mark.usefixtures("flux_resolution")
@pytest.mark.parametrize(
    "base_repo, base_embeds, override_embeds, expected",
    [
        (SCHNELL_REPOS[0], False, None, ("FluxSchnellSamplingParams", 4, 0.0)),
        ("black-forest-labs/FLUX.1-dev", True, None, ("FluxSamplingParams", 50, 3.5)),
        (SCHNELL_REPOS[0], False, True, ("FluxSamplingParams", 50, 3.5)),
        (
            "black-forest-labs/FLUX.1-dev",
            True,
            False,
            ("FluxSchnellSamplingParams", 4, 0.0),
        ),
    ],
)
def test_a_transformer_override_decides_the_recipe(
    tmp_path, base_repo, base_embeds, override_embeds, expected
) -> None:
    """A local --component-paths.transformer directory replaces the transformer the loader
    reads, so its own path and guidance_embeds, not the base checkpoint's name, set the
    default recipe."""
    base = _flux_checkpoint(tmp_path / "base", base_repo, guidance_embeds=base_embeds)
    argv = ["--model-path", base]
    if override_embeds is not None:
        # A real component directory sits under the repo it came from.
        override_repo = (
            SCHNELL_REPOS[0]
            if override_embeds is False
            else "black-forest-labs/FLUX.1-dev"
        )
        override = tmp_path / "override" / override_repo / "transformer"
        override.mkdir(parents=True)
        (override / "config.json").write_text(
            json.dumps({"guidance_embeds": override_embeds})
        )
        argv.append(f"--component-paths.transformer={override}")
    sampling_cls, request = _launch_flux(argv)
    assert (
        sampling_cls.__name__,
        type(request).__name__,
        request.num_inference_steps,
        request.guidance_scale,
    ) == (expected[0], expected[0], expected[1], expected[2])


@pytest.mark.usefixtures("flux_resolution")
@pytest.mark.parametrize(
    "base_repo, base_embeds, override, expected",
    [
        # A Hub override is not readable locally without a download, so its repo id decides:
        # a dev one is dev's recipe, a schnell one is schnell's, any other id keeps dev's.
        (
            SCHNELL_REPOS[0],
            False,
            "black-forest-labs/FLUX.1-dev/transformer",
            ("FluxSamplingParams", 50, 3.5),
        ),
        (
            SCHNELL_REPOS[0],
            False,
            "black-forest-labs/FLUX.1-dev",
            ("FluxSamplingParams", 50, 3.5),
        ),
        (
            "black-forest-labs/FLUX.1-dev",
            True,
            "unsloth/FLUX.1-schnell/transformer",
            ("FluxSchnellSamplingParams", 4, 0.0),
        ),
        (
            SCHNELL_REPOS[0],
            False,
            "acme/FLUX.1-turbo/transformer",
            ("FluxSamplingParams", 50, 3.5),
        ),
    ],
)
def test_a_hub_id_transformer_override_decides_by_its_own_repo(
    tmp_path, base_repo, base_embeds, override, expected
) -> None:
    """An override that is a Hub id decides by the repo id it names, without a download; a
    local override still reads its own config, and no override keeps the base's rule."""
    base = _flux_checkpoint(tmp_path / "base", base_repo, guidance_embeds=base_embeds)
    sampling_cls, request = _launch_flux(
        ["--model-path", base, f"--component-paths.transformer={override}"]
    )
    assert (
        sampling_cls.__name__,
        request.num_inference_steps,
        request.guidance_scale,
    ) == expected


@pytest.mark.usefixtures("flux_resolution")
@pytest.mark.parametrize(
    "base_repo, base_embeds, override_repo, expected",
    [
        # A readable local replacement is judged like a base checkpoint: the directory that
        # holds it has to name a schnell repo as well as set guidance_embeds false.
        (
            "black-forest-labs/FLUX.1-dev",
            True,
            SCHNELL_REPOS[0],
            ("FluxSchnellSamplingParams", 4, 0.0),
        ),
        (
            "black-forest-labs/FLUX.1-dev",
            True,
            "ostris/OpenFLUX.1",
            ("FluxSamplingParams", 50, 3.5),
        ),
        (
            SCHNELL_REPOS[0],
            False,
            "ostris/OpenFLUX.1",
            ("FluxSamplingParams", 50, 3.5),
        ),
    ],
)
def test_a_local_transformer_override_needs_a_schnell_name_too(
    tmp_path, base_repo, base_embeds, override_repo, expected
) -> None:
    """OpenFLUX.1 is de-distilled and also sets guidance_embeds false, so contents alone
    cannot make a replacement schnell's; its path has to name a schnell repo."""
    base = _flux_checkpoint(tmp_path / "base", base_repo, guidance_embeds=base_embeds)
    override = _flux_checkpoint(
        tmp_path / "override", override_repo, guidance_embeds=False
    )
    sampling_cls, request = _launch_flux(
        [
            "--model-path",
            base,
            f"--component-paths.transformer={Path(override) / 'transformer'}",
        ]
    )
    assert (
        sampling_cls.__name__,
        request.num_inference_steps,
        request.guidance_scale,
    ) == expected


@pytest.mark.usefixtures("flux_resolution")
@pytest.mark.parametrize(
    "component, own_embeds, sibling_embeds, expected",
    [
        # The guidance half reads the override's own config.json, not a sibling transformer's.
        ("transformer_dev", True, False, ("FluxSamplingParams", 50, 3.5)),
        ("transformer_bf16", False, None, ("FluxSchnellSamplingParams", 4, 0.0)),
    ],
)
def test_a_local_override_reads_its_own_config_json(
    tmp_path, component, own_embeds, sibling_embeds, expected
) -> None:
    """A replacement directory not named ``transformer`` decides by its own config, and its
    path is matched on the directory that holds it."""
    base = _flux_checkpoint(
        tmp_path / "base", "black-forest-labs/FLUX.1-dev", guidance_embeds=True
    )
    override = tmp_path / "override" / SCHNELL_REPOS[0] / component
    override.mkdir(parents=True)
    (override / "config.json").write_text(json.dumps({"guidance_embeds": own_embeds}))
    if sibling_embeds is not None:
        sibling = override.parent / "transformer"
        sibling.mkdir()
        (sibling / "config.json").write_text(
            json.dumps({"guidance_embeds": sibling_embeds})
        )
    sampling_cls, request = _launch_flux(
        ["--model-path", base, f"--component-paths.transformer={override}"]
    )
    assert (
        sampling_cls.__name__,
        request.num_inference_steps,
        request.guidance_scale,
    ) == expected


def _local_repo_dir(tmp_path, spelling: str, index: dict | None) -> str:
    """A directory on disk whose name is the repo id; ``index`` None makes it an LLM checkpoint."""
    path = tmp_path / spelling
    path.mkdir(parents=True)
    if index is None:
        (path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    else:
        (path / "transformer").mkdir()
        (path / "vae").mkdir()
        (path / "model_index.json").write_text(json.dumps(index))
    return str(path)


@pytest.mark.parametrize(
    "index",
    [
        None,
        {"_class_name": "FluxPipeline", "_diffusers_version": "0.40.0.dev0"},
    ],
)
def test_a_local_directory_named_like_the_id_is_routed_by_its_own_contents(
    tmp_path, monkeypatch, index
) -> None:
    """An LLM directory stays an LLM; a diffusers download is routed as diffusion."""
    from sglang.cli import utils as cli_utils

    _local_repo_dir(tmp_path, "black-forest-labs/FLUX.1-schnell", index)
    monkeypatch.chdir(tmp_path)
    if index is None:

        def no_hub_lookup(**kwargs):
            raise OSError("no Hub lookup in this test")

        monkeypatch.setattr("huggingface_hub.hf_hub_download", no_hub_lookup)
        assert not cli_utils.get_is_diffusion_model("black-forest-labs/FLUX.1-schnell")
    else:
        assert cli_utils.get_is_diffusion_model("black-forest-labs/FLUX.1-schnell")


@pytest.mark.usefixtures("flux_resolution")
def test_a_schnell_model_id_does_not_force_the_recipe_on_another_checkpoint(
    tmp_path, caplog
) -> None:
    """--model-id is not a registered id, so the local checkpoint keeps its own recipe."""
    path = _flux_checkpoint(tmp_path, "FLUX.1-dev-local-copy", guidance_embeds=True)
    with caplog.at_level(logging.WARNING, logger="sglang.multimodal_gen.registry"):
        assert _steps(path, model_id="black-forest-labs/FLUX.1-schnell") == 50
    assert "did not match any registered model" in caplog.text


@pytest.mark.usefixtures("flux_resolution")
def test_flux1_schnell_request_steps_override_the_default() -> None:
    """A request that omits the step count gets 4; one that sends it keeps its own value."""
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

    server_args = _server_args()
    omitted = SamplingParams.from_user_sampling_params_args(
        "unsloth/FLUX.1-schnell", server_args
    )
    explicit = SamplingParams.from_user_sampling_params_args(
        "unsloth/FLUX.1-schnell", server_args, num_inference_steps=12
    )
    assert (omitted.num_inference_steps, explicit.num_inference_steps) == (4, 12)


@pytest.mark.usefixtures("flux_resolution")
def test_a_negative_prompt_only_request_keeps_cfg_with_an_explicit_scale() -> None:
    """The 0.0 default turns CFG off for a negative-prompt-only request; an explicit scale keeps it."""
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

    server_args = _server_args()

    def uses_cfg(model_path: str, **kwargs) -> bool:
        params = SamplingParams.from_user_sampling_params_args(
            model_path, server_args, **kwargs
        )
        return params.should_use_classifier_free_guidance()

    assert uses_cfg("black-forest-labs/FLUX.1-dev", negative_prompt="blurry")
    assert not uses_cfg("unsloth/FLUX.1-schnell", negative_prompt="blurry")
    assert uses_cfg(
        "unsloth/FLUX.1-schnell", negative_prompt="blurry", true_cfg_scale=3.5
    )
    assert uses_cfg(
        "unsloth/FLUX.1-schnell", negative_prompt="blurry", guidance_scale=3.5
    )
    assert not uses_cfg("unsloth/FLUX.1-schnell")


@pytest.mark.usefixtures("flux_resolution")
@pytest.mark.parametrize(
    "field, value, expected",
    [
        ("num_inference_steps", 12, 4),
        ("guidance_scale", 5.0, 0.0),
        ("negative_prompt", "blurry", None),
    ],
)
def test_flux1_schnell_protected_fields_keep_their_defaults(
    field, value, expected
) -> None:
    """A request that asks not to override protected fields keeps the class default."""
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

    params = SamplingParams.from_user_sampling_params_args(
        "unsloth/FLUX.1-schnell",
        _server_args(),
        no_override_protected_fields=True,
        **{field: value},
    )
    assert getattr(params, field) == expected


@pytest.mark.parametrize(
    "index_class, expected",
    [
        ("CogVideoXPipeline", "T2V"),
        ("AnimateDiffPipeline", "T2V"),
        ("CogVideoXImageToVideoPipeline", "I2V"),
        ("StableVideoDiffusionPipeline", "I2V"),
        ("SomeImagePipeline", "T2I"),
    ],
)
def test_diffusers_fallback_infers_video_task_from_pipeline_class(
    tmp_path, index_class, expected
):
    ckpt = _checkpoint_dir(tmp_path, index_class=index_class)
    info = registry.get_model_info(ckpt, backend="diffusers")
    assert info.pipeline_config_cls.task_type.name == expected


def test_the_launcher_resolves_h3_without_the_pipeline_stack():
    """Before it starts its workers, the launcher asks for the pipeline's config
    classes, for the model's classes with the pipeline import deferred and, in
    auto and speed mode, for the checkpoint partition to size. The config module
    answers all three, with and without the pipeline's name given, so none may
    import the pipeline, which brings every loader and the quantization
    registry. The same holds for the stage constants that MAGI-2 checks, for the
    --quantization-overrides rules and, when the checkpoint is sized, for the
    ranks that share an encoder and the weights that H3 rebuilds. H3 needs none
    of the large libraries listed below for this or to pack its config. Its
    ServerArgs validation, which does not run here, imports some of them."""
    code = """
import sys
from types import SimpleNamespace

import torch

# A device backend that torch loads by itself can bring some of the libraries.
with_torch = set(sys.modules)
from sglang.multimodal_gen import registry
from sglang.multimodal_gen.configs.pipeline_configs.magi2 import Magi2PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.runtime.managers.worker_bootstrap import ServerArgsPayload
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args.auto_tune import ServerArgsAutoTuner

assert registry.get_pipeline_config_classes("MiniMaxH3Pipeline") is not None
with registry.defer_pipeline_import():
    info = registry.get_model_info("MiniMaxAI/MiniMax-H3")
assert info.pipeline == "MiniMaxH3Pipeline", info
assert info.pipeline_config_cls is MiniMaxH3PipelineConfig, info
for name in (None, "MiniMaxH3Pipeline"):
    tuner = ServerArgsAutoTuner(
        SimpleNamespace(
            pipeline_class_name=name,
            pipeline_config=MiniMaxH3PipelineConfig(),
            model_path="MiniMaxAI/MiniMax-H3",
            model_variant="fl2va",
            model_subfolder=None,
            is_arg_explicitly_set=lambda name: False,
            explicit_residency_mode=lambda component: None,
        )
    )
    assert tuner._checkpoint_subfolder() == "FL2VA"
args = tuner.server_args
vars(args).update(
    backend="auto",
    num_gpus=2,
    disagg_mode=False,
    encoder_parallel="fold",
    batching_max_size=1,
    performance_mode="manual",
    transformer_weights_path=None,
    component_quantizations={},
    minimax_h3_adaln_online=None,
    _resolve_cfg_and_sp_degrees=lambda: SimpleNamespace(
        tp_size=1, dp_size=1, sp_degree=2
    ),
)
tuner._checkpoint_configs["text_encoder"] = {
    "num_attention_heads": 32,
    "intermediate_size": 1024,
}
assert tuner._resolved_encoder_ranks("text_encoder") == 2
assert args.pipeline_config.auto_resident_weight_savings_gb(args) == 0.0
ServerArgsPayload.capture(args.pipeline_config)
libraries = sys.modules.keys() - with_torch
# The text config of MAGI-2 comes from transformers, which brings torch._dynamo.
Magi2PipelineConfig().check_stage_invariants()
ServerArgs._normalize_quantization_overrides(
    SimpleNamespace(quantization="fp8", quantization_overrides=["blocks.0=mxfp4"])
)
runtime = "sglang.multimodal_gen.runtime."
heavy = [
    name
    for name in (
        runtime + "cache.conditioning",
        runtime + "loader.component_loaders.text_encoder_loader",
        runtime + "loader.gguf_weights",
        runtime + "pipelines.minimax_h3_pipeline",
        runtime + "pipelines_core.composed_pipeline_base",
        runtime + "loader.fsdp_load",
        runtime + "layers.quantization.configs.base_config",
    )
    if name in sys.modules
]
heavy += libraries & {
    "diffusers",
    "torch._dynamo",
    "torch.distributed.fsdp",
    "torch.distributed.tensor",
    "torchcodec",
    "torchvision",
}
assert not heavy, heavy
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_an_encoder_layer_does_not_import_the_model_runner():
    """The runner brings about a thousand modules that a diffusion worker never uses."""
    code = "import sys, sglang.srt.layers.qk_norm\n"
    code += "assert 'sglang.srt.model_executor.runner' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=600)


@pytest.mark.parametrize(
    "model_path, pipeline_class_name",
    [
        ("Lightricks/LTX-2.5-Diffusers", "LTX2Pipeline"),
        ("Efficient-Large-Model/SANA-Video_2.0_5B_720p", None),
        ("tencent/HunyuanImage-3.0-Instruct", None),
    ],
)
def test_the_launcher_reads_configs_not_pipelines(model_path, pipeline_class_name):
    """Neither the parser's model-specific flags, nor the checkpoint partition,
    nor whether the model is served in realtime need the pipeline or a stage,
    with --pipeline-class-name or for a model that is not in the Diffusers
    layout. Nor does telling a diffusion model by that flag."""
    argv = ["--model-path", model_path]
    if pipeline_class_name:
        argv += ["--pipeline-class-name", pipeline_class_name]
    code = f"""
import argparse, sys
from types import SimpleNamespace
from sglang.cli.utils import is_registered_native_pipeline
from sglang.multimodal_gen import registry
from sglang.multimodal_gen.runtime.entrypoints.cli.utils import (
    add_resolved_pipeline_config_cli_args,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    has_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.server_args.auto_tune import ServerArgsAutoTuner

argv = {argv!r}
assert is_registered_native_pipeline({pipeline_class_name!r}) is {bool(pipeline_class_name)}
add_resolved_pipeline_config_cli_args(argparse.ArgumentParser(), argv=argv)
config_info = registry._get_config_info(argv[1])
assert config_info is not None, argv
tuner = ServerArgsAutoTuner(
    SimpleNamespace(
        pipeline_class_name={pipeline_class_name!r},
        pipeline_config=config_info.pipeline_config_cls(),
        model_path=argv[1],
        model_variant=None,
        model_subfolder=None,
        is_arg_explicitly_set=lambda name: False,
        explicit_residency_mode=lambda component: None,
    )
)
assert tuner._checkpoint_subfolder() is None
assert not has_realtime_model_adapter(tuner.server_args)
runtime = "sglang.multimodal_gen.runtime."
heavy = [
    name
    for name in sys.modules
    if name.startswith(runtime + "pipelines.")
    or name.startswith(runtime + "entrypoints.openai.realtime.adapters.")
    or name == runtime + "loader.fsdp_load"
]
assert not heavy, heavy
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_a_worker_imports_the_configs_of_its_model_only():
    """A worker takes the launcher's answer about its model, and the modules that
    serve every model do not import the configs of one."""
    model_path = "black-forest-labs/FLUX.1-dev"
    info = registry._get_config_info(model_path)
    code = f"""
import sys
from sglang.multimodal_gen import registry
from sglang.multimodal_gen.runtime.managers import gpu_worker, scheduler

registry.use_resolved_config_names({registry.get_resolved_config_names(model_path)!r})
info = registry._get_config_info({model_path!r})
# A process that starts workers itself passes the answer on.
assert registry.get_resolved_config_names({model_path!r})
print(info.sampling_param_cls.__name__, info.pipeline_config_cls.__name__)
package = "sglang.multimodal_gen.configs.pipeline_configs."
print(*sorted(name[len(package):] for name in sys.modules if name.startswith(package)))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]
    classes, modules = result.stdout.splitlines()[-2:]
    assert classes.split() == [
        info.sampling_param_cls.__name__,
        info.pipeline_config_cls.__name__,
    ]
    assert modules.split() == ["base", "flux", "hunyuan", "model_deployment_config"]


def test_is_config_names_the_defining_modules():
    from sglang.multimodal_gen.configs import pipeline_configs

    for name in pipeline_configs._EXPORTS:
        config = object.__new__(getattr(pipeline_configs, name))
        assert pipeline_configs.is_config(config, name), name
        assert pipeline_configs.is_config(config, "PipelineConfig"), name
    assert not pipeline_configs.is_config(config, "WanT2V480PConfig")
