# SPDX-License-Identifier: Apache-2.0
"""Unit tests for multimodal weight-loading utilities."""

import fnmatch
import json
import os
import shutil
import tempfile
import unittest
from functools import partial
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from huggingface_hub import constants, parse_local_safetensors_file_metadata
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file

from sglang.multimodal_gen.runtime.loader.utils import (
    _list_safetensors_files,
    checkpoint_bytes,
    checkpoint_component_sizes,
    dit_parameter_count,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weight_readers import safetensors_mmap
from sglang.multimodal_gen.runtime.loader.weight_readers.safetensors_mmap import (
    SafetensorsMmapReader,
    on_device_or_cpu,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    _disable_runai_streamer_rank_discovery_collective,
    get_lock,
    load_safetensors_file,
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.loader.weights.source import (
    filter_duplicate_precision_variant_safetensors,
)
from sglang.multimodal_gen.runtime.post_training.tensor_update_checker import (
    compute_tensor_sha256,
)
from sglang.test.test_utils import CustomTestCase

_DIST_STREAMER_MOD = "runai_model_streamer.distributed_streamer.distributed_streamer"


class TestPrecisionVariantSelection(unittest.TestCase):
    def test_prefers_canonical_family_across_shard_layouts(self):
        files = [
            "/tmp/model.safetensors",
            "/tmp/model.fp16-00001-of-00002.safetensors",
            "/tmp/model.fp16-00002-of-00002.safetensors",
            "/tmp/other.bf16.safetensors",
        ]

        self.assertEqual(
            filter_duplicate_precision_variant_safetensors(files),
            ["/tmp/model.safetensors", "/tmp/other.bf16.safetensors"],
        )

    def test_index_selection_precedes_canonical_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            canonical = model_dir / "model.safetensors"
            variant = model_dir / "model.fp16.safetensors"
            index = model_dir / "model.safetensors.index.json"
            canonical.touch()
            variant.touch()
            index.write_text('{"weight_map":{"weight":"model.fp16.safetensors"}}')

            selected = _list_safetensors_files(str(model_dir), index_file=index.name)

        self.assertEqual(selected, [str(variant)])

    def test_raw_candidates_preserve_explicit_precision_choice(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            canonical = model_dir / "model.safetensors"
            variant = model_dir / "model.fp16.safetensors"
            canonical.touch()
            variant.touch()

            selected = _list_safetensors_files(str(model_dir), raw_candidates=True)

        self.assertEqual(selected, [str(variant), str(canonical)])

    def test_precision_only_index_is_discovered(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            shard = model_dir / "model.fp16-00001-of-00001.safetensors"
            index = model_dir / "model.fp16.safetensors.index.json"
            shard.touch()
            index.write_text(
                '{"weight_map":{"weight":"model.fp16-00001-of-00001.safetensors"}}'
            )

            selected = _list_safetensors_files(str(model_dir))

        self.assertEqual(selected, [str(shard)])

    def test_checkpoint_bytes_counts_only_selected_family(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            canonical = model_dir / "model.safetensors"
            variant = model_dir / "model.fp16.safetensors"
            canonical.write_bytes(b"a" * 17)
            variant.write_bytes(b"b" * 11)

            self.assertEqual(checkpoint_bytes(str(model_dir)), 17)

    def test_checkpoint_bytes_supports_explicit_file(self):
        with tempfile.NamedTemporaryFile() as checkpoint:
            checkpoint.write(b"checkpoint")
            checkpoint.flush()

            self.assertEqual(checkpoint_bytes(checkpoint.name), 10)


_LOADER_UTILS = "sglang.multimodal_gen.runtime.loader.utils"
_SNAPSHOT_DOWNLOAD = f"{_LOADER_UTILS}.snapshot_download"
_TWO_SHARD_INDEX = (
    '{"weight_map":{"a":"shard-1.safetensors","b":"shard-2.safetensors"}}'
)


def _write_sharded_transformer(root: Path) -> None:
    transformer = root / "transformer"
    transformer.mkdir(parents=True)
    safetensors_save_file({"a": torch.zeros(3, 4)}, transformer / "shard-1.safetensors")
    safetensors_save_file(
        {"b": torch.zeros(5, dtype=torch.bfloat16)},
        transformer / "shard-2.safetensors",
    )
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        _TWO_SHARD_INDEX
    )


class TestDitParameterCount(CustomTestCase):
    def test_counts_every_indexed_shard_across_float_dtypes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_sharded_transformer(Path(tmpdir) / "sub")

            self.assertEqual(
                dit_parameter_count(tmpdir, subfolder="sub", revision=None), 17
            )

    def test_counts_the_canonical_file_over_a_precision_variant(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            transformer = Path(tmpdir) / "transformer"
            transformer.mkdir()
            safetensors_save_file(
                {"w": torch.zeros(2, 3)},
                transformer / "diffusion_pytorch_model.safetensors",
            )
            safetensors_save_file(
                {"w": torch.zeros(2, 3, dtype=torch.float16)},
                transformer / "diffusion_pytorch_model.fp16.safetensors",
            )

            self.assertEqual(
                dit_parameter_count(tmpdir, subfolder=None, revision=None), 6
            )

    def test_expands_a_home_relative_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_sharded_transformer(Path(tmpdir) / "model")
            with patch.dict(os.environ, {"HOME": tmpdir}):
                self.assertEqual(
                    dit_parameter_count("~/model", subfolder=None, revision=None), 17
                )

    def test_missing_shard_or_quantized_weights_leave_the_dit_unsized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_shard = Path(tmpdir) / "missing" / "transformer"
            missing_shard.mkdir(parents=True)
            (
                missing_shard / "diffusion_pytorch_model.safetensors.index.json"
            ).write_text(_TWO_SHARD_INDEX)
            quantized = Path(tmpdir) / "quantized" / "transformer"
            quantized.mkdir(parents=True)
            safetensors_save_file(
                {
                    "w": torch.zeros(2, 3, dtype=torch.float8_e4m3fn),
                    "scale": torch.ones(1),
                },
                quantized / "diffusion_pytorch_model.safetensors",
            )

            for model_dir in ("missing", "quantized"):
                with self.subTest(model_dir=model_dir):
                    self.assertIsNone(
                        dit_parameter_count(
                            os.path.join(tmpdir, model_dir),
                            subfolder=None,
                            revision=None,
                        )
                    )

    def test_single_file_checkpoint_is_not_sized(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            snapshot_download = Mock()
            with patch(_SNAPSHOT_DOWNLOAD, snapshot_download):
                self.assertIsNone(
                    dit_parameter_count(checkpoint.name, subfolder=None, revision=None)
                )

        snapshot_download.assert_not_called()

    def test_cached_hub_snapshot_is_sized_without_the_network(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_sharded_transformer(Path(tmpdir))
            hub_download = Mock()
            with (
                patch(_SNAPSHOT_DOWNLOAD, return_value=tmpdir) as snapshot_download,
                patch(f"{_LOADER_UTILS}.hf_hub_download", hub_download),
            ):
                self.assertEqual(
                    dit_parameter_count("org/model", subfolder=None, revision="abc"),
                    17,
                )

        hub_download.assert_not_called()
        self.assertTrue(snapshot_download.call_args.kwargs["local_files_only"])
        self.assertEqual(snapshot_download.call_args.kwargs["revision"], "abc")

    def test_hub_headers_size_an_uncached_or_partly_cached_repo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            index = Path(tmpdir) / "index.json"
            index.write_text(_TWO_SHARD_INDEX)
            # a cached snapshot whose second shard never finished downloading
            partial = Path(tmpdir) / "partial"
            _write_sharded_transformer(partial)
            (partial / "transformer" / "shard-2.safetensors").unlink()
            both_reading = Barrier(2, timeout=10)

            def header(*, repo_id, filename, revision):
                self.assertEqual((repo_id, revision), ("org/model", "abc"))
                both_reading.wait()
                return SimpleNamespace(parameter_count={"F32": 10, "BF16": 2})

            for snapshot in (
                Mock(side_effect=LocalEntryNotFoundError("not cached")),
                Mock(return_value=str(partial)),
            ):
                with (
                    self.subTest(snapshot=snapshot),
                    patch.dict(os.environ, {"SGLANG_USE_MODELSCOPE": "0"}),
                    patch(_SNAPSHOT_DOWNLOAD, snapshot),
                    patch(f"{_LOADER_UTILS}.hf_hub_download", return_value=str(index)),
                    patch(
                        f"{_LOADER_UTILS}.parse_safetensors_file_metadata",
                        side_effect=header,
                    ) as parse,
                ):
                    self.assertEqual(
                        dit_parameter_count(
                            "org/model", subfolder=None, revision="abc"
                        ),
                        24,
                    )
                    self.assertCountEqual(
                        [call.kwargs["filename"] for call in parse.call_args_list],
                        [
                            "transformer/shard-1.safetensors",
                            "transformer/shard-2.safetensors",
                        ],
                    )

    def test_one_bad_hub_shard_does_not_report_a_partial_size(self):
        def header(*, filename, **kwargs):
            if filename.endswith("shard-2.safetensors"):
                raise OSError("range request failed")
            return SimpleNamespace(parameter_count={"F32": 10})

        with tempfile.TemporaryDirectory() as tmpdir:
            index = Path(tmpdir) / "index.json"
            index.write_text(_TWO_SHARD_INDEX)
            with (
                patch.dict(os.environ, {"SGLANG_USE_MODELSCOPE": "0"}),
                patch(_SNAPSHOT_DOWNLOAD, side_effect=LocalEntryNotFoundError("miss")),
                patch(f"{_LOADER_UTILS}.hf_hub_download", return_value=str(index)),
                patch(f"{_LOADER_UTILS}.parse_safetensors_file_metadata", header),
            ):
                self.assertIsNone(
                    dit_parameter_count("org/model", subfolder=None, revision=None)
                )

    def test_unreachable_hub_or_modelscope_leaves_the_dit_unsized(self):
        for use_modelscope, hub_download in (
            ("0", Mock(side_effect=LocalEntryNotFoundError("unreachable"))),
            ("1", Mock()),
        ):
            with (
                self.subTest(use_modelscope=use_modelscope),
                patch.dict(os.environ, {"SGLANG_USE_MODELSCOPE": use_modelscope}),
                patch(_SNAPSHOT_DOWNLOAD, side_effect=LocalEntryNotFoundError("miss")),
                patch(f"{_LOADER_UTILS}.hf_hub_download", hub_download),
                patch(f"{_LOADER_UTILS}.parse_safetensors_file_metadata") as parse,
            ):
                self.assertIsNone(
                    dit_parameter_count("org/model", subfolder=None, revision=None)
                )
                parse.assert_not_called()
                self.assertEqual(hub_download.called, use_modelscope == "0")


def _write_pipeline(root: Path) -> None:
    """A Diffusers layout: a 58-byte DiT, a 16-byte encoder and weightless parts."""
    _write_sharded_transformer(root)
    (root / "text_encoder").mkdir()
    safetensors_save_file(
        {"e": torch.zeros(4)}, root / "text_encoder" / "model.safetensors"
    )
    for weightless in ("tokenizer", "scheduler"):
        (root / weightless).mkdir()
        (root / weightless / "config.json").write_text("{}")
    (root / "model_index.json").write_text(
        '{"_class_name": "P", "transformer": ["diffusers", "T"], '
        '"text_encoder": ["transformers", "E"], "tokenizer": ["transformers", "K"], '
        '"scheduler": ["diffusers", "S"], "safety_checker": [null, null], '
        '"boundary_ratio": 0.9}'
    )


def _write_nested_vae_partition(root: Path) -> None:
    """MiniMax-H3's FL2VA layout: video_vae holds code at its top level and its
    weights in source/, where the pipeline's VAE selector points the loader."""
    _write_pipeline(root)
    vae = root / "video_vae"
    (vae / "source").mkdir(parents=True)
    (vae / "config.json").write_text("{}")
    (vae / "autoencoder.py").write_text("")
    safetensors_save_file({"v": torch.zeros(8)}, vae / "source" / "model.safetensors")
    index = json.loads((root / "model_index.json").read_text())
    index["video_vae"] = ["diffusers", "V"]
    (root / "model_index.json").write_text(json.dumps(index))


def _select_source_weights(component, paths):
    return (
        [f"{component}/source/model.safetensors"] if component == "video_vae" else paths
    )


class TestCheckpointComponentSizes(CustomTestCase):
    SIZES = {"transformer": (17, 58), "text_encoder": (4, 16)}

    def test_batchnorm_step_counter_does_not_unsize_the_checkpoint(self):
        # FLUX.2's VAE stores a BatchNorm, whose num_batches_tracked is int64
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_pipeline(root)
            (root / "vae").mkdir()
            bn = torch.nn.BatchNorm2d(8)
            safetensors_save_file(
                {f"bn.{k}": v for k, v in bn.state_dict().items()},
                root / "vae" / "diffusion_pytorch_model.safetensors",
            )
            index = json.loads((root / "model_index.json").read_text())
            index["vae"] = ["diffusers", "V"]
            (root / "model_index.json").write_text(json.dumps(index))

            self.assertEqual(
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None),
                {**self.SIZES, "vae": (32, 128)},
            )

    def test_list_valued_pipeline_setting_is_not_a_component(self):
        # Qwen-Image-2.1-Turbo keeps its sampling grid in model_index.json
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_pipeline(root)
            index = json.loads((root / "model_index.json").read_text())
            index["sample_sigmas"] = [1.0, 0.978453, 0.414568]
            (root / "model_index.json").write_text(json.dumps(index))

            self.assertEqual(
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None),
                self.SIZES,
            )

    def test_sizes_every_weighted_component(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_pipeline(Path(tmpdir) / "sub")

            self.assertEqual(
                checkpoint_component_sizes(tmpdir, subfolder="sub", revision=None),
                self.SIZES,
            )

    def test_cached_hub_snapshot_is_sized_without_the_network(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_pipeline(Path(tmpdir))
            with patch(_SNAPSHOT_DOWNLOAD, return_value=tmpdir) as snapshot_download:
                self.assertEqual(
                    checkpoint_component_sizes(
                        "org/model", subfolder=None, revision="abc"
                    ),
                    self.SIZES,
                )
        self.assertTrue(snapshot_download.call_args.kwargs["local_files_only"])

    def test_cached_partition_is_sized_without_requiring_other_partitions(self):
        # sglang downloads only FL2VA/** for MiniMax-H3 fl2va; Ref2VA is absent
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_pipeline(Path(tmpdir) / "FL2VA")
            with patch(_SNAPSHOT_DOWNLOAD, return_value=tmpdir) as snapshot_download:
                self.assertEqual(
                    checkpoint_component_sizes(
                        "org/model", subfolder="FL2VA", revision="abc"
                    ),
                    self.SIZES,
                )
        self.assertEqual(
            snapshot_download.call_args.kwargs["allow_patterns"],
            ["FL2VA/model_index.json", "FL2VA/modular_model_index.json"],
        )

    def test_partial_download_other_formats_or_quantized_weights_are_unsized(self):
        cases = {
            # only model_index.json fetched so far, as before the worker downloads
            "index only": lambda root: shutil.rmtree(root / "text_encoder"),
            "missing shard": lambda root: (
                root / "transformer" / "shard-2.safetensors"
            ).unlink(),
            "bin weights": lambda root: (
                (root / "text_encoder" / "model.safetensors").unlink(),
                (root / "text_encoder" / "pytorch_model.bin").write_bytes(b"0"),
            ),
            "quantized": lambda root: safetensors_save_file(
                {"q": torch.zeros(4, dtype=torch.float8_e4m3fn)},
                root / "text_encoder" / "model.safetensors",
            ),
        }
        for name, damage in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmpdir:
                _write_pipeline(Path(tmpdir))
                damage(Path(tmpdir))
                self.assertIsNone(
                    checkpoint_component_sizes(tmpdir, subfolder=None, revision=None)
                )

    def test_cold_partial_and_warm_hub_snapshots_have_identical_sizes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "upstream"
            cached = Path(tmpdir) / "cache"
            _write_pipeline(repo / "sub")
            info = SimpleNamespace(
                sha="pinned",
                siblings=[
                    SimpleNamespace(rfilename=p.relative_to(repo).as_posix())
                    for p in repo.rglob("*")
                    if p.is_file()
                ],
            )

            def fetch_json(repo_id, filename, *, revision):
                self.assertEqual((repo_id, revision), ("org/model", "pinned"))
                self.assertTrue(filename.endswith(".json"))
                return str(repo / filename)

            def header(*, repo_id, filename, revision):
                self.assertEqual((repo_id, revision), ("org/model", "pinned"))
                return parse_local_safetensors_file_metadata(repo / filename)

            def size():
                return checkpoint_component_sizes(
                    "org/model", subfolder="sub", revision="branch"
                )

            with (
                patch(_SNAPSHOT_DOWNLOAD, return_value=str(cached)),
                patch(f"{_LOADER_UTILS}.model_info", return_value=info) as listing,
                patch(f"{_LOADER_UTILS}.hf_hub_download", side_effect=fetch_json),
                patch(
                    f"{_LOADER_UTILS}.parse_safetensors_file_metadata",
                    side_effect=header,
                ) as headers,
            ):
                self.assertEqual(size(), self.SIZES)
                listing.assert_called_once_with(
                    "org/model",
                    revision="branch",
                    timeout=constants.HF_HUB_ETAG_TIMEOUT,
                )
                self.assertEqual(headers.call_count, 3)
                shutil.copytree(repo, cached)
                encoder = Path("sub/text_encoder/model.safetensors")
                (cached / encoder).unlink()
                self.assertEqual(size(), self.SIZES)
                self.assertEqual(listing.call_count, 2)
                shutil.copyfile(repo / encoder, cached / encoder)
                listing.reset_mock()
                headers.reset_mock()
                self.assertEqual(size(), self.SIZES)
                listing.assert_not_called()
                headers.assert_not_called()

    def test_partition_with_nested_vae_weights_is_sized_from_cache_without_the_network(
        self,
    ):
        """A partition whose VAE weights sit below the component folder must be
        sized from a local directory or a warm cache that holds only that
        partition, with no Hub request; a cold cache sizes it from the Hub."""
        sizes = {**self.SIZES, "video_vae": (8, 32)}
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "upstream"
            cached = Path(tmpdir) / "cache"
            for partition in ("FL2VA", "Ref2VA"):
                _write_nested_vae_partition(repo / partition)
            listing = [
                p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file()
            ]
            shutil.copytree(repo / "FL2VA", cached / "FL2VA")

            def warm_snapshot(*, repo_id, revision, allow_patterns, local_files_only):
                # an online snapshot_download leaves the whole repo listing in the
                # cache, so a pattern matching an absent partition fails the lookup
                wanted = [
                    f
                    for f in listing
                    if any(fnmatch.fnmatch(f, pattern) for pattern in allow_patterns)
                ]
                if not all((cached / f).is_file() for f in wanted):
                    raise LocalEntryNotFoundError("incomplete snapshot")
                return str(cached)

            def size(model_path, select=_select_source_weights):
                return checkpoint_component_sizes(
                    model_path,
                    subfolder="FL2VA",
                    revision=None,
                    select_vae_weight_files=select,
                )

            with (
                patch(_SNAPSHOT_DOWNLOAD, side_effect=warm_snapshot),
                patch(f"{_LOADER_UTILS}.model_info") as hub_listing,
                patch(f"{_LOADER_UTILS}.hf_hub_download") as hub_json,
                patch(f"{_LOADER_UTILS}.parse_safetensors_file_metadata") as headers,
            ):
                self.assertEqual(size(str(repo)), sizes)
                self.assertEqual(size("org/model"), sizes)
                # without the selector the VAE has no weights the loader would read
                self.assertIsNone(size(str(repo), select=lambda c, paths: paths))
                (cached / "FL2VA/video_vae/source/model.safetensors").unlink()
                self.assertIsNone(size(str(cached)))
                for hub_call in (hub_listing, hub_json, headers):
                    hub_call.assert_not_called()

            info = SimpleNamespace(
                sha="pinned", siblings=[SimpleNamespace(rfilename=f) for f in listing]
            )
            with (
                patch(_SNAPSHOT_DOWNLOAD, side_effect=LocalEntryNotFoundError("cold")),
                patch(f"{_LOADER_UTILS}.model_info", return_value=info),
                patch(
                    f"{_LOADER_UTILS}.hf_hub_download",
                    side_effect=lambda repo_id, filename, *, revision: str(
                        repo / filename
                    ),
                ),
                patch(
                    f"{_LOADER_UTILS}.parse_safetensors_file_metadata",
                    side_effect=lambda *, repo_id, filename, revision: (
                        parse_local_safetensors_file_metadata(repo / filename)
                    ),
                ),
            ):
                self.assertEqual(size("org/model"), sizes)

    def test_missing_numbered_shard_without_an_index_is_not_a_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_pipeline(root)
            (root / "text_encoder/model.safetensors").rename(
                root / "text_encoder/model-00001-of-00002.safetensors"
            )
            self.assertIsNone(
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None)
            )

    def test_shard_index_without_shards_is_unsized_not_zero(self):
        # `hf download --include "*.json"` fetches a model's index but not its
        # shards; such a folder is not a weightless tokenizer or scheduler
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_pipeline(root)
            for shard in (root / "transformer").glob("*.safetensors"):
                shard.unlink()
            for shard in (root / "text_encoder").glob("*.safetensors"):
                shard.unlink()
            (root / "text_encoder" / "model.safetensors.index.json").write_text(
                '{"weight_map": {"e": "model.safetensors"}}'
            )
            self.assertIsNone(
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None)
            )

    def test_checkpoint_without_any_sized_component_is_unsized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for weightless in ("tokenizer", "scheduler"):
                (root / weightless).mkdir()
                (root / weightless / "config.json").write_text("{}")
            (root / "model_index.json").write_text(
                '{"tokenizer": ["transformers", "K"], "scheduler": ["diffusers", "S"]}'
            )
            self.assertIsNone(
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None)
            )

    def test_modular_model_index_local_cached_and_hub_are_sized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_pipeline(root)
            standard_index = json.loads((root / "model_index.json").read_text())
            (root / "model_index.json").unlink()
            modular_index = {
                "_class_name": "AnimaModularPipeline",
                "_blocks_class_name": "AnimaAutoBlocks",
            }
            for name, spec in standard_index.items():
                if isinstance(spec, list):
                    modular_index[name] = [
                        spec[0],
                        spec[1],
                        {
                            "pretrained_model_name_or_path": "org/modular-model",
                            "subfolder": name,
                            "revision": None,
                            "variant": None,
                            "type_hint": spec,
                        },
                    ]
                else:
                    modular_index[name] = spec
            (root / "modular_model_index.json").write_text(json.dumps(modular_index))

            # Local directory
            self.assertEqual(
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None),
                self.SIZES,
            )

            # Cached HF hub snapshot
            with patch(_SNAPSHOT_DOWNLOAD, return_value=tmpdir) as snapshot_download:
                self.assertEqual(
                    checkpoint_component_sizes(
                        "org/modular-model", subfolder=None, revision="abc"
                    ),
                    self.SIZES,
                )
            self.assertEqual(
                snapshot_download.call_args.kwargs["allow_patterns"],
                ["model_index.json", "modular_model_index.json"],
            )

            # Cold HF hub listing
            info = SimpleNamespace(
                sha="pinned",
                siblings=[
                    SimpleNamespace(rfilename=f.relative_to(root).as_posix())
                    for f in root.rglob("*")
                    if f.is_file()
                ],
            )
            with (
                patch(_SNAPSHOT_DOWNLOAD, side_effect=LocalEntryNotFoundError("cold")),
                patch(f"{_LOADER_UTILS}.model_info", return_value=info),
                patch(
                    f"{_LOADER_UTILS}.hf_hub_download",
                    side_effect=lambda repo_id, filename, *, revision: str(
                        root / filename
                    ),
                ),
                patch(
                    f"{_LOADER_UTILS}.parse_safetensors_file_metadata",
                    side_effect=lambda *, repo_id, filename, revision: (
                        parse_local_safetensors_file_metadata(root / filename)
                    ),
                ),
            ):
                self.assertEqual(
                    checkpoint_component_sizes(
                        "org/modular-model", subfolder=None, revision=None
                    ),
                    self.SIZES,
                )

    def test_modular_component_with_mismatched_subfolder_is_unsized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_pipeline(root)
            (root / "model_index.json").unlink()
            (root / "modular_model_index.json").write_text(
                json.dumps(
                    {
                        "_class_name": "ModularPipe",
                        "transformer": [
                            "diffusers",
                            "T",
                            {
                                "pretrained_model_name_or_path": "org/other",
                                "subfolder": "alt_transformer",
                            },
                        ],
                    }
                )
            )
            self.assertIsNone(
                checkpoint_component_sizes(tmpdir, subfolder=None, revision=None)
            )

    def test_unreachable_uncached_repo_is_unsized(self):
        with (
            patch(_SNAPSHOT_DOWNLOAD, side_effect=LocalEntryNotFoundError("miss")),
            patch(f"{_LOADER_UTILS}.model_info", side_effect=OSError("offline")),
        ):
            self.assertIsNone(
                checkpoint_component_sizes("org/model", subfolder=None, revision=None)
            )


class TestDisableRunaiStreamerRankDiscoveryCollective(unittest.TestCase):
    def test_never_touches_torch_distributed_even_when_initialized(self):
        from runai_model_streamer.distributed_streamer.distributed_streamer import (
            _distributedStreamerParams,
        )

        _disable_runai_streamer_rank_discovery_collective()

        with (
            patch(f"{_DIST_STREAMER_MOD}.dist.is_initialized", return_value=True),
            patch(f"{_DIST_STREAMER_MOD}.dist.get_world_size", return_value=2),
            patch(f"{_DIST_STREAMER_MOD}.dist.get_rank", return_value=1),
            patch(f"{_DIST_STREAMER_MOD}.dist.new_group") as mock_new_group,
            patch(f"{_DIST_STREAMER_MOD}.dist.all_gather_object") as mock_all_gather,
            patch(f"{_DIST_STREAMER_MOD}.dist.destroy_process_group") as mock_destroy,
        ):
            result = _distributedStreamerParams().find_local_ranks()

        mock_new_group.assert_not_called()
        mock_all_gather.assert_not_called()
        mock_destroy.assert_not_called()
        # rank is still reported correctly -- only the collective is gone
        self.assertEqual(result, (1, 1, [[1]]))

    def test_reports_rank_zero_when_not_distributed(self):
        from runai_model_streamer.distributed_streamer.distributed_streamer import (
            _distributedStreamerParams,
        )

        _disable_runai_streamer_rank_discovery_collective()

        with patch(f"{_DIST_STREAMER_MOD}.dist.is_initialized", return_value=False):
            result = _distributedStreamerParams().find_local_ranks()

        self.assertEqual(result, (1, 0, [[0]]))

    def test_idempotent_across_repeated_calls(self):
        # Import-time application plus any re-import/re-entry must not stack
        # wrappers or otherwise change behavior.
        _disable_runai_streamer_rank_discovery_collective()
        _disable_runai_streamer_rank_discovery_collective()

        from runai_model_streamer.distributed_streamer.distributed_streamer import (
            _distributedStreamerParams,
        )

        with (
            patch(f"{_DIST_STREAMER_MOD}.dist.is_initialized", return_value=True),
            patch(f"{_DIST_STREAMER_MOD}.dist.get_world_size", return_value=4),
            patch(f"{_DIST_STREAMER_MOD}.dist.get_rank", return_value=3),
            patch(f"{_DIST_STREAMER_MOD}.dist.new_group") as mock_new_group,
        ):
            result = _distributedStreamerParams().find_local_ranks()

        mock_new_group.assert_not_called()
        self.assertEqual(result, (1, 3, [[3]]))

    def test_noop_when_library_missing_attribute(self):
        # Defensive path: if a future runai_model_streamer release renames or
        # removes find_local_ranks, patching must skip (with a warning) rather
        # than crash import.
        import sglang.multimodal_gen.runtime.loader.weight_utils as wu

        class _StubParams:
            pass

        with patch(f"{_DIST_STREAMER_MOD}._distributedStreamerParams", _StubParams):
            wu._disable_runai_streamer_rank_discovery_collective()  # must not raise

        self.assertFalse(hasattr(_StubParams, "find_local_ranks"))


class TestDiffusionWeightLock(unittest.TestCase):
    def test_long_snapshot_path_uses_bounded_lock_filename(self):
        component_path = os.path.join(
            "/scratch",
            "models--" + "very-long-repository-name-" * 8,
            "snapshots",
            "a" * 64,
            "transformer",
            "config.json",
        )

        with tempfile.TemporaryDirectory() as lock_dir:
            lock = get_lock(component_path, lock_dir)
            lock_filename = os.path.basename(lock.lock_file)

            self.assertLessEqual(len(os.fsencode(lock_filename)), 255)
            with lock:
                self.assertTrue(os.path.exists(lock.lock_file))


class TestCheckpointReadFailure(unittest.TestCase):
    def test_failed_read_never_removes_checkpoint_or_shared_blob(self):
        for symlink in (False, True):
            for error in (None, PermissionError("denied"), OSError("I/O error")):
                with (
                    self.subTest(symlink=symlink, error=error),
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    root = Path(tmpdir)
                    blob = root / "blob"
                    if error is None:
                        blob.write_bytes(b"incomplete safetensors")
                    else:
                        safetensors_save_file({"weight": torch.ones(2)}, blob)
                    original = blob.read_bytes()
                    path = root / "model.safetensors"
                    if symlink:
                        path.symlink_to(blob)
                    else:
                        blob.rename(path)
                        blob = path
                    other_snapshot = root / "other.safetensors"
                    other_snapshot.symlink_to(blob)

                    with patch(
                        "sglang.multimodal_gen.runtime.loader.weight_utils.safe_open",
                        side_effect=error,
                        wraps=safe_open,
                    ):
                        with self.assertRaises(RuntimeError):
                            next(
                                safetensors_weights_iterator(
                                    [str(path)], use_runai_model_streamer=False
                                )
                            )

                    self.assertTrue(
                        path.exists(), "loader removed the requested checkpoint"
                    )
                    self.assertEqual(path.is_symlink(), symlink)
                    self.assertEqual(blob.read_bytes(), original)
                    self.assertEqual(other_snapshot.read_bytes(), original)
                    if error is not None:
                        loaded = dict(
                            safetensors_weights_iterator(
                                [str(path)], use_runai_model_streamer=False
                            )
                        )
                        torch.testing.assert_close(loaded["weight"], torch.ones(2))


class TestLoadOntoDeviceSafetensorsRejects(unittest.TestCase):
    """safetensors rejects unsupported out-of-tree device names,
    so loads onto such a device must read on CPU and then move."""

    # PyTorch's default name for an out-of-tree backend.
    _UNSUPPORTED_DEVICE = "privateuseone:0"

    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.path = str(Path(tmpdir.name) / "model.safetensors")
        self.tensors = {
            "a.weight": torch.ones(2, 3),
            "b.weight": torch.zeros(4, dtype=torch.bfloat16),
        }
        safetensors_save_file(self.tensors, self.path)
        with self.assertRaises(SafetensorError):
            with safe_open(self.path, framework="pt", device=self._UNSUPPORTED_DEVICE):
                pass

    def _assert_loads_onto_the_device(self, load) -> None:
        # No backend is registered for the device, so record each move instead.
        moved_to = []

        def record_move(tensor: torch.Tensor, device: str) -> torch.Tensor:
            moved_to.append(device)
            return tensor

        with patch.object(torch.Tensor, "to", record_move):
            loaded = load()
        self.assertEqual(moved_to, [self._UNSUPPORTED_DEVICE] * len(self.tensors))
        self.assertEqual(set(loaded), set(self.tensors))
        for name, expected in self.tensors.items():
            torch.testing.assert_close(loaded[name], expected, rtol=0, atol=0)

    def test_weights_iterator_loads_onto_the_plan_device(self):
        plan = WeightLoadPlan(
            checkpoint_load_device=torch.device(self._UNSUPPORTED_DEVICE)
        )
        self._assert_loads_onto_the_device(
            lambda: dict(
                safetensors_weights_iterator(
                    [self.path], use_runai_model_streamer=False, weight_load_plan=plan
                )
            )
        )

    def test_load_safetensors_file_loads_onto_the_device(self):
        self._assert_loads_onto_the_device(
            lambda: load_safetensors_file(self.path, device=self._UNSUPPORTED_DEVICE)
        )

    def test_device_safetensors_accepts_is_not_staged_through_cpu(self):
        # Opening on "cuda:0" needs no GPU; reading would.
        handle, move_to = on_device_or_cpu(
            partial(safe_open, self.path, framework="pt"), device="cuda:0"
        )
        with handle:
            self.assertIsNone(move_to)

    def test_reader_passes_a_device_safetensors_accepts_straight_through(self):
        # The key filter skips every tensor, so opening on cuda:0 needs no GPU.
        with patch.object(safetensors_mmap, "safe_open", wraps=safe_open) as spy:
            loaded = list(
                SafetensorsMmapReader().iter_weights(
                    [self.path],
                    device="cuda:0",
                    to_cpu=False,
                    key_filter=lambda _: False,
                    show_progress=False,
                )
            )
        self.assertEqual(loaded, [])
        spy.assert_called_once_with(self.path, framework="pt", device="cuda:0")


class TestPostTrainingTensorChecksum(unittest.TestCase):
    def test_scalar_bfloat16_tensor_has_sha256_checksum(self):
        scalar = torch.tensor(1.0, dtype=torch.bfloat16)

        digest = compute_tensor_sha256(scalar)

        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, compute_tensor_sha256(scalar))


if __name__ == "__main__":
    unittest.main()
