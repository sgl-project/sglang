"""Export a three-codebook SID catalog for model-bundled beam search.

The input is a headerless CSV with one zero-based code triple per row, such as
`0,5,17`. Codes are relative to their codebook. Code `c` at depth `d` maps to
model token ID `token_start + d * codebook_size + c`.

Example:
    python examples/runtime/export_sid_trie.py catalog.csv ./model \
        --token-start 151700 --codebook-size 4096

Set `"beam_trie_output_head": true` in the model's config.json after exporting.
The model must already have the corresponding token IDs in its vocabulary.
Export to a local filesystem with hard-link support. For object-storage
mounts, export locally and copy the finished artifact into the model bundle.
"""

import argparse
import csv
import tempfile
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from sglang.srt.beam_search.trie_config import (
    TRIE_OUTPUT_HEAD_FILENAME,
    TRIE_OUTPUT_HEAD_FORMAT_VERSION,
)


def read_catalog(path: Path, codebook_size: int) -> list[tuple[int, int, int]]:
    codes = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        for row in reader:
            if not row:
                continue
            try:
                a, b, c = map(int, row)
            except ValueError as exc:
                raise ValueError(
                    f"Line {reader.line_num} must contain three integer codes"
                ) from exc
            if not all(0 <= code < codebook_size for code in (a, b, c)):
                raise ValueError(
                    f"Line {reader.line_num} has a code outside [0, {codebook_size})"
                )
            codes.add((a, b, c))
    if not codes:
        raise ValueError("The catalog must contain at least one SID")
    return sorted(codes)


def build_trie(catalog: list[tuple[int, int, int]]) -> dict[str, np.ndarray]:
    roots, level1, level2 = [], [], []
    level1_offsets, level2_offsets = [0], [0]
    for a, prefixes in groupby(catalog, key=itemgetter(0)):
        roots.append(a)
        for b, leaves in groupby(prefixes, key=itemgetter(1)):
            level1.append(b)
            level2.extend(c for _, _, c in leaves)
            level2_offsets.append(len(level2))
        level1_offsets.append(len(level1))
    return {
        "root_token_ids": np.asarray(roots, dtype=np.int64),
        "level1_offsets": np.asarray(level1_offsets, dtype=np.int64),
        "level1_token_ids": np.asarray(level1, dtype=np.int64),
        "level2_offsets": np.asarray(level2_offsets, dtype=np.int64),
        "level2_token_ids": np.asarray(level2, dtype=np.int64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("catalog", type=Path, help="Headerless CSV of SID code triples")
    parser.add_argument("model_dir", type=Path, help="Local model directory")
    parser.add_argument("--token-start", type=int, required=True)
    parser.add_argument("--codebook-size", type=int, required=True)
    args = parser.parse_args()
    if args.token_start < 0 or args.codebook_size <= 0:
        parser.error("--token-start must be nonnegative and --codebook-size positive")

    output = args.model_dir / TRIE_OUTPUT_HEAD_FILENAME
    if output.exists() or output.is_symlink():
        parser.error(f"Catalog already exists: {output}")
    try:
        catalog = read_catalog(path=args.catalog, codebook_size=args.codebook_size)
        metadata = {
            "format_version": str(TRIE_OUTPUT_HEAD_FORMAT_VERSION),
            "token_start": str(args.token_start),
            "codebook_size": str(args.codebook_size),
            "num_codebooks": "3",
        }
        # Publish the completed file without overwriting an existing catalog.
        with tempfile.TemporaryDirectory(dir=args.model_dir) as tmpdir:
            temporary_file = Path(tmpdir) / output.name
            save_file(build_trie(catalog), temporary_file, metadata=metadata)
            output.hardlink_to(temporary_file)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(catalog)} unique SIDs to {output}")


if __name__ == "__main__":
    main()
