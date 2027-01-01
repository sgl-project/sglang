import copy
import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path

# Must match SuffixAutomaton::kSeparatorToken in suffix_automaton.h.
SEPARATOR_TOKEN = -(2**31)

# Default chunk size for streaming tokenized documents into the SAM.
DEFAULT_CHUNK_SIZE = 4096


# TokenizerManager initializes vocabulary once; each worker owns a snapshot.
# Replacing the source invalidates the snapshot.
class _CorpusTokenizer(threading.local):
    def __init__(self):
        self._source = None
        self._tokenizer = None

    def get(self, source):
        if self._source is not source:
            tokenizer = copy.deepcopy(source)
            self._source = source
            self._tokenizer = tokenizer
        return self._tokenizer


_CORPUS_TOKENIZER = _CorpusTokenizer()


def iter_external_corpus_chunks(
    path: str, tokenizer, max_tokens: int, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> Iterator[list[int]]:
    """Chunk documents and yield fixed-size token chunks from a JSONL corpus file."""
    corpus_path = Path(path)
    if not corpus_path.is_file():
        raise ValueError(f"External ngram corpus path does not exist: {path}")
    if tokenizer is None:
        raise ValueError("A tokenizer is required to load an external ngram corpus.")
    if max_tokens <= 0:
        raise ValueError("External ngram corpus max tokens must be positive.")

    total_tokens = 0
    has_previous_doc = False
    with corpus_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON in external ngram corpus at line {line_no}: {e.msg}"
                ) from e

            if not isinstance(record, str):
                raise ValueError(
                    "Invalid external ngram corpus record at line "
                    f"{line_no}: expected a JSON string."
                )

            token_ids = list(tokenizer.encode(record, add_special_tokens=False))
            if not token_ids:
                continue

            separator_cost = 1 if has_previous_doc else 0
            next_total_tokens = total_tokens + separator_cost + len(token_ids)
            if next_total_tokens > max_tokens:
                raise ValueError(
                    "External ngram corpus exceeds the configured token limit "
                    f"({max_tokens}) at line {line_no} after loading "
                    f"{total_tokens} tokens."
                )
            total_tokens = next_total_tokens

            if has_previous_doc:
                token_ids = [SEPARATOR_TOKEN] + token_ids
            for i in range(0, len(token_ids), chunk_size):
                yield token_ids[i : i + chunk_size]
            has_previous_doc = True


def prepare_external_corpus(
    *,
    tokenizer,
    file_path: str | None,
    documents: Sequence[str] | None,
    max_tokens: int,
    cancelled: threading.Event,
) -> tuple[list[list[int]], bool]:
    if file_path is None and documents is None:
        raise ValueError("Either file_path or documents must be provided.")
    if cancelled.is_set():
        return [], False

    tokenizer = _CORPUS_TOKENIZER.get(tokenizer)
    chunks = []
    if file_path is not None:
        with closing(
            iter_external_corpus_chunks(file_path, tokenizer, max_tokens)
        ) as source:
            while not cancelled.is_set():
                chunk = next(source, None)
                if chunk is None:
                    break
                chunks.append(chunk)
        return chunks, False

    total_tokens = 0
    for document in documents:
        if cancelled.is_set():
            break
        if not document:
            continue
        tokens = list(tokenizer.encode(document, add_special_tokens=False))
        if not tokens:
            continue
        if chunks:
            tokens = [SEPARATOR_TOKEN] + tokens
        if total_tokens + len(tokens) > max_tokens:
            return chunks, True
        chunks.append(tokens)
        total_tokens += len(tokens)
    return chunks, False
