import argparse
import atexit
import json
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import meteorjson
import requests
from fastapi import FastAPI, HTTPException, Request, Response
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import Hf3fsMetadataInterface
from sglang.srt.utils.json_response import ORJSONResponse

# --- Configuration ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# --- Data Models ---
class RankMetadata:
    """Holds all metadata for a single rank."""

    def __init__(self, num_pages: int):
        self.lock = threading.Lock()
        self.num_pages = num_pages
        self.free_pages: List[int] = list(range(num_pages))
        self.key_to_index: OrderedDict[str, int] = OrderedDict()
        # Generation of each key's current incarnation. Assigned from a
        # monotonic counter on every confirm_write, so a key that is
        # evicted/deleted and later re-created (possibly on the same page)
        # never compares equal to its previous incarnation. Readers compare
        # (page index, generation) before and after a file read to detect
        # that the page changed owner in between.
        self.key_to_generation: Dict[str, int] = {}
        self.next_generation: int = 1
        # Todo: Support multi files for HF3FS

    def exists_keys(self, keys: List[str]) -> List[bool]:
        """Check if keys exist in metadata."""
        with self.lock:
            return [key in self.key_to_index for key in keys]

    def reserve_and_allocate_page_indices(
        self, keys: List[Tuple[str, str]]
    ) -> List[Tuple[bool, int]]:
        """Reserve and allocate page indices for keys."""
        with self.lock:
            results = [None] * len(keys)
            new_keys_to_process = []

            for i, (key, prefix_key) in enumerate(keys):
                if key in self.key_to_index:
                    results[i] = (True, self.key_to_index[key])
                    self.key_to_index.move_to_end(key)
                else:
                    new_keys_to_process.append((i, key, prefix_key))

            # Todo: Implementing data eviction logic after HiCache supports prefix information pass-through
            for i, key, prefix_key in new_keys_to_process:
                if len(self.free_pages) > 0:
                    page_index = self.free_pages.pop()
                else:
                    evicted_key, page_index = self.key_to_index.popitem(last=False)
                    self.key_to_generation.pop(evicted_key, None)

                results[i] = (False, page_index)

            return results

    def confirm_write(
        self,
        written_keys_to_confirm: List[Tuple[str, int]],
        pages_to_release: List[int],
    ) -> None:
        """Confirm write operations and release pages."""
        with self.lock:
            for key, page_index in written_keys_to_confirm:
                self.key_to_index[key] = page_index
                self.key_to_index.move_to_end(key)
                self.key_to_generation[key] = self.next_generation
                self.next_generation += 1

            for page_index in pages_to_release:
                if page_index not in self.free_pages:
                    self.free_pages.append(page_index)

    def delete_keys(self, keys: List[str]) -> int:
        """Delete keys and return count of deleted keys."""
        with self.lock:
            count = 0
            for key in keys:
                if key in self.key_to_index:
                    page_index = self.key_to_index.pop(key)
                    self.key_to_generation.pop(key, None)
                    if page_index not in self.free_pages:
                        self.free_pages.append(page_index)
                    count += 1
            return count

    def clear_all(self) -> None:
        """Clear all metadata."""
        with self.lock:
            self.free_pages = list(range(self.num_pages))
            self.key_to_index.clear()
            self.key_to_generation.clear()
            # next_generation keeps increasing so keys re-created after a
            # clear never reuse a previous incarnation's generation.

    def get_page_indices(self, keys: List[str]) -> List[Optional[int]]:
        """Get page indices for keys."""
        return [
            page_ref[0] if page_ref is not None else None
            for page_ref in self.get_page_indices_with_generations(keys)
        ]

    def get_page_indices_with_generations(
        self, keys: List[str]
    ) -> List[Optional[Tuple[int, int]]]:
        """Get (page index, generation) pairs for keys."""
        with self.lock:
            results = []
            for key in keys:
                if key in self.key_to_index:
                    results.append(
                        (self.key_to_index[key], self.key_to_generation.get(key))
                    )
                    self.key_to_index.move_to_end(key)
                else:
                    results.append(None)
            return results


class GlobalMetadataState:
    """Manages the state for all ranks and persistence."""

    def __init__(self, persistence_path: Optional[str], save_interval: int):
        self.global_lock = threading.RLock()
        self.ranks: Dict[str, RankMetadata] = {}
        self.persistence_path = Path(persistence_path) if persistence_path else None
        self.save_interval = save_interval
        self.save_timer: Optional[threading.Timer] = None
        self.is_shutting_down = False

    def load_from_disk(self):
        if not self.persistence_path or not self.persistence_path.exists():
            logging.info("Persistence file not found. Starting with a clean state.")
            return

        logging.info(f"Loading state from {self.persistence_path}")
        try:
            with open(self.persistence_path, "r") as f:
                persisted_data = json.load(f)

            with self.global_lock:
                for key_str, data in persisted_data.items():
                    if ":" not in key_str:
                        key_str = f"{key_str}:kv"  # For backward compatibility
                    num_pages = data["num_pages"]
                    rank_meta = RankMetadata(num_pages)
                    rank_meta.free_pages = data["free_pages"]
                    rank_meta.key_to_index = OrderedDict(data["key_to_index"])
                    # Older persistence files have no generations; assign
                    # fresh ones so restored keys still compare consistently.
                    rank_meta.key_to_generation = dict(
                        data.get("key_to_generation", {})
                    )
                    for key in rank_meta.key_to_index:
                        if key not in rank_meta.key_to_generation:
                            rank_meta.key_to_generation[key] = rank_meta.next_generation
                            rank_meta.next_generation += 1
                    rank_meta.next_generation = max(
                        rank_meta.next_generation,
                        data.get("next_generation", 1),
                        max(rank_meta.key_to_generation.values(), default=0) + 1,
                    )
                    self.ranks[key_str] = rank_meta
                logging.info(
                    f"Successfully loaded metadata for {len(self.ranks)} ranks."
                )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logging.error(
                f"Failed to load or parse persistence file: {e}. Starting fresh.",
                exc_info=True,
            )
            self.ranks.clear()

    def save_to_disk(self):
        if not self.persistence_path:
            return

        logging.info("Persisting metadata to disk...")
        with self.global_lock:
            serializable_state = {}
            for key_str, rank_meta in self.ranks.items():
                with rank_meta.lock:
                    serializable_state[key_str] = {
                        "num_pages": rank_meta.num_pages,
                        "free_pages": rank_meta.free_pages,
                        "key_to_index": list(rank_meta.key_to_index.items()),
                        "key_to_generation": rank_meta.key_to_generation,
                        "next_generation": rank_meta.next_generation,
                    }

        try:
            temp_path = self.persistence_path.with_suffix(".tmp")
            with open(temp_path, "w") as f:
                json.dump(serializable_state, f, indent=4)
            temp_path.rename(self.persistence_path)
            logging.info(f"Metadata successfully persisted to {self.persistence_path}")
        except Exception as e:
            logging.error(f"Failed to save metadata to disk: {e}", exc_info=True)

    def schedule_save(self):
        if self.is_shutting_down or not self.persistence_path:
            return
        self.save_to_disk()
        self.save_timer = threading.Timer(self.save_interval, self.schedule_save)
        self.save_timer.start()

    def shutdown(self):
        logging.info("Shutting down metadata server...")
        self.is_shutting_down = True
        if self.save_timer:
            self.save_timer.cancel()
        self.save_to_disk()
        logging.info("Shutdown complete.")


# --- Global MetadataServer implementation ---
class Hf3fsMetadataServer:
    """HF3FS Metadata Server that manages metadata for multiple ranks."""

    def __init__(self, persistence_path: Optional[str] = None, save_interval: int = 60):
        self.state = GlobalMetadataState(persistence_path, save_interval)
        self.app = FastAPI(default_response_class=ORJSONResponse)

        self._setup_routes()

    def _setup_routes(self):
        """Setup FastAPI routes."""
        self.app.post("/{rank}/initialize")(self.initialize)
        self.app.post("/{rank}/exists")(self.exists)
        self.app.post("/{rank}/reserve_and_allocate_page_indices")(
            self.reserve_and_allocate_page_indices
        )
        self.app.post("/{rank}/confirm_write")(self.confirm_write)
        self.app.post("/{rank}/delete_keys")(self.delete_keys)
        self.app.post("/{rank}/clear")(self.clear)
        self.app.post("/{rank}/get_page_indices")(self.get_page_indices)

    def _rank_key(self, rank: int, namespace: str) -> str:
        """Generate the composite key for rank+namespace."""
        return f"{rank}:{namespace}"

    def get_rank_metadata(self, rank: int, namespace: str = "kv") -> RankMetadata:
        """Get rank metadata with proper error handling."""
        key = self._rank_key(rank, namespace)
        if key not in self.state.ranks:
            raise HTTPException(
                status_code=404,
                detail=f"Rank {rank} namespace '{namespace}' not initialized. Please call /{rank}/initialize first.",
            )
        return self.state.ranks[key]

    async def _read_json(self, request: Request) -> dict:
        """Parse request JSON with meteorjson."""
        body = await request.body()
        return meteorjson.loads(body)

    def _json_response(self, content: dict):
        """Return ORJSONResponse when available to bypass jsonable_encoder."""
        return ORJSONResponse(content)

    async def initialize(self, rank: int, request: Request):
        """Initialize a rank with specified number of pages."""
        data = await self._read_json(request)
        num_pages = data["num_pages"]
        namespace = data.get("namespace", "kv")
        key = self._rank_key(rank, namespace)
        with self.state.global_lock:
            if key in self.state.ranks:
                logging.info(
                    f"Rank {rank} namespace '{namespace}' already exists. Initialization request ignored."
                )
                if self.state.ranks[key].num_pages != num_pages:
                    logging.warning(
                        f"Rank {rank} namespace '{namespace}' initialized with different num_pages. Existing: {self.state.ranks[key].num_pages}, New: {num_pages}"
                    )
            else:
                logging.info(
                    f"Initializing new Rank {rank} namespace '{namespace}' with {num_pages} pages."
                )
                self.state.ranks[key] = RankMetadata(num_pages)
        return Response(status_code=204)

    async def exists(self, rank: int, request: Request):
        """Check if keys exist in metadata."""
        data = await self._read_json(request)
        keys = data["keys"]
        namespace = data.get("namespace", "kv")
        metadata = self.get_rank_metadata(rank, namespace)
        results = metadata.exists_keys(keys)
        return self._json_response({"exists": results})

    async def reserve_and_allocate_page_indices(self, rank: int, request: Request):
        """Reserve and allocate page indices for keys."""
        data = await self._read_json(request)
        namespace = data.get("namespace", "kv")
        metadata = self.get_rank_metadata(rank, namespace)
        keys = data["keys"]
        results = metadata.reserve_and_allocate_page_indices(keys)
        return self._json_response({"indices": results})

    async def confirm_write(self, rank: int, request: Request):
        """Confirm write operations and release pages."""
        data = await self._read_json(request)
        namespace = data.get("namespace", "kv")
        metadata = self.get_rank_metadata(rank, namespace)
        success_written_keys = data.get("written_keys_to_confirm", [])
        released_pages = data.get("pages_to_release", [])

        metadata.confirm_write(success_written_keys, released_pages)

        return Response(status_code=204)

    async def delete_keys(self, rank: int, request: Request):
        """Delete keys from metadata."""
        data = await self._read_json(request)
        namespace = data.get("namespace", "kv")
        metadata = self.get_rank_metadata(rank, namespace)
        metadata.delete_keys(data["keys"])
        return Response(status_code=204)

    async def clear(self, rank: int, request: Request):
        """Clear all metadata for a rank."""
        data = await self._read_json(request)
        namespace = data.get("namespace", "kv")
        metadata = self.get_rank_metadata(rank, namespace)
        metadata.clear_all()
        return Response(status_code=204)

    async def get_page_indices(self, rank: int, request: Request):
        """Get page indices for keys."""
        data = await self._read_json(request)
        namespace = data.get("namespace", "kv")
        metadata = self.get_rank_metadata(rank, namespace)
        keys = data["keys"]
        page_refs = metadata.get_page_indices_with_generations(keys)
        return self._json_response(
            {
                "indices": [
                    page_ref[0] if page_ref is not None else None
                    for page_ref in page_refs
                ],
                "generations": [
                    page_ref[1] if page_ref is not None else None
                    for page_ref in page_refs
                ],
            }
        )

    def run(self, host: str = "0.0.0.0", port: int = 18000):
        """Run the metadata server."""
        self.state.load_from_disk()
        if self.state.persistence_path:
            self.state.schedule_save()
            atexit.register(self.state.shutdown)

        import uvicorn

        logging.info(f"Starting metadata server on http://{host}:{port}")
        if self.state.persistence_path:
            logging.info(
                f"Persistence is ENABLED. Saving to '{self.state.persistence_path}' every {self.state.save_interval} seconds."
            )
        else:
            logging.info("Persistence is DISABLED.")

        uvicorn.run(self.app, host=host, port=port)


# --- Client implementation ---
class Hf3fsGlobalMetadataClient(Hf3fsMetadataInterface):
    """Global http metadata client for HF3FS."""

    def __init__(self, base_url: str, max_retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()

        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=0.3,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET", "POST"],
        )
        adapter = HTTPAdapter(
            max_retries=retry_strategy, pool_connections=256, pool_maxsize=256
        )
        self._session.mount("http://", adapter)

    def _post(self, endpoint: str, json_data: dict) -> dict:
        try:
            url = f"{self.base_url}/{endpoint}"
            headers = {"Content-Type": "application/json"}
            payload = meteorjson.dumps(json_data)  # type: ignore[union-attr]
            response = self._session.post(url, data=payload, headers=headers)
            response.raise_for_status()

            if response.status_code == 204 or not response.content:
                return {}
            return meteorjson.loads(response.content)  # type: ignore[union-attr]
        except requests.exceptions.RequestException as e:
            logging.error(f"Failed to POST to {endpoint} after retries: {e}")
            raise RuntimeError(f"Failed to connect to metadata server: {e}") from e

    def initialize(
        self, rank: int, num_pages: int, namespace: PoolName = PoolName.KV
    ) -> None:
        self._post(
            f"{rank}/initialize", {"num_pages": num_pages, "namespace": str(namespace)}
        )

    def reserve_and_allocate_page_indices(
        self, rank: int, keys: List[Tuple[str, str]], namespace: PoolName = PoolName.KV
    ) -> List[Tuple[bool, int]]:
        response = self._post(
            f"{rank}/reserve_and_allocate_page_indices",
            {"keys": keys, "namespace": str(namespace)},
        )
        return [tuple(item) for item in response.get("indices")]

    def confirm_write(
        self,
        rank: int,
        written_keys_to_confirm: List[Tuple[str, int]],
        pages_to_release: List[int],
        namespace: PoolName = PoolName.KV,
    ) -> None:
        self._post(
            f"{rank}/confirm_write",
            {
                "written_keys_to_confirm": written_keys_to_confirm,
                "pages_to_release": pages_to_release,
                "namespace": str(namespace),
            },
        )

    def delete_keys(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> None:
        self._post(f"{rank}/delete_keys", {"keys": keys, "namespace": str(namespace)})

    def exists(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> List[bool]:
        response = self._post(
            f"{rank}/exists", {"keys": keys, "namespace": str(namespace)}
        )
        return response.get("exists", [])

    def clear(self, rank: int, namespace: PoolName = PoolName.KV) -> None:
        self._post(f"{rank}/clear", {"namespace": str(namespace)})

    def get_page_indices(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> List[Optional[int]]:
        response = self._post(
            f"{rank}/get_page_indices", {"keys": keys, "namespace": str(namespace)}
        )
        return response.get("indices")

    def get_page_indices_with_generations(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> List[Optional[Tuple[int, Optional[int]]]]:
        response = self._post(
            f"{rank}/get_page_indices", {"keys": keys, "namespace": str(namespace)}
        )
        indices = response.get("indices") or []
        # Older metadata servers do not return generations; fall back to
        # page-index-only comparison in that case.
        generations = response.get("generations") or [None] * len(indices)
        return [
            (page_index, generation) if page_index is not None else None
            for page_index, generation in zip(indices, generations)
        ]


class Hf3fsLocalMetadataClient(Hf3fsMetadataInterface):
    """Local metadata client that directly operates on RankMetadata in memory without metadata server."""

    def __init__(self):
        self._metadata: Dict[str, RankMetadata] = {}  # key: "rank:namespace"

    def _ns_key(self, rank: int, namespace: PoolName) -> str:
        return f"{rank}:{namespace}"

    def _get_metadata(self, rank: int, namespace) -> RankMetadata:
        key = self._ns_key(rank, namespace)
        if key not in self._metadata:
            raise RuntimeError(
                f"Namespace '{namespace}' for rank {rank} not initialized"
            )
        return self._metadata[key]

    def initialize(
        self, rank: int, num_pages: int, namespace: PoolName = PoolName.KV
    ) -> None:
        key = self._ns_key(rank, namespace)
        if key not in self._metadata:
            self._metadata[key] = RankMetadata(num_pages)

    def reserve_and_allocate_page_indices(
        self, rank: int, keys: List[Tuple[str, str]], namespace: PoolName = PoolName.KV
    ) -> List[Tuple[bool, int]]:
        """Reserve and allocate page indices for keys."""
        return self._get_metadata(rank, namespace).reserve_and_allocate_page_indices(
            keys
        )

    def confirm_write(
        self,
        rank: int,
        written_keys_to_confirm: List[Tuple[str, int]],
        pages_to_release: List[int],
        namespace: PoolName = PoolName.KV,
    ) -> None:
        """Confirm write operations."""
        self._get_metadata(rank, namespace).confirm_write(
            written_keys_to_confirm, pages_to_release
        )

    def delete_keys(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> None:
        """Delete keys."""
        self._get_metadata(rank, namespace).delete_keys(keys)

    def exists(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> List[bool]:
        """Check if keys exist."""
        return self._get_metadata(rank, namespace).exists_keys(keys)

    def clear(self, rank: int, namespace: PoolName = PoolName.KV) -> None:
        """Clear all metadata for rank."""
        self._get_metadata(rank, namespace).clear_all()

    def get_page_indices(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> List[Optional[int]]:
        """Get page indices for keys."""
        return self._get_metadata(rank, namespace).get_page_indices(keys)

    def get_page_indices_with_generations(
        self, rank: int, keys: List[str], namespace: PoolName = PoolName.KV
    ) -> List[Optional[Tuple[int, int]]]:
        """Get (page index, generation) pairs for keys."""
        return self._get_metadata(rank, namespace).get_page_indices_with_generations(
            keys
        )


def run_metadata_server(
    host: str = "0.0.0.0",
    port: int = 18000,
    persistence_path: Optional[str] = None,
    save_interval: int = 60,
):
    """Run the HF3FS metadata server."""
    global server
    server = Hf3fsMetadataServer(
        persistence_path=persistence_path, save_interval=save_interval
    )

    server.run(host=host, port=port)


# --- Main Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HF3FS Metadata Server")
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Host to bind the server to."
    )
    parser.add_argument(
        "--port", type=int, default=18000, help="Port to run the server on."
    )
    parser.add_argument(
        "--persistence-path",
        type=str,
        default=None,
        help="Path to the file for persisting metadata. If not provided, persistence is disabled.",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=60,
        help="Interval in seconds for periodically saving metadata to disk.",
    )
    args = parser.parse_args()

    run_metadata_server(args.host, args.port, args.persistence_path, args.save_interval)
