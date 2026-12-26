import asyncio
from contextvars import ContextVar
from typing import Any, Dict, Optional


def job_etag(item: Dict[str, Any]) -> str:
    """Entity tag of a job's status and progress, for long-polling its status."""
    return f'"{item.get("status")}-{item.get("progress")}"'


# asyncio tasks spawned by a request inherit its scope; independent requests do not.
media_tenant: ContextVar[str | None] = ContextVar("media_tenant", default=None)


class AsyncDictStore:
    """A small async-safe in-memory key-value store for dict items.

    This encapsulates the usual pattern of a module-level dict guarded by
    an asyncio.Lock and provides simple CRUD methods that are safe to call
    concurrently from FastAPI request handlers and background tasks.
    """

    def __init__(self) -> None:
        self._items: dict[str, tuple[str | None, dict[str, Any]]] = {}
        self._lock = asyncio.Lock()
        # Wakes status long-polls; it shares the lock that guards the items.
        self._changed = asyncio.Condition(self._lock)

    def _owned(self, key: str) -> Optional[Dict[str, Any]]:
        entry = self._items.get(key)
        return entry[1] if entry and entry[0] == media_tenant.get() else None

    async def upsert(self, key: str, value: Dict[str, Any]) -> None:
        async with self._lock:
            if key in self._items and self._owned(key) is None:
                raise ValueError("Job ID already allocated")
            self._items[key] = (media_tenant.get(), value)
            self._changed.notify_all()

    async def update_fields(
        self, key: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        async with self._lock:
            item = self._owned(key)
            if item is None:
                return None
            item.update(updates)
            self._changed.notify_all()
            return item

    async def get(self, key: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            return self._owned(key)

    async def wait_for_change(
        self, key: str, *, etag: str, timeout_s: float
    ) -> Optional[Dict[str, Any]]:
        """The item once its job_etag differs from etag (or it is gone), else after timeout_s."""

        def moved() -> bool:
            item = self._owned(key)
            return item is None or job_etag(item) != etag

        async with self._changed:
            try:
                await asyncio.wait_for(self._changed.wait_for(moved), timeout_s)
            except asyncio.TimeoutError:
                pass
            return self._owned(key)

    async def pop(self, key: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            if self._owned(key) is None:
                return None
            item = self._items.pop(key)[1]
            self._changed.notify_all()
            return item

    async def list_page(
        self,
        *,
        after: Optional[str] = None,
        limit: int = 20,
        order: Optional[str] = "desc",
    ) -> Dict[str, Any]:
        """Return a created-time ordered page, with OpenAI-style cursor semantics."""
        normalized_order = (order or "desc").lower()
        reverse = normalized_order != "asc"
        async with self._lock:
            tenant = media_tenant.get()
            items = sorted(
                (item for owner, item in self._items.values() if owner == tenant),
                key=lambda item: item.get("created_at", 0),
                reverse=reverse,
            )

        if after is not None:
            try:
                index = next(i for i, item in enumerate(items) if item["id"] == after)
                items = items[index + 1 :]
            except StopIteration:
                items = []

        page = items[:limit]
        return {
            "data": page,
            "first_id": page[0]["id"] if page else None,
            "last_id": page[-1]["id"] if page else None,
            "has_more": len(items) > limit,
        }


class VideoJobStore(AsyncDictStore):
    def __init__(self) -> None:
        super().__init__()
        # job id -> output index -> (step, mime, payload) of its latest preview
        self._previews: dict[str, dict[int, tuple[int, str, bytes]]] = {}

    async def update_fields(
        self, key: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        item = await super().update_fields(key, updates)
        if item is not None and item.get("status") not in ("queued", "in_progress"):
            # the result replaces the previews
            self._previews.pop(key, None)
            item.pop("preview", None)
        return item

    async def pop(self, key: str) -> Optional[Dict[str, Any]]:
        item = await super().pop(key)
        if item is not None:
            self._previews.pop(key, None)
        return item

    async def record_scheduler_preview(
        self,
        job_id: str,
        output_index: int,
        *,
        step: int,
        total: int,
        mime: str,
        payload: bytes,
    ) -> None:
        async with self._lock:
            entry = self._items.get(job_id)
            if not entry or (job := entry[1])["status"] not in (
                "queued",
                "in_progress",
            ):
                return
            previews = self._previews.setdefault(job_id, {})
            if output_index in previews and previews[output_index][0] >= step:
                return  # an older preview arriving late
            previews[output_index] = (step, mime, payload)
            job["preview"] = {
                "step": max(entry[0] for entry in previews.values()),
                "total_steps": total,
                "mime_type": mime,
                "outputs": sorted(previews),
            }

    async def get_preview(
        self, job_id: str, output_index: int
    ) -> Optional[tuple[str, bytes]]:
        """(mime type, payload) of the latest preview of a running job's output."""
        async with self._lock:
            if self._owned(job_id) is None:
                return None
            entry = self._previews.get(job_id, {}).get(output_index)
            return None if entry is None else entry[1:]

    async def record_scheduler_progress(self, job_id: str, progress: int) -> None:
        # The internal scheduler knows only a server-issued job ID, not the tenant.
        # Give the listener a progress-only write, never an unscoped record accessor.
        async with self._lock:
            entry = self._items.get(job_id)
            if entry and (job := entry[1])["status"] in ("queued", "in_progress"):
                before = job_etag(job)
                job["status"] = "in_progress"
                job["progress"] = max(job["progress"], min(progress, 99))
                if job_etag(job) != before:
                    self._changed.notify_all()


VIDEO_STORE = VideoJobStore()
IMAGE_STORE = AsyncDictStore()
MESH_STORE = AsyncDictStore()
