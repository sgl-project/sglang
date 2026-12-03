"""Account for media bytes and image pixels in request workers."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from threading import Lock

from sglang.srt.environ import envs

# same encoded ingress allowance as sglang-mm's MAX_REQUEST_BYTES
MAX_REQUEST_BYTES = 1280 << 20


class MediaBudgetExceeded(ValueError):
    pass


class ImagePixelBudgetExceeded(MediaBudgetExceeded):
    def __init__(self, per_image_limit: int | None = None):
        self.per_image_limit = per_image_limit
        super().__init__(self.public_message())

    def public_message(self) -> str:
        if self.per_image_limit is None:
            return "Images exceed the request pixel budget"
        return f"Image exceeds the {self.per_image_limit} pixel limit"


class ImagePixelBudget:
    def __init__(self, max_image_pixels: int, max_request_pixels: int):
        self.max_image_pixels = max_image_pixels
        self.remaining: int | None = (
            max_request_pixels if max_request_pixels > 0 else None
        )
        self.lock = Lock()

    def charge(self, size: tuple[int, int]) -> None:
        width, height = size
        pixels = width * height
        if 0 < self.max_image_pixels < pixels:
            raise ImagePixelBudgetExceeded(self.max_image_pixels)
        if self.remaining is not None:
            with self.lock:
                if pixels > self.remaining:
                    raise ImagePixelBudgetExceeded()
                self.remaining -= pixels


def _new_image_pixel_budget() -> ImagePixelBudget | None:
    max_image_pixels = envs.SGLANG_IMAGE_DECODE_MAX_PIXELS.get()
    max_request_pixels = envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.get()
    if max_image_pixels > 0 or max_request_pixels > 0:
        return ImagePixelBudget(max_image_pixels, max_request_pixels)
    return None


class MediaBudget:
    def __init__(self, limit: int):
        self.remaining = limit
        self.lock = Lock()
        self.image_pixels = _new_image_pixel_budget()

    def charge(self, size: int):
        with self.lock:
            if size > self.remaining:
                raise MediaBudgetExceeded("Media exceeds the request byte budget")
            self.remaining -= size


_active: ContextVar[MediaBudget | None] = ContextVar("media_budget", default=None)
_admitted_image_pixels: ContextVar[bytes | None] = ContextVar(
    "admitted_image_pixels", default=None
)


@contextmanager
def media_budget(limit: int = MAX_REQUEST_BYTES):
    budget = MediaBudget(limit)
    token = _active.set(budget)
    try:
        yield budget
    finally:
        _active.reset(token)


def charge_media_bytes(size: int):
    budget = _active.get()
    if budget is not None:
        budget.charge(size)


def get_image_pixel_budget(data: bytes | None = None) -> ImagePixelBudget | None:
    if data is not None and data is _admitted_image_pixels.get():
        return None
    budget = _active.get()
    if budget is not None:
        return budget.image_pixels
    # A standalone image load is its own scope.
    return _new_image_pixel_budget()


def admit_image_pixels(size: tuple[int, int]) -> None:
    budget = get_image_pixel_budget()
    if budget is not None:
        budget.charge(size)


@contextmanager
def decoding_admitted_image_pixels(data: bytes):
    """Allow a prechecked immutable image to enter a shared cache fill."""
    token = _admitted_image_pixels.set(data)
    try:
        yield
    finally:
        _admitted_image_pixels.reset(token)


# A snapshot has already paid for this exact immutable buffer. Other sources
# decoded by the same worker still consume the active request's allowance.
_admitted = ContextVar("admitted_media_buffer", default=None)


@contextmanager
def decoding_admitted_media(data):
    token = _admitted.set(data)
    try:
        yield
    finally:
        _admitted.reset(token)


def charge_media_buffer(data: bytes):
    if data is not _admitted.get():
        charge_media_bytes(len(data))


def charge_base64(encoded: str | bytes | bytearray):
    pad = "=" if isinstance(encoded, str) else b"="
    padding = 2 if encoded.endswith(pad * 2) else int(encoded.endswith(pad))
    charge_media_bytes(max(0, ((len(encoded) + 3) // 4) * 3 - padding))


class MediaThreadPool(ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        return super().submit(copy_context().run, fn, *args, **kwargs)


def clear_inherited_media_budget():
    _active.set(None)
    _admitted.set(None)
    _admitted_image_pixels.set(None)


@contextmanager
def ensure_media_budget():
    if _active.get() is not None:
        yield
    else:
        with media_budget():
            yield
