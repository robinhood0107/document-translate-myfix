from __future__ import annotations

import ctypes
import errno
import os
import re
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Callable, Iterable, Literal

import psutil
from PIL import Image

from modules.utils.exceptions import OperationCancelledError

MAX_IMAGE_PIXELS = 200_000_000
ESTIMATED_PEAK_BYTES_PER_PIXEL = 15


@dataclass(frozen=True)
class ImageResourcePlan:
    """Read-only image safety facts with no workflow-routing decision."""

    page_count: int = 0
    largest_pixels: int = 0
    largest_page_peak_bytes: int = 0
    hard_cap_passed: bool = True


class ImageResourceLimitError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        path: str = "",
        width: int = 0,
        height: int = 0,
        pixels: int = 0,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.width = int(width)
        self.height = int(height)
        self.pixels = int(pixels)


@dataclass(frozen=True)
class HostMemorySnapshot:
    physical_available_bytes: int
    physical_total_bytes: int
    commit_available_bytes: int | None = None
    commit_limit_bytes: int | None = None
    cgroup_available_bytes: int | None = None
    cgroup_limit_bytes: int | None = None

    @property
    def limiting_headroom(self) -> tuple[str, int]:
        resources = [("physical", int(self.physical_available_bytes))]
        if self.commit_available_bytes is not None:
            resources.append(("commit", int(self.commit_available_bytes)))
        if self.cgroup_available_bytes is not None:
            resources.append(("cgroup", int(self.cgroup_available_bytes)))
        return min(resources, key=lambda item: item[1])

    @property
    def admission_available_bytes(self) -> int:
        return self.limiting_headroom[1]


@dataclass(frozen=True)
class MemoryPressureAssessment:
    pressure: Literal["adequate", "insufficient"]
    required_bytes: int
    available_bytes: int
    limiting_resource: str


@dataclass(frozen=True)
class HostMemoryWaitResult:
    ready: bool
    checks: int
    waited_seconds: float
    snapshot: HostMemorySnapshot


def _windows_commit_memory() -> tuple[int | None, int | None]:
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None, None
        return int(status.ullAvailPageFile), int(status.ullTotalPageFile)
    except (AttributeError, OSError):
        return None, None


@lru_cache(maxsize=1)
def _cgroup_memory_paths() -> tuple[Path, Path] | None:
    for root, limit_name, usage_name in (
        (Path("/sys/fs/cgroup"), "memory.max", "memory.current"),
        (Path("/sys/fs/cgroup/memory"), "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ):
        limit_path, usage_path = root / limit_name, root / usage_name
        if limit_path.is_file() and usage_path.is_file():
            return limit_path, usage_path
    return None


def _cgroup_memory() -> tuple[int | None, int | None]:
    paths = _cgroup_memory_paths()
    if paths is None:
        return None, None
    try:
        limit_text = paths[0].read_text(encoding="ascii").strip()
        usage_text = paths[1].read_text(encoding="ascii").strip()
        if limit_text == "max":
            return None, None
        limit, usage = int(limit_text), int(usage_text)
        if limit <= 0 or limit >= 1 << 60:
            return None, None
        return max(0, limit - usage), limit
    except (OSError, ValueError):
        return None, None


def host_memory_snapshot() -> HostMemorySnapshot:
    memory = psutil.virtual_memory()
    commit_available = commit_limit = None
    cgroup_available = cgroup_limit = None
    if os.name == "nt":
        commit_available, commit_limit = _windows_commit_memory()
    else:
        cgroup_available, cgroup_limit = _cgroup_memory()
    return HostMemorySnapshot(
        physical_available_bytes=int(memory.available),
        physical_total_bytes=int(memory.total),
        commit_available_bytes=commit_available,
        commit_limit_bytes=commit_limit,
        cgroup_available_bytes=cgroup_available,
        cgroup_limit_bytes=cgroup_limit,
    )


def classify_memory_pressure(
    snapshot: HostMemorySnapshot,
    required_bytes: int,
) -> MemoryPressureAssessment:
    required = max(0, int(required_bytes))
    limiting_resource, available = snapshot.limiting_headroom
    return MemoryPressureAssessment(
        "adequate" if available >= required else "insufficient",
        required,
        available,
        limiting_resource,
    )


def wait_for_host_memory_headroom(
    required_bytes: int,
    *,
    cancel_checker: Callable[[], bool] | None = None,
    timeout_seconds: float = 30.0,
) -> HostMemoryWaitResult:
    started_at = time.monotonic()
    deadline = started_at + max(0.0, float(timeout_seconds))
    delay = 0.25
    checks = 0
    while True:
        if cancel_checker is not None and cancel_checker():
            raise OperationCancelledError("Cancelled while waiting for host memory headroom.")
        snapshot = host_memory_snapshot()
        checks += 1
        if classify_memory_pressure(snapshot, required_bytes).pressure == "adequate":
            return HostMemoryWaitResult(
                True,
                checks,
                time.monotonic() - started_at,
                snapshot,
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return HostMemoryWaitResult(
                False,
                checks,
                time.monotonic() - started_at,
                snapshot,
            )
        time.sleep(min(delay, remaining))
        delay = min(delay * 2.0, 2.0)


def classify_memory_error(error: BaseException) -> Literal["host", "cuda"] | None:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        module = type(current).__module__.lower()
        name = type(current).__name__.lower()
        message = str(current).lower()
        if isinstance(current, MemoryError):
            return "host"
        if isinstance(current, OSError) and (
            current.errno == errno.ENOMEM or getattr(current, "winerror", None) == 1455
        ):
            return "host"
        if name == "outofmemoryerror" and module.startswith("torch"):
            return "cuda" if "cuda" in module or "cuda" in message else "host"
        if re.search(r"\bcuda(?: runtime)?(?: error)?:? out of memory\b", message):
            return "cuda"
        if any(
            marker in message
            for marker in (
                "defaultcpuallocator: can't allocate memory",
                "defaultcpuallocator: not enough memory",
                "std::bad_alloc",
            )
        ):
            return "host"
        current = current.__cause__ or current.__context__
    return None


def configure_pillow_image_policy() -> None:
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    warnings.filterwarnings("error", category=Image.DecompressionBombWarning)


configure_pillow_image_policy()


def _validated_dimensions(
    width: int,
    height: int,
    *,
    path: str = "",
) -> tuple[int, int]:
    width = int(width)
    height = int(height)
    pixels = width * height
    if width <= 0 or height <= 0 or pixels > MAX_IMAGE_PIXELS:
        raise ImageResourceLimitError(
            f"Image exceeds the supported {MAX_IMAGE_PIXELS:,}-pixel limit.",
            path=path,
            width=width,
            height=height,
            pixels=pixels,
        )
    return width, height


def inspect_image_stream_dimensions(
    stream: BinaryIO,
    *,
    source_label: str = "",
) -> tuple[int, int]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(stream) as image:
                width, height = (int(image.width), int(image.height))
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ImageResourceLimitError(
            f"Image exceeds the supported {MAX_IMAGE_PIXELS:,}-pixel limit.",
            path=source_label,
        ) from exc
    except (OSError, ValueError) as exc:
        raise ImageResourceLimitError(
            "Image dimensions could not be read safely.",
            path=source_label,
        ) from exc
    return _validated_dimensions(width, height, path=source_label)


@lru_cache(maxsize=512)
def _inspect_cached(path: str, size: int, mtime_ns: int) -> tuple[int, int]:
    del size, mtime_ns
    try:
        with open(path, "rb") as stream:
            return inspect_image_stream_dimensions(stream, source_label=path)
    except ImageResourceLimitError:
        raise
    except OSError as exc:
        raise ImageResourceLimitError(
            "Image dimensions could not be read safely.",
            path=path,
        ) from exc


def inspect_image_dimensions(path: str | os.PathLike[str]) -> tuple[int, int]:
    resolved = Path(path).resolve()
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise ImageResourceLimitError("Image file is missing.", path=str(resolved)) from exc
    return _inspect_cached(str(resolved), int(stat.st_size), int(stat.st_mtime_ns))


def build_image_resource_plan(
    resources: Iterable[tuple[str, int, int]],
    *,
    available_memory_bytes: int | None = None,
) -> ImageResourcePlan:
    largest_pixels = 0
    largest_page_peak = 0
    page_count = 0
    available = int(
        host_memory_snapshot().admission_available_bytes
        if available_memory_bytes is None
        else available_memory_bytes
    )

    for path, width, height in resources:
        width, height = _validated_dimensions(width, height, path=str(path))
        pixels = int(width) * int(height)
        page_peak = pixels * ESTIMATED_PEAK_BYTES_PER_PIXEL
        if page_peak > int(available * 0.70):
            raise ImageResourceLimitError(
                "The image fits the pixel limit but requires too much currently available memory.",
                path=str(path),
                width=width,
                height=height,
                pixels=pixels,
            )
        largest_pixels = max(largest_pixels, pixels)
        largest_page_peak = max(largest_page_peak, page_peak)
        page_count += 1

    return ImageResourcePlan(
        page_count=page_count,
        largest_pixels=largest_pixels,
        largest_page_peak_bytes=largest_page_peak,
        hard_cap_passed=True,
    )
